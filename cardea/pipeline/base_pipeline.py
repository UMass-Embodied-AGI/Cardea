from __future__ import annotations

import torch, os, math
import copy
import json
import shutil
import numpy as np
import sys
import re
import time

import diffusers
import transformers

from loguru import logger
from omegaconf import OmegaConf
from abc import ABC, abstractmethod
from PIL import Image
from omegaconf import DictConfig
from typing import Any, Dict, Tuple, List, Callable
from typing_extensions import Self
from tqdm.auto import tqdm
from pathlib import Path
from datetime import datetime, timedelta
from hydra.utils import instantiate

from torch.utils.data import DataLoader, Subset, default_collate
from torch.optim.lr_scheduler import ConstantLR, CosineAnnealingLR, LinearLR, SequentialLR

from accelerate import Accelerator
from accelerate.utils import (DistributedDataParallelKwargs, DistributedType, InitProcessGroupKwargs,
                              ProjectConfiguration)

from diffusers.utils.torch_utils import is_compiled_module


from cardea.experiments.robotwin.eval_runtime import validate_checkpoint_mot_mode
from cardea.dataset.dataset_utils import ResumableEpochSampler
from cardea.dataset.lerobot.robot_video_dataset import RobotVideoDataset

from cardea.utils import (flatten_dict, reset_memory, print_memory, get_gradient_norm)

torch.autograd.set_detect_anomaly(False)


os.umask(0o000)


def _optional_config_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null"}:
        return None
    return text


def _ensure_log_symlink(link_path: Path, target_path: Path) -> None:
    target_path = target_path.resolve(strict=False)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    link_path.parent.mkdir(parents=True, exist_ok=True)

    if link_path.is_symlink():
        if link_path.resolve(strict=False) == target_path:
            return
        link_path.unlink()
    elif link_path.exists():
        if target_path.exists():
            raise FileExistsError(f"Both pipeline log paths already exist: {link_path}, {target_path}")
        shutil.copyfile(link_path, target_path)
        link_path.unlink()

    link_path.symlink_to(target_path)


def configure_logging(
    logging_cfg: DictConfig,
    log_file: Path | None = None,
    log_link: Path | None = None,
    is_local_main_process: bool = False,
) -> None:
    logger.remove()
    console_format = "<green>[{time:MMDD-HH:mm:ss}]</green> | <level>{level:<8}</level> | <cyan>{name}:{line}</cyan> - {message}"

    process_enabled = (not logging_cfg.main_process_only) or is_local_main_process

    if process_enabled and logging_cfg.enable_console:
        logger.add(sys.stdout, level=logging_cfg.level, format=console_format, colorize=logging_cfg.colorize_console, backtrace=False, diagnose=False)
    if process_enabled and log_file is None and logging_cfg.log_file is not None:
        log_file = Path(logging_cfg.log_file)
    if process_enabled and log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        if log_link is not None:
            _ensure_log_symlink(log_link, log_file)
        logger.add(
            str(log_file),
            level=logging_cfg.file_level,
            format="[{time:YYYY-MM-DD HH:mm:ss.SSS}] | {level:<8} | {name}:{function}:{line} - {message}",
            backtrace=False,
            diagnose=False,
        )


class BasePipeline(ABC):

    _config: DictConfig
    _transformer_model = None

    accelerator: Accelerator

    _worker_init_fn: Callable
    _train_infer_batch: dict[str, Any] | None = None
    experiment_dir: Path
    seed: int
    batch_size: int
    max_train_steps: int
    num_train_epochs: int

    @property
    def device(self) -> torch.device:
        return next(self.transformer_model.parameters()).device

    @classmethod
    @abstractmethod
    def from_config(cls, config: DictConfig, **kwargs) -> Self:
        raise NotImplementedError

    @torch.no_grad()
    def _encode_prompt(
        self,
        prompt: str | list[str],
        dtype: torch.dtype = torch.float32,
        num_videos_per_prompt: int = 1,
        max_sequence_length: int = 226,
    ) -> torch.Tensor:
        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt)

        text_inputs = self.tokenizer(
            prompt,
            padding='max_length',
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors='pt',
        )
        text_input_ids = text_inputs.input_ids

        prompt_embeds = self.text_encoder(text_input_ids.to(self.device))[0]
        prompt_embeds = prompt_embeds.to(dtype=dtype, device=self.device)

        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_videos_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_videos_per_prompt, seq_len, -1)

        return prompt_embeds


    def _setup_train(self, config: DictConfig,
    ) -> Tuple[Accelerator, DataLoader, List[dict], torch.Generator, Dict[str, Any]]:
        output_dir = Path(config.output_dir)
        init_train = "DDP"
        logger.info(f"[Pipeline] Initializing {init_train} training accelerator ...")

        accelerator_project_config = ProjectConfiguration(project_dir=output_dir, logging_dir=output_dir)
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=config.find_unused_parameters)
        init_process_group_kwargs = InitProcessGroupKwargs(backend='nccl', timeout=timedelta(seconds=int(config.nccl_timeout)))
        report_to = _optional_config_str(OmegaConf.select(config, "report_to", default=None))
        wandb_enabled = bool(OmegaConf.select(config, "wandb.enabled", default=False)) or report_to == "wandb"
        if wandb_enabled and report_to is None:
            report_to = "wandb"
        accelerator = Accelerator(
            cpu=False,
            gradient_accumulation_steps=config.train.gradient_accumulation_steps,
            mixed_precision=config.train.mixed_precision,
            step_scheduler_with_optimizer=False,
            log_with=report_to,
            project_config=accelerator_project_config,
            kwargs_handlers=[ddp_kwargs, init_process_group_kwargs],
        )
        self.accelerator = accelerator
        self.gradient_accumulation_steps = int(config.train.gradient_accumulation_steps)
        logger.info(f"[Pipeline] Initialized accelerator on {accelerator.device=} state: {accelerator.state}")

        if accelerator.device == torch.device('cpu'):
            raise RuntimeError(f"[Pipeline] Invalid accelerator device: {accelerator.device}")
        generator = torch.Generator(accelerator.device).manual_seed(self._config.seed)

        weight_dtype = torch.float32
        if accelerator.mixed_precision == 'fp16':
            weight_dtype = torch.float16
        elif accelerator.mixed_precision == 'bf16':
            weight_dtype = torch.bfloat16
        logger.info(f"[Pipeline] Using {accelerator.mixed_precision=} and {weight_dtype=}")

        self._set_trainable()

        dataset_config = config.dataset
        train_dataset: RobotVideoDataset = instantiate(
            dataset_config.train,
            output_dir=self.experiment_dir.resolve().as_posix(),
        )
        if dataset_config.get("val") is None:
            val_dataset = train_dataset
        else:
            train_stats_path = dataset_config.train.get("pretrained_norm_stats")
            val_stats_path = dataset_config.val.get("pretrained_norm_stats")
            default_stats_path = (self.experiment_dir / "dataset_stats.json").resolve().as_posix()
            pretrained_norm_stats = val_stats_path or train_stats_path or default_stats_path
            logger.info(f"Building val dataset with pretrained_norm_stats: {pretrained_norm_stats}")
            val_dataset: RobotVideoDataset = instantiate(
                dataset_config.val,
                output_dir=self.experiment_dir.resolve().as_posix(),
            )
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self._check_dataset_length_consistent(train_dataset, "train_dataset")
        self._check_dataset_length_consistent(val_dataset, "val_dataset")

        self.train_sampler = ResumableEpochSampler(
            dataset=train_dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        self.train_dataloader = DataLoader(
            dataset=train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=self._worker_init_fn,
        )

        val_size = len(val_dataset) if val_dataset is not None else len(train_dataset)
        logger.info(f"Train/val dataset size: {len(train_dataset)}/{val_size}")

        if torch.backends.mps.is_available():
            accelerator.native_amp = False

        if accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()

        def unwrap_model(model):
            model = accelerator.unwrap_model(model)
            model = model._orig_mod if is_compiled_module(model) else model
            return model

        def save_model_hook(models, weights, output_dir):
            if accelerator.is_main_process:
                for model in models:
                    model = unwrap_model(model)
                    if not isinstance(model, self.checkpoint_model_cls):
                        raise ValueError(f"Unexpected save model: {model.__class__}")
                    model.save_checkpoint(output_dir, step=self.global_step)
            weights.clear()

        def load_model_hook(models, input_dir):
            while len(models) > 0:
                model = unwrap_model(models.pop())
                if not isinstance(model, self.checkpoint_model_cls):
                    raise ValueError(f"Unexpected load model: {model.__class__}")
                model.load_checkpoint(input_dir)

        accelerator.register_save_state_pre_hook(save_model_hook)
        accelerator.register_load_state_pre_hook(load_model_hook)

        scheduler_config = config.scheduler
        train_config = config.train
        total_train_steps = self._calc_total_train_steps()
        self.max_train_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)

        trainable_params = self._get_trainable_params()
        self.optimizer = torch.optim.AdamW(
            params=trainable_params,
            lr=float(scheduler_config.learning_rate),
            weight_decay=float(train_config.weight_decay),
            betas=(0.9, 0.95),
        )
        self.optimizer.zero_grad()

        self.lr_scheduler = self._build_scheduler(
            scheduler_type=str(scheduler_config.lr_scheduler_type),
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
            learning_rate=float(scheduler_config.learning_rate),
        )

        self.checkpoint_root = self.experiment_dir / "checkpoints"
        self.eval_dir = self.experiment_dir / "eval"
        self.checkpoint_root.mkdir(parents=True, exist_ok=True)
        self.eval_dir.mkdir(parents=True, exist_ok=True)

        if accelerator.distributed_type == DistributedType.DEEPSPEED:
            (
                self._transformer_model,
                self.optimizer,
                self.train_dataloader,
                self.lr_scheduler,
            ) = accelerator.prepare(
                self._transformer_model,
                self.optimizer,
                self.train_dataloader,
                self.lr_scheduler,
            )
        else:
            self._transformer_model, self.optimizer, self.train_dataloader, self.lr_scheduler = accelerator.prepare(
                self._transformer_model, self.optimizer, self.train_dataloader, self.lr_scheduler
            )
        self.optimizer.zero_grad()

        if accelerator.is_main_process and wandb_enabled:
            wandb_mode = _optional_config_str(OmegaConf.select(config, "wandb.mode", default=None)) or "online"
            wandb_id = _optional_config_str(OmegaConf.select(config, "wandb.id", default=None))
            wandb_name = _optional_config_str(OmegaConf.select(config, "wandb.name", default=None))
            wandb_group = _optional_config_str(OmegaConf.select(config, "wandb.group", default=None))
            tracker_name = _optional_config_str(OmegaConf.select(config, "wandb.project", default=None)) or "uwm_train"
            wandb_kwargs = {
                "mode": wandb_mode,
            }
            if wandb_id is not None:
                wandb_kwargs["id"] = wandb_id
                wandb_kwargs["resume"] = "allow"
            if wandb_name is not None:
                wandb_kwargs["name"] = wandb_name
            if wandb_group is not None:
                wandb_kwargs["group"] = wandb_group
            logger.info(
                f"[Pipeline] Initializing wandb: project={tracker_name} "
                f"name={wandb_name} id={wandb_id} mode={wandb_mode}"
            )
            try:
                accelerator.init_trackers(
                    tracker_name,
                    config=flatten_dict(config),
                    init_kwargs={"wandb": wandb_kwargs},
                )
            except Exception as exc:
                accelerator.trackers.clear()
                logger.error(
                    f"[Pipeline] wandb init failed ({type(exc).__name__}): {exc}. "
                    "Continuing without wandb."
                )

        if accelerator.is_main_process:
            logger.info('===== Memory before training =====')
            reset_memory(accelerator.device)
            print_memory(accelerator.device)

        total_batch_size = config.batch_size * accelerator.num_processes * config.train.gradient_accumulation_steps
        num_trainable_parameters = sum(param.numel() for param in trainable_params)
        accelerator.print("***** Running training *****")
        accelerator.print(f"  Num trainable parameters = {num_trainable_parameters}")
        accelerator.print(f"  Num examples = {len(train_dataset)}")
        accelerator.print(f"  Num batches each epoch = {len(self.train_dataloader)}")
        accelerator.print(f"  Num epochs = {config.scheduler.num_epochs}")
        accelerator.print(f"  Instantaneous batch size per device = {config.batch_size}")
        accelerator.print(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
        accelerator.print(f"  Gradient accumulation steps = {config.train.gradient_accumulation_steps}")
        accelerator.print(f"  Total optimization steps = {self.max_train_steps}")

        self.global_step = 0
        self.epoch = 0
        self.initial_global_step = 0
        self.initial_epoch = 0
        self.batch_in_epoch = 0
        self._last_checkpoint_step = None

        self._resume_or_load_checkpoint()
        scheduler = getattr(self.lr_scheduler, "scheduler", self.lr_scheduler)
        scheduler_step = getattr(scheduler, "last_epoch", None)
        if scheduler_step is None:
            raise TypeError(
                f"LR scheduler {type(scheduler).__name__} does not expose `last_epoch`; "
                "cannot verify scheduler/global-step consistency."
            )
        if int(scheduler_step) != self.global_step:
            raise RuntimeError(
                "LR scheduler state is incompatible with the restored global step: "
                f"scheduler last_epoch={int(scheduler_step)}, global_step={self.global_step}. "
                "This usually means the checkpoint was created with Accelerate's "
                "world-size scheduler multiplication enabled. Start a new run or load "
                "model weights only and create a fresh optimizer/scheduler."
            )

        if (
            'deepspeed_config' not in config
            or config.deepspeed_config is None
        ):
            accelerator.wait_for_everyone()

    def _set_trainable(self) -> None:
        self._transformer_model.eval()
        self._transformer_model.requires_grad_(False)

        self._transformer_model.dit.train()
        self._transformer_model.dit.requires_grad_(True)

        proprio_encoder = getattr(self._transformer_model, "proprio_encoder", None)
        if proprio_encoder is not None:
            proprio_encoder.train()
            proprio_encoder.requires_grad_(True)

    def _get_trainable_params(self) -> list:
        trainable_params = list(self._transformer_model.dit.parameters())
        proprio_encoder = getattr(self._transformer_model, "proprio_encoder", None)
        if proprio_encoder is not None:
            trainable_params.extend(list(proprio_encoder.parameters()))
        return trainable_params

    def _check_dataset_length_consistent(
        self,
        dataset: torch.utils.data.Dataset,
        dataset_name: str,
    ):
        if not hasattr(dataset, "__len__"):
            raise TypeError(f"`{dataset_name}` must implement __len__ for rank consistency checks.")

        local_length = len(dataset)
        gathered_lengths = self.accelerator.gather(
            torch.tensor([local_length], device=self.accelerator.device, dtype=torch.int64)
        ).reshape(-1)
        if torch.all(gathered_lengths == gathered_lengths[0]):
            return

        if self.accelerator.is_main_process:
            print(f"[dataset-check] {dataset_name} length mismatch across ranks after initialization:")
            for rank, rank_length in enumerate(gathered_lengths.cpu().tolist()):
                print(f"rank {rank}: {rank_length}")
        self.accelerator.wait_for_everyone()
        raise RuntimeError(
            f"{dataset_name} length mismatch across ranks: {gathered_lengths.cpu().tolist()}"
        )

    def _build_scheduler(
        self,
        scheduler_type: str,
        total_train_steps: int,
        warmup_steps: int,
        learning_rate: float,
    ):
        scheduler_type = str(scheduler_type).strip().lower()
        total_train_steps = max(int(total_train_steps), 1)
        warmup_steps = min(max(int(warmup_steps), 0), total_train_steps - 1)

        remaining_steps = max(total_train_steps - warmup_steps, 1)
        if scheduler_type == "cosine":
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=remaining_steps,
                eta_min=learning_rate * 0.01,
            )
        elif scheduler_type == "constant":
            main_scheduler = ConstantLR(self.optimizer, factor=1.0, total_iters=remaining_steps)
        else:
            raise ValueError(
                f"Unsupported lr_scheduler_type: {scheduler_type}. "
                "Expected one of: ['cosine', 'constant']."
            )

        if warmup_steps <= 0:
            return main_scheduler

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1.0 / warmup_steps,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        return SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_steps],
        )

    def _calc_total_train_steps(self) -> int:
        if self.max_train_steps is not None:
            return max(int(self.max_train_steps), 1)

        if not hasattr(self.train_dataset, "__len__"):
            raise TypeError("`train_dataset` must implement __len__ when `max_train_steps` is None.")

        num_processes = max(int(self.accelerator.num_processes), 1)
        global_batch_size = max(self.batch_size * num_processes, 1)
        micro_steps_per_epoch = max(math.ceil(len(self.train_dataset) / global_batch_size), 1)
        opt_steps_per_epoch = max(
            math.ceil(micro_steps_per_epoch / self.gradient_accumulation_steps),
            1,
        )
        return max(opt_steps_per_epoch * self.num_train_epochs, 1)

    def save_checkpoint(self) -> dict[str, str]:
        step_tag = f"step_{int(self.global_step):06d}"
        checkpoint_path = self.checkpoint_root / step_tag

        self.accelerator.wait_for_everyone()
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        self.accelerator.save_state(output_dir=checkpoint_path.as_posix())

        if self.accelerator.is_main_process:
            logger.info(f"[Pipeline] Saved checkpoint to {checkpoint_path.as_posix()} successfully.")
            trainer_state = {
                "global_step": int(self.global_step),
                "epoch": int(self.epoch),
                "batch_in_epoch": int(self.batch_in_epoch),
                "max_train_steps": int(self.max_train_steps),
            }
            (checkpoint_path / "trainer_state.json").write_text(
                json.dumps(trainer_state, ensure_ascii=True, indent=2) + "\n",
                encoding="utf-8",
            )

            OmegaConf.save(self._config, (self.checkpoint_root / "config.yaml").as_posix())

            limit = self._config.scheduler.get("num_checkpoint_limit")
            if limit is not None and int(limit) > 0:
                checkpoint_paths = sorted(
                    [path for path in self.checkpoint_root.glob("step_*") if path.is_dir()],
                    key=lambda path: path.name,
                )
                for old_checkpoint_path in checkpoint_paths[: max(len(checkpoint_paths) - int(limit), 0)]:
                    shutil.rmtree(old_checkpoint_path)
                    logger.info(f"[Pipeline] Pruned old checkpoint: {old_checkpoint_path.name}")

        self.accelerator.wait_for_everyone()
        self._last_checkpoint_step = int(self.global_step)
        return {
            "checkpoint_path": checkpoint_path.resolve().as_posix(),
        }

    def _resume_or_load_checkpoint(self) -> None:
        resume = self._config.train.get("resume")
        if resume in (None, "", "null", "None", False):
            return

        resume_path = Path(os.path.expandvars(str(resume).strip())).expanduser()
        logger.info(f"[Pipeline] Found resume path: {resume_path}")

        if str(resume).strip().lower() == "latest":
            checkpoint_paths = sorted(
                [path for path in self.checkpoint_root.glob("step_*") if path.is_dir()],
                key=lambda path: path.name,
            )
            if not checkpoint_paths:
                raise FileNotFoundError(f"No checkpoints found under {self.checkpoint_root}")
            resume_path = checkpoint_paths[-1]

        if (
            resume_path.is_dir()
            and (resume_path / "checkpoints").is_dir()
            and not (resume_path / "trainer_state.json").exists()
        ):
            resume_path = resume_path / "checkpoints"

        if resume_path.is_dir() and not (resume_path / "trainer_state.json").exists():
            checkpoint_paths = sorted(
                [path for path in resume_path.glob("step_*") if path.is_dir()],
                key=lambda path: path.name,
            )
            if checkpoint_paths:
                resume_path = checkpoint_paths[-1]

        if resume_path.is_dir():
            logger.info(f"[Pipeline] Resuming full training state from {resume_path}")
            self.load_training_state(resume_path)
            return

        raise FileNotFoundError(f"Resume checkpoint not found: {resume}")

    def load_training_state(self, checkpoint_dir: Path | str) -> None:
        checkpoint_dir = Path(checkpoint_dir)
        state_file = checkpoint_dir / "trainer_state.json"
        if not state_file.exists():
            raise FileNotFoundError(f"Missing trainer state file: {state_file}")

        payload = json.loads(state_file.read_text(encoding="utf-8"))
        self.accelerator.load_state(input_dir=checkpoint_dir.as_posix())

        self.global_step = int(payload["global_step"])
        self.epoch = int(payload["epoch"])
        self.batch_in_epoch = int(payload["batch_in_epoch"])
        self.train_sampler.set_epoch_offset(self.epoch)
        self.train_sampler.set_resume_batch_offset(self.batch_in_epoch)
        logger.info(
            f"[Pipeline] Restored dataloader progress: epoch={self.epoch} "
            f"batch_in_epoch={self.batch_in_epoch} "
            f"sample_offset={self.batch_in_epoch * self.batch_size * self.accelerator.num_processes}"
        )

        self.initial_global_step = int(self.global_step)
        self.initial_epoch = int(self.epoch)
        self._last_checkpoint_step = int(self.global_step)
        self.accelerator.wait_for_everyone()

    @abstractmethod
    def _train_step(self) -> Any:
        raise NotImplementedError

    def _get_train_infer_batch(self) -> dict[str, Any]:
        if self._train_infer_batch is not None:
            return self._train_infer_batch

        configured_indices = OmegaConf.select(
            self._config,
            "dataset.infer_samples_in_training",
            default=None,
        )
        if configured_indices is None:
            raise ValueError(
                "Training-time inference requires `dataset.infer_samples_in_training`."
            )
        sample_indices = [int(index) for index in configured_indices]
        if len(sample_indices) != 3 or len(set(sample_indices)) != 3:
            raise ValueError(
                "`dataset.infer_samples_in_training` must contain exactly three "
                f"distinct dataset indices, got {sample_indices}."
            )

        samples = []
        for sample_idx in sample_indices:
            if sample_idx < 0 or sample_idx >= len(self.train_dataset):
                raise IndexError(
                    f"Training inference sample index {sample_idx} is outside "
                    f"[0, {len(self.train_dataset)})."
                )
            sample = self.train_dataset[sample_idx]
            actual_idx = sample.get("idx")
            if isinstance(actual_idx, torch.Tensor):
                if actual_idx.numel() != 1:
                    raise ValueError(
                        f"Expected scalar dataset sample index, got {tuple(actual_idx.shape)}."
                    )
                actual_idx = int(actual_idx.item())
            else:
                actual_idx = int(actual_idx)
            if actual_idx != sample_idx:
                raise RuntimeError(
                    f"Dataset replaced fixed training inference sample {sample_idx} "
                    f"with {actual_idx}; choose a sample that loads without fallback."
                )
            samples.append(sample)

        self._train_infer_batch = default_collate(samples)
        logger.info(f"[train-infer] Fixed dataset sample indices: {sample_indices}")
        return self._train_infer_batch

    def _format_train_log(
        self,
        *,
        global_loss: float,
        last_lr: float,
        step_loss_info: dict[str, Any],
    ) -> str:
        message = (
            f"[train] step={self.global_step}/{self.max_train_steps} "
            f"epoch={self.epoch} batch_in_epoch={self.batch_in_epoch} "
            f"loss={global_loss:.6f} lr={last_lr:.6e}"
        )
        gamma_one_fraction = step_loss_info.get("visual_gate_one_fraction")
        if gamma_one_fraction is not None:
            message += f" gamma1_sample_fraction={float(gamma_one_fraction):.3f}"
        return message

    def train(self) -> None:
        config = copy.deepcopy(self._config)
        os.environ['WANDB_MODE'] = 'online'

        self._setup_train(config)
        self.transformer_model = self.accelerator.unwrap_model(self._transformer_model)
        if bool(config.train.get("initial_infer", False)):
            self.infer_joint()
            self.accelerator.wait_for_everyone()

        progress_bar = tqdm(
            range(0, self.max_train_steps),
            initial=self.initial_global_step,
            desc='Steps',
            disable=not self.accelerator.is_local_main_process,
        )

        data_iter = iter(self.train_dataloader)
        while self.global_step < self.max_train_steps:
            try:
                sample = next(data_iter)
                self.batch_in_epoch += 1
            except StopIteration:
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_dataloader)
                continue

            models_to_accumulate = [self._transformer_model]
            with self.accelerator.accumulate(*models_to_accumulate):
                gradient_norm_before_clip = None
                gradient_norm_after_clip = None

                tracker_logs = dict()
                printer_logs = dict()

                if self.accelerator.is_main_process:
                    memory_infos = {
                        'Allocated Memory': (torch.cuda.memory_allocated() / 1024 ** 3),
                        'Reserved Memory': (torch.cuda.memory_reserved() / 1024 ** 3),
                    }

                with self.accelerator.autocast():
                    step_loss, step_loss_info = self._train_step(
                        sample=sample,
                        batch_idx=self.batch_in_epoch,
                        step_idx=self.global_step,
                        epoch_idx=self.epoch,
                        loss_config=config.model.loss,
                    )

                self.accelerator.backward(step_loss)

                if self.accelerator.sync_gradients:
                    gradient_norm_before_clip, gradient_norm_after_clip = self._check_grad_norm(config)

                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        scheduler = getattr(self.lr_scheduler, "scheduler", self.lr_scheduler)
                        scheduler_step_before = int(scheduler.last_epoch)
                        self.lr_scheduler.step()
                        scheduler_step_after = int(scheduler.last_epoch)
                        if scheduler_step_after != scheduler_step_before + 1:
                            raise RuntimeError(
                                "LR scheduler must advance exactly once per synchronized optimizer update, "
                                f"but advanced {scheduler_step_after - scheduler_step_before} times "
                                f"({scheduler_step_before} -> {scheduler_step_after}). "
                                "Construct Accelerator with `step_scheduler_with_optimizer=False`."
                            )
                    self.optimizer.zero_grad(set_to_none=True)

                    progress_bar.update(1)
                    self.global_step += 1

                    global_loss = float(
                        self.accelerator.gather(step_loss.detach().float().reshape(1)).mean().item()
                    )

                    last_lr = self.lr_scheduler.get_last_lr()[0] if self.lr_scheduler is not None else self.learning_rate
                    tracker_logs.update(
                        {
                            "train/loss": global_loss,
                            "train/lr": float(last_lr),
                        }
                    )
                    for loss_key, loss_value in step_loss_info.items():
                        if isinstance(loss_value, torch.Tensor):
                            loss_value = loss_value.detach().float().mean().item()
                        try:
                            tracker_logs[f"train/{loss_key}"] = float(loss_value)
                        except (TypeError, ValueError):
                            continue

                    log_every = int(config.scheduler.log_every)
                    if self.accelerator.is_main_process and log_every > 0 and self.global_step % log_every == 0:
                        logger.info(
                            self._format_train_log(
                                global_loss=global_loss,
                                last_lr=float(last_lr),
                                step_loss_info=step_loss_info,
                            )
                        )

                    self.accelerator.log(tracker_logs, step=self.global_step)

                    if (
                        int(config.scheduler.save_every) > 0
                        and self.global_step % int(config.scheduler.save_every) == 0
                    ):
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                f"[Pipeline] step={self.global_step} "
                                f"checkpoint={ckpt_info['checkpoint_path']}"
                            )

                    if (
                        int(config.scheduler.eval_every) > 0
                        and self.global_step % int(config.scheduler.eval_every) == 0
                    ):
                        self.infer_joint(step=self.global_step)
                        self.accelerator.wait_for_everyone()

        if self.global_step > 0 and self._last_checkpoint_step != self.global_step:
            ckpt_info = self.save_checkpoint()
            if self.accelerator.is_main_process:
                logger.info(
                    f"[done] final checkpoint step={self.global_step} "
                    f"checkpoint={ckpt_info['checkpoint_path']}"
                )

        self.accelerator.end_training()

    @classmethod
    def _configure_eval_runtime(cls, config: DictConfig) -> dict[str, Any]:
        def is_null(value: Any) -> bool:
            return value in (None, "", "null", "None", False)

        def expand_path(path: str | os.PathLike[str]) -> Path:
            path = Path(os.path.expandvars(str(path).strip())).expanduser()
            return path if path.is_absolute() else (Path.cwd() / path).resolve()

        def step_from_dir(path: Path) -> int:
            match = re.match(r"^step_(\d+)$", path.name)
            if match is None:
                raise ValueError(f"Checkpoint directory must be named step_XXXXXX, got: {path}")
            return int(match.group(1))

        def safe_tag(value: str) -> str:
            value = str(value).strip().replace(".", "p")
            return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in value)

        if not hasattr(config, "eval") or is_null(config.eval.ckpt):
            raise ValueError("`eval.ckpt` is required for --mode eval.")

        ckpt_path = expand_path(str(config.eval.ckpt))
        if ckpt_path.is_dir() and (ckpt_path / "model.safetensors").is_file():
            checkpoint_dir = ckpt_path
            run_root = checkpoint_dir.parent.parent if checkpoint_dir.parent.name == "checkpoints" else checkpoint_dir.parent
        elif ckpt_path.is_dir() and ckpt_path.name == "checkpoints":
            run_root = ckpt_path.parent
            checkpoint_dirs = sorted(
                [path for path in ckpt_path.glob("step_*") if path.is_dir() and (path / "model.safetensors").is_file()],
                key=step_from_dir,
            )
            if not checkpoint_dirs:
                raise FileNotFoundError(f"No eval checkpoints with model.safetensors found under {ckpt_path}")
            checkpoint_dir = checkpoint_dirs[-1]
        elif ckpt_path.is_dir() and (ckpt_path / "checkpoints").is_dir():
            run_root = ckpt_path
            checkpoint_root = ckpt_path / "checkpoints"
            checkpoint_dirs = sorted(
                [path for path in checkpoint_root.glob("step_*") if path.is_dir() and (path / "model.safetensors").is_file()],
                key=step_from_dir,
            )
            if not checkpoint_dirs:
                raise FileNotFoundError(f"No eval checkpoints with model.safetensors found under {checkpoint_root}")
            checkpoint_dir = checkpoint_dirs[-1]
        else:
            raise FileNotFoundError(
                "`eval.ckpt` must be a run dir, checkpoints dir, or step dir containing model.safetensors. "
                f"Got: {ckpt_path}"
            )

        training_config_path = run_root / "checkpoints" / "config.yaml"
        validate_checkpoint_mot_mode(
            config,
            {
                "resolved_ckpt_dir": checkpoint_dir.resolve().as_posix(),
                "training_config_path": (
                    training_config_path.resolve().as_posix() if training_config_path.is_file() else None
                ),
            },
        )

        step = step_from_dir(checkpoint_dir)
        if is_null(config.eval.output_dir):
            cfg_tag = safe_tag(str(config.eval.text_cfg_scale))
            split_name = safe_tag(str(config.eval.split))
            name = config.eval.name
            run_tag = safe_tag(str(name).strip() if not is_null(name) else f"step_{step:06d}_cfg{cfg_tag}")
            suffix = f"{split_name}_{run_tag}"
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            parent_dir = run_root / "pipeline_eval"
            rank = int(os.getenv("RANK", "0"))
            world_size = int(os.getenv("WORLD_SIZE", "1"))
            if world_size <= 1:
                output_dir = parent_dir / f"{suffix}_{timestamp}"
            else:
                token = os.getenv("TORCHELASTIC_RUN_ID")
                if not token or token.lower() in {"none", "null"}:
                    token = "_".join([
                        os.getenv("MASTER_ADDR", "local"),
                        os.getenv("MASTER_PORT", "none"),
                        os.getenv("WORLD_SIZE", "1"),
                        f"ppid{os.getppid()}",
                    ])
                token = safe_tag(token)
                rendezvous_dir = parent_dir / ".eval_dir_rendezvous"
                rendezvous_dir.mkdir(parents=True, exist_ok=True)
                run_dir_file = rendezvous_dir / f"{token}_{suffix}.txt"
                if rank == 0:
                    output_dir = parent_dir / f"{suffix}_{timestamp}"
                    output_dir.mkdir(parents=True, exist_ok=True)
                    tmp_file = run_dir_file.with_suffix(".rank0.tmp")
                    tmp_file.write_text(output_dir.resolve().as_posix() + "\n", encoding="utf-8")
                    tmp_file.replace(run_dir_file)
                else:
                    deadline = time.time() + 120.0
                    while time.time() < deadline:
                        if run_dir_file.exists():
                            output_dir = Path(run_dir_file.read_text(encoding="utf-8").strip())
                            break
                        time.sleep(0.1)
                    else:
                        raise TimeoutError(f"Timed out waiting for shared eval dir file: {run_dir_file}")
        else:
            output_dir = expand_path(str(config.eval.output_dir))

        output_dir.mkdir(parents=True, exist_ok=True)
        config.output_dir = output_dir.resolve().as_posix()
        return {
            "checkpoint_dir": checkpoint_dir.resolve().as_posix(),
            "run_root": run_root.resolve().as_posix(),
            "checkpoint_step": int(step),
        }

    @torch.no_grad()
    def _eval_infer_joint_sample(
        self,
        sample: dict[str, Any],
        *,
        local_order: int,
        eval_info: dict[str, Any],
    ) -> None:
        eval_cfg = self._config.eval

        video = sample.get("video")
        video_latents = sample.get("video_latents")
        has_video = isinstance(video, torch.Tensor)
        has_video_latents = isinstance(video_latents, torch.Tensor)
        if has_video == has_video_latents:
            raise ValueError("Pipeline eval requires exactly one of `sample['video']` or `sample['video_latents']`.")

        input_image = None
        first_frame_latents = None
        input_source = "video"
        if has_video:
            if video.ndim == 5 and video.shape[0] == 1:
                video = video[0]
            if video.ndim != 4 or video.shape[0] != 3:
                raise ValueError(f"`sample['video']` must be [3,T,H,W], got {tuple(video.shape)}")
            input_image = video[:, 0]
            num_video_frames = int(video.shape[1])
            input_shape = tuple(video.shape)
            video_latents_shape = None
        else:
            if video_latents.ndim == 5 and video_latents.shape[0] == 1:
                video_latents = video_latents[0]
            if video_latents.ndim != 4:
                raise ValueError(f"`sample['video_latents']` must be [C,F,H,W], got {tuple(video_latents.shape)}")
            expected_channels = int(self.transformer_model.vae_config.vae_latent_dim)
            if video_latents.shape[0] != expected_channels:
                raise ValueError(
                    "`sample['video_latents']` channel dimension mismatch: "
                    f"expected {expected_channels}, got {video_latents.shape[0]}."
                )
            temporal_factor = int(self.transformer_model.vae_config.vae_stride[0])
            num_video_frames = (int(video_latents.shape[1]) - 1) * temporal_factor + 1
            first_frame_latents = video_latents[:, 0:1].unsqueeze(0)
            input_source = "video_latents"
            input_shape = tuple(video_latents.shape)
            video_latents_shape = list(video_latents.shape)

        action = sample.get("action")
        if not isinstance(action, torch.Tensor):
            raise ValueError("`sample['action']` must be provided for pipeline eval.")
        if action.ndim == 3 and action.shape[0] == 1:
            action = action[0]
        if action.ndim != 2:
            raise ValueError(f"`sample['action']` must be [T,A], got {tuple(action.shape)}")

        sample_idx_value = sample.get("idx")
        if isinstance(sample_idx_value, torch.Tensor):
            if sample_idx_value.numel() != 1:
                raise ValueError(f"Expected scalar sample idx, got shape {tuple(sample_idx_value.shape)}")
            sample_idx = int(sample_idx_value.detach().cpu().item())
        elif sample_idx_value is None:
            sample_idx = int(local_order)
        else:
            sample_idx = int(sample_idx_value)
        rank = int(eval_info["rank"])
        sample_name = f"sample_{sample_idx:08d}_rank{rank:02d}"
        sample_dir = Path(eval_info["infer_dir"]) / sample_name
        action_dir = sample_dir / f"{sample_name}_actions"

        prompt_data = sample.get("prompt")
        prompt = str(prompt_data) if prompt_data is not None else None

        context = sample.get("context")
        context_mask = sample.get("context_mask")
        if isinstance(context, torch.Tensor) and isinstance(context_mask, torch.Tensor):
            infer_prompt = None
        elif context is None and context_mask is None:
            context = None
            context_mask = None
            infer_prompt = prompt
        else:
            raise ValueError("`context` and `context_mask` must be provided together.")

        proprio = None
        if getattr(self.transformer_model, "proprio_encoder", None) is not None:
            sample_proprio = sample.get("proprio")
            if not isinstance(sample_proprio, torch.Tensor):
                raise ValueError("`sample['proprio']` is required because the checkpoint has a proprio encoder.")
            if sample_proprio.ndim == 2:
                proprio = sample_proprio[0]
            elif sample_proprio.ndim == 1:
                proprio = sample_proprio
            else:
                raise ValueError(f"`sample['proprio']` must be [T,D] or [D], got {tuple(sample_proprio.shape)}")

        action_is_pad = sample.get("action_is_pad")
        if isinstance(action_is_pad, torch.Tensor):
            if action_is_pad.ndim == 2 and action_is_pad.shape[0] == 1:
                action_is_pad = action_is_pad[0]
            if action_is_pad.ndim != 1:
                raise ValueError(f"`sample['action_is_pad']` must be [T], got {tuple(action_is_pad.shape)}")
            action_is_pad_np = action_is_pad.detach().cpu().numpy().astype(bool)
        else:
            action_is_pad_np = None

        action_horizon = int(action.shape[0])
        seed = int(self.seed) + int(sample_idx)

        logger.info(
            f"[pipeline-eval] rank={rank} sample={sample_idx} "
            f"input_source={input_source} input_shape={input_shape} action_shape={tuple(action.shape)} "
            f"cfg={float(eval_cfg.text_cfg_scale)} steps={int(eval_cfg.num_inference_steps)}"
        )
        output = self.transformer_model.infer_joint(
            prompt=infer_prompt,
            input_image=input_image,
            num_video_frames=num_video_frames,
            action_horizon=action_horizon,
            proprio=proprio,
            context=context,
            context_mask=context_mask,
            negative_prompt=" ",
            text_cfg_scale=float(eval_cfg.text_cfg_scale),
            num_inference_steps=int(eval_cfg.num_inference_steps),
            seed=seed,
            rand_device="cpu",
            first_frame_latents=first_frame_latents,
            visual_gate=OmegaConf.select(eval_cfg, "visual_gate", default=None),
        )

        if not bool(eval_cfg.save_each_sample):
            return None

        sample_dir.mkdir(parents=True, exist_ok=True)
        pred_action = output["action"]
        if isinstance(pred_action, (list, tuple)):
            if len(pred_action) != 1:
                raise ValueError(f"`output['action']` must contain one sample, got {len(pred_action)}.")
            pred_action = pred_action[0]
        if not isinstance(pred_action, torch.Tensor):
            raise TypeError(f"Unsupported `output['action']` type: {type(pred_action)!r}")
        if pred_action.ndim == 3 and pred_action.shape[0] == 1:
            pred_action = pred_action[0]
        if pred_action.ndim != 2:
            raise ValueError(f"`output['action']` must be [T,A] or [1,T,A], got {tuple(pred_action.shape)}")
        pred_action = pred_action.detach().float().cpu()

        gt_action = action.detach().float().cpu()
        action_payload = {
            "pred_action": pred_action.numpy().astype(np.float32),
            "gt_action": gt_action.numpy().astype(np.float32),
        }
        if action_is_pad_np is not None:
            action_payload["action_is_pad"] = action_is_pad_np

        action_mae = action_mse = action_max_abs = None
        if tuple(pred_action.shape) == tuple(gt_action.shape):
            action_error = pred_action - gt_action
            action_payload["action_abs_error"] = action_error.abs().numpy().astype(np.float32)
            action_mae = float(action_error.abs().mean().item())
            action_mse = float((action_error ** 2).mean().item())
            action_max_abs = float(action_error.abs().max().item())
        else:
            logger.warning(
                f"[pipeline-eval] Pred/GT action shape mismatch: {tuple(pred_action.shape)} vs {tuple(gt_action.shape)}."
            )

        action_dir.mkdir(parents=True, exist_ok=True)
        for name, array in action_payload.items():
            np.save(action_dir / f"{name}.npy", array)

        pred_frames = output["video"]
        gt_frames = []
        if has_video:
            video_to_save = video.detach().float().clamp(-1, 1).cpu()
        else:
            video_to_save = self._decode_video_latents_for_visualization(video_latents)
        for frame_idx in range(video_to_save.shape[1]):
            frame = ((video_to_save[:, frame_idx] + 1.0) * 127.5).round().clamp(0, 255).to(torch.uint8)
            gt_frames.append(Image.fromarray(frame.permute(1, 2, 0).numpy()))

        if not pred_frames:
            raise ValueError(f"Cannot save empty pred GIF for sample {sample_name}.")
        pred_frames[0].save(sample_dir / "pred.gif", save_all=True, append_images=pred_frames[1:], duration=100, loop=0)
        gt_frames[0].save(sample_dir / "first_frame.png")
        gt_frames[0].save(sample_dir / "gt.gif", save_all=True, append_images=gt_frames[1:], duration=100, loop=0)

        comparison_frames = []
        for pred_frame, gt_frame in zip(pred_frames, gt_frames):
            pred_frame = pred_frame.convert("RGB")
            gt_frame = gt_frame.convert("RGB")
            if pred_frame.size != gt_frame.size:
                raise ValueError(f"Pred/GT frame size mismatch: {pred_frame.size} vs {gt_frame.size}.")
            canvas = Image.new("RGB", (pred_frame.width * 2, pred_frame.height))
            canvas.paste(pred_frame, (0, 0))
            canvas.paste(gt_frame, (pred_frame.width, 0))
            comparison_frames.append(canvas)
        comparison_frames[0].save(
            sample_dir / "pred_gt.gif",
            save_all=True,
            append_images=comparison_frames[1:],
            duration=100,
            loop=0,
        )

        metadata = {
            "sample_idx": int(sample_idx),
            "sample_name": sample_name,
            "rank": rank,
            "local_order": int(local_order),
            "checkpoint_dir": str(eval_info["checkpoint_dir"]),
            "checkpoint_step": int(eval_info["checkpoint_step"]),
            "input_source": input_source,
            "video_shape": list(video.shape) if has_video else None,
            "video_latents_shape": video_latents_shape,
            "action_shape": list(action.shape),
            "pred_action_shape": list(pred_action.shape),
            "action_dir": action_dir.as_posix(),
            "num_video_frames": num_video_frames,
            "action_horizon": action_horizon,
            "num_inference_steps": int(eval_cfg.num_inference_steps),
            "text_cfg_scale": float(eval_cfg.text_cfg_scale),
            "seed": seed,
            "prompt": prompt or "",
            "action_mae": action_mae,
            "action_mse": action_mse,
            "action_max_abs": action_max_abs,
        }
        (sample_dir / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=True, indent=2) + "\n",
            encoding="utf-8",
        )

    def _setup_eval(self, config: DictConfig,
    ) -> Tuple[Accelerator, DataLoader, torch.Generator, Dict[str, Any]]:
        output_dir = Path(config.output_dir)
        logger.info("[Pipeline] Initializing pipeline evaluation accelerator ...")

        accelerator_project_config = ProjectConfiguration(project_dir=output_dir, logging_dir=output_dir)
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)
        init_process_group_kwargs = InitProcessGroupKwargs(backend='nccl', timeout=timedelta(seconds=int(config.nccl_timeout)))
        accelerator = Accelerator(
            cpu=False,
            mixed_precision=config.train.mixed_precision,
            log_with=None,
            project_config=accelerator_project_config,
            kwargs_handlers=[ddp_kwargs, init_process_group_kwargs],
        )
        self.accelerator = accelerator
        if accelerator.device == torch.device('cpu'):
            raise RuntimeError(f"[Pipeline] Invalid eval accelerator device: {accelerator.device}")

        if not self._eval_runtime:
            raise RuntimeError("Missing eval runtime info. Run pipeline eval through `Pipeline.from_config(..., mode='eval')`.")
        checkpoint_dir = str(self._eval_runtime["checkpoint_dir"])
        run_root = Path(str(self._eval_runtime["run_root"]))
        checkpoint_step = int(self._eval_runtime["checkpoint_step"])

        self._transformer_model.load_checkpoint(checkpoint_dir)
        self._transformer_model.eval()
        self._transformer_model.requires_grad_(False)
        self.transformer_model = self._transformer_model

        dataset_config = copy.deepcopy(config.dataset)
        split_name = str(config.eval.split)
        split_config = OmegaConf.select(dataset_config, split_name)
        if split_config is None:
            raise ValueError(f"`dataset.{split_name}` is not configured for pipeline eval.")
        if hasattr(split_config, "video_latent_cache") and bool(split_config.video_latent_cache.enabled):
            logger.info("[pipeline-eval] Using cached video latents for infer_joint input frames.")

        dataset_stats_path = None
        if run_root is not None and (run_root / "dataset_stats.json").is_file():
            dataset_stats_path = (run_root / "dataset_stats.json").resolve().as_posix()

        eval_dataset: RobotVideoDataset = instantiate(
            split_config,
            output_dir=self.experiment_dir.resolve().as_posix(),
            pretrained_norm_stats=dataset_stats_path,
        )
        self.eval_dataset = eval_dataset
        self._check_dataset_length_consistent(eval_dataset, "eval_dataset")

        sample_offset = max(int(config.eval.sample_offset), 0)
        if config.eval.num_samples is None:
            sample_end = len(eval_dataset)
        else:
            sample_end = min(sample_offset + max(int(config.eval.num_samples), 0), len(eval_dataset))
        all_indices = list(range(sample_offset, sample_end))
        rank = int(accelerator.process_index)
        world_size = int(accelerator.num_processes)
        local_indices = all_indices[rank::world_size]
        local_dataset = Subset(eval_dataset, local_indices)
        self.eval_indices = all_indices
        self.local_eval_indices = local_indices

        eval_dataloader = DataLoader(
            dataset=local_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=max(int(config.num_workers), 0),
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=self._worker_init_fn,
        )
        self.eval_dataloader = eval_dataloader

        infer_dir = self.experiment_dir / "infer_joint"
        infer_dir.mkdir(parents=True, exist_ok=True)

        eval_info = {
            "checkpoint_dir": Path(checkpoint_dir).resolve().as_posix(),
            "checkpoint_step": int(checkpoint_step),
            "run_root": run_root.resolve().as_posix() if run_root is not None else None,
            "dataset_stats_path": dataset_stats_path,
            "infer_dir": infer_dir.resolve().as_posix(),
            "split": split_name,
            "rank": rank,
            "world_size": world_size,
            "num_total_indices": len(all_indices),
            "num_local_indices": len(local_indices),
        }

        if accelerator.is_main_process:
            OmegaConf.save(config, (self.experiment_dir / "resolved_config.yaml").as_posix())
            (self.experiment_dir / "ckpt_info.json").write_text(
                json.dumps(eval_info, ensure_ascii=True, indent=2) + "\n",
                encoding="utf-8",
            )
            (self.experiment_dir / "eval_indices.json").write_text(
                json.dumps({"indices": all_indices}, ensure_ascii=True, indent=2) + "\n",
                encoding="utf-8",
            )
            logger.info(
                f"[pipeline-eval] output_dir={self.experiment_dir.resolve().as_posix()} "
                f"checkpoint={eval_info['checkpoint_dir']} total_samples={len(all_indices)} "
                f"world_size={world_size}"
            )

        generator = torch.Generator(device="cpu").manual_seed(int(config.seed) + rank)
        accelerator.wait_for_everyone()
        return accelerator, eval_dataloader, generator, eval_info

    @torch.no_grad()
    def eval(self) -> None:
        config = copy.deepcopy(self._config)
        accelerator, eval_dataloader, _generator, eval_info = self._setup_eval(config)
        progress_bar = tqdm(
            eval_dataloader,
            total=len(eval_dataloader),
            desc=f"Eval rank{accelerator.process_index}",
            disable=False,
            position=int(accelerator.local_process_index),
        )
        local_order = 0
        for batch in progress_bar:
            sample = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == 1:
                    sample[key] = value[0]
                elif isinstance(value, (list, tuple)) and len(value) == 1:
                    sample[key] = value[0]
                else:
                    sample[key] = value
            self._eval_infer_joint_sample(
                sample,
                local_order=local_order,
                eval_info=eval_info,
            )
            local_order += 1

        accelerator.wait_for_everyone()
        accelerator.end_training()

    def _check_grad_norm(self, config: DictConfig) -> Tuple[float, float]:
        gradient_norm_before_clip = get_gradient_norm(self._transformer_model.parameters())
        self.accelerator.clip_grad_norm_(self._transformer_model.parameters(), config.train.max_grad_norm)
        gradient_norm_after_clip = get_gradient_norm(self._transformer_model.parameters())

        if (gradient_norm_after_clip == 0 or gradient_norm_after_clip is None) and self.accelerator.state.deepspeed_plugin is None:
            raise RuntimeError(f'Got invalid gradient {gradient_norm_after_clip=}.')

        return gradient_norm_before_clip, gradient_norm_after_clip


