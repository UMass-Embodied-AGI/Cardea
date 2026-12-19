import glob
import hashlib
import json
import os
import re
import numpy as np
import traceback
import torch
import torchvision.transforms.functional as transformsF
from typing import Optional, Any
from hydra.utils import instantiate
from omegaconf import DictConfig
from accelerate import PartialState
from loguru import logger

from cardea.dataset.lerobot.base_lerobot_dataset import BaseLerobotDataset
from cardea.dataset.lerobot.processors.fastwam_processor import FastWAMProcessor
from cardea.dataset.lerobot.utils.normalizer import save_dataset_stats_to_json, load_dataset_stats_from_json
from cardea.dataset.dataset_utils import ResizeSmallestSideAspectPreserving, CenterCrop, Normalize
from cardea.dataset.lerobot.video_latent_cache import VideoLatentCacheReader, to_plain_dict


DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"

_TASK_NAME_VERBS = frozenset(
    "place put pick move handover a2b left right dual two get press open close "
    "lift take shake scan turn stack adjust beat click".split()
)


def robotwin_task_sample_range(
    dataset_dirs: list[str], task_name: str
) -> tuple[int, int, int, int]:
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)
    ))))
    env_dir = os.path.join(repo_root, "thirdparty", "robotwin", "envs")
    tasks = sorted(
        os.path.basename(path)[:-3]
        for path in glob.glob(os.path.join(env_dir, "*.py"))
        if not os.path.basename(path).startswith("_")
    )
    if not tasks:
        raise FileNotFoundError(f"No RoboTwin task modules under {env_dir}.")
    if task_name not in tasks:
        raise ValueError(
            f"Unknown RoboTwin task {task_name!r}. "
            f"{len(tasks)} available, e.g. {tasks[:3]} ... {tasks[-3:]}."
        )

    if len(dataset_dirs) != 1:
        raise ValueError(
            f"Selecting a task needs exactly one dataset directory, got {dataset_dirs}."
        )
    episodes_path = os.path.join(str(dataset_dirs[0]), "meta", "episodes.jsonl")
    with open(episodes_path, encoding="utf-8") as handle:
        episodes = [json.loads(line) for line in handle if line.strip()]
    if len(episodes) % len(tasks):
        raise ValueError(
            f"{len(episodes)} episodes do not divide into {len(tasks)} tasks; "
            "the recording is not one equal block per task."
        )
    per_task = len(episodes) // len(tasks)

    index = tasks.index(task_name)
    first, last = per_task * index, per_task * (index + 1)
    lo = sum(episode["length"] for episode in episodes[:first])
    hi = lo + sum(episode["length"] for episode in episodes[first:last])

    tokens = [part for part in re.split(r"[_0-9]+", task_name) if len(part) > 2]
    content = [part for part in tokens if part not in _TASK_NAME_VERBS] or tokens
    blob = " ".join(
        instruction
        for episode in episodes[first:last]
        for instruction in episode["tasks"]
    ).lower()
    flat = re.sub(r"[^a-z0-9]", "", blob)
    if not any(
        token in haystack or token.rstrip("s") in haystack
        for token in content
        for haystack in (blob, flat)
    ):
        raise ValueError(
            f"Episodes [{first}, {last}) do not mention any of {content}, so they "
            f"are probably not {task_name!r}. First instruction: "
            f"{episodes[first]['tasks'][0]!r}"
        )

    logger.info(
        f"RoboTwin task {task_name!r} is task {index} of {len(tasks)}: "
        f"episodes [{first}, {last}), samples [{lo}, {hi}), {hi - lo} frames. "
        f"First instruction: {episodes[first]['tasks'][0]!r}"
    )
    return lo, hi, first, last

class RobotVideoDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        output_dir: str,
        dataset_dirs: list[str],
        shape_meta: dict[str, Any],
        num_frames: int = 33,
        video_size: list[int] = [384, 640],
        camera_key: str = None,
        processor: DictConfig = None,
        text_embedding_cache_dir: str = None,
        context_len: int = 128,
        pretrained_norm_stats: Optional[dict] = None,
        val_set_proportion: float = 0.05,
        is_training_set: bool = False,
        global_sample_stride: int = 1,
        action_video_freq_ratio: int = 1,
        skip_padding_as_possible: bool = False,
        max_padding_retry: int = 3,
        concat_multi_camera: str = "horizontal",
        load_text_embeds: bool = True,
        text_embedding_cache_tag: str = "wan22_t5_3b",
        zero_pad_text_context: bool = False,
        override_instruction: Optional[str] = None,
        video_latent_cache: Optional[dict[str, Any]] = None,
        strict_getitem: bool = False,
        task_name: Optional[str] = None,
        sample_range: Optional[list[int]] = None,
    ):
        cache_cfg = to_plain_dict(video_latent_cache) if video_latent_cache is not None else None
        self.video_latent_cache_enabled = bool(cache_cfg["enabled"]) if cache_cfg is not None else False
        self.video_latent_cache = None
        if self.video_latent_cache_enabled:
            filesystem = str(cache_cfg["filesystem"])
            if filesystem not in {"posix", "hdfs"}:
                raise ValueError(f"`video_latent_cache.filesystem` must be 'posix' or 'hdfs', got {filesystem}.")
            cache_dir = cache_cfg["cache_dir"]
            if cache_dir is None:
                raise ValueError("`video_latent_cache.cache_dir` is required when latent cache is enabled.")
            cache_dir = str(cache_dir).strip().lower()
            required = bool(cache_cfg["required"])
            manifest_path = os.path.join(cache_dir, "manifest.json")
            if not os.path.exists(manifest_path) and not required:
                logger.warning(f"Video latent cache is enabled but missing {manifest_path}; falling back to video decode.")
                self.video_latent_cache_enabled = False
            else:
                self.video_latent_cache = VideoLatentCacheReader(
                    cache_dir=cache_dir,
                    expected_metadata=cache_cfg["expected_metadata"],
                    verify_complete=bool(cache_cfg["verify_complete"]),
                    filesystem=filesystem,
                )

        self.lerobot_dataset = BaseLerobotDataset(
            dataset_dirs=dataset_dirs,
            shape_meta=shape_meta,
            obs_size=num_frames,
            action_size=num_frames - 1,
            val_set_proportion=val_set_proportion,
            is_training_set=is_training_set,
            global_sample_stride=global_sample_stride,
            download_videos=not self.video_latent_cache_enabled,
        )

        if task_name is not None:
            if sample_range is not None:
                raise ValueError("`task_name` and `sample_range` are exclusive.")
            lo, hi, first, last = robotwin_task_sample_range(dataset_dirs, str(task_name))
            episode_index = getattr(self.lerobot_dataset, "episode_data_index", None)
            if episode_index is not None:
                loader_lo = int(episode_index["from"][first].item())
                loader_hi = int(episode_index["to"][last - 1].item())
                if (lo, hi) != (loader_lo, loader_hi):
                    raise ValueError(
                        f"Task {task_name!r} spans samples [{lo}, {hi}) by the "
                        f"recording's metadata but [{loader_lo}, {loader_hi}) by the "
                        "loader's episode index; the loader is not presenting the "
                        "episodes in recorded order."
                    )
            sample_range = [lo, hi]
        if sample_range is not None and val_set_proportion >= 1e-6:
            raise ValueError(
                "Selecting a slice requires `val_set_proportion` to be zero, "
                f"got {val_set_proportion}: a split shuffles the episode order."
            )
        total_samples = len(self.lerobot_dataset)
        self._sample_offset = 0
        self._length = total_samples
        if sample_range is not None:
            if len(sample_range) != 2:
                raise ValueError(f"`sample_range` must be [lo, hi), got {sample_range}.")
            lo, hi = int(sample_range[0]), int(sample_range[1])
            if not 0 <= lo < hi <= total_samples:
                raise ValueError(
                    f"`sample_range` must satisfy 0 <= lo < hi <= {total_samples}, "
                    f"got [{lo}, {hi})."
                )
            self._sample_offset = lo
            self._length = hi - lo
            logger.info(
                f"Restricted dataset to samples [{lo}, {hi}): "
                f"{self._length} of {total_samples}."
            )

        self.num_frames = num_frames
        self.action_video_freq_ratio = action_video_freq_ratio

        assert (num_frames - 1) % self.action_video_freq_ratio == 0, \
            f"num_frames-1 must be divisible by action_video_freq_ratio, got {num_frames - 1} and {self.action_video_freq_ratio}"
        assert ((num_frames - 1) // self.action_video_freq_ratio) % 4 == 0, \
            f"video frames must be divisible by 4 for tokenization, got {(num_frames - 1) // self.action_video_freq_ratio}"
        self.video_sample_indices = list(range(0, num_frames, self.action_video_freq_ratio))

        self.camera_key = camera_key
        self.video_size = video_size
        self.text_embedding_cache_dir = text_embedding_cache_dir
        self.context_len = int(context_len)
        self.text_embedding_cache_tag = str(text_embedding_cache_tag)
        self.zero_pad_text_context = bool(zero_pad_text_context)
        self.skip_padding_as_possible = skip_padding_as_possible
        self.max_padding_retry = max_padding_retry
        self.concat_multi_camera = concat_multi_camera
        self.override_instruction = override_instruction
        self.load_text_embeds = load_text_embeds
        self.strict_getitem = strict_getitem

        self.lerobot_dataset._set_return_images(not self.video_latent_cache_enabled)

        self.resize_transform = ResizeSmallestSideAspectPreserving(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.crop_transform = CenterCrop(
            args={"img_w": self.video_size[1], "img_h": self.video_size[0]},
        )
        self.normalize_transform = Normalize(args={"mean": 0.5, "std": 0.5})

        if processor is not None:
            if isinstance(processor, DictConfig):
                processor: FastWAMProcessor = instantiate(processor)

            if not pretrained_norm_stats:
                if not is_training_set:
                    raise ValueError("pretrained_norm_stats must be provided for validation/test sets since we don't want to calculate stats on them.")
                if PartialState().is_main_process:
                    logger.info("Calculating dataset stats for normalization...")
                    dataset_stats = self.lerobot_dataset.get_dataset_stats(processor)
                    save_dataset_stats_to_json(dataset_stats, os.path.join(output_dir, "dataset_stats.json"))
                else:
                    dataset_stats = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    obj_list = [dataset_stats]
                    torch.distributed.broadcast_object_list(obj_list, src=0)
                    dataset_stats = obj_list[0]
            else:
                dataset_stats = load_dataset_stats_from_json(pretrained_norm_stats)
                logger.info(f"Using dataset stats: {pretrained_norm_stats}")
                if PartialState().is_main_process:
                    save_dataset_stats_to_json(dataset_stats, os.path.join(output_dir, "dataset_stats.json"))

            processor.set_normalizer_from_stats(dataset_stats)
            self.lerobot_dataset.set_processor(processor)

    def __len__(self):
        return self._length

    def _get(self, idx):
        sample_idx = self._sample_offset + idx
        sample = None
        for attempt in range(self.max_padding_retry + 1):
            sample = self.lerobot_dataset[sample_idx]

            if not self.skip_padding_as_possible:
                break

            action_is_pad = sample["action_is_pad"]
            image_is_pad = sample["image_is_pad"]
            proprio_is_pad = sample["proprio_is_pad"]
            has_pad = False
            if bool(action_is_pad.any().item()):
                has_pad = True
            if bool(image_is_pad.any().item()):
                has_pad = True
            if bool(proprio_is_pad.any().item()):
                has_pad = True

            if not has_pad or attempt >= self.max_padding_retry:
                break

            sample_idx = self._sample_offset + np.random.randint(self._length)

        actual_sample_idx = sample["idx"]
        if self._length != len(self.lerobot_dataset):
            probe = actual_sample_idx
            if isinstance(probe, torch.Tensor):
                probe = int(probe.item())
            if not self._sample_offset <= int(probe) < self._sample_offset + self._length:
                raise RuntimeError(
                    f"Sample {int(probe)} is outside the selected range "
                    f"[{self._sample_offset}, {self._sample_offset + self._length}); "
                    "a failed load was substituted from another part of the dataset."
                )
        if isinstance(actual_sample_idx, torch.Tensor):
            actual_sample_idx = int(actual_sample_idx.item())
        else:
            actual_sample_idx = int(actual_sample_idx)

        image_is_pad = sample["image_is_pad"][self.video_sample_indices]
        T_video = len(self.video_sample_indices)
        video = None
        video_latents = None

        if self.video_latent_cache_enabled:
            video_latents = self.video_latent_cache.get(actual_sample_idx)
        else:
            video = sample["pixel_values"]
            num_cameras = 1
            if video.ndim == 5:
                video = video[:, self.video_sample_indices, :, :, :]
                num_cameras, T_video, C, H, W = video.shape
            else:
                assert video.ndim == 4, f"Expected video to have shape [T, C, H, W], but got {video.shape}"
                video = video[self.video_sample_indices, :, :, :]
                T_video, C, H, W = video.shape

            video = video.view(num_cameras, T_video, C, H, W)
            if self.concat_multi_camera == "robotwin":
                if num_cameras != 3:
                    raise ValueError(
                        f"`concat_multi_camera='robotwin'` requires exactly 3 cameras, got {num_cameras}"
                    )
                cam_top = transformsF.resize(
                    video[0],
                    size=[256, 320],
                    interpolation=transformsF.InterpolationMode.BILINEAR,
                    antialias=True,
                )
                cam_left = transformsF.resize(
                    video[1],
                    size=[128, 160],
                    interpolation=transformsF.InterpolationMode.BILINEAR,
                    antialias=True,
                )
                cam_right = transformsF.resize(
                    video[2],
                    size=[128, 160],
                    interpolation=transformsF.InterpolationMode.BILINEAR,
                    antialias=True,
                )
                bottom = torch.cat([cam_left, cam_right], dim=-1)
                video = torch.cat([cam_top, bottom], dim=-2)
            elif num_cameras > 1:
                if self.concat_multi_camera == "horizontal":
                    video = torch.cat([video[i] for i in range(num_cameras)], dim=-1)
                elif self.concat_multi_camera == "vertical":
                    video = torch.cat([video[i] for i in range(num_cameras)], dim=-2)
                else:
                    raise ValueError(
                        f"Invalid concat_multi_camera: {self.concat_multi_camera}. "
                        "Expected one of: horizontal, vertical, robotwin."
                    )
            else:
                video = video.squeeze(0)

            video = self.resize_transform(video)
            video = self.crop_transform(video)
            video = self.normalize_transform(video)

            video = video.permute(1, 0, 2, 3)

        action = sample["action"]
        proprio = sample["proprio"][:-1, :]
        if T_video <= 1:
            raise ValueError(f"`video` must have at least 2 frames, got T={T_video}")
        if action.shape[0] % (T_video - 1) != 0:
            raise ValueError(
                f"`action` horizon must be divisible by `video` transitions, got {action.shape[0]} and {T_video - 1}"
            )

        task = sample["instruction"]

        if self.override_instruction is not None:
            task = self.override_instruction
        instruction = DEFAULT_PROMPT.format(task=task)

        context_data = dict()
        if self.load_text_embeds:
            context, context_mask = self._get_cached_text_context(instruction)
            context_data["context"] = context
            context_data["context_mask"] = context_mask

        data = {
            "action": action,
            "proprio": proprio,
            "prompt": instruction,
            **context_data,
            "image_is_pad": image_is_pad,
            "action_is_pad": sample["action_is_pad"],
            "proprio_is_pad": sample["proprio_is_pad"],
            "idx": actual_sample_idx,
        }
        if video_latents is not None:
            data["video_latents"] = video_latents
        else:
            data["video"] = video

        return data

    def _get_cached_text_context(self, prompt: str):
        if self.text_embedding_cache_dir is None:
            raise ValueError("text_embedding_cache_dir is not set.")
        cache_dir = self.text_embedding_cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        cache_path = os.path.join(
            cache_dir,
            f"{hashed}.text_len{self.context_len}.{self.text_embedding_cache_tag}.pt",
        )
        if not os.path.exists(cache_path):
            raise FileNotFoundError(
                f"Missing text embedding cache: {cache_path}. "
                "Run the model-specific text embedding precompute script first."
            )
        payload = torch.load(cache_path, map_location="cpu")
        context = payload["context"]
        context_mask = payload["mask"].bool()
        if context.ndim != 2:
            raise ValueError(
                f"Cached `context` must be 2D [L, D], got shape {tuple(context.shape)} in {cache_path}"
            )
        if context_mask.ndim != 1:
            raise ValueError(
                f"Cached `mask` must be 1D [L], got shape {tuple(context_mask.shape)} in {cache_path}"
            )
        if context.shape[0] != self.context_len:
            raise ValueError(
                f"Cached context_len mismatch: expected {self.context_len}, got {context.shape[0]} in {cache_path}"
            )
        if context_mask.shape[0] != self.context_len:
            raise ValueError(
                f"Cached mask_len mismatch: expected {self.context_len}, got {context_mask.shape[0]} in {cache_path}"
            )

        if self.zero_pad_text_context:
            context = context.clone()
            context[~context_mask] = 0.0
            context_mask = torch.ones_like(context_mask)

        return context, context_mask

    def __getitem__(self, idx):
        try:
            data = self._get(idx)
        except Exception as e:
            if self.strict_getitem:
                raise
            print(f"Error processing sample idx {idx}: {e}. Returning a random sample instead.")
            print(traceback.format_exc())
            random_idx = np.random.randint(len(self))
            data = self._get(random_idx)
        return data
