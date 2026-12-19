# Cardea: Learning How Much Robot Policies Should Rely on Imagination

TL;DR We use an imagination gate to control how much actions attend to the imagined future, and a gate policy learned from task success sets it in each state.

<img src="assets/teaser.png" width="100%"/>

> [**Cardea: Learning How Much Robot Policies Should Rely on Imagination**](https://orangesodahub.github.io/Cardea/)  
> Xiuyu Yang, Haoyu Zhen, Yuncong Yang, Junyi Cao, Xueyang Yu, Chuang Gan  
> *Preprint 2026 ([arXiv 2612.27229](https://arxiv.org/abs/2612.27229))*

## Environment Setup

```bash
git clone https://github.com/UMass-Embodied-AGI/Cardea.git
cd Cardea/

conda create -n cardea python=3.10 -y
conda activate cardea
pip install -r requirements.txt
```

Run all commands from the repository root. RoboTwin 2.0 is vendored in `thirdparty/fastwam/third_party/RoboTwin`: install its dependencies and download its assets into that folder with the [RoboTwin 2.0 guide](https://github.com/RoboTwin-Platform/RoboTwin), then run `python script/update_embodiment_config_path.py` inside it. Wan2.2-TI2V-5B is downloaded into `./checkpoints` on first use.

## Data Preparation

Download the RoboTwin 2.0 [LeRobot data](https://huggingface.co/datasets/yuanty/robotwin2.0-fastwam) of Fast-WAM into `data/robotwin2.0`, then run:

```bash
python cardea/tools/prepare_robotwin_clean_dataset.py --source-root data/robotwin2.0/robotwin2.0 --output-root data/robotwin2.0.clean
bash scripts/precompute_wan22_robotwin_text_embedding_cache.sh
bash scripts/precompute_wan22_robotwin_video_latent_cache.sh
bash scripts/precompute_wan22_action_dit_backbone.sh
```

## Training

#### Stage 1: Endpoint Training

Fill in `HF_TOKEN` and `WANDB_API_KEY` at the top of `scripts/train/wan22_5b_4gpu_zero1.sh`. Then train on 4 GPUs:

```bash
bash scripts/train/wan22_5b_4gpu_zero1.sh report_to=wandb
```

Checkpoints are saved to `runs/train/wan22_robotwin_joint_visual_gate_3cam384_1e-4/<timestamp>/checkpoints/step_*`.

#### Stage 2: Gate Policy

Each task gets its own gate policy. First generate the validation scenes of the task that the RoboTwin expert solves:

```bash
python scripts/make_eval_seeds.py --task open_microwave
```

> Check and set the stage-1 checkpoint path `train.backbone_checkpoint` in `configs/wan22_robotwin_gate_chunkwise_grpo_s32_r8_p2.yaml`.

Then train on 4 GPUs:

```bash
ROBOTWIN_TASK=open_microwave NUM_CHUNKS=18 ROBOTWIN_CUROBO_SKIP_BATCH_PLANNER=1 \
bash scripts/train/wan22_5b_adaptive_gate_grpo_4gpu.sh
```

> Check and set `ROBOTWIN_TASK`, `NUM_CHUNKS` and `ROBOTWIN_CUROBO_SKIP_BATCH_PLANNER` for each task.

Checkpoints are saved to `runs/train/wan22_robotwin_gate_chunkwise_grpo_logmul_s32_r8_p2/<timestamp>/checkpoints/`.

Warm up cuRobo once before the first run:

```bash
python -c "from curobo.types.base import TensorDeviceType; from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig; MotionGen(MotionGenConfig.load_from_robot_config('franka.yml', 'collision_table.yml', TensorDeviceType())).warmup()"
```

## Evaluation

`CKPT` is the stage-1 checkpoint. To test a fixed gate on all 50 tasks:

```bash
CKPT=runs/train/wan22_robotwin_joint_visual_gate_3cam384_1e-4/<timestamp> FIXED_VISUAL_GATE=0.5 \
bash scripts/eval/robotwin_all.sh
```

To test a gate policy on its task, also set `POLICY_CHECKPOINT` to its stage-2 checkpoint:

```bash
CKPT=runs/train/wan22_robotwin_joint_visual_gate_3cam384_1e-4/<timestamp> \
POLICY_CHECKPOINT=runs/train/wan22_robotwin_gate_chunkwise_grpo_logmul_s32_r8_p2/<timestamp>/checkpoints/top_eval/step_XXXXXX \
bash scripts/eval/robotwin_all.sh EVALUATION.task_name=open_microwave
```

## Acknowledgement

This code builds on [Fast-WAM](https://yuantianyuan01.github.io/FastWAM/), and [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin). `thirdparty/fastwam` keeps the Fast-WAM license, `thirdparty/fastwam/third_party/RoboTwin` keeps the RoboTwin license, and `cardea/dataset/lerobot` keeps the Apache 2.0 headers of LeRobot.

## BibTeX
If you find our work useful in your research, please consider citing our paper:
```bibtex
@article{yang2026cardea,
      title={Cardea: Learning How Much Robot Policies Should Rely on Imagination},
      author={Yang, Xiuyu and Zhen, Haoyu and Yang, Yuncong and Cao, Junyi and Yu, Xueyang and Gan, Chuang},
      journal={arXiv preprint arXiv:2612.27229},
      year={2026}
}
```
