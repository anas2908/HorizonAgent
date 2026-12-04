# HorizonAgent: Explicit and Implicit Spatial Grounding for Aerial VLA Navigation

**CV805 Life-long Learning (Prof. Salman Khan), MBZUAI, Fall 2026: final project.**
Author: Anas Anwarul Haq Khan (anas.khan@mbzuai.ac.ae)

<p align="center">
  <a href="docs/HorizonAgent_CV805_Final_Report.pdf"><img src="https://img.shields.io/badge/report-PDF-b31b1b.svg" alt="report"></a>
  <a href="https://github.com/anas2908/GRID-UAV/releases/tag/v1.0"><img src="https://img.shields.io/badge/weights-v1.0-1f6fb4.svg" alt="weights"></a>
</p>

**Report:** [`docs/HorizonAgent_CV805_Final_Report.pdf`](docs/HorizonAgent_CV805_Final_Report.pdf)
**Pretrained weights:** <https://github.com/anas2908/GRID-UAV/releases/tag/v1.0> (see [Pretrained weights](#pretrained-weights))

<p align="center">
  <img src="docs/assets/teaser.png" width="100%" alt="HorizonAgent teaser">
</p>

HorizonAgent is a vision-language-action (VLA) policy for aerial vision-language navigation. The UAV sees the world only through a forward and a downward RGB camera, receives a description of the target and a coarse bearing, and outputs forward, vertical and yaw commands or `LAND`.

Following the distinction between **explicit** and **implicit** regularization in continual learning (CV805, Lecture 3), HorizonAgent gives a pretrained VLA 3D knowledge in two complementary ways:

1. **Explicit 3D lifting.** An aerial metric depth model Φ estimates the range along each pixel ray in both cameras. Every visual token is placed at its 3D position in the UAV body frame, and these positions are added to the tokens through a Fourier-feature MLP (`horizonagent/geometry.py`, `horizonagent/model.py`).
2. **Implicit geometric alignment (training only).** The policy's visual tokens at layer 24 of the language model are aligned with the features of a frozen VGGT teacher, a form of feature distillation (`horizonagent/alignment.py`). The alignment head and the teacher are discarded after training, so they add nothing at inference.

The policy is built on OpenVLA-7B with LoRA. On TravelUAV (3,005 test episodes) it raises success over the state of the art (AeroVLA, same headless evaluation) from 41.7% to 48.2% and is the best on every split.

<p align="center">
  <img src="docs/assets/pipeline.png" width="100%" alt="HorizonAgent pipeline">
</p>

**Flight videos on the unseen map.** Top and side views of the flight paths; the star marks the target.

<p align="center">
  <img src="docs/assets/videos/flight_1.gif" width="100%" alt="270 m route, man by a fence"><br>
  <em>270 m route: the man by a metal fence</em>
</p>

<p align="center">
  <img src="docs/assets/videos/flight_2.gif" width="100%" alt="202 m route, man next to a fence"><br>
  <em>202 m route: the man next to a fence</em>
</p>

<p align="center">
  <img src="docs/assets/videos/flight_3.gif" width="100%" alt="148 m route, blue motorcycle"><br>
  <em>148 m route: the blue motorcycle</em>
</p>

**Failure case.** [Video](docs/assets/videos/failures/failure_1.gif) of an unseen-map episode in which HorizonAgent sends `LAND` before reaching the 20 m success radius.

## Contents

- [Quick start (demo)](#quick-start-demo)
- [Installation and dependencies](#installation-and-dependencies)
- [Pretrained weights](#pretrained-weights)
- [Data and simulator](#data-and-simulator)
- [Evaluation](#evaluation)
- [Training from scratch](#training-from-scratch)
- [Repository layout](#repository-layout)
- [Results](#results)
- [Code this project builds on](#code-this-project-builds-on)
- [License](#license)

## Quick start (demo)

On a Linux machine with a CUDA GPU (about 20 GB of memory) and Python 3.10:

```bash
git clone https://github.com/anas2908/HorizonAgent.git && cd HorizonAgent && bash scripts/quickstart.sh
```

The script does four things:

1. Installs the package (and PyTorch 2.1.2 for CUDA 11.8 if PyTorch is missing).
2. Downloads the pretrained weights from the [release page](https://github.com/anas2908/GRID-UAV/releases/tag/v1.0) into `checkpoints/horizonagent/`.
3. Fetches OpenVLA-7B from Hugging Face.
4. Runs `horizonagent/demo.py`, one inference step on the sample inputs below.

**Sample inputs** (`docs/assets/example/`): a 256×256 front image `front.png`, a 256×256 downward image `down.png`, the coarse bearing `forward-right` and the target description *"The red car with white stripes and a sunroof is parked on a cracked asphalt surface in an urban area ..."* (the default in `demo.py`).

**Sample output.** The demo prints the generated action tokens, the decoded command and the median depth that Φ predicts for each camera:

```text
output:  <three action bins> [LAND]
action:  forward ... m, down ... m, yaw ... rad, land ...
depth:   front median ... m, down median ... m
```

Add `--save-depth depth.npy` to also save the two 64×64 range maps. The demo runs on other frames too:

```bash
python -m horizonagent.demo --weights checkpoints/horizonagent \
    --front my_front.png --down my_down.png --hint "to your left" \
    --description "The white truck is parked on a residential street."
```

or from Python:

```python
from PIL import Image
from horizonagent.actions import navigation_prompt
from horizonagent.policy import HorizonAgentPolicy

policy = HorizonAgentPolicy("checkpoints/horizonagent")
front, down = Image.open("front.png"), Image.open("down.png")
prompt = navigation_prompt("forward-left ", "The white truck is parked on a residential street.")
print(policy.generate(policy.prepare(front, down, prompt)))
```

Front and down images must be 256×256 RGB, as rendered by the TravelUAV simulator. The hint is one of the coarse bearings used in training: `straight ahead`, `forward-left`, `forward-right`, `to your left`, `to your right`, `to your left rear` or `to your right rear`.

## Installation and dependencies

```bash
conda create -n horizonagent python=3.10 -y
conda activate horizonagent
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -e .            # inference
pip install -e ".[train]"   # adds VGGT, needed only for training
```

`requirements.txt` lists the same pinned packages for `pip install -r requirements.txt`.

| Package | Version | Used for |
|---|---|---|
| CUDA toolkit | 11.8 | GPU build of PyTorch |
| `torch`, `torchvision` | 2.1.2, 0.16.2 | model, training, inference |
| `transformers`, `tokenizers` | 4.42.4, 0.19.1 | OpenVLA-7B backbone and tokenizer |
| `peft` | 0.11.1 | LoRA adapters |
| `accelerate` | 0.32.1 | multi-GPU training |
| `timm` | 0.9.10 | OpenVLA vision encoders |
| `safetensors`, `huggingface_hub` | ≥0.4, ≥0.23 | loading and downloading weights |
| `sentencepiece` | 0.1.99 | Llama-2 tokenizer |
| `numpy`, `scipy` | 1.26.3, ≥1.11 | geometry, bearings |
| `pillow`, `opencv-python`, `einops`, `tqdm` | see `pyproject.toml` | images, utilities |
| `vggt` (optional, `[train]`) | commit `a288dd0` | frozen teacher for implicit alignment |
| `flash-attn` (optional) | any | faster attention |
| `7z` (`apt install p7zip-full`) | any | extracting the TravelUAV archives |
| `airsim` 1.8.1 + AeroVLA harness | fixed commit | closed-loop evaluation (`scripts/setup_eval.sh`) |

## Pretrained weights

The released weights are hosted on this GitHub release:

**<https://github.com/anas2908/GRID-UAV/releases/tag/v1.0>**

| File | Size | Description | Place it at |
|---|---|---|---|
| `adapter_model.safetensors` | 473 MB | LoRA (r = 64) and projector weights, including the 3D position MLP and camera embedding | `checkpoints/horizonagent/policy/` |
| `adapter_config.json` | 1 KB | PEFT configuration | `checkpoints/horizonagent/policy/` |
| `aerial_depth.pt` | 1.3 GB | Aerial metric depth model Φ (Depth Anything V2 Large, fine-tuned on TravelUAV) | `checkpoints/horizonagent/depth/` |
| `SHA256SUMS` | 1 KB | checksums of the files above | `checkpoints/horizonagent/` |

Download them with the script, which places every file and verifies the checksums:

```bash
bash scripts/download_weights.sh checkpoints/horizonagent
```

or by hand:

```bash
BASE=https://github.com/anas2908/GRID-UAV/releases/download/v1.0
mkdir -p checkpoints/horizonagent/policy checkpoints/horizonagent/depth
curl -L -o checkpoints/horizonagent/policy/adapter_model.safetensors $BASE/adapter_model.safetensors
curl -L -o checkpoints/horizonagent/policy/adapter_config.json      $BASE/adapter_config.json
curl -L -o checkpoints/horizonagent/depth/aerial_depth.pt            $BASE/aerial_depth.pt
curl -L -o checkpoints/horizonagent/SHA256SUMS                       $BASE/SHA256SUMS
(cd checkpoints/horizonagent && sha256sum -c SHA256SUMS)
```

The resulting layout is:

```text
checkpoints/horizonagent/
├── policy/adapter_config.json
├── policy/adapter_model.safetensors
├── depth/aerial_depth.pt
└── SHA256SUMS
```

The pretrained backbone, [`openvla/openvla-7b`](https://huggingface.co/openvla/openvla-7b), is downloaded automatically from Hugging Face at a pinned revision. On a cluster without internet access, download it once and set `HORIZONAGENT_BASE_MODEL=/path/to/openvla-7b`.

## Data and simulator

All data comes from public sources:

- [TravelUAV](https://github.com/prince687028/TravelUAV) benchmark (UAV-Need-Help task): trajectories on Hugging Face at [`wangxiangyu0814/TravelUAV`](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV) and simulator scenes at [`wangxiangyu0814/TravelUAV_env`](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_env).
- Training manifest: the curated set of 7,611 trajectories and 410,450 frames released with AeroVLA at [`XuPeng23/AerialVLA`](https://huggingface.co/XuPeng23/AerialVLA).

```bash
bash scripts/download_data.sh data   # training manifest, TravelUAV archives and simulator scenes
bash scripts/prepare_data.sh data    # extracts the archives to data/dataset_raw and builds merged_data.json
```

After these steps, `data/` contains:

```text
data/
├── aerovla_train_dataset.json   # training manifest (410,450 rows)
├── traveluav_zips/              # downloaded split archives (can be removed after extraction)
├── dataset_raw/                 # <Map>/<trajectory>/{frontcamera,downcamera,...}/000123.png, log/, merged_data.json
└── envs/                        # Unreal Engine scenes: carla_town_envs/, closeloop_envs/, extra_envs/
```

The full TravelUAV download is about 480 GB, and the simulator scenes are another 84 GB. If disk space is short, extract only the front and down images that training uses:

```bash
python -m horizonagent.prepare_data --manifest data/aerovla_train_dataset.json \
    --archives data/traveluav_zips --output data/dataset_raw --with-depth
```

## Evaluation

Closed-loop evaluation uses the TravelUAV AirSim interface as released with AeroVLA, fetched at a fixed commit. The test set is the official one: 3,005 episodes split into Seen (1,418), Unseen Object (629) and Unseen Map (958).

```bash
bash scripts/setup_eval.sh                                  # harness, AirSim client and test splits
WEIGHTS=checkpoints/horizonagent bash scripts/eval.sh       # all splits; writes eval_results/horizonagent
```

`scripts/eval.sh` starts the simulator server on `GPU` (default 0) and `PORT` (default 30000), runs every map of every split, and then prints SR, OSR, NE and SPL for the Full, Easy and Hard subsets. To run some splits only, set `SPLITS`, for example `SPLITS=unseen_map_valset`. Per-map results go to `eval_results/horizonagent/metrics_per_map.csv` and the summary to `metrics_summary.csv`.

All numbers below were obtained on headless GPUs (no attached display), as is typical on clusters.

## Training from scratch

The full pipeline has three stages. The commands below assume 4 GPUs (A100 40 GB); set `GPUS` to change this. The global batch size stays fixed and gradient accumulation is adjusted automatically.

**1. Aerial depth model Φ** (optional; the released Φ can be used instead). This stage fine-tunes Depth Anything V2 Large (metric, Virtual KITTI) on TravelUAV's ground-truth depth for the front and down cameras:
- SiLog loss
- learning rate 5e-5 for the head and 5e-6 for the encoder
- 3 epochs at a batch of 16 frame pairs
- trajectory-level 80/10/10 split

```bash
bash scripts/train_depth.sh      # writes checkpoints/aerial_depth/aerial_depth.pt
```

**2. Depth cache.** This runs Φ once on every training frame and stores 64×64 range maps in a 6.7 GB float16 array.

```bash
DEPTH=checkpoints/horizonagent/depth/aerial_depth.pt bash scripts/build_depth_cache.sh
```

**3. Policy.** This starts from OpenVLA-7B, trains LoRA (r 64, α 128), the projector, the 3D position MLP and the camera embedding, and adds VGGT alignment with weight 0.5:
- 5 epochs (32,065 steps)
- batch 64
- learning rate 2e-4, cosine schedule

```bash
bash scripts/train_horizonagent.sh   # writes checkpoints/horizonagent_train/final
```

To evaluate the result, copy `checkpoints/horizonagent_train/final` to `checkpoints/horizonagent/policy`.

## Repository layout

```text
HorizonAgent/
├── horizonagent/                 # the Python package
│   ├── __init__.py
│   ├── model.py                  # two-view encoder, Ego3D position embedding (Fourier MLP), camera embedding, projector
│   ├── geometry.py               # ray-range back-projection of 4 depth samples per token into the UAV body frame
│   ├── alignment.py              # frozen VGGT teacher, alignment head h_psi and cosine alignment loss
│   ├── depth.py                  # aerial metric depth model Φ (build, load, predict 64x64 range maps)
│   ├── actions.py                # 99-bin action tokens, LAND, prompts, coarse bearing from the target position
│   ├── data.py                   # training dataset (front/down frames, cached depth, teacher views) and collator
│   ├── policy.py                 # HorizonAgentPolicy: inference wrapper (prepare -> generate -> act)
│   ├── train.py                  # policy training: action loss + 0.5 x alignment loss (HorizonAgentTrainer)
│   ├── build_depth_cache.py      # runs Φ on every training frame and stores the range maps
│   ├── prepare_data.py           # extracts only the frames that training needs from the TravelUAV archives
│   └── demo.py                   # one inference step on docs/assets/example
├── dav2_finetune/train.py        # fine-tuning of Φ from Depth Anything V2 Large (SiLog loss)
├── eval/
│   ├── run_eval.py               # closed-loop evaluation of one map inside the AeroVLA/TravelUAV harness
│   └── metrics.py                # SR, OSR, NE, SPL per map and per split (Full / Easy / Hard)
├── scripts/
│   ├── quickstart.sh             # install + download weights + demo
│   ├── download_weights.sh       # pretrained weights from the release page (checksummed)
│   ├── download_data.sh          # TravelUAV archives, simulator scenes, training manifest
│   ├── prepare_data.sh           # extracts archives and builds merged_data.json
│   ├── setup_eval.sh             # clones the evaluation harness at a fixed commit, installs AirSim
│   ├── eval.sh                   # starts the simulator and evaluates every split
│   ├── train_depth.sh            # stage 1: Φ
│   ├── build_depth_cache.sh      # stage 2: depth cache
│   └── train_horizonagent.sh     # stage 3: policy
├── third_party/depth_anything_v2/ # Depth Anything V2 model code (with its own LICENSE)
├── docs/
│   ├── HorizonAgent_CV805_Final_Report.pdf
│   └── assets/                   # teaser, pipeline figure, flight videos, example frames for the demo
├── pyproject.toml                # package metadata and pinned dependencies
├── requirements.txt              # the same dependencies for pip install -r
└── LICENSE                       # Apache 2.0
```

## Results

TravelUAV test set, 3,005 episodes, headless evaluation. SR, OSR and SPL are in %, NE is in meters.

| Split | Episodes | SR | OSR | NE | SPL |
|---|---:|---:|---:|---:|---:|
| Seen | 1,418 | 48.03 | 56.35 | 68.83 | 38.15 |
| Unseen Object | 629 | 56.76 | 61.37 | 68.32 | 46.71 |
| Unseen Map | 958 | 42.69 | 59.39 | 58.14 | 31.77 |
| All | 3,005 | 48.15 | | | 37.91 |

Under the same evaluation, the released AeroVLA checkpoint reaches 41.70% SR over all episodes. The report gives the full comparison, the ablations and the failure analysis.

## Code this project builds on

The course rules ask that existing code be credited and the differences stated:

| Source | What is used | What HorizonAgent changes or adds |
|---|---|---|
| [AeroVLA](https://github.com/XuPeng23/AeroVLA) | Policy formulation (99-bin action tokens, `LAND`, coarse bearing prompt); the closed-loop evaluation harness, cloned unmodified at a fixed commit by `scripts/setup_eval.sh`; the curated training manifest | Encodes the front and down views separately instead of as one mosaic image; adds explicit 3D lifting and implicit VGGT alignment; new training code (`horizonagent/train.py`, `data.py`) and inference wrapper (`policy.py`, `eval/run_eval.py`) |
| [OpenVLA](https://github.com/openvla/openvla) | OpenVLA-7B weights and model code from Hugging Face (`trust_remote_code`) | Replaces the projector with a two-view projector that adds 3D position and camera embeddings (`model.py`); LoRA fine-tuning |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | Model code in `third_party/depth_anything_v2/`; metric (Virtual KITTI) Large weights as initialization | Fine-tuned on aerial TravelUAV depth for both cameras (`dav2_finetune/train.py`) and used as the frozen Φ |
| [VGGT](https://github.com/facebookresearch/vggt) | Frozen aggregator as teacher, installed as a pinned dependency | Used only during training as the target of the alignment loss |
| [Spatial Forcing](https://github.com/OpenHelix-Team/Spatial-Forcing) | Recipe for aligning VLA hidden states with VGGT features | Applied to two cameras with per-view resampling to the 16×16 token grid, combined with explicit lifting |
| [SpatialVLA](https://github.com/SpatialVLA/SpatialVLA) | Idea of egocentric 3D position encodings with 4 depth samples per token | Ray-range back-projection (range, not z-depth) into one body frame shared by both cameras |
| [TravelUAV](https://github.com/prince687028/TravelUAV) | Benchmark, data and simulator; `generate_merged_json.py` is fetched by `scripts/prepare_data.sh` | None |

## License

The code is released under the Apache 2.0 license (see `LICENSE`). The pretrained weights inherit the terms of the models they are built on:
- [OpenVLA](https://github.com/openvla/openvla), whose base is Llama 2
- [Depth Anything V2 Large](https://github.com/DepthAnything/Depth-Anything-V2) (CC BY-NC 4.0): Φ is fine-tuned from it, so the Φ weights may be used for non-commercial purposes only
- [VGGT](https://github.com/facebookresearch/vggt), used during training only
