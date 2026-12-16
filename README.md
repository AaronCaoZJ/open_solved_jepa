<div align="center">

# open_solved_jepa

**Unofficial Reproduction & Empirical Audit of *"I Have Solved JEPA / Platonic INTACT"* (`siglip_cka_delta_hybrid`)**

<p>
  <a href="https://vanwayplus.github.io/open_solved_jepa/"><img src="assets/badges/blog.svg" height="24" alt="Project Blog (GitHub Pages)"></a>
  <a href="https://x.com/Evanwwwwei"><img src="assets/badges/author_x.svg" height="24" alt="Repro Author X (@Evanwwwwei)"></a>
  <a href="https://x.com/DavidSunok47"><img src="assets/badges/orig_x.svg" height="24" alt="Original X Post (@DavidSunok47)"></a>
  <a href="https://x.com/HaoZhang623"><img src="assets/badges/thread_x.svg" height="24" alt="Follow-up X Thread (@HaoZhang623)"></a>
</p>
<p>
  <a href="docs/TECHNICAL_REPORT.md"><img src="assets/badges/report_en.svg" height="24" alt="English Technical Report"></a>
  <a href="docs/FAQ_CN.md"><img src="assets/badges/faq_cn.svg" height="24" alt="中文大白话解读 & FAQ"></a>
  <a href="benchmarks/"><img src="assets/badges/benchmarks.svg" height="24" alt="Benchmark Suite & Leaderboard JSONs"></a>
</p>

</div>

> [!IMPORTANT]
> **Unofficial Reproduction Disclaimer (非官方复现声明)**:
> - **EN**: This repository is **NOT the original author's official code release** and is unaffiliated with Junhan Sun ([@DavidSunok47 on X](https://x.com/DavidSunok47)). Following the viral Dec 13, 2026 X post (*"I have completely solved JEPA. A new era—the multimodal era—is coming. I will open-source it."* — see [@DavidSunok47](https://x.com/DavidSunok47) and quote thread [@HaoZhang623](https://x.com/HaoZhang623)), for which official code/paper have not yet been published, **this repository is strictly an independent community reproduction and stress-test version** reconstructed from leaked plots and the author's prior open-source [SADL](https://github.com/zju3dv/SADL) / [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) primitives.
> - **中文**：本仓库**不是原作者官方开源版本**，仅为**第三方独立复现与压力测试版本**。针对 X 热帖（[@DavidSunok47](https://x.com/DavidSunok47) 与转述帖 [@HaoZhang623](https://x.com/HaoZhang623)），因官方尚未发布论文与代码，本项目仅基于流传实验截图与作者过往开源的 `SADL` / `INTACT-JEPA` 组件进行机制重建与实测验证。

---

## Contents / 目录

1. [Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)](#1-spec-by-spec-replication-table-leaked-original-vs-our-v0-reproduction)
2. [Standalone Benchmark Suite (`benchmarks/`): Official 40-Task `LIBERO` vs. Published Baselines](#2-standalone-benchmark-suite-benchmarks-official-40-task-libero-vs-published-baselines)
3. [Core Mechanism & Alignment Architecture (De-Hyped)](#3-core-mechanism--alignment-architecture-de-hyped)
4. [Live 3D MuJoCo Demonstrations](#4-live-3d-mujoco-demonstrations)
5. [Internal Ablations & Three Hard Structural Limitations](#5-internal-ablations--three-hard-structural-limitations)
6. [Repository Structure & Quick Start](#6-repository-structure--quick-start)
7. [Citation & License](#7-citation--license)

---

## 1. Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)

| Spec / Module | Leaked Original *(unpublished ref)* | **Our `V0` Reproduction** (`src/`) |
| --- | --- | --- |
| **Parameters** | `~18M` | **`15.28M`** active training / **`10.28M`** inference (`16.34M` full class; [`src/bench_v0_latency.py`](src/bench_v0_latency.py)) |
| **Closed-Loop Latency (H200)** | `~2 ms` (`~500 Hz`) | **`1.90 ms`** eager (`526 Hz`) / **`0.48 ms`** CUDA Graph *(isolated `act_direct`; concurrent `eval_mujoco`: `34.4 ms` 20-shot / `3.89 ms` 10-shot)* |
| **Visual Backbone** | Small pure-VA visual encoder | ImageNet-pretrained `ResNet-18 + SpatialSoftmax` *(no robot/VLA pretraining)* |
| **Language Alignment** | `siglip_cka_delta_hybrid` (`val_cos ≈ 0.73`) | **`val_cos = 0.738`**, `Linear CKA = 0.723`, 10-way within-suite `R@1 = 91.9%` (`100%` Goal) |
| **Action Head** | Single-pass zero-search deterministic MLP (`INTACT`) | **Official `INTACT` `IntentActionActor`** *(direct import from `zju3dv/SADL`, 4-slot MLP)* |
| **Zero-Shot Unseen Speed / Reversal** | Conversational speed & antonym flip | Live drawer demo **`4.39x`** (`2.04 → 8.95 cm/s`; offline 160-trial batch: `16.25%`) · **`66.7%`** offline direction reversal (`0%` `Open/Close`) |

---

## 2. Standalone Benchmark Suite (`benchmarks/`): Official 40-Task `LIBERO` vs. Published Baselines

All structured benchmark JSONs, evaluation protocols, and the unified machine-readable leaderboard live in the dedicated **[`benchmarks/`](benchmarks/)** directory ([`benchmarks/README.md`](benchmarks/README.md) · [`benchmarks/leaderboard.json`](benchmarks/leaderboard.json)). Every JSON is directly reproducible via [`src/`](src/).

| Model / Protocol | Train Demos/Task | Params | Latency | `LIBERO-Spatial` | `LIBERO-Object` | `LIBERO-Goal` | `LIBERO-10` (Long) | **40-Task Macro Avg** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OpenVLA-OFT`** *(published ref)* | Full (50) | 7B | ~25–40 ms | 97.5% | 98.1% | 96.8% | 96.0% | **97.1%** |
| **`π0 / π0.5`** *(published ref)* | Full (50) | ~3B | ~50–100 ms | ~96%+ | ~97%+ | ~95%+ | ~94%+ | **~95.5%+** |
| **`OpenVLA`** *(published ref)* | Full (50) | 7B | ~150–200 ms | 84.7% | 88.4% | 79.2% | 53.7% | **76.5%** |
| **`Octo`** *(published ref)* | Full (50) | 93M | ~15–25 ms | 78.9% | 85.7% | 84.6% | 51.1% | **75.1%** |
| **`Diffusion Policy`** *(published ref)* | Full (50) | ~25M | ~40–60 ms | 78.2% | 85.6% | 74.0% | 48.5% | **71.6%** |
| **`V0`: `Platonic INTACT` (20-shot)** (`src/`) | **20-shot** | `15.28M` | **`1.90 ms`** *(iso.)* | **63.3%** | **73.3%** | 53.3% | **16.7%** | **51.7%** |
| **`V0`: `Platonic INTACT` (10-shot)** (`src/`) | **10-shot** *(few-shot)* | `15.28M` | **`1.90 ms`** *(iso.)* | **70.0%** | **73.3%** | **66.7%** | **20.0%** | **57.5%** |
| `Visual-Goal INTACT` *(25-step image oracle)* | 20-shot | `12.46M` | ~1.9 ms | 40.0% | 40.0% | 56.7% | 16.7% | 38.3% |
| `Static Frame/Endpoint Align` *(different training recipe)* | 20-shot | `13.51M` | ~1.9 ms | 36.7% | 6.7% | 20.0% | 6.7% | 17.5% |

> **Empirical Verdict**: Tangent-space alignment (`51.7%` at 20-shot, `57.5%` at 10-shot) decisively beats static frame alignment (`17.5%`, **`2.95x`**; note that `frame_align` also differs in loss terms and `SADL` weights) while running at **`1.90 ms` (`526 Hz`)** isolated eager (`0.48 ms` CUDA Graph) on a `15.28M` active model—yet still trails pretrained 7B VLAs (`76.5%–97.1%`) and collapses on multi-step `LIBERO-10` (`16.7%–20.0%`) due to its memoryless Markov structure.
>
> **Why did 10-shot (`57.5%`) outperform 20-shot (`51.7%`)?** Checkpoint-level diagnostic forensics ([`shot_ablation_bn_forensics.json`](benchmarks/01_libero_40/shot_ablation_bn_forensics.json)) show that both runs used the same fixed `2,200` steps (`2x` draws per demo for 10-shot), and in the 20-shot checkpoint `SADL`'s `BatchNorm1d` projector showed a `10x` `running_var` outlier spike on 1 channel near step 2000—coinciding with an eval-mode feature rank drop (`38.3 → 2.11`) and `9.8x` lower temporal Δz energy, while 20-shot still won slightly more individual tasks (`11` vs `10`, `19` tied). Note this is a diagnostic hypothesis pending a controlled `LayerNorm` causal ablation; see [`benchmarks/README.md`](benchmarks/README.md).

---

## 3. Core Mechanism & Alignment Architecture (De-Hyped)

<p align="center">
  <img src="assets/00_architecture_alignment.png" width="100%" alt="Architecture & Tangent-Space Alignment Pipeline">
</p>

In raw `SigLIP` text space, antonym commands (`"open the drawer"` vs. `"close the drawer"`) have **`+0.953` cosine similarity** because `>95%` of the embedding energy comes from static nouns. Pulling static JEPA states $`z_t`$ toward sentence vectors (**Static Frame/Endpoint Alignment**) collapses multi-object geometry (`6.7%` on `LIBERO-Object`) and yields **`0.0%` action reversal**.

Instead, `platonic_intact` keeps the visual-motor latent manifold $`\mathcal{M}_z`$ pure (`SADL + SIGReg` + `ARPredictor` + `IntentActionActor`, with stop-gradient $`\mathrm{sg}(z_t)`$ blocking static text collapse) and aligns language solely to the **physical state displacement** $`\Delta z_t = z_{t+\tau} - z_t \in T_{z_t}\mathcal{M}_z`$ :

1. **Orthogonal SigLIP Decomposition**: split frozen `SigLIP` $`e(u)`$ into a **761-D object/spatial locus** $`e_{\mathrm{locus}}(u) = (I - \Pi_{\mathcal{A}})e(u)`$ and a **bias-free odd-symmetric polarity & tempo fiber** $`v_{\mathrm{dir}}(u)`$.
2. **Fiber-Linear Tangent-Bundle Morphism**:

```math
\hat{m}_t(z_t, u) = \gamma_{\mathrm{tempo}}(u)\cdot J_\psi\big(\mathrm{sg}(z_t),\, e_{\mathrm{locus}}(u)\big)\,v_{\mathrm{dir}}(u)
```

3. **Zero-Search `1.83 ms` Execution**: feed $`\hat{m}_t`$ directly into the official 4-slot `IntentActionActor` $`G([z_t, \hat{m}_t, z_t \odot \hat{m}_t, A(a_{t-1})])`$ trained with `Linear CKA + Cosine + Norm + Pairwise Delta` hybrid tangent loss.

---

## 4. Live 3D MuJoCo Demonstrations

### 1. Pixel-Identical Starting Room (`L1 diff = 0.000`) → 3 Divergent 3D Trajectories from Pure Text
<p align="center">
  <img src="assets/03_demo1_same_room_3_fates.gif" width="96%" alt="Same Room 3 Fates">
</p>

### 2. Zero-Shot Unseen Conversational Adverb Speed & Smoothness Control (Live Drawer Demo: `2.04` vs `3.57` vs `8.95 cm/s`)
*Note: In this live 3-prompt demo, Slow/Steady hit the 340-tick horizon while Fast opened the drawer at 122 ticks; in the systematic 160-trial offline batch probe (`results/offline_eval.json`), strict adverb scaling accuracy is `16.25%` (`0.997` mean ratio).*
<p align="center">
  <img src="assets/04_demo2_voice_speed_control.gif" width="96%" alt="Unseen Adverb Speed Control">
</p>

### 3. Live In-Flight Counterfactual Motor Reversal (`Push` → Unseen `Pull Back`)
<p align="center">
  <img src="assets/05_demo3_counterfactual_reversal.gif" width="52%" alt="Live Counterfactual Reversal">
</p>

### 4. Dual-Arm White-Table Red-Block Handoff: Mid-Air Yank Recovery vs. Duplicate-Block Clutter Failure
<p align="center">
  <img src="assets/06_demo4_bimanual_handoff_and_limit.gif" width="96%" alt="Bimanual Handoff and Clutter Limit">
</p>

---

## 5. Internal Ablations & Three Hard Structural Limitations

<p align="center">
  <img src="assets/01_cover_same_style_card.png" width="100%" alt="1:1 Scorecard Reproduction">
</p>

<p align="center">
  <img src="assets/02_three_panel_benchmark.png" width="100%" alt="3-Panel Quantitative Benchmark">
</p>

**Three Hard Structural Limitations**:
1. **Memoryless Markov Bottleneck (`16.7%` on `LIBERO-10`)**: $`\hat{m}_t`$ is a purely reactive vector field over $`(z_t, a_{t-1})`$ with no task-history state. Multi-subgoal instructions (`"put BOTH A and B in the basket"`) alias once subgoal A finishes.
2. **Lexical Axis Drift (`0%` on `Open vs Close`)**: Zero-shot sign reversal depends on linear verb-polarity axes in frozen `SigLIP`. Cross-noun drift on `"middle drawer"` collapses `Open vs Close` reversal to `0%`, while the other 5 antonym pairs hit `53%–100%`. The encoder and Jacobian $`J_\psi`$ remain standard neural black boxes.
3. **Clean White-Table Servoing ≠ Open-World Grounding (`0%` under Clutter)**: Single-task dual-arm handoff relies on high-frequency (`~2 ms`) pure-visual reflex without pretrained VLM object grounding—tossing two identical red distractor blocks onto the white table immediately drops success to **`0.0%`**.

---

## 6. Repository Structure & Quick Start

```text
open_solved_jepa/
├── benchmarks/                     # Standalone Benchmark Suite & Machine-Readable Leaderboard
│   ├── README.md                   # Spec replication table + LIBERO 20-shot/10-shot vs baselines
│   ├── leaderboard.json            # Unified machine-readable JSON across all suites
│   ├── 01_libero_40/               # Published baselines + V0 20-shot/10-shot + BN forensic JSON
│   ├── 02_unseen_language/         # 180-pair counterfactual reversal, R@1 & live demos JSONs
│   └── 03_bimanual_stress_test/    # Bimanual handoff, mid-air yank & clutter JSON
├── assets/                         # Architecture diagram, benchmark plots, and 4 merged 3D MuJoCo GIFs
├── docs/
│   ├── TECHNICAL_REPORT.md         # Full English mathematical & empirical audit report
│   └── FAQ_CN.md                   # Plain-language Chinese blog/Q&A summary (大白话拆解)
├── results/                        # Raw evaluation JSONs mirrored into benchmarks/
├── scripts/
│   └── verify_archive.py           # Zero-GPU stdlib check for JSON arithmetic, mirrors & local links
├── src/
│   ├── bench_v0_latency.py         # Reproducible parameter count & isolated H200 Eager / CUDA Graph latency
│   ├── cka_losses.py               # Linear CKA, tangent hybrid loss, and official SADL + SIGReg wrapper
│   ├── models.py                   # DualViewSpatialEncoder, TangentBundleMorphism, UnifiedPlatonicJEPA
│   ├── dataset.py                  # 4-suite multi-stride LIBERO loader + orthogonal SigLIP subspace builder
│   ├── train.py                    # Unified trainer for visual_intact, frame_align, and platonic_intact
│   ├── eval_offline.py             # Held-out alignment, retrieval R@1, 180-pair reversal, unseen adverbs
│   ├── eval_mujoco.py              # Live 40-task 3D MuJoCo closed-loop rollout & GIF recorder
│   ├── bimanual_handoff.py         # 3-camera 14-DoF red-block handoff + mid-air yank + clutter test
│   ├── plot_results.py             # 3-panel benchmark & convergence plotter
│   ├── render_architecture_diagram.py
│   └── render_same_style_card.py
├── index.html                      # Bilingual GitHub Pages project blog
└── requirements.txt
```

*Note: This repository ships source code and archived JSON results; LIBERO HDF5 demos (`./data`), `zju3dv/SADL`, and `.pt` checkpoints are external setup steps.*

```bash
# 0. Verify all archived benchmark totals, mirrors, and local links (zero GPU, stdlib only)
python scripts/verify_archive.py

pip install -r requirements.txt
git clone https://github.com/zju3dv/SADL.git third_party/SADL

# 1. Train all 3 comparison models across 40 LIBERO tasks (20-shot, ~18 min on 1x H200/A100)
python src/train.py --modes visual_intact,frame_align,platonic_intact --train-demos 20 --steps 2200 --batch-size 128

# 1b. Optional: 10-Shot Few-Shot LIBERO training (ONLY 10 demos/task)
python src/train.py --modes platonic_intact --train-demos 10 --steps 2200 --batch-size 128 --out-dir ./runs_10shot

# 2. Run offline cross-modal retrieval, 180-probe counterfactual reversal, and unseen adverb evaluation
python src/eval_offline.py

# 3. Run live 3D LIBERO MuJoCo closed-loop evaluation & record GIFs
MUJOCO_GL=egl python src/eval_mujoco.py --episodes-per-task 3

# 4. Benchmark exact V0 parameters & isolated single-GPU Eager / CUDA Graph latency
python src/bench_v0_latency.py --ckpt ./runs/platonic_intact.pt

# 5. Run 3-camera bimanual red-block handoff + mid-air yank + duplicate-block clutter stress test
MUJOCO_GL=egl python src/bimanual_handoff.py
```

---

## 7. Citation & License

If you find this open reproduction, benchmark suite, or empirical audit helpful, please cite this repository alongside the foundational open-source `INTACT` and `SADL` works that our implementation builds upon:

```bibtex
@misc{opensolvedjepa2026,
  title        = {{open\_solved\_jepa}: An Unofficial 40-Task Reproduction and Empirical Audit of Tangent-Bundle Language Grounding for JEPA Action World Models},
  author       = {{open\_solved\_jepa Contributors}},
  year         = {2026},
  howpublished = {\url{https://github.com/vanwayplus/open_solved_jepa}}
}

@misc{sun2026intact,
  title         = {{INTACT}: Isomorphic Intent-to-Action Learning for Search-Free World Models},
  author        = {Sun, Junhan and Zhao, Hao and Zhang, Guofeng},
  year          = {2026},
  eprint        = {2607.26056},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2607.26056}
}

@article{sun2026sadl,
  title   = {{SADL}: On the Demand-Supply Geometry of Representation Collapse},
  author  = {Sun, Junhan and Feng, Yigui and Liu, Mingzhe and Xu, Haoyan and
             Ye, Lei and Han, Ziqi and Bai, Hanru and Zhang, Yanzhao and
             Zhao, Hao and Zhang, Guofeng},
  journal = {arXiv preprint arXiv:2611.21596},
  year    = {2026}
}
```

**License**: MIT License. Built on top of MIT-licensed [zju3dv/SADL](https://github.com/zju3dv/SADL), [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
