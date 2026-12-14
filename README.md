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
  <a href="results/"><img src="assets/badges/benchmarks.svg" height="24" alt="Benchmark JSONs"></a>
</p>

</div>

> [!IMPORTANT]
> **Unofficial Reproduction Disclaimer (非官方复现声明)**:
> - **EN**: This repository is **NOT the original author's official code release** and is unaffiliated with Junhan Sun ([@DavidSunok47 on X](https://x.com/DavidSunok47)). Following the viral Dec 13, 2026 X post (*"I have completely solved JEPA. A new era—the multimodal era—is coming. I will open-source it."* — see [@DavidSunok47](https://x.com/DavidSunok47) and quote thread [@HaoZhang623](https://x.com/HaoZhang623)), for which official code/paper have not yet been published, **this repository is strictly an independent community reproduction and stress-test version** reconstructed from leaked plots and the author's prior open-source [SADL](https://github.com/zju3dv/SADL) / [INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) primitives.
> - **中文**：本仓库**不是原作者官方开源版本**，仅为**第三方独立复现与压力测试版本**。针对 X 热帖（[@DavidSunok47](https://x.com/DavidSunok47) 与转述帖 [@HaoZhang623](https://x.com/HaoZhang623)），因官方尚未发布论文与代码，本项目仅基于流传实验截图与作者过往开源的 `SADL` / `INTACT-JEPA` 组件进行机制重建与实测验证。

An independent, zero-search PyTorch & 3D MuJoCo reproduction and stress-test audit of **Tangent-Bundle Language Grounding for JEPA Action World Models** across all **40 `LIBERO` 3D manipulation tasks** (`LIBERO-Spatial`, `LIBERO-Object`, `LIBERO-Goal`, `LIBERO-10`, 360 live closed-loop rollouts) plus a **3-camera Bimanual Red-Block Handoff & Clutter Stress Test**.

Built upon the official open-source [zju3dv/SADL](https://github.com/zju3dv/SADL) and [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) primitives (`SIGReg`, `CanonicalCapacityMatching`, `ARPredictor`, and 4-slot `IntentActionActor`), paired with frozen `google/siglip-base-patch16-224` text embeddings.

---

## TL;DR: What Actually Works vs. What Is Overhyped

| Claim / Capability | Our Empirical Verdict | Key Numbers |
| --- | --- | --- |
| **Aligning text to $\Delta z$ instead of static $z_t$** | **Works cleanly** | **`51.7%` vs. `17.5%`** 40-task closed-loop SR (**`2.95x`**), `val_cos = 0.738` (leaked ref: `0.73`), `CKA = 0.723` |
| **Same starting frame $\rightarrow$ 3 divergent tasks** | **Verified in 3D MuJoCo** | `100.0%` zero-shortcut retrieval `R@1` on `LIBERO-Goal`; 3 distinct closed-loop trajectories from `L1 = 0.000` identical room |
| **Zero-shot conversational speed & verb reversal** | **Partially verified** | **`4.39x`** zero-shot speed scaling (`2.04` $\rightarrow$ `8.95 cm/s`); **`86%–100%`** reversal on `Push/Pull`, `In/Out`, `Up/Down`, **but `0%` on `Open/Close`** |
| **Mid-air human perturbation recovery (`~2 ms`)** | **Verified (visual reflex)** | Zero-search actor (`~1.8 ms`/step, no CEM) recovers mid-air yanks (`30%` vs `40%` clean SR in 28 demos) |
| ***"Solved JEPA / True Non-Black-Box Intelligence"*** | **Overhyped** | **`16.7%`** on multi-step `LIBERO-10` (memoryless Markov policy) and **`0.0%`** when 2 identical red distractor blocks are placed on the white table |

---

## Core Mechanism & Alignment Architecture (De-Hyped)

<p align="center">
  <img src="assets/00_architecture_alignment.png" width="100%" alt="Architecture & Tangent-Space Alignment Pipeline">
</p>

In raw `SigLIP` text space, antonym commands (`"open the drawer"` vs. `"close the drawer"`) have **`+0.953` cosine similarity** because `>95%` of the embedding energy comes from static nouns. Pulling static JEPA states $z_t$ toward sentence vectors (**Static Frame/Endpoint Alignment**) collapses multi-object geometry (`6.7%` on `LIBERO-Object`) and yields **`0.0%` action reversal**.

Instead, `platonic_intact` keeps the visual-motor latent manifold $\mathcal{M}_z$ pure (`SADL + SIGReg` + `ARPredictor` + `IntentActionActor`, with stop-gradient $\mathrm{sg}(z_t)$ blocking static text collapse) and aligns language solely to the **physical state displacement** $\Delta z_t = z_{t+\tau} - z_t \in T_{z_t}\mathcal{M}_z$:

1. **Orthogonal SigLIP Decomposition**: split frozen `SigLIP` $e(u)$ into a **761-D object/spatial locus** $e_{\mathrm{locus}}(u) = (I - \Pi_{\mathcal{A}})e(u)$ and a **bias-free odd-symmetric polarity & tempo fiber** $v_{\mathrm{dir}}(u)$.
2. **Fiber-Linear Tangent-Bundle Morphism**:

$$\hat{m}_t(z_t, u) = \gamma_{\mathrm{tempo}}(u)\cdot J_\psi\big(\mathrm{sg}(z_t),\, e_{\mathrm{locus}}(u)\big)\,v_{\mathrm{dir}}(u)$$

3. **Zero-Search 2 ms Execution**: feed $\hat{m}_t$ directly into the 4-slot `IntentActionActor` $G([z_t, \hat{m}_t, z_t \odot \hat{m}_t, A(a_{t-1})])$ trained with `Linear CKA + Cosine + Norm + Pairwise Delta` hybrid tangent loss.

---

## Live 3D MuJoCo Demonstrations

### 1. Pixel-Identical Starting Room (`L1 diff = 0.000`) $\rightarrow$ 3 Divergent 3D Trajectories from Pure Text
<p align="center">
  <img src="assets/03_demo1_same_room_3_fates.gif" width="96%" alt="Same Room 3 Fates">
</p>

### 2. Zero-Shot Unseen Conversational Adverb Speed & Smoothness Control (`2.04` vs `3.57` vs `8.95 cm/s`)
<p align="center">
  <img src="assets/04_demo2_voice_speed_control.gif" width="96%" alt="Unseen Adverb Speed Control">
</p>

### 3. Live In-Flight Counterfactual Motor Reversal (`Push` $\rightarrow$ Unseen `Pull Back`)
<p align="center">
  <img src="assets/05_demo3_counterfactual_reversal.gif" width="52%" alt="Live Counterfactual Reversal">
</p>

### 4. Dual-Arm White-Table Red-Block Handoff: Mid-Air Yank Recovery vs. Duplicate-Block Clutter Failure
<p align="center">
  <img src="assets/06_demo4_bimanual_handoff_and_limit.gif" width="96%" alt="Bimanual Handoff and Clutter Limit">
</p>

---

## Head-to-Head Benchmark Summary (40 `LIBERO` Tasks)

<p align="center">
  <img src="assets/01_cover_same_style_card.png" width="100%" alt="1:1 Scorecard Reproduction">
</p>

<p align="center">
  <img src="assets/02_three_panel_benchmark.png" width="100%" alt="3-Panel Quantitative Benchmark">
</p>

| Metric | `Visual-Goal INTACT` (25-Step Visual Subgoal Oracle, No Text) | `Static Frame/Endpoint Align` (Static `SigLIP` State Alignment) | `Platonic INTACT` (`siglip_cka_delta_hybrid` in $T_z\mathcal{M}_z$) |
| --- | :---: | :---: | :---: |
| **`LIBERO-Spatial` (10 tasks)** | 40.0% | 36.7% | **63.3%** |
| **`LIBERO-Object` (10 tasks)** | 40.0% | 6.7% *(multi-object collapse)* | **73.3%** (**10.9x**) |
| **`LIBERO-Goal` (10 tasks, identical room)** | **56.7%** *(needs future frames)* | 20.0% | **53.3%** *(text only)* |
| **`LIBERO-10` (10 long-horizon dual-subgoal tasks)** | 16.7% | 6.7% | **16.7%** |
| **40-Task Macro Closed-Loop SR (360 rollouts)** | 38.3% | 17.5% | **51.7%** (**2.95x baseline**) |
| **Held-Out Physical Tangent Cosine (`val_cos`)** | 0.393 | 0.274 | **0.738** *(leaked ref: `0.73`)* |
| **Held-Out Physical Tangent `Linear CKA`** | 0.279 | 0.237 | **0.723** *(peak `0.784`)* |
| **`LIBERO-Goal` Zero-Shortcut Text Retrieval `R@1`** | — | 95.0% | **100.0%** |
| **Zero-Shot Counterfactual Motor Reversal (180 pairs)** | — | 0.0% *(action cos `+0.999`)* | **66.7%** *(83.3% latent flip)* |

---

## Three Hard Structural Limitations

1. **Memoryless Markov Bottleneck (`16.7%` on `LIBERO-10`)**: $\hat{m}_t$ is a purely reactive vector field over $(z_t, a_{t-1})$ with no task-history state. Multi-subgoal instructions (`"put BOTH A and B in the basket"`) alias once subgoal A finishes.
2. **Lexical Axis Drift (`0%` on `Open vs Close`)**: Zero-shot sign reversal depends on linear verb-polarity axes in frozen `SigLIP`. Cross-noun drift on `"middle drawer"` collapses `Open vs Close` reversal to `0%`, while the other 5 antonym pairs hit `53%–100%`. The encoder and Jacobian $J_\psi$ remain standard neural black boxes.
3. **Clean White-Table Servoing $\neq$ Open-World Grounding (`0%` under Clutter)**: Single-task dual-arm handoff relies on high-frequency (`~2 ms`) pure-visual reflex without pretrained VLM object grounding—tossing two identical red distractor blocks onto the white table immediately drops success to **`0.0%`**.

---

## Repository Structure

```text
open_solved_jepa/
├── assets/                     # Architecture diagram, benchmark plots, and 4 merged 3D MuJoCo GIFs
├── docs/
│   ├── TECHNICAL_REPORT.md     # Full English mathematical & empirical audit blog/report
│   └── FAQ_CN.md               # Plain-language Chinese blog/Q&A summary (大白话拆解)
├── results/                    # Raw evaluation metrics (40-task LIBERO + bimanual stress test)
│   ├── offline_eval.json
│   ├── mujoco_closedloop.json
│   ├── demos_metrics.json
│   └── bimanual_metrics.json
├── src/
│   ├── cka_losses.py           # Linear CKA, tangent hybrid loss, and official SADL + SIGReg wrapper
│   ├── models.py               # DualViewSpatialEncoder, TangentBundleMorphism, UnifiedPlatonicJEPA
│   ├── dataset.py              # 4-suite multi-stride LIBERO loader + orthogonal SigLIP subspace builder
│   ├── train.py                # Unified trainer for visual_intact, frame_align, and platonic_intact
│   ├── eval_offline.py         # Held-out alignment, retrieval R@1, 180-pair reversal, unseen adverbs
│   ├── eval_mujoco.py          # Live 40-task 3D MuJoCo closed-loop rollout & GIF recorder
│   ├── bimanual_handoff.py     # 3-camera 14-DoF red-block handoff + mid-air yank + clutter test
│   ├── plot_results.py         # 3-panel benchmark & convergence plotter
│   ├── render_architecture_diagram.py
│   └── render_same_style_card.py
└── requirements.txt
```

---

## Quick Start

```bash
pip install -r requirements.txt
git clone https://github.com/zju3dv/SADL.git third_party/SADL

# 1. Train all 3 comparison models across 40 LIBERO tasks (~18 min on 1x H200/A100)
python src/train.py --modes visual_intact,frame_align,platonic_intact --steps 2200 --batch-size 128

# 2. Run offline cross-modal retrieval, 180-pair counterfactual reversal, and unseen adverb evaluation
python src/eval_offline.py

# 3. Run live 3D LIBERO MuJoCo closed-loop evaluation & record GIFs
MUJOCO_GL=egl python src/eval_mujoco.py --episodes-per-task 3

# 4. Run 3-camera bimanual red-block handoff + mid-air yank + duplicate-block clutter stress test
MUJOCO_GL=egl python src/bimanual_handoff.py
```

---

## Citation

If you find this open reproduction, empirical audit, or stress-test codebase helpful, please cite this repository alongside the foundational open-source `INTACT` and `SADL` works that our implementation builds upon:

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

## License

MIT License. Built on top of MIT-licensed [zju3dv/SADL](https://github.com/zju3dv/SADL), [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA), and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO).
