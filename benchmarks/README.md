# `open_solved_jepa` Benchmark Suite & Leaderboard

Standalone, JSON-backed benchmark archive comparing the **Leaked Original Specs**, our **Reconstructed `V0` (`src/`)**, and **Published Paper Baselines** across all **40 official `LIBERO` tasks (`20-shot` & `10-shot`)**, unseen counterfactual language evaluation, and the 3-camera bimanual clutter stress test.

Every JSON in this directory is directly reproducible by a script in [`src/`](../src/). Machine-readable summary: [`leaderboard.json`](leaderboard.json).

---

## 1. Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)

| Spec / Module | Leaked Original Reference *(unpublished)* | **Our `V0` Reproduction** (`src/`) |
| --- | --- | --- |
| **Parameters** | `~18M` | **`15.28M`** active training / **`10.28M`** inference (`16.34M` full class; [`src/bench_v0_latency.py`](../src/bench_v0_latency.py)) |
| **Closed-Loop Latency (H200)** | `~2 ms` (`~500 Hz`) | **`1.90 ms`** eager (`526 Hz`) / **`0.48 ms`** CUDA Graph *(isolated `act_direct`; archived `eval_mujoco` logs: `34.4 ms` 4-way concurrent 20-shot / `3.89 ms` 10-shot)* |
| **Visual Backbone** | Small pure-VA visual encoder | ImageNet-pretrained `ResNet-18 + SpatialSoftmax` *(no robot/VLA pretraining)* |
| **Language Alignment** | `siglip_cka_delta_hybrid` (`val_cos ≈ 0.73`) | **`val_cos = 0.738`**, `Linear CKA = 0.723`, 10-way within-suite `R@1 = 91.9%` (`100%` Goal) |
| **Action Head** | Single-pass zero-search deterministic MLP (`INTACT`) | **Official `INTACT` `IntentActionActor`** *(direct import from `zju3dv/SADL`, 4-slot MLP)* |

---

## 2. Benchmark Suites & Raw JSON Index

### Suite 01 — Official 40-Task `LIBERO` (`01_libero_40/`)
- [`published_baselines.json`](01_libero_40/published_baselines.json) — Published literature baselines (`OpenVLA-OFT`, `π0`, `OpenVLA`, `Octo`, `Diffusion Policy`)
- [`v0_20shot_closedloop.json`](01_libero_40/v0_20shot_closedloop.json) — `V0` + `Visual-Goal INTACT` + `Static Frame Align` (20 demos/task, 360 rollouts)
- [`v0_10shot_closedloop.json`](01_libero_40/v0_10shot_closedloop.json) — **`10-Shot` Few-Shot `V0`** (ONLY 10 demos/task, 120 rollouts, same 2,200 steps)
- [`v0_latency_and_params.json`](01_libero_40/v0_latency_and_params.json) — Reproducible parameter breakdown & isolated single-GPU NVIDIA H200 Eager / CUDA Graph latency (`src/bench_v0_latency.py`)
- [`shot_ablation_bn_forensics.json`](01_libero_40/shot_ablation_bn_forensics.json) — Checkpoint-level diagnostic hypothesis on why 10-shot (`57.5%`) outperformed 20-shot (`51.7%`)

| Model / Protocol | Train Demos/Task | Params | Latency | `Spatial` | `Object` | `Goal` | `LIBERO-10` | **40-Task Avg** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenVLA-OFT` *(paper ref)* | Full (50) | 7B | ~30 ms | 97.5% | 98.1% | 96.8% | 96.0% | **97.1%** |
| `π0 / π0.5` *(paper ref)* | Full (50) | ~3B | ~60 ms | ~96%+ | ~97%+ | ~95%+ | ~94%+ | **~95.5%+** |
| `OpenVLA-7B` *(paper ref)* | Full (50) | 7B | ~150 ms | 84.7% | 88.4% | 79.2% | 53.7% | **76.5%** |
| `Octo-93M` *(paper ref)* | Full (50) | 93M | ~20 ms | 78.9% | 85.7% | 84.6% | 51.1% | **75.1%** |
| `Diffusion Policy` *(paper ref)* | Full (50) | ~25M | ~50 ms | 78.2% | 85.6% | 74.0% | 48.5% | **71.6%** |
| **`V0` (`Platonic INTACT`, 20-shot)** | **20-shot** | `15.28M` | **`1.90 ms`** *(iso.)* | **63.3%** | **73.3%** | 53.3% | **16.7%** | **51.7%** |
| **`V0` (`Platonic INTACT`, 10-shot)** | **10-shot** *(few-shot)* | `15.28M` | **`1.90 ms`** *(iso.)* | **70.0%** | **73.3%** | **66.7%** | **20.0%** | **57.5%** |
| `Visual-Goal INTACT` *(25-step image oracle)* | 20-shot | `12.46M` | ~1.8 ms | 40.0% | 40.0% | 56.7% | 16.7% | 38.3% |
| `Static Frame/Endpoint Align` *(ablation)* | 20-shot | `13.51M` | ~1.8 ms | 36.7% | 6.7% | 20.0% | 6.7% | 17.5% |

#### Why Did 10-Shot (`57.5%`) Outperform 20-Shot (`51.7%`)? (`BatchNorm1d` Forensic Finding)

Inspecting both saved checkpoints ([`shot_ablation_bn_forensics.json`](01_libero_40/shot_ablation_bn_forensics.json)) reveals a subtle multi-task failure mode in the official `SADL` `BatchNorm1d` projector rather than "more data hurting":

| Diagnostic Metric | `20-shot` (800 eps, 2,200 steps) | `10-shot` (400 eps, 2,200 steps) |
| --- | :---: | :---: |
| Per-Task Head-to-Head Wins (40 tasks) | **11 wins** (19 tied, 62/120 eps) | 10 wins (19 tied, **69/120 eps**) |
| Projector Output Weight Effective Rank | `234.6 / 256` *(weights intact)* | `239.0 / 256` |
| Projector Weight Top-5 Singular Values | **`[2.61, 1.55, 1.48, 1.43, 1.41]`** *(1 outlier spike)* | **`[1.39, 1.33, 1.29, 1.28, 1.27]`** *(flat)* |
| `BatchNorm1d` `running_var` (med / max) | `0.024` / **`0.243` (`10×` spike!)** | `0.039` / **`0.064`** *(stable)* |
| Step 1500 → 2000 `loss_fwd` / `train_cka` | `0.0248 → 0.0388` / `0.789 → 0.708` | `0.0225 → 0.0223` / `0.777 → 0.850` |
| Eval Feature `Z` Eff. Rank / Δz Energy Ratio | `2.11` / `0.0092` | **`38.3` (`18×`)** / **`0.0899` (`9.8×` SNR)** |

1. **Late-Training `BatchNorm1d` Single-Channel Spike**: Under 40-task multi-scene heterogeneity (800 demos), 1 of 256 channels in `SADL`'s `BatchNorm1d` projector spiked `10×` in `running_var` around step 2,000 when cosine LR had already decayed to `1.3e-5`. In `eval()` mode, that single static outlier direction dominated feature variance—collapsing Shannon effective rank to `2.11` and diluting frame-to-frame Δz signal energy (`||Δz||² / ||z||²`) by `9.8×`.
2. **Equal Steps (`2,200`) = 2× Epochs + Small-Sample Eval Variance**: 10-shot ran 2× more epochs over fewer, lower-variance trajectories (`mae_local: 0.0285` vs `0.0313`), avoiding the BN spike. Across all 40 tasks, 20-shot actually won 11 tasks vs. 10 for 10-shot (19 tied), with a 7-episode swing over 120 rollouts.
3. **Proposed Mitigation (Hypothesis)**: Replacing `SADL`'s `BatchNorm1d` projector with `LayerNorm` / `RMSNorm` (or EMA weights) and scaling steps with dataset size is a plausible fix (pending a controlled causal ablation).

### Suite 02 — Unseen Counterfactual Language & Live Demos (`02_unseen_language/`)
- [`v0_unseen_verb_adverb.json`](02_unseen_language/v0_unseen_verb_adverb.json) — Cross-modal alignment (`val_cos = 0.738`, `CKA = 0.723`), 10-way within-suite `R@1` (`100%` on `LIBERO-Goal`), 180-probe counterfactual offline action-direction reversal (`66.7%` overall, `0%` on `Open/Close`; candidate pool draws from val + first 120 train episodes), and 160-trial offline unseen-adverb batch check (`16.25%` accuracy, mean speed ratio `0.997`)
- [`v0_live_demos.json`](02_unseen_language/v0_live_demos.json) — Pixel-identical room 3-branching (`L1 = 0.000`; 2/3 succeeded, `turn on the stove` timed out at 220 ticks), live 3-prompt drawer speed scaling (`2.04 → 3.57 → 8.95 cm/s`, `4.39x`; Slow/Steady timed out at 340 ticks while Fast succeeded at 122 ticks), live `Push → Pull` reversal

### Suite 03 — Bimanual Handoff & Clutter Stress Test (`03_bimanual_stress_test/`)
- [`bimanual_yank_clutter.json`](03_bimanual_stress_test/bimanual_yank_clutter.json) — 3-camera 14-DoF bimanual red-block handoff (`Clean 40%`, `Mid-Air Yank 30%`, `Duplicate Red Distractors 0.0%`, reproducible via `src/bimanual_handoff.py`)

---

## 3. Submitting Future Iterations

To benchmark a new architecture or improvement against `V0` and published `LIBERO` baselines, add your evaluation JSON under `01_libero_40/` and append an entry to [`leaderboard.json`](leaderboard.json) with:
1. Trainable & frozen parameter counts (`params_trainable_m`, `params_frozen_vision_m`);
2. Isolated single-GPU closed-loop latency (`isolated_gpu_latency_eager_ms`);
3. Exact per-suite closed-loop success rates across all 4 official `LIBERO` suites (`20-shot` and/or `10-shot`) plus reproducible training/eval commands.
