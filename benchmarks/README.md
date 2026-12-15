# `open_solved_jepa` Benchmark Suite & Leaderboard

Standalone, JSON-backed benchmark archive comparing the **Leaked Original Specs**, our **Reconstructed `V0` (`src/`)**, and **Published Paper Baselines** across all **40 official `LIBERO` tasks (`20-shot` & `10-shot`)**, unseen counterfactual language evaluation, and the 3-camera bimanual clutter stress test.

Every JSON in this directory is directly reproducible by a script in [`src/`](../src/). Machine-readable summary: [`leaderboard.json`](leaderboard.json).

---

## 1. Spec-by-Spec Replication Table (`Leaked Original` vs. `Our V0 Reproduction`)

| Spec / Module | Leaked Original Reference *(unpublished)* | **Our `V0` Reproduction** (`src/`) |
| --- | --- | --- |
| **Parameters** | `~18M` | **`15.29M`** trainable *(10.28M active at inference)* |
| **Closed-Loop Latency (H200)** | `~2 ms` (`~500 Hz`) | **`1.83 ms`** eager (`545 Hz`) / **`0.48 ms`** CUDA Graph |
| **Visual Backbone** | Small pure-VA visual encoder | `ResNet-18 + SpatialSoftmax` (dual-cam + proprio) |
| **Language Alignment** | `siglip_cka_delta_hybrid` (`val_cos ≈ 0.73`) | **`val_cos = 0.738`**, `Linear CKA = 0.723`, `R@1 = 91.9%` (`100%` Goal) |
| **Action Head** | Single-pass zero-search deterministic MLP (`INTACT`) | **Official `INTACT` `IntentActionActor`** *(direct import from `zju3dv/SADL`, 4-slot MLP)* |

---

## 2. Benchmark Suites & Raw JSON Index

### Suite 01 — Official 40-Task `LIBERO` (`01_libero_40/`)
- [`published_baselines.json`](01_libero_40/published_baselines.json) — Published literature baselines (`OpenVLA-OFT`, `π0`, `OpenVLA`, `Octo`, `Diffusion Policy`)
- [`v0_20shot_closedloop.json`](01_libero_40/v0_20shot_closedloop.json) — `V0` + `Visual-Goal INTACT` + `Static Frame Align` (20 demos/task, 360 rollouts)
- [`v0_10shot_closedloop.json`](01_libero_40/v0_10shot_closedloop.json) — **`10-Shot` Few-Shot `V0`** (ONLY 10 demos/task, 120 rollouts)

| Model / Protocol | Train Demos/Task | Params | Latency | `Spatial` | `Object` | `Goal` | `LIBERO-10` | **40-Task Avg** |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `OpenVLA-OFT` *(paper ref)* | Full (50) | 7B | ~30 ms | 97.5% | 98.1% | 96.8% | 96.0% | **97.1%** |
| `π0 / π0.5` *(paper ref)* | Full (50) | ~3B | ~60 ms | ~96%+ | ~97%+ | ~95%+ | ~94%+ | **~95.5%+** |
| `OpenVLA-7B` *(paper ref)* | Full (50) | 7B | ~150 ms | 84.7% | 88.4% | 79.2% | 53.7% | **76.5%** |
| `Octo-93M` *(paper ref)* | Full (50) | 93M | ~20 ms | 78.9% | 85.7% | 84.6% | 51.1% | **75.1%** |
| `Diffusion Policy` *(paper ref)* | Full (50) | ~25M | ~50 ms | 78.2% | 85.6% | 74.0% | 48.5% | **71.6%** |
| **`V0` (`Platonic INTACT`, 20-shot)** | **20-shot** | `15.29M` | **`1.83 ms`** | **63.3%** | **73.3%** | 53.3% | **16.7%** | **51.7%** |
| **`V0` (`Platonic INTACT`, 10-shot)** | **10-shot** *(few-shot)* | `15.29M` | **`1.83 ms`** | **70.0%** | **73.3%** | **66.7%** | **20.0%** | **57.5%** |
| `Visual-Goal INTACT` *(25-step image oracle)* | 20-shot | `12.46M` | ~1.8 ms | 40.0% | 40.0% | 56.7% | 16.7% | 38.3% |
| `Static Frame/Endpoint Align` *(ablation)* | 20-shot | `13.51M` | ~1.8 ms | 36.7% | 6.7% | 20.0% | 6.7% | 17.5% |

### Suite 02 — Unseen Counterfactual Language & Live Demos (`02_unseen_language/`)
- [`v0_unseen_verb_adverb.json`](02_unseen_language/v0_unseen_verb_adverb.json) — Cross-modal alignment (`val_cos = 0.738`, `CKA = 0.723`), `R@1` (`100%` on `LIBERO-Goal`), 180-pair counterfactual reversal (`66.7%` overall, `0%` on `Open/Close`)
- [`v0_live_demos.json`](02_unseen_language/v0_live_demos.json) — Pixel-identical room 3-branching (`L1 = 0.000`), `4.39x` unseen adverb speed scaling (`2.04 → 8.95 cm/s`), live `Push → Pull` reversal

### Suite 03 — Bimanual Handoff & Clutter Stress Test (`03_bimanual_stress_test/`)
- [`bimanual_yank_clutter.json`](03_bimanual_stress_test/bimanual_yank_clutter.json) — 3-camera 14-DoF bimanual red-block handoff (`Clean 40%`, `Mid-Air Yank 30%`, `Duplicate Red Distractors 0.0%`, reproducible via `src/bimanual_handoff.py`)

---

## 3. Submitting Future Iterations

To benchmark a new architecture or improvement against `V0` and published `LIBERO` baselines, add your evaluation JSON under `01_libero_40/` and append an entry to [`leaderboard.json`](leaderboard.json) with:
1. Trainable & frozen parameter counts (`params_trainable_m`, `params_frozen_vision_m`);
2. Isolated single-GPU closed-loop latency (`isolated_gpu_latency_eager_ms`);
3. Exact per-suite closed-loop success rates across all 4 official `LIBERO` suites (`20-shot` and/or `10-shot`) plus reproducible training/eval commands.
