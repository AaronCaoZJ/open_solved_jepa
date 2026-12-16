# Unofficial Reproduction & Technical Audit of "Platonic INTACT" (Zero-Template Centered `CKA + Δz`)

> [!NOTE]
> **Unofficial Reproduction Disclaimer**: This work is **NOT the original author's official release** and has no affiliation with Junhan Sun ([@DavidSunok47 on X](https://x.com/DavidSunok47)). It is strictly an **independent community reproduction and empirical audit** following the viral Dec 13, 2026 X announcement (see [@DavidSunok47](https://x.com/DavidSunok47) and follow-up quote thread [@HaoZhang623](https://x.com/HaoZhang623)), reconstructed before any official paper or code release.

Combining the recovered alignment principle with the author's open-source [zju3dv/INTACT-JEPA](https://github.com/zju3dv/INTACT-JEPA) and [zju3dv/SADL](https://github.com/zju3dv/SADL) codebases, we implemented a **100% zero-template, data-driven reproduction** and evaluated it across:
1. **All 4 official `LIBERO` suites** (40 3D manipulation tasks, 360 live MuJoCo closed-loop rollouts, 160 held-out trajectories, and 160 unseen-adverb trials);
2. **A dedicated Real 3D MuJoCo RGB Bidirectional Emergent Reversal Suite** (800 live 3D closed-loop rollouts across 5 strictly held-out zero-shot antonym pairs, comparing 5 alignment heads on the exact same frozen Pure-VA JEPA manifold);
3. **A 3-camera 14-DoF Bimanual Handoff & Clutter Stress Test**.

> [!IMPORTANT]
> **Executive Takeaway**: Stripped of the *"I solved JEPA / True Intelligence"* social-media hype, the core architectural idea—**keeping the physical visual-motor JEPA manifold $`\mathcal{M}_z`$ completely untouched by language and aligning corpus-centered `SigLIP` text vectors solely to physical latent displacement $`\Delta z_t = z_{t+\tau} - z_t \in T_{z_t}\mathcal{M}_z`$ via `Linear CKA + Cosine`**—is genuinely clean and effective. At **`15.16M`** active training parameters and **`1.62 ms`** isolated single-GPU latency (`0.44 ms` CUDA Graph), it achieves **`46.7%`** macro SR across 40 `LIBERO` tasks (**`2.67×`** Static Frame Alignment `17.5%`, **`66.7%`** on `LIBERO-Goal`), matches **`val_cos = 0.739`** (`CKA = 0.742`, `Goal R@1 = 100%`), scales unseen adverb speed by **`4.49×`** live (`37.5%` offline batch), and spontaneously emerges **`75.0%`** zero-shot 3D antonym reversal when trained on bidirectional manipulation data—with zero hand-written antonym templates. Yet it remains a **memoryless local vector field** that drops to **`23.3%`** on multi-subgoal `LIBERO-10`, fails on orthogonal `SigLIP` verb pairs, and collapses to **`0.0%`** under duplicate-object visual clutter.

---

## 1. Zero-Template Mathematical Formulation & Alignment Architecture

<p align="center">
  <img src="../assets/00_architecture_alignment.png" width="100%" alt="Architecture & Zero-Template Centered Tangent Alignment Diagram">
</p>

Probing frozen `SigLIP` (`google/siglip-base-patch16-224`) shows why naive static state-text alignment breaks action control: antonym sentences such as `"open the white box"` vs. `"close the white box"` (`+0.925`) or `"slide the red block left"` vs. `"slide the red block right"` (`+0.985`) share over `90%` cosine similarity because static nouns dominate the sentence vector.

Pulling static JEPA states $`z_t`$ toward raw `SigLIP` embeddings (**Static Frame/Endpoint Alignment**) creates two failure modes:
1. **Intra-trajectory spatial collapse**: pulling every frame $`z_t`$ of an episode toward a static sentence vector degrades multi-object geometry (`LIBERO-Object` collapses to `6.7%`);
2. **Poor zero-shot action reversal**: even on bidirectional 3D data, static endpoint alignment reaches only **`26.6%`** on held-out opposite verbs.

```mermaid
flowchart LR
    subgraph Phys["Physical JEPA Manifold (Official INTACT + SADL)"]
        Obs["Dual-Cam RGB + Proprio"] --> Enc["ResNet18 + SpatialSoftmax (h_t)"]
        Enc --> Proj["BN Projector (z_t in M_z)"]
        Enc -. "Official SADL + SIGReg" .-> Proj
    end

    subgraph Lang["Zero-Template Corpus-Centered SigLIP"]
        Txt["Instruction u"] --> Sig["Frozen SigLIP e(u)"]
        Sig --> Ctr["Corpus Centering: e_c = e(u) - e_mean"]
    end

    Proj -- "sg(z_t)" --> Frame["State Frame J_psi(sg(z_t))"]
    Ctr --> Head["CenteredTangentAlignHead: m_hat = W e_c + J_psi P e_c"]
    Frame --> Head
    Head -- "CKA + Cosine + Norm + PairDelta -> Delta z_t" --> Act["Official 4-Slot IntentActionActor"]
    Proj --> Act
    Act --> Motor["Zero-Search 5-Step 7-DoF Action Chunk (1.62 ms)"]
```

In [`src/models.py`](../src/models.py) and [`src/cka_losses.py`](../src/cka_losses.py), `CenteredTangentAlignHead` uses **zero hand-written templates** and stores only the training-instruction mean $`\bar{e}`$:

```math
e_c(u) = e_{\mathrm{SigLIP}}(u) - \bar{e}_{\mathrm{train}}, \qquad \hat{m}_t(z_t, u) = W_{\mathrm{lin}}\,e_c(u) + J_\psi\big(\mathrm{sg}(z_t)\big)\,P_{\mathrm{sem}}\,e_c(u) \in T_{z_t}\mathcal{M}_z
```

- **Strictly linear in $`e_c(u)`$ for any fixed visual state $`z_t`$**: preserves linear extrapolation across frozen `SigLIP` verb difference vectors without nonlinear MLP memorization of noun-verb pairs.
- **Stop-gradient $`\mathrm{sg}(z_t)`$**: shields the pure-VA physical manifold $`\mathcal{M}_z`$ (regularized by `SADL + SIGReg`) from static text collapse while allowing $`J_\psi(\mathrm{sg}(z_t))`$ to adapt tangent directions across multi-stage manipulation phases.

---

## 2. Quantitative Benchmark Results

<p align="center">
  <img src="../assets/01_cover_same_style_card.png" width="100%" alt="1:1 Scorecard Counterpart">
</p>

<p align="center">
  <img src="../assets/02_three_panel_benchmark.png" width="100%" alt="3-Panel Quantitative Reproduction">
</p>

### A. Official 40-Task `LIBERO` Closed-Loop & Alignment ([`results/mujoco_closedloop.json`](../results/mujoco_closedloop.json), [`results/offline_eval.json`](../results/offline_eval.json))

| Metric | `Visual-Goal INTACT` (25-Step Image Oracle, No Text) | `Static Frame/Endpoint Align` (Static `SigLIP` State Align) | `Platonic INTACT` (Zero-Template Centered $`\Delta z`$) |
| --- | :---: | :---: | :---: |
| **`LIBERO-Spatial` Live 3D Closed-Loop SR** | **40.0%** | 36.7% | 30.0% |
| **`LIBERO-Object` Live 3D Closed-Loop SR** | 40.0% | 6.7% (multi-object collapse) | **66.7%** (**10.0×**) |
| **`LIBERO-Goal` (Zero-Visual-Shortcut) Closed-Loop SR** | 56.7% (uses future goal frames) | 20.0% | **66.7%** (text only) |
| **`LIBERO-10` (Long-Horizon Dual-Subgoal) SR** | 16.7% | 6.7% | **23.3%** |
| **40-Task Overall Macro Closed-Loop SR (360 rollouts)** | 38.3% | 17.5% | **46.7%** (**2.67× static**) |
| **Held-Out Physical Tangent Cosine (`val_cos`)** | 0.393 | 0.274 | **0.739** (leaked ref: `0.73`) |
| **Held-Out Physical Tangent `Linear CKA`** | 0.279 | 0.237 | **0.742** |
| **`LIBERO-Goal` Zero-Shortcut Text Retrieval `R@1`** | — | 95.0% | **100.0%** (`88.1%` all 4 suites) |
| **Offline Unseen Adverb Scaling (160 trials)** | — | 27.5% | **37.5%** (`1.201×` tangent norm) |

### B. Live 3D MuJoCo RGB Bidirectional Emergent Reversal ([`results/bidirectional_zero_wlex_3d.json`](../results/bidirectional_zero_wlex_3d.json))

Stage 1 trains a Pure-VA 3D JEPA (`128×128` RGB + 4-D proprio, zero text, official `SADL` + `INTACT` `IntentActionActor`, `inv_MAE = 0.0408`) and freezes it. Stage 2 trains 5 alignment heads with **zero hand-written templates** and runs 800 live 3D MuJoCo closed-loop rollouts from pixel-identical starting states across 5 strictly held-out pairs:

| Model (Identical Frozen Pure-VA JEPA) | `Open/Close` White Box | `Push/Pull` Red Block | `Pick/Put` Red Block | `Slide L/R` Red Block | **4-Pair Macro** | `Raise/Lower` *(Orth. Bound.)* |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Bidir Centered Bilinear Δz` (Repo Head)** | **100.0%** (`cos -0.875`) | **87.5%** (`rev 100%`) | 50.0% (`rev 100%`) | **62.5%** (`cos -0.359`) | **75.0%** | 50.0% |
| **`Bidir Centered Linear Δz`** | **100.0%** (`cos -0.848`) | **100.0%** (`cos -0.878`) | **68.8%** (`cos -0.515`) | 31.2% | **75.0%** | **0.0%** |
| `Bidir Centered 2-Layer MLP Δz` | **0.0%** *(noun overfit)* | 100.0% | 100.0% | 50.0% | 62.5% | 0.0% |
| `Bidir Static Frame Align` *(Control)* | 6.2% | 56.2% | 43.8% | 0.0% | **26.6%** | 0.0% |
| `One-Way Data Control` *(No Opposite Demos)* | **0.0%** (`cos +1.000`) | **0.0%** (`cos +0.891`) | **0.0%** (`cos +0.993`) | **0.0%** (`cos +0.995`) | **0.0%** | 0.0% |

---

## 3. Live 3D MuJoCo Closed-Loop Demonstrations

### Demo 1: Pixel-Identical Starting Room (`L1 diff = 0.000`) → 3 Divergent Trajectories from Pure Text
Starting from the exact same `LIBERO-Goal` initial state `demo_20/states[0]`:
- **Screen 1 (`"put the bowl on the stove"`)**: grasps the center black bowl and places it onto the right stove burner (**SUCCESS @ 100 ticks**);
- **Screen 2 (`"turn on the stove"`)**: ignores the center bowl and turns on the top-right stove switch (**SUCCESS @ 82 ticks**);
- **Screen 3 (`"put the bowl on the plate"`)**: diverges smoothly toward the front ceramic plate from the pixel-identical starting frame.

<p align="center">
  <img src="../assets/03_demo1_same_room_3_fates.gif" width="96%" alt="Identical Frame 3-Branch Closed-Loop MuJoCo GIF">
</p>

### Demo 2: Zero-Shot Unseen Conversational Adverb Speed Control (`4.49×` Scaling, Zero Tempo Rules)
Trained only on multi-stride transitions ($`\tau \in \{2, 5, 8\}`$ with `slowly` / `quickly`) with **zero hand-crafted tempo scalars**, unseen conversational prompts continuously modulate physical execution speed ([`results/demos_metrics.json`](../results/demos_metrics.json)):

| Unseen Conversational Prompt (Zero-Shot) | Mean 3D EEF Speed | Trajectory Jerk (Lower = Smoother) | Closed-Loop Behavior |
| --- | :---: | :---: | --- |
| `"carefully and gently, open the middle drawer..."` | **`2.07 cm/s`** | **`0.0657`** (smoothest) | Gentle, low-acceleration approach |
| `"steadily, not too slow, open the middle drawer..."` | **`5.75 cm/s`** | **`0.2382`** (balanced) | Moderate steady velocity |
| `"hurry, rapidly open the middle drawer..."` | **`9.30 cm/s`** (**4.49× faster**) | **`0.3249`** (high vigor) | **Completes drawer opening in 113 ticks** |

<p align="center">
  <img src="../assets/04_demo2_voice_speed_control.gif" width="96%" alt="Zero-Shot Unseen Adverb Velocity Scaling GIF">
</p>

### Demo 3: Live 3D MuJoCo Emergent Zero-Shot Antonym Reversal (Zero Hand-Written Templates)
Top row: **`Bidir Centered Δz`** spontaneously reverses unseen `"pull the red block backward"` (`cos = -0.878`) and unseen compositional `"close the white box"` (`cos = -0.848`) from pixel-identical 3D frames. Bottom row: **`One-Way Data Control`** fails to reverse (`cos = +0.891 ~ +1.000`).

<p align="center">
  <img src="../assets/07_emergent_reversal_zero_wlex.gif" width="96%" alt="Live 3D MuJoCo Zero-Template Emergent Reversal GIF">
</p>

### Demo 4: 3-Camera Bimanual Red-Block Handoff, Mid-Air Perturbation & Duplicate-Block Clutter Stress Test
In our 14-DoF 3-camera white-table red-block handoff environment ([`src/bimanual_handoff.py`](../src/bimanual_handoff.py), [`results/bimanual_metrics.json`](../results/bimanual_metrics.json)):
- **Clean Handoff (`40.0%` SR)** & **Mid-Air Human Yank Perturbation (`30.0%` SR)**: `~1.6 ms` zero-search wrist-cam feedback reactively chases mid-air block displacement;
- **2-Duplicate-Red-Block Clutter (`0.0%` SR)**: placing two identical red distractor blocks onto the same white table collapses handoff success immediately to **`0.0%`**.

<p align="center">
  <img src="../assets/06_demo4_bimanual_handoff_and_limit.gif" width="96%" alt="Bimanual Handoff and Clutter Stress Test GIF">
</p>

---

## 4. Critical Limitations & Scaling Outlook

> [!WARNING]
> **Three Structural Bottlenecks Exposed by Reproduction**:
> 1. **Memoryless Markov Bottleneck (`23.3%` on `LIBERO-10`)**: $`\hat{m}_t`$ depends only on $`(z_t, a_{t-1})`$ without subgoal completion memory, causing visual aliasing on multi-subgoal tasks.
> 2. **Pretrained Text-Geometry & Data-Support Boundary**: Emergent reversal requires bidirectional motion axes in training data (`75.0%` vs `0.0%` one-way) and linear difference alignment in frozen `SigLIP` (orthogonal `raise/lower` with raw `SigLIP` delta cos `+0.053` fails under pure linear projection). The encoder and $`J_\psi`$ remain standard black-box neural nets.
> 3. **Single-Object Tabletop Visual Servoing ≠ Open-World Grounding (`0.0%` under Clutter)**: Without pretrained VLM object-referential grounding, single-task visual servoing breaks immediately on duplicate distractors.

### Scaling Outlook
While the *"I solved JEPA / True Intelligence"* framing is terminology inflation, **aligning centered language to physical tangent displacements $`\Delta z \in T_z\mathcal{M}_z`$ rather than static $`z_t`$ is a clean, high-leverage interface**:
- Upgrading the small visual encoder to a pretrained video/VLM backbone addresses open-world clutter grounding;
- Conditioning $`J_\psi`$ on a causal history state $`h_{0:t}`$ (Transformer/SSM memory) breaks the Markov bottleneck while preserving `~1.6 ms` zero-search motor execution as a fast visuomotor cerebellum.
