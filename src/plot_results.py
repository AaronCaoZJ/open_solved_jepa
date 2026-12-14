"""Generate the 3-Panel Platonic INTACT Reproduction Figure and Training/Demo Storyboards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageSequence


def plot_three_panel_scorecard(
    offline_data: dict,
    mujoco_data: dict,
    out_png: Path,
) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.8,
    })

    fig = plt.figure(figsize=(16, 9.8), dpi=200)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.20)

    fig.suptitle(
        "Platonic INTACT Independent Reproduction: Tangent-Bundle Grounding in Physical Tangent Space $T_z\\mathcal{M}_z$\n"
        "Official SADL + SIGReg + 4-Slot INTACT + SigLIP CKA/Cosine/Delta Hybrid across 40 LIBERO 3D MuJoCo Tasks",
        fontsize=13.5,
        fontweight="bold",
        y=0.975,
    )

    c_blue = "#2b7bba"   # Visual-Goal INTACT (Oracle Visual Goal)
    c_red = "#c84335"    # Static Endpoint / Frame Alignment
    c_green = "#1f9d73"  # Platonic INTACT (Tangent-CKA Hybrid)

    # --- PANEL A: Unified 6-Metric Scorecard ---
    ax_a = fig.add_subplot(gs[0, :])
    metrics_a = [
        "Live 3D MuJoCo\nClosed-Loop SR (%)",
        "Counterfactual T-0\nMotor Reversal (%)",
        "Zero-Shortcut Goal\nRetrieval R@1 (%)",
        "Held-Out Val\nTangent Cos (x100)",
        "Held-Out Val\nTangent CKA (x100)",
        "SADL Encoder\nEffective Rank",
    ]

    vis_sr = mujoco_data["visual_intact"]["overall_macro_sr"] * 100.0
    frm_sr = mujoco_data["frame_align"]["overall_macro_sr"] * 100.0
    plt_sr = mujoco_data["platonic_intact"]["overall_macro_sr"] * 100.0

    frm_rev = offline_data["frame_align"]["counterfactual_reversal"]["overall_motor_reversal_rate"] * 100.0
    plt_rev = offline_data["platonic_intact"]["counterfactual_reversal"]["overall_motor_reversal_rate"] * 100.0

    frm_r1 = offline_data["frame_align"]["alignment"]["retrieval_r1_libero_goal"] * 100.0
    plt_r1 = offline_data["platonic_intact"]["alignment"]["retrieval_r1_libero_goal"] * 100.0

    vis_cos = max(0.0, offline_data["visual_intact"]["alignment"]["val_tangent_cos"] * 100.0)
    frm_cos = max(0.0, offline_data["frame_align"]["alignment"]["val_tangent_cos"] * 100.0)
    plt_cos = max(0.0, offline_data["platonic_intact"]["alignment"]["val_tangent_cos"] * 100.0)

    vis_cka = max(0.0, offline_data["visual_intact"]["alignment"]["val_tangent_cka"] * 100.0)
    frm_cka = max(0.0, offline_data["frame_align"]["alignment"]["val_tangent_cka"] * 100.0)
    plt_cka = max(0.0, offline_data["platonic_intact"]["alignment"]["val_tangent_cka"] * 100.0)

    vis_rk = offline_data["visual_intact"]["alignment"]["encoder_eff_rank"]
    frm_rk = offline_data["frame_align"]["alignment"]["encoder_eff_rank"]
    plt_rk = offline_data["platonic_intact"]["alignment"]["encoder_eff_rank"]

    vals_vis = [vis_sr, np.nan, np.nan, vis_cos, vis_cka, vis_rk]
    vals_frm = [frm_sr, frm_rev, frm_r1, frm_cos, frm_cka, frm_rk]
    vals_plt = [plt_sr, plt_rev, plt_r1, plt_cos, plt_cka, plt_rk]

    x_a = np.arange(len(metrics_a))
    w = 0.25
    for offset, vals, col, lbl in [
        (-w, vals_vis, c_blue, "Visual-Goal INTACT + SADL (Oracle Goal Image, No Language)"),
        (0.0, vals_frm, c_red, "Static Endpoint/Frame SigLIP Alignment (Baseline)"),
        (+w, vals_plt, c_green, "Platonic INTACT (`siglip_cka_delta_hybrid` in $T_z\\mathcal{M}_z$)"),
    ]:
        mask = ~np.isnan(vals)
        bars = ax_a.bar(x_a[mask] + offset, np.array(vals)[mask], width=w, color=col, label=lbl, edgecolor="white", linewidth=0.8)
        for bx, by in zip(x_a[mask] + offset, np.array(vals)[mask]):
            ax_a.text(bx, by + 1.4, f"{by:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=col)

    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(metrics_a)
    ax_a.set_ylim(0, 122)
    ax_a.set_ylabel("Score / Percentage")
    ax_a.set_title("A. Unified Embodied Control + Semantic Retrieval + Tangent Alignment Scorecard")
    ax_a.grid(axis="y", linestyle="--", alpha=0.35)
    ax_a.legend(loc="upper left", ncol=3, frameon=True)

    # --- PANEL B: 4-Suite Live 3D MuJoCo Closed-Loop Control ---
    ax_b = fig.add_subplot(gs[1, 0])
    suite_keys = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    suite_labels = ["LIBERO-Spatial\n(10 Tasks)", "LIBERO-Object\n(10 Tasks)", "LIBERO-Goal\n(Zero-Shortcut)", "LIBERO-10\n(Long-Horizon)", "Overall Macro\n(40 Tasks)"]

    b_vis = [mujoco_data["visual_intact"]["suites"][s]["sr"] * 100.0 for s in suite_keys] + [vis_sr]
    b_frm = [mujoco_data["frame_align"]["suites"][s]["sr"] * 100.0 for s in suite_keys] + [frm_sr]
    b_plt = [mujoco_data["platonic_intact"]["suites"][s]["sr"] * 100.0 for s in suite_keys] + [plt_sr]

    x_b = np.arange(len(suite_labels))
    for offset, vals, col, lbl in [
        (-w, b_vis, c_blue, f"Visual-Goal INTACT ({vis_sr:.1f}%)"),
        (0.0, b_frm, c_red, f"Static Frame/Endpoint Align ({frm_sr:.1f}%)"),
        (+w, b_plt, c_green, f"Platonic Tangent-CKA ({plt_sr:.1f}%)"),
    ]:
        ax_b.bar(x_b + offset, vals, width=w, color=col, label=lbl, edgecolor="white", linewidth=0.8)
        for bx, by in zip(x_b + offset, vals):
            ax_b.text(bx, by + 1.3, f"{by:.0f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=col)

    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(suite_labels, fontsize=9.0)
    ax_b.set_ylim(0, 118)
    ax_b.set_ylabel("Closed-Loop 3D MuJoCo SR (%)")
    ax_b.set_title("B. Live 3D MuJoCo Closed-Loop Control Across All 4 LIBERO Suites")
    ax_b.grid(axis="y", linestyle="--", alpha=0.35)
    ax_b.legend(loc="upper right", frameon=True)

    # --- PANEL C: Zero-Shot Counterfactual T-0 Motor Action Reversal ---
    ax_c = fig.add_subplot(gs[1, 1])
    cat_keys = ["turn_on_off", "pick_up_put_down", "push_pull", "put_in_take_out", "open_close", "left_right"]
    cat_labels = [offline_data["platonic_intact"]["counterfactual_reversal"]["categories"][k]["label"] for k in cat_keys]
    c_frm = [offline_data["frame_align"]["counterfactual_reversal"]["categories"][k]["motor_reversal_rate"] * 100.0 for k in cat_keys]
    c_plt = [offline_data["platonic_intact"]["counterfactual_reversal"]["categories"][k]["motor_reversal_rate"] * 100.0 for k in cat_keys]

    x_c = np.arange(len(cat_keys))
    w_c = 0.32
    ax_c.axhline(50.0, color="#666666", linestyle="--", linewidth=1.1, label="Random Chance (50%)")
    ax_c.bar(x_c - w_c / 2, c_frm, width=w_c, color=c_red, label=f"Static Frame/Endpoint Align ({frm_rev:.1f}%)", edgecolor="white")
    ax_c.bar(x_c + w_c / 2, c_plt, width=w_c, color=c_green, label=f"Platonic Tangent-CKA ({plt_rev:.1f}%)", edgecolor="white")

    for bx, by in zip(x_c - w_c / 2, c_frm):
        ax_c.text(bx, by + 1.3, f"{by:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=c_red)
    for bx, by in zip(x_c + w_c / 2, c_plt):
        ax_c.text(bx, by + 1.3, f"{by:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=c_green)

    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(cat_labels, fontsize=8.8)
    ax_c.set_ylim(0, 124)
    ax_c.set_ylabel("T-0 Physical Motor Action Reversal (%)")
    ax_c.set_title("C. Zero-Shot Counterfactual Motor Reversal from Identical Image")
    ax_c.grid(axis="y", linestyle="--", alpha=0.35)
    ax_c.legend(loc="upper left", frameon=True)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def plot_training_and_storyboard(
    train_summary: dict,
    demos_dir: Path,
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), dpi=180)
    colors = {
        "visual_intact": ("#2b7bba", "Visual-Goal INTACT + SADL"),
        "frame_align": ("#c84335", "Static Frame/Endpoint Align"),
        "platonic_intact": ("#1f9d73", "Platonic Tangent-CKA (Ours)"),
    }

    for mode, (col, lbl) in colors.items():
        if mode not in train_summary:
            continue
        hist = train_summary[mode]["history"]
        steps = [h["step"] for h in hist]
        maes = [h["mae_lang_or_goal"] for h in hist]
        axes[0].plot(steps, maes, label=lbl, color=col, linewidth=2.2)

    axes[0].set_title("Action Chunk Prediction Error (MAE) vs. Steps")
    axes[0].set_xlabel("Optimizer Step (Batch=128 x 6 Frames)")
    axes[0].set_ylabel("5-Step Action Chunk MAE")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    if "platonic_intact" in train_summary:
        hist = train_summary["platonic_intact"]["history"]
        steps = [h["step"] for h in hist]
        cos_v = [h["train_cos"] for h in hist]
        cka_v = [h["train_cka"] for h in hist]
        axes[1].plot(steps, cos_v, label="Tangent Cosine Sim $\\cos(\\hat{m}_t, \\Delta z_t)$", color="#1f9d73", linewidth=2.2)
        axes[1].plot(steps, cka_v, label="Tangent Linear CKA", color="#7a5af8", linewidth=2.2, linestyle="--")
        val_c = train_summary["platonic_intact"]["val_metrics"]["val_tangent_cos"]
        axes[1].axhline(0.73, color="#e67e22", linestyle=":", linewidth=1.6, label="Leaked Screenshot Ref (val_cos=0.73)")
        axes[1].axhline(val_c, color="#1f9d73", linestyle="-.", linewidth=1.4, label=f"Our Held-Out val_cos={val_c:.3f}")

    axes[1].set_title("Platonic INTACT Physical Tangent Alignment ($T_z\\mathcal{M}_z$)")
    axes[1].set_xlabel("Optimizer Step")
    axes[1].set_ylabel("Alignment Score")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)

    # Also save a crisp 3-timepoint static storyboard PNG from demo1 GIF if present
    gif1 = demos_dir / "demo1_identical_room_3branch.gif"
    if gif1.exists():
        im = Image.open(gif1)
        frames = [f.copy().convert("RGB") for f in ImageSequence.Iterator(im)]
        if len(frames) >= 4:
            picks = [0, len(frames) // 3, (2 * len(frames)) // 3, len(frames) - 1]
            rows = [frames[i] for i in picks]
            w, h = rows[0].size
            board = Image.new("RGB", (w, h * len(rows) + 6 * (len(rows) - 1)), (12, 14, 18))
            for idx, r_im in enumerate(rows):
                board.paste(r_im, (0, idx * (h + 6)))
            board.save(demos_dir / "demo1_storyboard.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-dir", type=str, default="./runs")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    with open(runs_dir / "offline_eval.json") as f:
        offline_data = json.load(f)
    with open(runs_dir / "mujoco_closedloop.json") as f:
        mujoco_data = json.load(f)
    train_summary = {}
    if (runs_dir / "train_summary.json").exists():
        with open(runs_dir / "train_summary.json") as f:
            train_summary.update(json.load(f))
    for mode in ["visual_intact", "frame_align", "platonic_intact"]:
        p_mode = runs_dir / f"train_summary_{mode}.json"
        if p_mode.exists():
            with open(p_mode) as f:
                train_summary.update(json.load(f))
        elif (runs_dir / f"{mode}.pt").exists() and mode not in train_summary:
            import torch
            ck = torch.load(runs_dir / f"{mode}.pt", map_location="cpu", weights_only=False)
            train_summary[mode] = {"history": ck["history"], "val_metrics": ck["val_metrics"]}

    plot_three_panel_scorecard(
        offline_data=offline_data,
        mujoco_data=mujoco_data,
        out_png=runs_dir / "platonic_intact_3panel_repro.png",
    )
    plot_training_and_storyboard(
        train_summary=train_summary,
        demos_dir=runs_dir / "demos",
        out_png=runs_dir / "training_convergence.png",
    )
    print("Generated platonic_intact_3panel_repro.png and training_convergence.png!", flush=True)


if __name__ == "__main__":
    main()
