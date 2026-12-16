#!/usr/bin/env python3
"""Zero-GPU Python standard-library verifier for archived benchmark JSONs, mirrors, and local links."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent.parent

MIRRORS = [
    ("results/mujoco_closedloop.json", "benchmarks/01_libero_40/v0_20shot_closedloop.json"),
    ("results/offline_eval.json", "benchmarks/02_unseen_language/v0_unseen_verb_adverb.json"),
    ("results/demos_metrics.json", "benchmarks/02_unseen_language/v0_live_demos.json"),
    ("results/bidirectional_zero_wlex_3d.json", "benchmarks/02_unseen_language/bidirectional_zero_wlex_3d.json"),
    ("results/bimanual_metrics.json", "benchmarks/03_bimanual_stress_test/bimanual_yank_clutter.json"),
]

DOC_FILES = [
    "README.md",
    "benchmarks/README.md",
    "docs/TECHNICAL_REPORT.md",
    "docs/FAQ_CN.md",
    "index.html",
]

MD_LINK = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
HTML_LINK = re.compile(r'(?:src|href)="([^"]+)"')


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def verify_mirrors() -> None:
    for left, right in MIRRORS:
        p1, p2 = ROOT / left, ROOT / right
        check(p1.read_bytes() == p2.read_bytes(), f"Mirror mismatch: {left} != {right}")
    print(f"[OK] {len(MIRRORS)} mirrored JSON pairs are byte-identical.")


def verify_libero_totals(rel_path: str, expected_modes: tuple[str, ...]) -> dict[str, dict]:
    data = json.loads((ROOT / rel_path).read_text(encoding="utf-8"))
    for mode in expected_modes:
        entry = data[mode]
        per_task = entry["per_task"]
        check(len(per_task) == 40, f"{rel_path}:{mode} expected 40 tasks, got {len(per_task)}")
        suite_srs = []
        for suite, sinfo in entry["suites"].items():
            rows = [r["sr"] for r in per_task if r["suite"] == suite]
            check(len(rows) == 10, f"{rel_path}:{mode}:{suite} expected 10 tasks")
            mean_sr = sum(rows) / len(rows)
            check(math.isclose(mean_sr, sinfo["sr"], abs_tol=1e-9), f"{rel_path}:{mode}:{suite} SR mismatch")
            suite_srs.append(mean_sr)
        macro = sum(suite_srs) / len(suite_srs)
        check(math.isclose(macro, entry["overall_macro_sr"], abs_tol=1e-9), f"{rel_path}:{mode} macro mismatch")
    print(f"[OK] {rel_path}: recomputed all {len(expected_modes)} model(s) across 40 tasks.")
    return data


def verify_bidir_totals() -> dict:
    p = ROOT / "benchmarks/02_unseen_language/bidirectional_zero_wlex_3d.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    aligned_keys = [
        "compositional_open_close_box",
        "unseen_verb_push_pull",
        "cross_obj_pick_put",
        "unseen_verb_slide_lr",
    ]
    for m_name, m_data in data["models"].items():
        vals = [m_data["pairs"][k]["closed_loop_both_right_3d"] for k in aligned_keys]
        macro = sum(vals) / len(vals)
        check(math.isclose(macro, m_data["macro_4_aligned_both_right_3d"], abs_tol=1e-3),
              f"bidirectional macro mismatch for {m_name}")
    print(f"[OK] bidirectional_zero_wlex_3d.json: verified all {len(data['models'])} models.")
    return data


def verify_leaderboard(cl20: dict, bidir: dict) -> None:
    lb = json.loads((ROOT / "benchmarks/leaderboard.json").read_text(encoding="utf-8"))
    off = json.loads((ROOT / "results/offline_eval.json").read_text(encoding="utf-8"))["platonic_intact"]
    lat = json.loads((ROOT / "benchmarks/01_libero_40/v0_latency_and_params.json").read_text(encoding="utf-8"))

    # Check 20-shot macro total matches leaderboard
    check(math.isclose(lb["suites"]["01_libero_40_20shot"]["v0_platonic_intact"]["macro_avg"],
                       cl20["platonic_intact"]["overall_macro_sr"], abs_tol=1e-3), "20-shot macro mismatch")

    # Check offline alignment & adverb totals match leaderboard
    u2 = lb["suites"]["02_unseen_language"]["v0_platonic_intact"]
    check(math.isclose(u2["val_cos"], off["alignment"]["val_tangent_cos"], abs_tol=1e-3), "val_cos mismatch")
    check(math.isclose(u2["val_cka"], off["alignment"]["val_tangent_cka"], abs_tol=1e-3), "val_cka mismatch")
    check(math.isclose(u2["r1_all_suites_10way"], off["alignment"]["retrieval_r1_all_suites"], abs_tol=1e-3), "r1 mismatch")
    check(math.isclose(u2["offline_adverb_160_accuracy"], off["unseen_adverb_scaling"]["unseen_adverb_scaling_accuracy"], abs_tol=1e-4), "adverb acc mismatch")

    # Check 3D bidirectional emergent reversal matches leaderboard
    b2 = lb["suites"]["02_unseen_language"]["bidirectional_3d_emergent_reversal"]
    check(math.isclose(b2["bidir_centered_bilinear_macro_4"],
                       bidir["models"]["bidir_centered_bilinear"]["macro_4_aligned_both_right_3d"], abs_tol=1e-3), "bidir bilinear mismatch")
    check(math.isclose(b2["bidir_static_frame_macro_4"],
                       bidir["models"]["bidir_static_frame"]["macro_4_aligned_both_right_3d"], abs_tol=1e-3), "bidir static mismatch")
    check(math.isclose(b2["pos_only_control_macro_4"],
                       bidir["models"]["pos_only_centered_linear"]["macro_4_aligned_both_right_3d"], abs_tol=1e-3), "bidir pos-only mismatch")

    # Check latency & params match v0_latency_and_params.json
    spec = lb["spec_comparison"]["v0_reconstructed_original"]
    check(math.isclose(spec["params_trainable_m"], lat["params"]["platonic_intact_training_m"], abs_tol=1e-2), "param count mismatch")
    check(math.isclose(spec["isolated_gpu_latency_eager_ms"], lat["latency"]["isolated_act_direct_eager"]["mean_ms"], abs_tol=1e-2), "eager latency mismatch")
    check(math.isclose(spec["isolated_gpu_latency_cudagraph_ms"], lat["latency"]["isolated_act_direct_cudagraph"]["mean_ms"], abs_tol=1e-2), "cudagraph latency mismatch")
    print("[OK] benchmarks/leaderboard.json matches all underlying archived JSONs.")


def verify_links() -> None:
    checked = 0
    for rel in DOC_FILES:
        src = ROOT / rel
        txt = src.read_text(encoding="utf-8")
        targets = set(MD_LINK.findall(txt)) | set(HTML_LINK.findall(txt))
        for t in sorted(targets):
            if t.startswith(("#", "http://", "https://", "mailto:")):
                continue
            clean = unquote(t.split("#", 1)[0].split("?", 1)[0])
            if not clean:
                continue
            cand = (src.parent / clean).resolve()
            check(cand.exists(), f"Broken local link in {rel}: {t}")
            checked += 1
    print(f"[OK] Checked {checked} local Markdown/HTML links across {len(DOC_FILES)} docs.")


def main() -> int:
    for jp in sorted(ROOT.glob("benchmarks/**/*.json")):
        json.loads(jp.read_text(encoding="utf-8"))
    verify_mirrors()
    cl20 = verify_libero_totals("benchmarks/01_libero_40/v0_20shot_closedloop.json",
                                ("visual_intact", "frame_align", "platonic_intact"))
    bidir = verify_bidir_totals()
    verify_leaderboard(cl20, bidir)
    verify_links()
    print("PASS: All archived JSON totals, mirrors, bidirectional checks, latency/param refs, and local links verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
