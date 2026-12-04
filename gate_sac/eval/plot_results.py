"""Generate summary tables and publication figures for the 3-seed Waymo v3 benchmark.

Usage:
    python -m gate_sac.eval.plot_results --out-dir docs/figures
"""
import argparse
import csv
import glob
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = [
    ("b1_sac", "B1: SAC", "#7f8c8d"),
    ("b2_saclag", "B2: SAC-Lag", "#1f77b4"),
    ("b3_mbpo_h3", "B3: MBPO (H=3)", "#9467bd"),
    ("b3_mbpo_h5", "B3: MBPO (H=5)", "#6b4c9a"),
    ("a1_penalty", "A1: Penalty", "#e67e22"),
    ("a2_gate", "A2: Gate", "#16a085"),
    ("a3_unaware_gate", "A3: Unaware Gate", "#d62728"),
    ("g_gatesac", "G: GATE-SAC", "#2ca02c"),
    ("g_tuned", "G-Tuned (512)", "#0b6623"),
    ("g_v4", "G-v4 (161D)", "#00897b"),
]

SEEDS = (0, 1, 2)


def _is_v3_run(run_dir: Path) -> bool:
    """Confirm run belongs to the 3-frame v3 experiment rather than older 1-frame runs."""
    cfg_path = run_dir / "config.json"
    if not cfg_path.exists():
        return False
    cfg = json.loads(cfg_path.read_text()).get("cfg", {})
    return cfg.get("env", {}).get("frame_stack") == 3


def load_eval_summaries(eval_dir: Path, sweep_dir: Path):
    """Load per-seed eval summaries for v3 runs across both test and failure splits."""
    data = {}
    for key, _, _ in METHODS:
        data[key] = {"test": [], "failure": []}
        for seed in SEEDS:
            if not _is_v3_run(sweep_dir / f"{key}_s{seed}"):
                continue
            for split in ("test", "failure"):
                path = eval_dir / f"{key}_s{seed}_{split}.json"
                if path.exists():
                    data[key][split].append(json.loads(path.read_text())["summary"])
    b0_path = eval_dir / "b0_test.json"
    b0 = json.loads(b0_path.read_text())["summary"] if b0_path.exists() else None
    return b0, data


def load_progress(run_dir: Path):
    """Load sorted progress rows (including resumed progress_part*.csv if present)."""
    parts = sorted(glob.glob(str(run_dir / "progress*.csv")))
    rows = []
    for part in parts:
        with open(part) as f:
            rows.extend(list(csv.DictReader(f)))
    rows.sort(key=lambda r: float(r.get("time/total_timesteps") or 0.0))
    return rows


def interp_series(run_dirs, col: str, grid: np.ndarray, smooth: int = 1):
    """Interpolate a progress.csv column onto a uniform step grid and compute mean/std."""
    curves = []
    for rdir in run_dirs:
        rows = load_progress(rdir)
        pts = [
            (float(r["time/total_timesteps"]), float(r[col]))
            for r in rows
            if r.get("time/total_timesteps", "") != "" and r.get(col, "") != ""
        ]
        if len(pts) < 2:
            continue
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        if smooth > 1 and len(ys) >= smooth:
            kernel = np.ones(smooth) / smooth
            ys = np.convolve(ys, kernel, mode="same")
        valid = (grid >= xs[0]) & (grid <= xs[-1])
        yi = np.full_like(grid, np.nan, dtype=float)
        yi[valid] = np.interp(grid[valid], xs, ys)
        curves.append(yi)
    if not curves:
        return None, None
    stack = np.vstack(curves)
    has_data = np.any(~np.isnan(stack), axis=0)
    mean = np.full(grid.shape, np.nan)
    std = np.full(grid.shape, np.nan)
    if has_data.any():
        mean[has_data] = np.nanmean(stack[:, has_data], axis=0)
        if stack.shape[0] > 1:
            std[has_data] = np.nanstd(stack[:, has_data], axis=0, ddof=1)
        else:
            std[has_data] = 0.0
    return mean, std


def load_checkpoints(eval_dir: Path, b0):
    """Load 25k..150k closed-loop test evaluations for s0 checkpoint progression."""
    curves = {}
    for key in ("b2_saclag", "g_gatesac", "g_tuned", "g_v4"):
        pts = [(0, b0["success_rate"] * 100.0)] if b0 else []
        pattern = str(eval_dir / f"{key}_s0_model_*_test.json")
        for fpath in glob.glob(pattern):
            m = re.search(r"_(\d+)_steps", fpath)
            if m:
                s = json.loads(Path(fpath).read_text())["summary"]
                pts.append((int(m.group(1)), s["success_rate"] * 100.0))
        final_p = eval_dir / f"{key}_s0_test.json"
        if final_p.exists():
            s = json.loads(final_p.read_text())["summary"]
            pts.append((150000, s["success_rate"] * 100.0))
        pts.sort(key=lambda t: t[0])
        if len(pts) > 1:
            curves[key] = pts
    return curves


def plot_eval_bars(b0, data, out_path: Path):
    """Plot 2x3 closed-loop evaluation bars (mean +/- std across 3 seeds) for Test vs Failure."""
    metrics = [
        ("success_rate", "Success Rate (%)", 100.0, True),
        ("route_completion", "Route Completion (%)", 100.0, True),
        ("cost_per_km", "Total Cost / km", 1.0, False),
        ("collisions_per_km", "Collisions / km", 1.0, False),
        ("out_of_road_per_km", "Out-of-Road / km", 1.0, False),
        ("ret", "Episode Return", 1.0, True),
    ]
    active = [(k, lbl, col) for (k, lbl, col) in METHODS if data[k]["test"] and data[k]["failure"]]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=300)
    x = np.arange(len(active))
    w = 0.36
    labels = [lbl for _, lbl, _ in active]
    colors = [col for _, _, col in active]

    for ax, (field, title, scale, higher_better) in zip(axes.flat, metrics):
        t_mean, t_std, f_mean, f_std = [], [], [], []
        for key, _, _ in active:
            t_vals = [e[field] * scale for e in data[key]["test"]]
            f_vals = [e[field] * scale for e in data[key]["failure"]]
            t_mean.append(np.mean(t_vals))
            t_std.append(np.std(t_vals, ddof=1) if len(t_vals) > 1 else 0.0)
            f_mean.append(np.mean(f_vals))
            f_std.append(np.std(f_vals, ddof=1) if len(f_vals) > 1 else 0.0)

        bars_t = ax.bar(x - w / 2, t_mean, w, yerr=t_std, capsize=3, color=colors,
                        alpha=0.92, edgecolor="#222222", linewidth=0.6, label="Test Split (82 scenarios)")
        ax.bar(x + w / 2, f_mean, w, yerr=f_std, capsize=3, color=colors,
               alpha=0.45, hatch="//", edgecolor="#222222", linewidth=0.6, label="BC-Failure Split (107 scenarios)")

        b0_val = b0[field] * scale if b0 is not None else None
        if b0_val is not None:
            ax.axhline(b0_val, color="#111111", linestyle="--", linewidth=1.2, label="B0: Pure BC (Test Split)")

        top = max([m + s for m, s in zip(t_mean + f_mean, t_std + f_std)] + ([b0_val] if b0_val is not None else [0.0]))
        ax.set_ylim(0, top * 1.18)
        for idx, (bar, val, err) in enumerate(zip(bars_t, t_mean, t_std)):
            txt = f"{val:.1f}" if scale == 100.0 or title == "Episode Return" else f"{val:.2f}"
            ax.text(bar.get_x() + bar.get_width() / 2, val + err + top * 0.02,
                    txt, ha="center", va="bottom", fontsize=7.2, color="#111111")

        arrow = "↑" if higher_better else "↓"
        ax.set_title(f"{title} ({arrow})", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=3, fontsize=9.5, frameon=True)
    fig.suptitle("Waymo 3-Frame Evaluation (Mean ± Std over 3 Seeds: Test vs. BC-Failure)", fontsize=14, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(sweep_dir: Path, out_path: Path):
    """Plot 2x3 training curves across 0..150k env steps (mean +/- std over 3 seeds)."""
    panels = [
        ("episode/success", "Rolling Train Success", 4, None),
        ("episode/cost_per_ep_window", "Train Cost / Episode (20-ep window)", 4, (0.15, "Cost Budget (0.15)")),
        ("train/q", "Reward Critic Q(s, π)", 1, None),
        ("train/qc", "Cost Critic Q_c(s, π) [Real Data]", 1, None),
        ("train/lambda_c", "Lagrange Multiplier λ_c", 1, (50.0, "λ_max (50)")),
        ("model/holdout_mse", "World-Model Holdout MSE", 1, None),
    ]
    grid = np.linspace(1500, 149500, 149)
    fig, axes = plt.subplots(2, 3, figsize=(17, 10), dpi=300)

    run_map = {}
    for key, _, _ in METHODS:
        rdirs = [sweep_dir / f"{key}_s{s}" for s in SEEDS if _is_v3_run(sweep_dir / f"{key}_s{s}")]
        run_map[key] = rdirs

    for ax, (col, title, smooth, ref) in zip(axes.flat, panels):
        for key, label, color in METHODS:
            if col.startswith("model/") and key in ("b1_sac", "b2_saclag"):
                continue
            mean, std = interp_series(run_map[key], col, grid, smooth=smooth)
            if mean is None:
                continue
            lw = 2.4 if key in ("b2_saclag", "g_gatesac", "g_tuned", "g_v4") else 1.5
            alpha_line = 0.95 if key in ("b2_saclag", "g_gatesac", "g_tuned", "g_v4", "b1_sac") else 0.72
            ax.plot(grid / 1000.0, mean, label=label, color=color, linewidth=lw, alpha=alpha_line)
            if key in ("b2_saclag", "g_gatesac", "g_tuned", "g_v4", "a2_gate"):
                ax.fill_between(grid / 1000.0, mean - std, mean + std, color=color, alpha=0.12)
        if ref is not None:
            ref_line = ax.axhline(ref[0], color="#333333", linestyle="--", linewidth=1.2)
            ax.legend([ref_line], [ref[1]], loc="lower left" if col == "episode/cost_per_ep_window" else "upper left", fontsize=8.5, frameon=True)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Env Steps (k)", fontsize=9.5)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, leg_labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=5, fontsize=9, frameon=True)
    fig.suptitle("Waymo 3-Frame Training Dynamics (0 → 150k Steps, Mean ± Std over 3 Seeds)", fontsize=14, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.075, 1, 0.955])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(b0, data, eval_dir: Path, out_path: Path):
    """Plot 1x2 diagnostics: (Left) s0 checkpoint learning curve, (Right) Test vs Failure success."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), dpi=300)

    # Left: s0 checkpoint curves
    ckpts = load_checkpoints(eval_dir, b0)
    styles = {
        "b2_saclag": ("B2: SAC-Lag (s0)", "#1f77b4", "o-"),
        "g_gatesac": ("G: GATE-SAC (s0)", "#2ca02c", "s-"),
        "g_tuned": ("G-Tuned (512, s0)", "#0b6623", "^--"),
        "g_v4": ("G-v4 (161D, s0)", "#00897b", "D-"),
    }
    for key, pts in ckpts.items():
        lbl, col, fmt = styles[key]
        xs = [p[0] / 1000.0 for p in pts]
        ys = [p[1] for p in pts]
        ax1.plot(xs, ys, fmt, color=col, linewidth=2.2, markersize=6, label=lbl)
    if b0 is not None:
        ax1.axhline(b0["success_rate"] * 100.0, color="#111111", linestyle=":", linewidth=1.2, label=f"B0 BC ({b0['success_rate']*100:.1f}%)")
    ax1.set_title("Closed-Loop Test Success Across Training Checkpoints (Seed 0)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Training Env Steps (k)", fontsize=10)
    ax1.set_ylabel("Test Success Rate (%)", fontsize=10)
    ax1.set_xticks([0, 25, 50, 75, 100, 125, 150])
    ax1.set_ylim(18, 68)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Test vs Failure 2D trade-off
    offsets = {
        "b1_sac": (8, -10),
        "b2_saclag": (8, 8),
        "b3_mbpo_h3": (12, 2),
        "b3_mbpo_h5": (-82, -16),
        "a1_penalty": (-68, 12),
        "a2_gate": (-58, 10),
        "a3_unaware_gate": (-92, -14),
        "g_gatesac": (10, 8),
        "g_tuned": (10, -14),
        "g_v4": (-75, -24),
    }
    for key, label, color in METHODS:
        if not data[key]["test"] or not data[key]["failure"]:
            continue
        tx = [e["success_rate"] * 100.0 for e in data[key]["test"]]
        fy = [e["success_rate"] * 100.0 for e in data[key]["failure"]]
        mx, sx = np.mean(tx), np.std(tx, ddof=1)
        my, sy = np.mean(fy), np.std(fy, ddof=1)
        ax2.errorbar(mx, my, xerr=sx, yerr=sy, fmt="o", color=color, ecolor=color,
                     elinewidth=1.4, capsize=3, markersize=8, markeredgecolor="#111111", alpha=0.9)
        dx, dy = offsets.get(key, (6, 6))
        ax2.annotate(label, (mx, my), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.5, fontweight="bold" if key.startswith("g_") or key == "b2_saclag" else "normal",
                     color=color)
    if b0 is not None:
        ax2.axvline(b0["success_rate"] * 100.0, color="#111111", linestyle="--", linewidth=1.1, label="B0 BC Test (50.0%)")
        ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax2.set_title("Generalization vs. Failure Recovery (Mean ± Std, 3 Seeds)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Held-Out Test Success Rate (%) ↑", fontsize=10)
    ax2.set_ylabel("Mined BC-Failure Success Rate (%) ↑", fontsize=10)
    ax2.set_xlim(35, 65)
    ax2.set_ylim(22, 50)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def print_summary_table(b0, data):
    """Print clean mean +/- std table across all v3 methods for both splits."""
    for split in ("test", "failure"):
        print(f"\n=== {split.upper()} SPLIT (3 seeds, mean ± std) ===")
        if split == "test" and b0 is not None:
            print(f"{'B0: BC':18s} | succ={b0['success_rate']*100:5.1f}%     | rc={b0['route_completion']*100:5.1f}%     | coll={b0['collisions_per_km']:4.2f}      | oor={b0['out_of_road_per_km']:4.2f}      | cost={b0['cost_per_km']:4.2f}      | spd={b0['avg_speed_kmh']:4.1f}")
        for key, label, _ in METHODS:
            vals = data[key][split]
            if not vals:
                continue
            fmt = lambda k, s=1.0: f"{np.mean([v[k]*s for v in vals]):5.1f}±{np.std([v[k]*s for v in vals], ddof=1):4.1f}" if s == 100.0 else f"{np.mean([v[k] for v in vals]):4.2f}±{np.std([v[k] for v in vals], ddof=1):4.2f}"
            print(f"{label:18s} | succ={fmt('success_rate', 100)}% | rc={fmt('route_completion', 100)}% | coll={fmt('collisions_per_km')} | oor={fmt('out_of_road_per_km')} | cost={fmt('cost_per_km')} | spd={np.mean([v['avg_speed_kmh'] for v in vals]):4.1f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", default="runs/eval")
    p.add_argument("--sweep-dir", default="runs/sweep")
    p.add_argument("--out-dir", default="docs/figures")
    a = p.parse_args()

    eval_dir, sweep_dir, out_dir = Path(a.eval_dir), Path(a.sweep_dir), Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b0, data = load_eval_summaries(eval_dir, sweep_dir)
    print_summary_table(b0, data)

    plot_eval_bars(b0, data, out_dir / "waymo_v3_eval_comparison.png")
    plot_training_curves(sweep_dir, out_dir / "waymo_v3_training_curves.png")
    plot_diagnostics(b0, data, eval_dir, out_dir / "waymo_v3_diagnostics.png")
    print(f"\nSaved figures to {out_dir}")


if __name__ == "__main__":
    main()
