"""Plotting utilities for the ADADELTA experiment suite."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


# Light, publication-oriented palette.
BG = "#ffffff"
PANEL = "#fbfbfc"
GRID = "#d9dde3"
SPINE = "#b5bcc8"
TXT = "#111827"
SUB = "#374151"

C = {
    # Consistent semantic mapping: scratch paper ADADELTA gets a distinct color.
    "SGD": "#4c78a8",
    "Momentum": "#f58518",
    "ADAGRAD": "#54a24b",
    "ADADELTA": "#e45756",
    "Custom ADADELTA (ours)": "#e45756",
    "PyTorch lr=0.01": "#b279a2",
    "PyTorch lr=1.0": "#72b7b2",
    "PyTorch lr=2.0": "#ff9da6",
}

LINESTYLE = {
    "SGD": "-",
    "Momentum": "--",
    "ADAGRAD": "-.",
    "ADADELTA": "-",
}


def _ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str, legend: bool = True) -> None:
    """Apply consistent axis styling across the multi-panel figure."""
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TXT, fontsize=11, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=SUB, fontsize=9)
    ax.set_ylabel(ylabel, color=SUB, fontsize=9)
    ax.tick_params(colors=SUB, labelsize=8, width=0.8)

    for sp in ax.spines.values():
        sp.set_edgecolor(SPINE)
        sp.set_linewidth(0.9)

    ax.grid(True, color=GRID, linewidth=0.8, linestyle="--", alpha=0.9)
    if legend:
        ax.legend(
            facecolor=PANEL,
            edgecolor=SPINE,
            labelcolor=TXT,
            fontsize=8,
            framealpha=0.95,
            loc="best",
        )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))


def _moving_average(arr: np.ndarray, window: int = 5) -> np.ndarray:
    """Return a simple moving average for readability overlays."""
    if arr.size == 0:
        return arr
    if window <= 1 or arr.size < window:
        return arr.copy()
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(arr, kernel, mode="same")


def _epochs_to_threshold(errors: List[float], threshold: float) -> int:
    """Return first epoch index (1-based) where error is <= threshold."""
    return next((i + 1 for i, e in enumerate(errors) if e <= threshold), len(errors) + 1)


def _print_consistency_summary(results: Dict[str, Dict[str, List[float]]], threshold: float) -> None:
    """Print a small table to verify figure values match computed metrics."""
    print("\nPlot consistency check (derived from results):")
    print(f"{'Method':<12} {'Final error':>12} {'Epoch <= threshold':>20}")
    print("-" * 48)
    for name, data in results.items():
        errs = [float(x) for x in data["test_error"]]
        epoch_hit = _epochs_to_threshold(errs, threshold)
        epoch_label = str(epoch_hit) if epoch_hit <= len(errs) else "N/A"
        print(f"{name:<12} {errs[-1]:>11.2f}% {epoch_label:>20}")


def _resolve_plot_paths(output_path: str) -> Dict[str, str]:
    """Build grouped output filenames from a single output path."""
    p = Path(output_path)
    parent = p.parent if str(p.parent) else Path(".")
    stem = p.stem
    suffix = p.suffix or ".png"
    return {
        "main": str(parent / f"{stem}_main_training_curves{suffix}"),
        "ablation": str(parent / f"{stem}_ablation_analysis{suffix}"),
        "comparison": str(parent / f"{stem}_scratch_vs_pytorch{suffix}"),
        "effective_lr": str(parent / f"{stem}_effective_learning_rates{suffix}"),
    }


def make_all_plots(
    results: Dict[str, Dict[str, List[float]]],
    ablation_results: Dict[str, Dict[str, object]],
    comparison: Dict[str, Dict[str, object]],
    step_sizes: Dict[int, List[np.ndarray]],
    weight_indices: List[int],
    output_path: str,
) -> None:
    """Generate grouped publication-ready figures and save them to disk."""

    if not results:
        raise ValueError("results is empty; cannot generate plots")

    threshold = 5.0
    _print_consistency_summary(results, threshold)
    out_paths = _resolve_plot_paths(output_path)

    epochs_main = len(next(iter(results.values()))["train_loss"])

    # Figure A: main training dynamics (similar plots grouped together).
    fig_a = plt.figure(figsize=(18, 6), facecolor=BG)
    gs_a = gridspec.GridSpec(1, 3, figure=fig_a, wspace=0.34)

    ax00 = fig_a.add_subplot(gs_a[0, 0])
    for name, data in results.items():
        y = np.asarray(data["test_error"], dtype=float)
        ax00.plot(
            range(1, epochs_main + 1),
            y,
            color=C.get(name, "#6b7280"),
            linestyle=LINESTYLE[name],
            label=name,
            linewidth=2.2,
        )
        # Light smoothing overlay to improve trend readability.
        ax00.plot(
            range(1, epochs_main + 1),
            _moving_average(y, window=5),
            color=C.get(name, "#6b7280"),
            linestyle=":",
            linewidth=1.1,
            alpha=0.9,
        )
    _ax(ax00, "Test Error vs Epoch (Fig. 1 replica)", "Epoch", "Test Error %")
    ax00.axhline(5.0, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.8, label="5% reference")
    final_errors = {k: float(v["test_error"][-1]) for k, v in results.items() if v.get("test_error")}
    if final_errors:
        best_name = min(final_errors, key=final_errors.get)
        best_val = final_errors[best_name]
        ax00.annotate(
            f"Best final: {best_name} ({best_val:.2f}%)",
            xy=(epochs_main, best_val),
            xytext=(max(1, epochs_main - 16), best_val + 0.9),
            fontsize=8,
            color=TXT,
            arrowprops=dict(arrowstyle="->", color=SUB, lw=0.9),
        )
    ax00.set_ylim(bottom=0)

    ax01 = fig_a.add_subplot(gs_a[0, 1])
    for name, data in results.items():
        y = np.asarray(data["train_loss"], dtype=float)
        ax01.plot(
            range(1, epochs_main + 1),
            y,
            color=C.get(name, "#6b7280"),
            linestyle=LINESTYLE[name],
            label=name,
            linewidth=2.2,
        )
        ax01.plot(
            range(1, epochs_main + 1),
            _moving_average(y, window=5),
            color=C.get(name, "#6b7280"),
            linestyle=":",
            linewidth=1.1,
            alpha=0.9,
        )
    _ax(ax01, "Training Loss vs Epoch", "Epoch", "Cross-Entropy Loss")

    ax02 = fig_a.add_subplot(gs_a[0, 2])
    for name, data in results.items():
        errs = data["test_error"]
        first = _epochs_to_threshold(errs, threshold)
        ax02.bar(name, first, color=C.get(name, "#6b7280"), edgecolor=SPINE, width=0.62)
        label = str(first) if first <= epochs_main else "N/A"
        ax02.text(name, first + 0.3, label, ha="center", va="bottom", color=TXT, fontsize=9)
    ax02.set_facecolor(PANEL)
    ax02.set_title(f"Epochs to Reach <{threshold:.0f}% Test Error", color=TXT, fontsize=11, fontweight="bold", pad=9)
    ax02.set_ylabel("Epochs", color=SUB, fontsize=9)
    ax02.tick_params(colors=SUB, labelsize=9)
    for sp in ax02.spines.values():
        sp.set_edgecolor(SPINE)
    ax02.grid(True, axis="y", color=GRID, linewidth=0.8, linestyle="--")
    ax02.axhline(epochs_main, color="#6b7280", linestyle=":", linewidth=1.0, alpha=0.8)
    ax02.set_ylim(0, epochs_main + 5)
    ax02.set_title(
        f"Epochs to Reach <= {threshold:.0f}% Test Error",
        color=TXT,
        fontsize=11,
        fontweight="bold",
        pad=9,
    )

    fig_a.suptitle(
        "ADADELTA Study - Main Training Curves",
        color=TXT,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig_a.text(
        0.5,
        -0.03,
        "Solid lines: raw trajectories | Dotted lines: 5-point moving average",
        ha="center",
        va="bottom",
        fontsize=9,
        color=SUB,
    )
    plt.savefig(out_paths["main"], dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig_a)

    # Figure B: ablation analyses.
    fig_b = plt.figure(figsize=(18, 6), facecolor=BG)
    gs_b = gridspec.GridSpec(1, 3, figure=fig_b, wspace=0.34)

    ax10 = fig_b.add_subplot(gs_b[0, 0])
    rho_colors = {0.90: "#4c78a8", 0.95: "#e45756", 0.99: "#54a24b"}
    rho_lines = {0.90: "-", 0.95: "--", 0.99: "-."}
    seen_rho = set()
    for _, data in ablation_results.items():
        if abs(float(data["eps"]) - 1e-6) < 1e-12:
            rho = float(data["rho"])
            ax10.plot(
                range(1, len(data["errors"]) + 1),
                data["errors"],
                color=rho_colors[rho],
                linestyle=rho_lines[rho],
                linewidth=2.0,
                label=f"rho={rho}" if rho not in seen_rho else "",
            )
            seen_rho.add(rho)
    _ax(ax10, "Ablation: Effect of rho (eps=1e-6)", "Epoch", "Test Error %")
    ax10.axvline(10, color="#6b7280", linestyle=":", linewidth=0.9, alpha=0.8)

    ax11 = fig_b.add_subplot(gs_b[0, 1])
    eps_colors = {1e-2: "#4c78a8", 1e-4: "#f58518", 1e-6: "#e45756"}
    eps_lines = {1e-2: "-", 1e-4: "--", 1e-6: "-."}
    seen_eps = set()
    for _, data in ablation_results.items():
        if abs(float(data["rho"]) - 0.95) < 1e-6:
            eps = float(data["eps"])
            ax11.plot(
                range(1, len(data["errors"]) + 1),
                data["errors"],
                color=eps_colors.get(eps, "#ffffff"),
                linestyle=eps_lines.get(eps, "-"),
                linewidth=2.0,
                label=f"eps={eps:.0e}" if eps not in seen_eps else "",
            )
            seen_eps.add(eps)
    _ax(ax11, "Ablation: Effect of eps (rho=0.95)", "Epoch", "Test Error %")
    ax11.axvline(10, color="#6b7280", linestyle=":", linewidth=0.9, alpha=0.8)

    ax12 = fig_b.add_subplot(gs_b[0, 2])
    rhos_abl = [0.90, 0.95, 0.99]
    eps_abl = [1e-2, 1e-4, 1e-6]
    heat_data = np.array(
        [
            [ablation_results[f"rho={rho}, eps={eps:.0e}"]["errors"][-1] for rho in rhos_abl]
            for eps in eps_abl
        ]
    )
    im = ax12.imshow(
        heat_data,
        cmap="YlOrRd",
        aspect="auto",
        vmin=heat_data.min() - 0.1,
        vmax=heat_data.max() + 0.1,
    )
    for i in range(len(eps_abl)):
        for j in range(len(rhos_abl)):
            txt_color = "#111827" if heat_data[i, j] <= np.median(heat_data) else "#ffffff"
            ax12.text(
                j,
                i,
                f"{heat_data[i, j]:.2f}%",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=9,
                fontweight="bold",
            )
    ax12.set_xticks(range(len(rhos_abl)))
    ax12.set_xticklabels([f"rho={rho}" for rho in rhos_abl], color=TXT, fontsize=9)
    ax12.set_yticks(range(len(eps_abl)))
    ax12.set_yticklabels([f"eps={eps:.0e}" for eps in eps_abl], color=TXT, fontsize=9)
    ax12.set_title("Ablation Heatmap - Final Test Error %", color=TXT, fontsize=11, fontweight="bold", pad=9)
    ax12.set_facecolor(PANEL)
    cbar = plt.colorbar(im, ax=ax12)
    cbar.ax.tick_params(colors=SUB, labelsize=8)
    cbar.set_label("Final test error (%)", color=SUB, fontsize=9)

    fig_b.suptitle(
        "ADADELTA Study - Ablation Analysis",
        color=TXT,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.savefig(out_paths["ablation"], dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig_b)

    # Figure C: scratch vs PyTorch comparison (loss + error).
    fig_c = plt.figure(figsize=(12.5, 6), facecolor=BG)
    gs_c = gridspec.GridSpec(1, 2, figure=fig_c, wspace=0.30)

    ax20 = fig_c.add_subplot(gs_c[0, 0])
    for label, data in comparison.items():
        color = C.get(str(data["color_key"]), "#cccccc")
        y = np.asarray(data["loss"], dtype=float)
        ax20.plot(
            range(1, len(data["loss"]) + 1),
            y,
            color=color,
            linestyle=str(data["ls"]),
            label=label,
            linewidth=2.2,
        )
        ax20.plot(
            range(1, len(data["loss"]) + 1),
            _moving_average(y, window=5),
            color=color,
            linestyle=":",
            linewidth=1.0,
            alpha=0.9,
        )
    _ax(ax20, "Scratch vs PyTorch (lr sweep): Loss", "Epoch", "Cross-Entropy Loss")

    ax21 = fig_c.add_subplot(gs_c[0, 1])
    for label, data in comparison.items():
        color = C.get(str(data["color_key"]), "#cccccc")
        y = np.asarray(data["error"], dtype=float)
        ax21.plot(
            range(1, len(data["error"]) + 1),
            y,
            color=color,
            linestyle=str(data["ls"]),
            label=label,
            linewidth=2.2,
        )
        ax21.plot(
            range(1, len(data["error"]) + 1),
            _moving_average(y, window=5),
            color=color,
            linestyle=":",
            linewidth=1.0,
            alpha=0.9,
        )
    _ax(ax21, "Scratch vs PyTorch (lr sweep): Test Error", "Epoch", "Test Error %")
    ax21.axhline(5.0, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.8)
    if "Scratch - paper (no lr)" in comparison and "PyTorch lr=1.0" in comparison:
        scratch_final = float(comparison["Scratch - paper (no lr)"]["error"][-1])
        builtin_1_final = float(comparison["PyTorch lr=1.0"]["error"][-1])
        gap = abs(scratch_final - builtin_1_final)
        ax21.text(
            0.03,
            0.96,
            f"Scratch vs PyTorch lr=1.0 final gap: {gap:.3f}%",
            transform=ax21.transAxes,
            fontsize=8,
            color=TXT,
            verticalalignment="top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#ffffff", edgecolor=SPINE, alpha=0.9),
        )
    if "Scratch - paper (no lr)" in comparison and "PyTorch lr=0.01" in comparison:
        scratch_final = float(comparison["Scratch - paper (no lr)"]["error"][-1])
        builtin_small_lr = float(comparison["PyTorch lr=0.01"]["error"][-1])
        gap_small = abs(scratch_final - builtin_small_lr)
        ax21.annotate(
            f"Low lr under-updates\nfinal gap = {gap_small:.2f}%",
            xy=(len(comparison["PyTorch lr=0.01"]["error"]), builtin_small_lr),
            xytext=(max(5, len(comparison["PyTorch lr=0.01"]["error"]) - 18), builtin_small_lr + 7),
            fontsize=8,
            color=TXT,
            arrowprops=dict(arrowstyle="->", color=SUB, lw=0.9),
        )

    fig_c.suptitle(
        "ADADELTA Study - Scratch vs PyTorch",
        color=TXT,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig_c.text(
        0.5,
        -0.03,
        "Solid lines: raw trajectories | Dotted lines: 5-point moving average",
        ha="center",
        va="bottom",
        fontsize=9,
        color=SUB,
    )
    plt.savefig(out_paths["comparison"], dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig_c)

    # Figure D: effective learning-rate behavior (separate for clarity).
    fig_d = plt.figure(figsize=(7.5, 6), facecolor=BG)
    gs_d = gridspec.GridSpec(1, 1, figure=fig_d)

    ax22 = fig_d.add_subplot(gs_d[0, 0])
    layer_colors = ["#f87171", "#4ade80", "#60a5fa"]
    layer_labels = ["Layer 1 (W1)", "Layer 2 (W2)", "Layer 3 (W3)"]
    for k, wi in enumerate(weight_indices):
        if wi not in step_sizes or not step_sizes[wi]:
            continue
        data_mat = np.array(step_sizes[wi])
        mean_eta = data_mat.mean(axis=1)
        std_eta = data_mat.std(axis=1)
        xs = np.arange(len(mean_eta))
        ax22.plot(xs, mean_eta, color=layer_colors[k], label=layer_labels[k], linewidth=2.0)
        ax22.fill_between(xs, mean_eta - std_eta, mean_eta + std_eta, alpha=0.18, color=layer_colors[k])
    _ax(ax22, "Effective Learning Rates per Layer (Fig. 2)", "Batch checkpoint", "Effective LR (RMS[dx]/RMS[g])")
    ax22.axhline(1.0, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.8)
    ax22.set_ylim(bottom=0)

    fig_d.suptitle(
        "ADADELTA Study - Effective Learning Rates",
        color=TXT,
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.savefig(out_paths["effective_lr"], dpi=180, bbox_inches="tight", facecolor=BG)
    plt.close(fig_d)

    print("Saved grouped figures:")
    for _, p in out_paths.items():
        print(f"  - {p}")
