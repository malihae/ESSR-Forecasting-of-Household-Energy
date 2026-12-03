"""Figures for the report: CDF, distribution, monthly fan, scatter.

Saved at 200 dpi under outputs/figures. The dashboard has the same four views
interactively, so these are for slides and the written report.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .utils import project_path  # noqa: E402

PAPER = "#f4f6f1"
INK = "#16241f"
SOLAR = "#b07a12"
ELEC = "#1f6577"
RISK = "#a03a24"
MUTED = "#56655d"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(PAPER)
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c9d3c8")
    ax.grid(axis="y", color="#dde4da", linewidth=0.7)
    ax.set_axisbelow(True)


def _ecdf(values):
    values = np.sort(np.asarray(values, dtype=float))
    return values, np.arange(1, len(values) + 1) / len(values)


def make_figures(cfg: dict, run: dict) -> list[Path]:
    out = project_path(cfg["outputs_dir"]) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    households = run["households"]
    ids = sorted(households)
    actual = np.array([households[h]["actual_annual"] for h in ids])
    predicted = np.array([households[h]["mean"] for h in ids])
    paths = []

    fig, ax = plt.subplots(figsize=(6.2, 4.0), facecolor=PAPER)
    xa, ya = _ecdf(actual)
    xp, yp = _ecdf(predicted)
    ax.step(xa, ya, where="post", color=INK, linewidth=1.6, label="Actual annual ESSR")
    ax.step(xp, yp, where="post", color=SOLAR, linewidth=1.6, label="Predicted mean")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax, "Distribution of annual ESSR across households", "Annual ESSR", "Cumulative share")
    for path in (out / "fig_cdf.png",):
        fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=PAPER)
        paths.append(path)
    plt.close(fig)

    household = ids[0]
    entry = households[household]
    fig, ax = plt.subplots(figsize=(6.2, 3.6), facecolor=PAPER)
    counts = np.array(entry["hist"]["counts"], dtype=float)
    edges = np.array(entry["hist"]["edges"], dtype=float)
    ax.bar(edges[:-1], counts, width=np.diff(edges), align="edge", color=SOLAR, alpha=0.85, linewidth=0)
    ax.axvline(entry["actual_annual"], color=INK, linewidth=1.5)
    ax.annotate(
        "actual",
        xy=(entry["actual_annual"], counts.max() * 0.92),
        xytext=(4, 0),
        textcoords="offset points",
        color=INK,
        fontsize=8,
    )
    ax.axvline(entry.get("threshold", 0.5), color=RISK, linewidth=1.2, linestyle=(0, (4, 3)))
    _style(ax, f"Simulated annual ESSR, household {household}", "Annual ESSR", "Scenarios")
    path = out / "fig_distribution.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=PAPER)
    paths.append(path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 3.6), facecolor=PAPER)
    months = np.arange(1, len(entry["monthly_q50"]) + 1)
    ax.fill_between(months, entry["monthly_q10"], entry["monthly_q90"], color=SOLAR, alpha=0.22, linewidth=0, label="10-90%")
    ax.plot(months, entry["monthly_q50"], color=SOLAR, linewidth=1.8, label="Median")
    observed = [v for v in entry["actual_monthly"] if v is not None]
    if observed:
        ax.plot(months[: len(observed)], observed, color=INK, linewidth=1.4, marker="o", markersize=3, label="Actual")
    ax.legend(frameon=False, fontsize=8)
    _style(ax, f"Monthly ESSR fan, household {household}", "Month of test year", "Monthly ESSR")
    path = out / "fig_monthly.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=PAPER)
    paths.append(path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.6, 4.4), facecolor=PAPER)
    ax.scatter(actual, predicted, s=26, color=ELEC, alpha=0.8, edgecolor="none")
    limit = max(float(np.nanmax(actual)), float(np.nanmax(predicted))) * 1.06
    ax.plot([0, limit], [0, limit], color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    _style(ax, "Predicted vs actual annual ESSR", "Actual", "Predicted mean")
    path = out / "fig_scatter.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor=PAPER)
    paths.append(path)
    plt.close(fig)

    for path in paths:
        print(f"  figure {path.relative_to(project_path('.'))}")
    return paths
