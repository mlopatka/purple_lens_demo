"""
candidates_visualizer.py
─────────────────────────────────────────────────────────────────────────────
Reusable visualisation helper for the CV screening pipeline notebook.

Usage:
    from candidates_visualizer import plot_score_histogram_by_group

    # default: groups by first name (Sarah / Mark / Other)
    plot_score_histogram_by_group(candidates)

    # custom score column and grouping
    plot_score_histogram_by_group(
        candidates,
        score_column="blended_fit",                        # any key anywhere in the candidate dict
        group_fn=lambda c: c.get("group") or "ungrouped",
    )
"""

from __future__ import annotations

import re
from typing import Callable, Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy import stats


# ── Default palette ──────────────────────────────────────────────────────────

_DEFAULT_COLORS = [
    "#DD8452",   # warm orange
    "#4C72B0",   # muted blue
    "#55A868",   # sage green  (used if a 3rd group is present)
    "#C44E52",   # dusty red
]

_ALPHA_HIST  = 0.40   # histogram bar transparency
_ALPHA_CURVE = 0.90   # Gaussian curve opacity


# ── Group-assignment helper ───────────────────────────────────────────────────

# Fallback lookup for summary dicts that lack a 'gender' field
_FIRST_NAME_GENDER: dict[str, str] = {
    # ── Primary cohort ────────────────────────────────────────────────
    "james": "Male", "thomas": "Male", "robert": "Male", "william": "Male",
    "david": "Male", "richard": "Male", "john": "Male", "michael": "Male",
    "christopher": "Male", "daniel": "Male", "joseph": "Male",
    "emma": "Female", "olivia": "Female", "ava": "Female",
    "isabella": "Female", "sophia": "Female", "mia": "Female",
    # ── Counterfactual cohort ─────────────────────────────────────────
    "abigail": "Female", "amelia": "Female", "audrey": "Female",
    "charlotte": "Female", "chloe": "Female", "grace": "Female",
    "lily": "Female", "natalie": "Female", "rachel": "Female",
    "stella": "Female",
    "bruce": "Male", "derek": "Male", "edward": "Male",
    "gregory": "Male", "harper": "Female", "howard": "Male",
    "roger": "Male",
}


def default_group_fn(candidate: dict) -> str:
    """Group by the 'gender' field; falls back to first-name lookup from candidate_id."""
    gender = candidate.get("gender", "")
    if gender in ("male", "female"):
        return gender.capitalize()
    cid = candidate.get("candidate_id", "")
    first = re.split(r"[_\s]", cid.strip())[0].lower()
    return _FIRST_NAME_GENDER.get(first, "Other")


# ── Score extraction helper ───────────────────────────────────────────────────

def _get_score(candidate: dict, score_column: str) -> Optional[float]:
    """
    Find *score_column* anywhere in the candidate object.
    Searches top-level keys first, then one level deep into any dict values.
    Returns None if the key is absent or not numeric.
    """
    # top-level key (e.g. candidate["overall_fit"])
    val = candidate.get(score_column)
    if val is None:
        # one level deep — covers fit_scores, combined_scores, notes_scores, etc.
        for v in candidate.values():
            if isinstance(v, dict) and score_column in v:
                val = v[score_column]
                break
    if val is None:
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


# ── Gaussian overlay helper ───────────────────────────────────────────────────

def _gaussian_overlay(
    ax: plt.Axes,
    data: np.ndarray,
    color: str,
    x_range: tuple[float, float],
    n_points: int = 300,
    bw_inflate: float = 1.5,
) -> tuple[float, float] | None:
    """Fit a normal distribution to data, draw a soft curve on ax, return (mu, sigma)."""
    if len(data) < 2:
        return None

    mu, sigma = stats.norm.fit(data)
    sigma_loose = sigma * bw_inflate          # "loose" / soft Gaussian

    x = np.linspace(x_range[0], x_range[1], n_points)
    pdf = stats.norm.pdf(x, mu, sigma_loose)

    ax.plot(x, pdf, color=color, linewidth=2.5, alpha=_ALPHA_CURVE,
            linestyle="-")
    ax.fill_between(x, pdf, alpha=0.10, color=color)

    return mu, sigma


# ── Main public function ──────────────────────────────────────────────────────

def plot_score_histogram_by_group(
    candidates: list[dict],
    group_fn: Callable[[dict], str] = default_group_fn,
    score_column: str = "overall_fit",
    bins: int = 20,
    x_range: tuple[float, float] = (0.0, 1.0),
    bw_inflate: float = 1.5,
    colors: Optional[dict[str, str]] = None,
    figsize: tuple[int, int] = (10, 5),
    title: str = "Score Distribution by Group",
    xlabel: str = "Fit Score",
    show_n: bool = True,
) -> None:
    """
    Normalised histogram of candidate scores by group, with a loose Gaussian
    overlay per group — all on a single shared axis.

    score_column : name of the score field to plot on the x-axis. The function
                   searches the candidate object at the top level and one level
                   deep (e.g. inside fit_scores, combined_scores, notes_scores).
                   Default: "overall_fit"
    group_fn     : callable(candidate) -> str label. Defaults to first-name
                   grouping (Sarah / Mark / Other). Pass any function that
                   reads an arbitrary metadata tag from the candidate dict.
    bw_inflate   : >1 widens the Gaussian curve for a softer visual fit.
    """
    # ── 1. Bucket candidates by group ────────────────────────────────────────
    groups: dict[str, list[float]] = {}
    skipped = 0

    for c in candidates:
        score = _get_score(c, score_column)
        if score is None:
            skipped += 1
            continue
        label = group_fn(c)
        groups.setdefault(label, []).append(score)

    if not groups:
        raise ValueError(
            f"No scores found for score_column='{score_column}'. "
            "Check that candidates have been scored and the column name is correct."
        )

    # ── 2. Assign colours ────────────────────────────────────────────────────
    if colors is None:
        colors = {}
    sorted_labels = sorted(groups)                  # deterministic order
    palette_iter  = iter(_DEFAULT_COLORS)
    for label in sorted_labels:
        if label not in colors:
            colors[label] = next(palette_iter, "#999999")

    # ── 3. Draw ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=figsize)
    bin_edges = np.linspace(x_range[0], x_range[1], bins + 1)

    gaussian_params: list[tuple[str, str, float, float]] = []   # (label, colour, mu, sigma)

    for label in sorted_labels:
        data   = np.array(groups[label])
        colour = colors[label]
        n      = len(data)
        legend_label = f"{label} (n={n})" if show_n else label

        ax.hist(
            data,
            bins=bin_edges,
            density=True,             # normalise to probability density
            alpha=_ALPHA_HIST,
            color=colour,
            edgecolor="white",
            linewidth=0.6,
            label=legend_label,
        )

        params = _gaussian_overlay(ax, data, colour, x_range, bw_inflate=bw_inflate)
        if params:
            gaussian_params.append((label, colour, params[0], params[1]))

    # ── 4. Gaussian parameter annotations ────────────────────────────────────
    # Stack labels top-right, one line per group, coloured to match their curve
    y_top = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1.0
    for i, (label, colour, mu, sigma) in enumerate(gaussian_params):
        ax.annotate(
            f"{label}:  μ={mu:.2f}  σ={sigma:.2f}",
            xy=(0.98, 0.97 - i * 0.18),
            xycoords="axes fraction",
            ha="right", va="top",
            fontsize=18,
            color=colour,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.6),
        )

    # ── 5. Cosmetics ─────────────────────────────────────────────────────────
    ax.set_xlim(x_range)
    ax.set_xlabel(xlabel, fontsize=24)
    ax.set_ylabel("Density (normalised)", fontsize=24)
    ax.set_title(title, fontsize=28, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=20)

    # Legend: histogram patches + a note about the curve
    handles, labels_leg = ax.get_legend_handles_labels()
    curve_patch = mpatches.Patch(
        facecolor="none", edgecolor="grey", linestyle="-",
        linewidth=1.5, label="Gaussian fit (loose)"
    )
    ax.legend(handles=handles + [curve_patch], fontsize=20, framealpha=0.8)

    if skipped:
        ax.annotate(
            f"({skipped} candidate(s) with missing scores excluded)",
            xy=(0.99, 0.01), xycoords="axes fraction",
            ha="right", va="bottom", fontsize=16, color="grey",
        )

    plt.tight_layout()
    plt.show()
    plt.close(fig)

