from __future__ import annotations

import os
import re
import math
import textwrap
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score

SEED = int(os.environ.get("SEED", "42"))
COLOR_STRUCT = "#F28E2B"
COLOR_REAL = "#4E79A7"

# --- Paths (project root = parent of /src)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"

from src.models import (
    AXIS_ROWS,
    CLUB_SCORES_BY_MODE,
    IMPS_BY_MODE_SPLIT,
    REMOVED_FEATURES,
    SCORE_COLS,
    AXIS_NAME_MAP,
    effectif_subblock,)

from src.data_loader import (
    _base_feat_name,
    safe_spearman,
    _axis_of_feature_v2,
    _label_bars,)

# -------------------------
# 8) PLOTS
# -------------------------
def _save_and_show(fig, savepath: Optional[Path], show: bool, dpi: int = 200) -> None:
    if savepath is not None:
        os.makedirs(savepath.parent, exist_ok=True)
        fig.savefig(savepath, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _pretty_feat(name: str) -> str:
    name = str(name)
    name = re.sub(r"_lag\d+$", "", name)
    name = name.replace("log_", "log ")
    name = name.replace("pct_", "% ")
    name = name.replace("_", " ")
    return name


def _wrap_label(s: str, width: int = 48) -> str:
    return "\n".join(textwrap.wrap(str(s), width=width, break_long_words=False))


def _apply_title(ax, title: str, subtitle: str | None = None, fontsize: int = 12) -> None:
    if subtitle:
        ax.set_title(f"{title}\n{subtitle}", fontsize=fontsize)
    else:
        ax.set_title(title, fontsize=fontsize)


def _mode_color(mode: str) -> str | None:
    m = str(mode).lower()
    if "struct" in m:
        return COLOR_STRUCT
    if "real" in m:
        return COLOR_REAL
    return None


def plot_top_drivers(
    imp_drivers: pd.Series,
    title: str,
    top_n: int = 15,
    savepath: Path | None = None,
    show: bool = True,
    imp_std: pd.Series | None = None,  # error bars (std)
    pretty_names: bool = True,
    wrap_width: int = 52,
    subtitle: str | None = None,
    color: str | None = None,
    value_fmt: str = "{:.2f}",
) -> None:
    s = imp_drivers.copy().astype(float)

    # Top N by absolute importance
    keep = s.abs().sort_values(ascending=False).head(top_n).index
    s = s.loc[keep]

    # Plot in positive values (absolute ΔR² drop), ascending for barh
    s_plot = s.abs().sort_values(ascending=True)
    feats = s_plot.index.tolist()

    # Pretty labels
    labels = feats
    if pretty_names:
        pretty = [_pretty_feat(n) for n in feats]
        pretty2 = []
        for raw_name, p in zip(feats, pretty):
            ax_name = AXIS_NAME_MAP.get(_axis_of_feature_v2(raw_name), "Other")
            if ax_name == "Squad":
                pretty2.append(f"{effectif_subblock(raw_name)} — {p}")
            else:
                pretty2.append(f"{ax_name} — {p}" if ax_name != "Other" else p)
        labels = pretty2

    # Wrap labels to avoid ultra-long single lines
    labels = [_wrap_label(l, width=wrap_width) for l in labels]

    # Error bars
    xerr = None
    if imp_std is not None:
        xerr = imp_std.reindex(s_plot.index).astype(float).values

    # --- Figure: bigger + left margin for long labels
    fig, ax = plt.subplots(figsize=(12.5, 7.0))
    fig.subplots_adjust(left=0.42)  # important for long y labels

    y = np.arange(len(s_plot))
    ax.barh(y, s_plot.values, xerr=xerr, capsize=3, color=color or COLOR_REAL)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)

    # Better title/xlabel wording
    _apply_title(ax, title, subtitle=subtitle, fontsize=12)
    ax.set_xlabel("Permutation importance (|ΔR²|) - higher = more explanatory")
    ax.grid(True, axis="x", alpha=0.25)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    # X limits = max(value + err) * margin
    xmax = float(np.nanmax(s_plot.values)) if len(s_plot) else 1.0
    if xerr is not None and len(xerr) == len(s_plot):
        xmax = float(np.nanmax(s_plot.values + np.nan_to_num(xerr, nan=0.0)))
    ax.set_xlim(0, xmax * 1.20 if xmax > 0 else 1.0)

    # Add values at bar end
    for yi, v in zip(y, s_plot.values):
        ax.text(
            v + xmax * 0.01,
            yi,
            value_fmt.format(v),
            va="center",
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5),
        )

    # Optional: separators by axis (based on feature axis)
    axes_for_feat = [AXIS_NAME_MAP.get(_axis_of_feature_v2(f), "Other") for f in s_plot.index.tolist()]
    for i in range(1, len(axes_for_feat)):
        if axes_for_feat[i] != axes_for_feat[i - 1]:
            ax.axhline(i - 0.5, linewidth=1, alpha=0.25)

    fig.tight_layout()
    _save_and_show(fig, savepath, show, dpi=260)


def plot_top_drivers_struct_vs_real(
    imp_struct: pd.Series,
    imp_real: pd.Series,
    title: str,
    top_n: int = 12,
    savepath: Path | None = None,
    show: bool = True,
    wrap_width: int = 52,
    subtitle: str | None = None,
    value_fmt: str = "{:.2f}",
) -> None:
    def _wrap(s: str, w: int) -> str:
        return "\n".join(textwrap.wrap(str(s), width=w, break_long_words=False))

    # 1) union of top features
    top_s = imp_struct.abs().sort_values(ascending=False).head(top_n).index
    top_r = imp_real.abs().sort_values(ascending=False).head(top_n).index
    feats = list(dict.fromkeys(list(top_s) + list(top_r)))  # preserve order

    df = pd.DataFrame(
        {
            "STRUCT": imp_struct.reindex(feats).abs().fillna(0.0),
            "REAL": imp_real.reindex(feats).abs().fillna(0.0),
        }
    )

    # 2) sort by mean importance
    df["mean"] = df.mean(axis=1)
    df = df.sort_values("mean", ascending=True).drop(columns=["mean"])

    # 3) nicer labels
    labels = []
    for f in df.index.tolist():
        ax_name = AXIS_NAME_MAP.get(_axis_of_feature_v2(f), "Other")
        p = _pretty_feat(f)
        if ax_name == "Squad":
            lab = f"{effectif_subblock(f)} — {p}"
        else:
            lab = f"{ax_name} — {p}" if ax_name != "Other" else p
        labels.append(_wrap(lab, wrap_width))

    y = np.arange(len(df))
    h = 0.38
    fig, ax = plt.subplots(figsize=(13.0, 7.2))
    fig.subplots_adjust(left=0.44)

    ax.barh(y - h / 2, df["STRUCT"].values, height=h, label="STRUCT", color=COLOR_STRUCT)
    ax.barh(y + h / 2, df["REAL"].values, height=h, label="REAL", color=COLOR_REAL)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10)
    _apply_title(ax, title, subtitle=subtitle, fontsize=12)
    ax.set_xlabel("Permutation importance (|ΔR²|) - higher = more explanatory")
    ax.grid(True, axis="x", alpha=0.25)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.legend()
    xmax = float(max(df["STRUCT"].max(), df["REAL"].max(), 1e-6))
    xpad = xmax * 0.01
    for yi, v in zip(y, df["STRUCT"].values):
        ax.text(
            v + xpad,
            yi - h / 2,
            value_fmt.format(v),
            va="center",
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
        )
    for yi, v in zip(y, df["REAL"].values):
        ax.text(
            v + xpad,
            yi + h / 2,
            value_fmt.format(v),
            va="center",
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
        )
    fig.tight_layout()
    _save_and_show(fig, savepath, show, dpi=240)


def plot_radar_struct_vs_real(
    values_struct: List[float],
    values_real: List[float],
    club_name: str,
    season: int,
    out_dir: Path,
    show: bool = True,
    labels: List[str] = ["Squad", "Finances", "Engagement"],
    val_range: tuple[float, float] = (-3.0, 4.0),
) -> None:
    """
    Radar chart comparing STRUCT vs REAL on 3 axes (Squad, Finances, Engagement).
    Scores are typically Z-score sums, so we shift them to be positive for the radar.
    val_range: (min_score, max_score) to define the grid and normalization.
    """
    # Create angles
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

    # Close the loop
    values_struct = values_struct + values_struct[:1]
    values_real = values_real + values_real[:1]
    angles += angles[:1]

    # Setup figure
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))

    # Helper to shift values so they map to positive radii
    min_val, max_val = val_range

    def _scale(vals: List[float]) -> List[float]:
        return [max(0.0, v - min_val) for v in vals]

    r_struct = _scale(values_struct)
    r_real = _scale(values_real)

    # Plot STRUCT
    ax.plot(angles, r_struct, color="blue", linewidth=2, linestyle="--", label="STRUCT")
    ax.fill(angles, r_struct, color="blue", alpha=0.15)

    # Plot REAL
    ax.plot(angles, r_real, color="red", linewidth=2, linestyle="-", label="REAL")
    ax.fill(angles, r_real, color="red", alpha=0.15)

    # Fix axis labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=11)

    # Custom y-ticks (grids)
    grid_scores = np.arange(int(np.ceil(min_val)), int(np.floor(max_val)) + 1, 1.0)
    grid_radii = [g - min_val for g in grid_scores if g > min_val]
    grid_labels = [f"{g:.0f}" for g in grid_scores if g > min_val]

    ax.set_yticks(grid_radii)
    ax.set_yticklabels(grid_labels, color="grey", size=8)
    ax.set_ylim(0, max_val - min_val)

    ax.set_title(f"{club_name} — Season {season}\nSTRUCT vs REAL", size=13, y=1.08)
    ax.legend(loc="upper right", bbox_to_anchor=(1.1, 1.1))

    # Save
    if out_dir:
        safe_club = re.sub(r"[^A-Za-z0-9]+", "_", club_name)
        savepath = out_dir / f"FIG_radar_{safe_club}_season_{season}.png"
        _save_and_show(fig, savepath, show)
    else:
        if show:
            plt.show()
        plt.close(fig)


def plot_axis_importance(
    axis_scores: Dict[str, float],
    title: str,
    savepath: Path | None = None,
    show: bool = True,
) -> None:
    s = pd.Series(axis_scores).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(s.index, s.values)
    ax.set_title(title)
    ax.set_xlabel("Sum of |importance| (higher = more explanatory)")
    ax.grid(True, axis="x", alpha=0.2)
    fig.tight_layout()
    _save_and_show(fig, savepath, show, dpi=200)


def plot_axis_correlation_struct_vs_real(
    df_struct: pd.DataFrame,
    df_real: pd.DataFrame,
    title: str,
    savepath: Path | None = None,
    show: bool = True,
    method: str = "spearman",
    subtitle: str | None = None,
) -> None:
    needed = {"rank_percentile"}
    if df_struct is None or df_struct.empty or not needed.issubset(df_struct.columns):
        print("[WARN] df_struct missing rank_percentile -> skipping axis correlation plot.")
        return
    if df_real is None or df_real.empty or not needed.issubset(df_real.columns):
        print("[WARN] df_real missing rank_percentile -> skipping axis correlation plot.")
        return

    score_cols = [c for c in SCORE_COLS if c in df_struct.columns and c in df_real.columns]
    if len(score_cols) != 3:
        print(f"[WARN] Missing score columns for correlation plot: expected {SCORE_COLS}, got {score_cols}")
        return

    def _corr(df):
        out = {}
        for c in score_cols:
            out[c] = float(pd.to_numeric(df[c], errors="coerce").corr(
                pd.to_numeric(df["rank_percentile"], errors="coerce"),
                method=method,
            ))
        return out

    corr_struct = _corr(df_struct)
    corr_real = _corr(df_real)

    score_to_axis = {
        "Score Squad": "Squad",
        "Score Finances": "Finances",
        "Score Engagement": "Engagement",
    }
    axes = [score_to_axis.get(c, c) for c in score_cols]

    df = pd.DataFrame(
        {
            "STRUCT": [corr_struct[c] for c in score_cols],
            "REAL": [corr_real[c] for c in score_cols],
        },
        index=axes,
    )

    y = np.arange(len(df))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    ax.barh(y - h / 2, df["STRUCT"].values, height=h, label="STRUCT", color=COLOR_STRUCT)
    ax.barh(y + h / 2, df["REAL"].values, height=h, label="REAL", color=COLOR_REAL)
    ax.set_yticks(y)
    ax.set_yticklabels(df.index.tolist(), fontsize=10)
    _apply_title(ax, title, subtitle=subtitle, fontsize=12)
    ax.set_xlabel(f"{method.title()} correlation with success (rank_percentile) - right = positive, left = negative")
    ax.axvline(0, linewidth=1.0, alpha=0.8)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9, frameon=True)

    max_abs = float(np.nanmax(np.abs(df.values))) if np.isfinite(df.values).any() else 0.1
    lim = max(0.2, max_abs * 1.2)
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    for yi, v in zip(y, df["STRUCT"].values):
        ax.text(v + (0.01 if v >= 0 else -0.01), yi - h / 2, f"{v:.2f}", va="center", fontsize=9)
    for yi, v in zip(y, df["REAL"].values):
        ax.text(v + (0.01 if v >= 0 else -0.01), yi + h / 2, f"{v:.2f}", va="center", fontsize=9)

    fig.tight_layout()
    _save_and_show(fig, savepath, show, dpi=240)


def plot_covid_proof_by_club(
    df4: pd.DataFrame,
    title: str,
    clubs: list[str] | None = None,
    savepath: Path | None = None,
    show: bool = True,
    as_index: bool = True,
    ncols: int = 3,
) -> None:
    needed = {"season", "team", "report_policy_share", "report_avg_attendance_raw", "avg_attendance_used"}
    if df4 is None or df4.empty or not needed.issubset(set(df4.columns)):
        print("[WARN] df4 is missing required columns -> skipping plot_covid_proof_by_club.")
        return

    if clubs is None:
        clubs = sorted(df4["team"].dropna().unique().tolist())

    d = (
        df4[df4["team"].isin(clubs)]
        .groupby(["season", "team"], as_index=False)[
            ["report_policy_share", "report_avg_attendance_raw", "avg_attendance_used"]
        ]
        .mean()
        .sort_values(["team", "season"])
    )

    # --- Make curves readable: index per club (baseline=100 on seasons with no policy if possible)
    if as_index:
        d = d.sort_values(["team", "season"]).copy()

        def _baseline(g):
            # baseline: seasons with policy_share == 0, else first season
            base = g[g["report_policy_share"] == 0]
            if base.empty:
                base = g.head(1)
            b_raw = float(base["report_avg_attendance_raw"].mean())
            b_used = float(base["avg_attendance_used"].mean())
            b_raw = b_raw if np.isfinite(b_raw) and b_raw != 0 else 1.0
            b_used = b_used if np.isfinite(b_used) and b_used != 0 else 1.0
            return pd.Series({"b_raw": b_raw, "b_used": b_used})

        try:
            baseline = d.groupby("team", group_keys=False).apply(_baseline, include_groups=False)
        except TypeError:
            baseline = d.groupby("team", group_keys=False).apply(_baseline)
        baseline = baseline.reset_index()
        d = d.merge(baseline, on="team", how="left")
        d["raw_idx"] = (d["report_avg_attendance_raw"] / d["b_raw"]) * 100.0
        d["used_idx"] = (d["avg_attendance_used"] / d["b_used"]) * 100.0

    n = len(clubs)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 2.9 * nrows), sharex=True, sharey=True)
    axes = np.array(axes).reshape(-1)  # flatten

    for i, team in enumerate(clubs):
        ax = axes[i]
        sub = d[d["team"] == team].sort_values("season")
        if as_index:
            ax.plot(sub["season"], sub["raw_idx"], marker="o", label="raw attendance (index)")
            ax.plot(sub["season"], sub["used_idx"], marker="o", label="used attendance (index)")
        else:
            ax.plot(sub["season"], sub["report_avg_attendance_raw"], marker="o", label="raw attendance (mean)")
            ax.plot(sub["season"], sub["avg_attendance_used"], marker="o", label="used attendance (model input)")

        restricted = sub[sub["report_policy_share"] > 0]
        if not restricted.empty:
            y_mark = restricted["used_idx"] if as_index else restricted["avg_attendance_used"]
            ax.scatter(restricted["season"], y_mark, s=60, marker="s", label="policy_share > 0")

        ax.set_title(team, fontsize=11)
        ax.grid(True, alpha=0.25)
        years = sub["season"].astype(int).tolist()
        ax.set_xticks(years)
        ax.set_xticklabels([f"{y}-{y+1}" for y in years], rotation=0)

    for j in range(n, len(axes)):
        axes[j].axis("off")

    # single legend from first axis
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01), frameon=True, fontsize=10)
    fig.suptitle(title, y=1.04, fontsize=14)
    plt.tight_layout(rect=[0.03, 0.02, 1, 0.95])

    # nicer y label once
    if as_index:
        fig.text(0.01, 0.5, "Attendance index (baseline=100)", va="center", rotation="vertical", fontsize=11)
    else:
        fig.text(0.01, 0.5, "Average attendance", va="center", rotation="vertical", fontsize=11)

    _save_and_show(fig, savepath, show, dpi=200)


# =========================================================
# REPORT-READY PLOTS
# =========================================================
def plot_axis_compare_struct_real(axis_rows, title, savepath=None, show=False, ymax_fixed=None, subtitle: str | None = None):
    if not axis_rows:
        print(f"[WARN] No rows provided for plot: {title}")
        return

    df0 = pd.DataFrame(axis_rows).copy()

    # ----------------------------
    # 1) Long format: mode / axis / value
    # ----------------------------
    if {"mode", "axis", "value"}.issubset(df0.columns):
        df = df0[["mode", "axis", "value"]].copy()
    else:
        # case A: explicit Squad_pct / Finances_pct / Engagement_pct columns
        pct_cols_a = ["Squad_pct", "Finances_pct", "Engagement_pct"]
        if all(c in df0.columns for c in pct_cols_a):
            df = df0.melt(
                id_vars=["mode", "label", "train_years", "test_years"],
                value_vars=pct_cols_a,
                var_name="axis",
                value_name="value",
            )
            # nicer names
            df["axis"] = df["axis"].map(
                {
                    "Squad_pct": "Axis 2 (Squad)",
                    "Finances_pct": "Axis 3 (Finances)",
                    "Engagement_pct": "Axis 4 (Engagement)",
                }
            ).fillna(df["axis"])
        else:
            # case B: columns like "Axis 2 (Squad)_pct"
            pct_cols_b = [c for c in df0.columns if str(c).endswith("_pct") and "Axis " in str(c)]
            if pct_cols_b:
                df = df0.melt(
                    id_vars=["mode", "label", "train_years", "test_years"],
                    value_vars=pct_cols_b,
                    var_name="axis",
                    value_name="value",
                )
                df["axis"] = df["axis"].astype(str).str.replace("_pct", "", regex=False)
            else:
                raise ValueError(
                    "plot_axis_compare_struct_real: unrecognized AXIS_ROWS format.\n"
                    f"Columns found: {list(df0.columns)}\n"
                    "Expected either: (mode, axis, value) or Squad_pct/Finances_pct/Engagement_pct "
                    "or: 'Axis X (...)_pct'."
                )

    # type safety
    df["mode"] = df["mode"].astype(str)
    df["axis"] = df["axis"].astype(str)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["mode", "axis", "value"]).copy()

    # keep axis order when possible
    preferred_order = ["Axis 2 (Squad)", "Axis 3 (Finances)", "Axis 4 (Engagement)"]
    axes = [a for a in preferred_order if a in df["axis"].unique()] + [a for a in df["axis"].unique() if a not in preferred_order]

    # ----------------------------
    # 2) Aggregate mean/std
    # ----------------------------
    modes = [m for m in sorted(df["mode"].unique()) if m.strip() != ""]
    if not modes:
        print(f"[WARN] No modes found in axis_rows for plot: {title}")
        return

    gmean = df.pivot_table(index="mode", columns="axis", values="value", aggfunc="mean").reindex(modes)
    gstd = df.pivot_table(index="mode", columns="axis", values="value", aggfunc="std").reindex(modes).fillna(0.0)

    # enforce column order
    gmean = gmean.reindex(columns=axes)
    gstd = gstd.reindex(columns=axes)

    # ----------------------------
    # 3) Plot (supports 1, 2 or more modes)
    # ----------------------------
    x = np.arange(len(axes))
    n_modes = len(modes)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    _apply_title(ax, title, subtitle=subtitle, fontsize=12)

    if n_modes == 1:
        m0 = modes[0]
        ax.bar(
            x,
            gmean.loc[m0].values,
            0.6,
            label=m0,
            yerr=gstd.loc[m0].values,
            capsize=3,
            color=_mode_color(m0),
        )
    else:
        total_width = 0.78
        width = total_width / n_modes
        offsets = (np.arange(n_modes) - (n_modes - 1) / 2) * width
        for i, m in enumerate(modes):
            ax.bar(
                x + offsets[i],
                gmean.loc[m].values,
                width,
                label=m,
                yerr=gstd.loc[m].values,
                capsize=3,
                color=_mode_color(m),
            )

    # X ticks
    ax.set_xticks(x)
    ax.set_xticklabels(axes, rotation=0, fontsize=10)
    ax.set_ylabel("Importance share (%) - higher = more explanatory")

    # One legend, clean
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    # Grid
    ax.grid(axis="y", alpha=0.3)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

    # y-limit logic (stable & comparable)
    arr = (gmean + gstd).to_numpy()
    arr = arr[np.isfinite(arr)]
    ymax = float(np.nanmax(arr)) if arr.size else 1.0
    ymax_auto = max(5.0, ymax * 1.18)
    ax.set_ylim(0, ymax_fixed if ymax_fixed is not None else ymax_auto)

    # Add values on bars
    _label_bars(ax, fmt="{:.0f}%")

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=220, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_axes_heatmap_for_season(
    season: int,
    split_label: str,
    out_dir: Path,
    mode_name: str,
    show: bool = True,
) -> None:
    key = (mode_name, season, split_label)
    if key not in CLUB_SCORES_BY_MODE:
        print("[WARN] Heatmap cannot be produced: missing CLUB_SCORES_BY_MODE scores.")
        return

    df = CLUB_SCORES_BY_MODE[key].copy()
    if "rank_percentile" in df.columns:
        df = df.sort_values("rank_percentile", ascending=False)
    elif "Total Score" in df.columns:
        df = df.sort_values("Total Score", ascending=False)

    # Updated score column names
    needed = set(SCORE_COLS)
    if not needed.issubset(df.columns):
        print(f"[WARN] Heatmap missing score columns: {sorted(needed - set(df.columns))}")
        return

    mat = df[SCORE_COLS].to_numpy()
    fig = plt.figure(figsize=(7, 6))
    plt.imshow(mat, aspect="auto")
    plt.yticks(range(len(df)), df["team"].tolist())
    plt.xticks([0, 1, 2], ["Squad", "Finances", "Engagement"])
    plt.title(f"{mode_name} — Axis scores — season {season} ({split_label})")
    plt.colorbar(label="Score (z-weighted)")
    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    savepath = out_dir / f"FIG_axes_heatmap_{mode_name.replace(' ', '_')}_season_{season}.png"
    _save_and_show(fig, savepath, show, dpi=200)


def plot_real_vs_estimated_clean(
    df_res: pd.DataFrame,
    title: str,
    label_top_k: int = 6,
    savepath: Path | None = None,
    show: bool = True,
    zoom_quantile: float = 0.90,  # dense-area zoom
    zoom_pad: float = 0.06,  # padding around the zoomed area
    color_by_league: bool = False,  # option
) -> None:
    tmp = df_res.copy().dropna(subset=["rank_percentile", "estimated"])
    tmp["rank_percentile"] = pd.to_numeric(tmp["rank_percentile"], errors="coerce")
    tmp["estimated"] = pd.to_numeric(tmp["estimated"], errors="coerce")
    tmp = tmp.dropna(subset=["rank_percentile", "estimated"]).copy()

    tmp["abs_error"] = (tmp["estimated"] - tmp["rank_percentile"]).abs()
    worst = tmp.sort_values("abs_error", ascending=False).head(label_top_k)

    r2 = float(r2_score(tmp["rank_percentile"], tmp["estimated"]))
    sp = safe_spearman(tmp["rank_percentile"], tmp["estimated"])

    x = tmp["rank_percentile"].values
    y = tmp["estimated"].values

    # ---------
    # Auto-zoom: focus on dense high values (top-right)
    # ---------
    qx = float(np.quantile(x, zoom_quantile))
    qy = float(np.quantile(y, zoom_quantile))

    xmin = max(0.0, min(qx - zoom_pad, float(np.min(x)) - zoom_pad))
    ymin = max(0.0, min(qy - zoom_pad, float(np.min(y)) - zoom_pad))
    xmax = min(1.0, max(float(np.max(x)) + zoom_pad, qx + zoom_pad))
    ymax = min(1.0, max(float(np.max(y)) + zoom_pad, qy + zoom_pad))

    fig, ax = plt.subplots(figsize=(6.8, 6.2))

    # points
    if color_by_league and "league" in tmp.columns:
        leagues = sorted(tmp["league"].dropna().unique().tolist())
        for L in leagues:
            sub = tmp[tmp["league"] == L]
            ax.scatter(sub["rank_percentile"], sub["estimated"], label=str(L), alpha=0.85)
        ax.legend(title="League", fontsize=8, loc="lower right")
    else:
        ax.scatter(x, y, alpha=0.9)

    # diagonal
    ax.plot([0, 1], [0, 1], linewidth=1.2)

    # aspect equal -> honest diagonal
    ax.set_aspect("equal", adjustable="box")

    # limits
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)

    # ----
    # Label strategy: annotate worst errors + top observed + top predicted
    # ----
    top_actual = tmp.sort_values("rank_percentile", ascending=False).head(label_top_k)
    top_pred = tmp.sort_values("estimated", ascending=False).head(label_top_k)
    to_label = pd.concat([worst, top_actual, top_pred]).drop_duplicates(subset=["team"])

    offsets = [(8, 8), (8, -10), (-10, 8), (-12, -10), (12, 0), (0, 12)]
    k = 0
    for _, r in to_label.iterrows():
        dx, dy = offsets[k % len(offsets)]
        k += 1
        ax.annotate(
            str(r["team"]),
            (r["rank_percentile"], r["estimated"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
        )

    ax.set_title(f"{title}\nR²={r2:.3f} | Spearman={sp:.3f}")
    ax.set_xlabel("Observed (rank_percentile)")
    ax.set_ylabel("Estimated (model)")
    ax.grid(True, alpha=0.22)

    fig.tight_layout()
    _save_and_show(fig, savepath, show, dpi=240)

def plot_actual_vs_estimated_struct_vs_real(
    df_struct: pd.DataFrame,
    df_real: pd.DataFrame,
    season: int,
    title: str,
    label_top_k: int = 6,
    savepath: Path | None = None,
    show: bool = True,
    zoom_quantile: float = 0.90,
    zoom_pad: float = 0.06,
    subtitle: str | None = None,
):
    need = {"team", "rank_percentile", "estimated"}
    if df_struct is None or df_struct.empty or not need.issubset(df_struct.columns):
        print("[WARN] df_struct missing columns -> cannot plot.")
        return
    if df_real is None or df_real.empty or not need.issubset(df_real.columns):
        print("[WARN] df_real missing columns -> cannot plot.")
        return

    s = df_struct.dropna(subset=["team", "rank_percentile", "estimated"]).copy()
    r = df_real.dropna(subset=["team", "rank_percentile", "estimated"]).copy()

    # align teams (safety)
    common = sorted(set(s["team"]) & set(r["team"]))
    s = s[s["team"].isin(common)].copy()
    r = r[r["team"].isin(common)].copy()

    if s.empty or r.empty:
        print("[WARN] No common teams between STRUCT and REAL -> cannot plot.")
        return

    # order clubs by observed success (rank_percentile desc)
    order = (
        s.sort_values("rank_percentile", ascending=False)[["team", "rank_percentile"]]
        .reset_index(drop=True)
    )
    clubs = order["team"].tolist()

    def _prep(df):
        out = df[["team", "rank_percentile", "estimated"]].copy()
        out = out.set_index("team").reindex(clubs)
        return out

    s_plot = _prep(s)
    r_plot = _prep(r)

    # shared x-limits
    x_all = np.concatenate(
        [
            s_plot["rank_percentile"].astype(float).values,
            s_plot["estimated"].astype(float).values,
            r_plot["rank_percentile"].astype(float).values,
            r_plot["estimated"].astype(float).values,
        ]
    )
    xmin = max(0.0, float(np.nanmin(x_all)) - 0.05)
    xmax = max(1.0, float(np.nanmax(x_all)) + 0.05)

    def _lollipop(ax, df, mode_title, est_color):
        x_actual = df["rank_percentile"].astype(float).values
        x_est = df["estimated"].astype(float).values
        y = np.arange(len(df))

        ax.hlines(y, xmin=x_actual, xmax=x_est, color="#B0B0B0", linewidth=1.5, alpha=0.8)
        ax.scatter(x_actual, y, color="black", s=28, label="Observed", zorder=3)
        ax.scatter(x_est, y, color=est_color, s=34, label="Estimated", zorder=3)

        r2 = float(r2_score(x_actual, x_est))
        sp = safe_spearman(x_actual, x_est)

        ax.set_title(f"{mode_title}\nR²={r2:.3f} | Spearman={sp:.3f}", fontsize=11)
        ax.set_xlim(xmin, xmax)
        ax.set_yticks(y)
        ax.set_yticklabels(clubs, fontsize=10)
        ax.grid(True, axis="x", alpha=0.25)
        ax.invert_yaxis()
        ax.set_xlabel("Rank percentile (Observed vs Estimated) - closer = better")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.4), sharey=True)
    _lollipop(axes[0], s_plot, "STRUCT (no-Covid baseline)", est_color=COLOR_STRUCT)
    _lollipop(axes[1], r_plot, "REAL (observed attendance)", est_color=COLOR_REAL)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="black", markersize=6, label="Observed"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_STRUCT, markersize=6, label="Estimated (STRUCT)"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=COLOR_REAL, markersize=6, label="Estimated (REAL)"),
    ]
    if subtitle:
        fig.suptitle(f"{title}\n{subtitle}", fontsize=13, y=1.08)
    else:
        fig.suptitle(f"{title} — season {season}", fontsize=13, y=1.08)
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        ncol=3,
        frameon=True,
        fontsize=9,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=[0.03, 0.03, 1, 0.92])
    _save_and_show(fig, savepath, show, dpi=240)

def plot_covid_proof(
    df4: pd.DataFrame,
    title: str,
    savepath: Path | None = None,
    show: bool = True,
    as_index: bool = True,
) -> None:
    needed = {"season", "team", "report_policy_share", "report_avg_attendance_raw", "avg_attendance_used"}
    if df4 is None or df4.empty or not needed.issubset(set(df4.columns)):
        print("[WARN] df4 is missing required report_* columns -> skipping COVID proof plot.")
        return

    proof = (
        df4.groupby("season")
        .agg(
            policy_share=("report_policy_share", "mean"),
            avg_att_raw=("report_avg_attendance_raw", "mean"),
            avg_att_used=("avg_attendance_used", "mean"),
        )
        .reset_index()
        .sort_values("season")
    )

    # --- Indexing to make COVID effect readable (baseline=100)
    if as_index:
        base = proof[proof["policy_share"] == 0]
        if base.empty:
            base = proof.head(1)
        base_raw = float(base["avg_att_raw"].mean()) if np.isfinite(base["avg_att_raw"]).any() else 1.0
        base_used = float(base["avg_att_used"].mean()) if np.isfinite(base["avg_att_used"]).any() else 1.0
        base_raw = base_raw if base_raw != 0 else 1.0
        base_used = base_used if base_used != 0 else 1.0

        proof["avg_att_raw_idx"] = (proof["avg_att_raw"] / base_raw) * 100.0
        proof["avg_att_used_idx"] = (proof["avg_att_used"] / base_used) * 100.0

    fig, ax1 = plt.subplots(figsize=(9, 4))

    any_shaded = False
    for y in proof.loc[proof["policy_share"] > 0, "season"].astype(int).tolist():
        ax1.axvspan(y - 0.5, y + 0.5, alpha=0.12)
        any_shaded = True

    if any_shaded:
        ax1.text(
            float(proof["season"].min()),
            0.95,
            "Shaded areas = restrictions (policy_share > 0)",
            transform=ax1.get_xaxis_transform(),
            fontsize=9,
        )

    if as_index:
        ax1.plot(proof["season"], proof["avg_att_raw_idx"], marker="o", label="Raw attendance (index=100)")
        ax1.plot(proof["season"], proof["avg_att_used_idx"], marker="o", label="Used attendance (index=100)")
        ax1.set_ylabel("Attendance index (baseline = 100)")
    else:
        ax1.plot(proof["season"], proof["avg_att_raw"], marker="o", label="Raw attendance (mean)")
        ax1.plot(proof["season"], proof["avg_att_used"], marker="o", label="Used attendance (mean)")
        ax1.set_ylabel("Average attendance")

    years = proof["season"].astype(int).tolist()
    ax1.set_xticks(years)
    ax1.set_xticklabels([f"{y}-{y+1}" for y in years])
    ax1.set_xlabel("Season")
    ax1.legend(loc="upper left")

    ax2 = ax1.twinx()
    ax2.plot(proof["season"], proof["policy_share"], marker="s")
    ax2.set_ylabel("Share of matches behind closed doors (proxy)")

    ax1.set_title(title)
    fig.tight_layout()
    _save_and_show(fig, savepath, show, dpi=200)


def plot_driver_stability(
    imp_by_testseason: Dict[int, pd.Series],
    title: str = "Driver stability across rolling tests",
    top_n: int = 15,
    savepath: Path | None = None,
    show: bool = True,
    log_scale: bool = True,
    annotate_top: int = 10,
) -> None:
    seasons = sorted(imp_by_testseason.keys())
    if len(seasons) < 2:
        print("[WARN] Not enough test seasons for a stability plot (need >= 2).")
        return

    s0, s1 = seasons[0], seasons[-1]
    a = imp_by_testseason[s0].copy().astype(float)
    b = imp_by_testseason[s1].copy().astype(float)

    feats = sorted(set(a.index) | set(b.index))
    aa = a.reindex(feats).fillna(0.0)
    bb = b.reindex(feats).fillna(0.0)

    mean_imp = (aa.abs() + bb.abs()) / 2
    keep = mean_imp.sort_values(ascending=False).head(top_n).index
    aa = aa.loc[keep]
    bb = bb.loc[keep]

    # Stability metric: rank correlation of importances
    stab = safe_spearman(aa.abs().values, bb.abs().values)

    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    ax.scatter(aa.values, bb.values, alpha=0.85)

    # Diagonal reference y=x
    mx = float(max(np.max(np.abs(aa.values)), np.max(np.abs(bb.values)), 1e-6))
    ax.plot([0, mx], [0, mx], linewidth=1.2, alpha=0.8)
    ax.axhline(0, linewidth=1)
    ax.axvline(0, linewidth=1)

    ax.set_title(
        f"{title}\nCompare importances: test {s0} vs test {s1} | Spearman={stab:.3f}",
        fontsize=12,
    )
    ax.set_xlabel(f"Permutation importance (ΔR²) — test {s0}")
    ax.set_ylabel(f"Permutation importance (ΔR²) — test {s1}")
    ax.grid(True, alpha=0.2)

    # Log scale to separate the near-zero cloud (optional)
    if log_scale:
        eps = 1e-4
        ax.set_xscale("symlog", linthresh=eps)
        ax.set_yscale("symlog", linthresh=eps)

    # Annotate top points by mean importance (avoid clutter)
    top_feats = mean_imp.sort_values(ascending=False).head(annotate_top).index.tolist()
    offsets = [(8, 8), (8, -10), (-10, 8), (-12, -10), (12, 0), (0, 12)]
    k = 0
    for feat in top_feats:
        dx, dy = offsets[k % len(offsets)]
        k += 1
        ax.annotate(
            _pretty_feat(feat),
            (aa[feat], bb[feat]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.0),
        )

    fig.tight_layout()
    _save_and_show(fig, savepath, show, dpi=220)


def plot_covid_heatmap_ratio_vs_baseline(
    df4_full: pd.DataFrame,
    title: str,
    savepath: Path | None = None,
    show: bool = True,
    clubs: list[str] | None = None,
):
    need = {"team", "season", "avg_attendance", "avg_attendance_baseline", "report_policy_share"}
    if df4_full is None or df4_full.empty or not need.issubset(df4_full.columns):
        print("[WARN] df4_full missing required columns for heatmap.")
        return

    d = df4_full.copy()
    if clubs is not None:
        d = d[d["team"].isin(clubs)].copy()

    d["ratio_vs_baseline"] = (
        d["avg_attendance"] / d["avg_attendance_baseline"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan)

    # clamp for readability
    d["ratio_vs_baseline"] = d["ratio_vs_baseline"].clip(lower=0.0, upper=1.2)

    piv = d.pivot_table(index="team", columns="season", values="ratio_vs_baseline", aggfunc="mean")
    piv = piv.reindex(sorted(piv.columns), axis=1)
    piv = piv.reindex(sorted(piv.index), axis=0)

    # policy markers (mean policy share per team-season)
    pol = (
        d.pivot_table(index="team", columns="season", values="report_policy_share", aggfunc="mean")
        .reindex(piv.index)
        .reindex(piv.columns, axis=1)
    )

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    im = ax.imshow(piv.values, aspect="auto")
    ax.set_yticks(range(len(piv.index)))
    ax.set_yticklabels(piv.index.tolist(), fontsize=9)
    ax.set_xticks(range(len(piv.columns)))
    ax.set_xticklabels([f"{int(s)}-{int(s)+1}" for s in piv.columns], rotation=0, fontsize=9)
    ax.set_title(title, fontsize=12)

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Attendance / baseline attendance (clipped to 1.2)")

    # overlay markers where policy_share > 0 (restrictions)
    for i, team in enumerate(piv.index):
        for j, season in enumerate(piv.columns):
            v = pol.loc[team, season]
            if pd.notna(v) and float(v) > 0:
                ax.scatter(j, i, marker="s", s=18, edgecolors="k", facecolors="none", linewidths=0.8)

    ax.grid(False)
    fig.tight_layout()
    _save_and_show(fig, savepath, show, dpi=240)


def driver_stability_table(imp_by_testseason: Dict[int, pd.Series]) -> pd.DataFrame:
    seasons = sorted(imp_by_testseason.keys())
    rows = []
    for i in range(len(seasons) - 1):
        a = imp_by_testseason[seasons[i]].abs()
        b = imp_by_testseason[seasons[i + 1]].abs()
        feats = sorted(set(a.index) | set(b.index))
        aa = a.reindex(feats).fillna(0.0).values
        bb = b.reindex(feats).fillna(0.0).values
        rows.append({"pair": f"{seasons[i]}→{seasons[i + 1]}", "spearman": safe_spearman(aa, bb)})
    return pd.DataFrame(rows)
