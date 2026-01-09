# -------------------------
# 7) MODELING (EXPLANATORY)
# -------------------------
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = int(os.environ.get("SEED", "42"))
N_JOBS = int(os.environ.get("N_JOBS", "-1"))

from src.data_loader import (
    AXIS_FEATURES,
    FEATURE_SIGN,
    _base_feat_name,
    _safe_zscore,
    _axis_of_feature_v2,
    make_ohe,
    safe_spearman,
    TOP_K_CLUBS_REPORT,
    TOP_VARS_PER_AXIS,
    make_walk_forward_cv_splits,
    compute_sign_map_from_train,
    PLOT_CFG,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # parent de /src
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"

# Features kept for diagnostics / narrative only (not used in the main model by default)
CONTEXT_ONLY_VARS = {
    "covid_season",
    "attendance_shock",
    "fill_rate_shock",
    "capacity_ratio_vs_baseline",
    "report_policy_share",
    "report_closed_raw_share",
    "attendance_raw",
    "report_avg_attendance_raw",
}

# Explicitly removed features (even if they no longer exist upstream, we guard here too)
REMOVED_FEATURES = {
    # Squad
    "total_minutes",
    "Top11_Minutes",
    "Top11_Players",
    "manager_entropy",
    # Engagement
    "stadium_seats",
    "attendance_std_used",
    "fill_rate_std_used",
    "attendance_std",
    "fill_rate_std",
    # Finances
    "spend_per_in_transfer",
    "income_per_out_transfer",
    "net_spend_per_total_transfer",
    "max_fee_in",
    "max_fee_out",
}

# Standard score column names (used in reporting tables)
SCORE_COLS = ["Score Squad", "Score Finances", "Score Engagement"]

# Mapping from axis IDs returned by _axis_of_feature_v2 (legacy French) to English labels
AXIS_NAME_MAP = {
    "Effectif": "Squad",
    "Squad": "Squad",
    "Finances": "Finances",
    "Engagement": "Engagement",
    "Other": "Other",
}

AXIS_DISPLAY = {
    "Squad": "Axis 2 (Squad)",
    "Finances": "Axis 3 (Finances)",
    "Engagement": "Axis 4 (Engagement)",
}

AXIS_ROWS: List[dict] = []
CLUB_SCORES_BY_MODE: Dict[tuple, pd.DataFrame] = {}
IMPS_BY_MODE_SPLIT: Dict[tuple, pd.Series] = {}

# =========================================================
# MAIN MODEL FEATURE WHITELIST (structural axes only)
# =========================================================
MAIN_FEATURES_BASE = sorted(set().union(*AXIS_FEATURES.values()))

def _lagged_name(c: str, lag: int) -> str:
    return f"{c}_lag{lag}"

def get_allowed_features(df: pd.DataFrame, lag_cfg: Optional[dict] = None) -> List[str]:
    """
    Returns the exact allowed feature names present in df.
    - Default (main model): contemporaneous axis features only (AXIS_FEATURES union)
    - Annex lag_only: lagged axis features only
    - Annex lag_plus: contemporaneous + lagged axis features
    """
    lag_cfg = lag_cfg or {"enabled": False}
    enabled = bool(lag_cfg.get("enabled", False))
    mode = str(lag_cfg.get("mode", "lag_only"))
    lag = int(lag_cfg.get("lag", 1))

    base = [c for c in MAIN_FEATURES_BASE if c in df.columns]
    if not enabled:
        return base

    lagged = [
        _lagged_name(c, lag)
        for c in MAIN_FEATURES_BASE
        if _lagged_name(c, lag) in df.columns
    ]

    if mode == "lag_only":
        return lagged
    if mode == "lag_plus":
        return sorted(set(base + lagged))

    # fallback
    return base

def build_feature_lists(
    df: pd.DataFrame,
    include_league: bool = True,
    include_context: bool = False,
    lag_cfg: Optional[dict] = None,
) -> Tuple[List[str], List[str]]:
    """
    Whitelist-based feature selection (no accidental leakage).
    - Main model: AXIS_FEATURES union only (+ league optional)
    - Annex lag_only / lag_plus controlled via lag_cfg
    """

    # Always exclude ids + target + raw performance components
    hard_exclude = {
        "team",
        "season",
        "league_rank",
        "rank_percentile",
        "points",
        "matches_played",
        "gf",
        "ga",
        "goal_difference",
    }

    # context variables not used in main model
    if not include_context:
        hard_exclude |= (CONTEXT_ONLY_VARS & set(df.columns))

    # guard rails: remove-by-design, report_*, baselines
    hard_exclude |= (REMOVED_FEATURES & set(df.columns))
    hard_exclude |= {c for c in df.columns if str(c).lower().startswith("report_")}
    hard_exclude |= {c for c in df.columns if str(c).lower().endswith("_baseline")}

    # 1) get allowed list from axis whitelist (and lag config if provided)
    allowed = get_allowed_features(df, lag_cfg=lag_cfg)

    # 2) keep only numeric allowed features and exclude any hard_exclude
    num_cols = [
        c
        for c in allowed
        if (c not in hard_exclude) and pd.api.types.is_numeric_dtype(df[c])
    ]

    # categorical
    cat_cols = ["league"] if include_league and ("league" in df.columns) else []

    if (len(num_cols) + len(cat_cols)) == 0:
        print("[WARN] build_feature_lists -> 0 features after whitelist+exclusions. Check merges / AXIS_FEATURES.")

    return num_cols, cat_cols

def make_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    transformers = []

    if num_cols:
        num_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("sc", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            [
                ("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                ("oh", make_ohe()),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    if not transformers:
        raise ValueError("No usable features: both num_cols and cat_cols are empty.")

    return ColumnTransformer(transformers, remainder="drop")

def axis_aggregation(imp_drivers: pd.Series) -> Dict[str, float]:
    """
    Aggregate absolute permutation importance by axis (excluding 'Other').
    Returns English axis labels.
    """
    axis_scores = {
        AXIS_DISPLAY["Squad"]: 0.0,
        AXIS_DISPLAY["Finances"]: 0.0,
        AXIS_DISPLAY["Engagement"]: 0.0,
    }
    for feat, val in imp_drivers.items():
        ax_raw = _axis_of_feature_v2(feat)  # may return legacy French names
        ax = AXIS_NAME_MAP.get(ax_raw, "Other")
        if ax in AXIS_DISPLAY:
            axis_scores[AXIS_DISPLAY[ax]] += abs(float(val))
    return axis_scores

def axis_shares(axis_scores: Dict[str, float]) -> Dict[str, float]:
    tot = float(sum(axis_scores.values()))
    tot = tot if tot != 0 else 1.0
    return {k: (float(v) / tot) * 100.0 for k, v in axis_scores.items()}

def effectif_subblock(feature: str) -> str:
    """
    Two sub-blocks within the Squad axis:
    - "Value & Composition"
    - "Usage & Management"
    """
    b = _base_feat_name(feature)

    value_comp = {
        "log_total_mv",
        "log_avg_mv",
        "top3_mv_share",
        "gini_mv",
        "avg_age",
        "std_age",
        "num_nationalities",
        "pct_left_foot",
        "pct_right_foot",
        "pct_both_foot",
        "pct_minutes_GK",
        "pct_minutes_DEF",
        "pct_minutes_MID",
        "pct_minutes_ATT",
        "pct_minutes_U23",
        "pct_minutes_30plus",
        "pct_returning_players_mv",
        "pct_new_players_mv",
        "n_players_mv",
    }

    # NOTE: even if some features are removed, keeping them here is harmless (they won't appear)
    usage_mgmt = {
        "used_players",
        "players_3150",
        "players_1800",
        "avg_minutes_per_used_player",
        "herfindahl_minutes",
        "continuity_minutes_share",
        "n_managers",
        "manager_primary_share",
        "manager_change_flag",
    }

    if b in value_comp:
        return "Squad — Value & Composition"
    if b in usage_mgmt:
        return "Squad — Usage & Management"

    bl = str(b).lower()
    if any(k in bl for k in ["minutes", "top11", "used_players", "herfindahl", "manager"]):
        return "Squad — Usage & Management"
    return "Squad — Value & Composition"

def axis_coverage_report(imp: pd.Series) -> Dict[str, float]:
    """
    Share of absolute importance explained by each axis (including 'Other').
    Returned keys are English ("Squad", "Finances", "Engagement", "Other").
    """
    imp_abs = imp.abs().astype(float)
    total = float(imp_abs.sum())
    total = total if total != 0 else 1.0

    by = {"Squad": 0.0, "Finances": 0.0, "Engagement": 0.0, "Other": 0.0}
    for feat, val in imp_abs.items():
        ax_raw = _axis_of_feature_v2(feat)
        ax = AXIS_NAME_MAP.get(ax_raw, "Other")
        by[ax] += float(val)

    return {k: (v / total) * 100.0 for k, v in by.items()}

def weighted_axis_scores(
    df_panel: pd.DataFrame,
    imp_drivers: pd.Series,
    target_year: int,
    sign_map: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """
    Compute club-level axis scores for a given season using:
    - z-scored features (within-season),
    - sign orientation (train-only sign_map if provided),
    - within-axis normalized weights from permutation importance.
    """
    df_panel = df_panel.copy()
    df_panel["season"] = pd.to_numeric(df_panel["season"], errors="coerce").astype("Int64")
    dfy = df_panel[df_panel["season"].astype(int) == int(target_year)].copy()
    if dfy.empty:
        return pd.DataFrame()

    # Keep only drivers that exist in the season frame and have at least some numeric signal
    cols = []
    for c in imp_drivers.index:
        if c in dfy.columns:
            s = pd.to_numeric(dfy[c], errors="coerce")
            if s.notna().any():
                cols.append(c)

    out = pd.DataFrame({"team": dfy["team"].values})
    for sc in SCORE_COLS:
        out[sc] = 0.0

    if not cols:
        out["dominance_gap"] = 0.0
        out["Total Score"] = 0.0
        return out

    # Z-scores (within-season)
    Z = _safe_zscore(dfy, cols)

    # Apply polarity (default +1) with lag-safe base feature name lookup
    if sign_map is None:
        sign = pd.Series({c: FEATURE_SIGN.get(_base_feat_name(c), +1) for c in cols})
    else:
        sign = pd.Series({c: sign_map.get(c, FEATURE_SIGN.get(_base_feat_name(c), +1)) for c in cols})

    Z = Z.mul(sign, axis=1)

    # Columns by axis (supports lag)
    axis_cols = {
        "Score Squad": [c for c in cols if AXIS_NAME_MAP.get(_axis_of_feature_v2(c), "Other") == "Squad"],
        "Score Finances": [c for c in cols if AXIS_NAME_MAP.get(_axis_of_feature_v2(c), "Other") == "Finances"],
        "Score Engagement": [c for c in cols if AXIS_NAME_MAP.get(_axis_of_feature_v2(c), "Other") == "Engagement"],
    }

    # Axis weights based on importance mass per axis
    axis_imp = axis_aggregation(imp_drivers)
    axis_w_raw = {
        "Score Squad": float(axis_imp.get(AXIS_DISPLAY["Squad"], 0.0)),
        "Score Finances": float(axis_imp.get(AXIS_DISPLAY["Finances"], 0.0)),
        "Score Engagement": float(axis_imp.get(AXIS_DISPLAY["Engagement"], 0.0)),
    }

    denom = sum(axis_w_raw.values())
    axis_w = (
        {k: 1 / 3 for k in axis_w_raw}
        if denom == 0
        else {k: v / denom for k, v in axis_w_raw.items()}
    )

    # Axis score = sum(z * within-axis normalized feature weights)
    for ax_score_name, ax_cols_list in axis_cols.items():
        ax_cols_list = [c for c in ax_cols_list if c in Z.columns]
        if not ax_cols_list:
            continue
        w = imp_drivers[ax_cols_list].abs().astype(float)
        w = w / (w.sum() if w.sum() != 0 else 1.0)
        out[ax_score_name] = (Z[ax_cols_list].values * w.values.reshape(1, -1)).sum(axis=1)

    out = out.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # dominance gap = top1 - top2 among axis scores
    top2 = np.sort(out[SCORE_COLS].values, axis=1)[:, -2:]
    out["dominance_gap"] = top2[:, 1] - top2[:, 0]

    # Total score = weighted average of axis scores
    out["Total Score"] = (
        out["Score Squad"] * axis_w["Score Squad"]
        + out["Score Finances"] * axis_w["Score Finances"]
        + out["Score Engagement"] * axis_w["Score Engagement"]
    )

    return out.sort_values("Total Score", ascending=False)


# -------------------------
# 10) BACKTEST (rolling splits)
# -------------------------
def _safe_slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(s))

def rolling_backtest(
    panel: pd.DataFrame,
    mode_name: str,
    splits: List[Tuple[List[int], List[int]]],
    label: str,
    make_plots: bool = True,
    include_league: bool = True,
    report_cb=None,
):
    rows = []
    imp_by_testseason: Dict[int, pd.Series] = {}
    out_dir = RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    safe_mode = _safe_slug(mode_name)
    safe_label = _safe_slug(label)

    for train_years, test_years in splits:
        train_str = "-".join(map(str, train_years))
        test_str = "-".join(map(str, test_years))

        train = panel[panel["season"].isin(train_years)].copy()
        test_all = panel[panel["season"].isin(test_years)].copy()

        if train.empty or test_all.empty:
            print(f"[WARN] Skipping split (train={train_years}, test={test_years}): missing data.")
            continue

        print("\n==============================")
        print(f"{label} — {mode_name}")
        print(f"Train={train_years} -> Test={test_years}")
        print(f"Train shape: {train.shape} | Test shape: {test_all.shape}")

        (
            best_name,
            best_pipe,
            X_cols,
            imp_input,
            imp_drivers_test,
            model_results_df,
            imp_drivers_val,
            sign_map,
            imp_std_drivers,
        ) = fit_best_model_on_train_eval_on_test(train, test_all, include_league=include_league)

        imp_weights = imp_drivers_val if imp_drivers_val is not None else imp_drivers_test
        IMPS_BY_MODE_SPLIT[(mode_name, label, test_str)] = imp_weights.copy()

        axis_scores = axis_aggregation(imp_weights)
        axis_pct = axis_shares(axis_scores)

        print("\nAxis importance (permutation) — % share (main drivers):")
        for ax, p in sorted(axis_pct.items(), key=lambda x: x[1], reverse=True):
            print(f"{ax:22} : {p:5.1f}%")

        axis_export = {**axis_scores, **{f"{k}_pct": v for k, v in axis_pct.items()}}

        # Removed axis_scores_* CSV export to keep results minimal (see repo policy).

        cov = axis_coverage_report(imp_weights)
        other_pct = float(cov.get("Other", 0.0))

        AXIS_ROWS.append(
            {
                "mode": mode_name,
                "label": label,
                "train_years": train_str,
                "test_years": test_str,
                "best_model": best_name,
                **axis_scores,
                **{f"{k}_pct": v for k, v in axis_pct.items()},
                "Squad_pct": float(cov.get("Squad", cov.get("Effectif", 0.0))),
                "Finances_pct": float(cov.get("Finances", 0.0)),
                "Engagement_pct": float(cov.get("Engagement", 0.0)),
                "Other_pct": other_pct,
            }
        )

        for s in test_years:
            df_s = panel[panel["season"] == s].copy()
            X = df_s.reindex(columns=X_cols).copy()
            y = df_s["rank_percentile"].copy()
            pred = best_pipe.predict(X)

            r2 = float(r2_score(y, pred))
            mae = float(mean_absolute_error(y, pred))
            sp = safe_spearman(y, pred)

            rows.append(
                {
                    "mode": mode_name,
                    "label": label,
                    "train_years": train_str,
                    "test_season": int(s),
                    "model": best_name,
                    "r2": r2,
                    "mae": mae,
                    "spearman": sp,
                }
            )

            imp_by_testseason[int(s)] = imp_weights.copy().abs().sort_values(ascending=False)

            print(f"\n-> TEST results season={s} | model={best_name}")
            print(f" R²={r2:.3f} | MAE={mae:.3f} | Spearman={sp:.3f}")

            if label == "OFFICIAL":
                report_for_season(
                    pipe=best_pipe,
                    X_cols=X_cols,
                    df_season=df_s,
                    imp_drivers_test=imp_drivers_test,
                    imp_weights=imp_weights,
                    season=int(s),
                    label=f"{mode_name} — {best_name}",
                    df_panel_all=panel,
                    mode_name=mode_name,
                    split_label=label,
                    top_k_clubs=TOP_K_CLUBS_REPORT,
                    top_vars_per_axis=TOP_VARS_PER_AXIS,
                    sign_map=sign_map,
                )

    metrics_df = pd.DataFrame(rows)
    # Removed metrics_* CSV export to keep results minimal (see repo policy).

    return metrics_df, imp_by_testseason

def compare_struct_real(season: int, split_label: str, out_dir: Path):
    key_struct = ("STRUCT (no-Covid baseline)", int(season), split_label)
    key_real = ("REAL (observed attendance)", int(season), split_label)

    if key_struct not in CLUB_SCORES_BY_MODE or key_real not in CLUB_SCORES_BY_MODE:
        print(f"[WARN] Comparison unavailable: missing STRUCT or REAL for season={season}, split={split_label}")
        return

    s = CLUB_SCORES_BY_MODE[key_struct].copy()
    r = CLUB_SCORES_BY_MODE[key_real].copy()

    # New preferred score columns; also allow older "Effectif" naming
    cols_new = ["Score Squad", "Score Finances", "Score Engagement"]
    cols_old = ["Score Effectif", "Score Finances", "Score Engagement"]
    score_cols = cols_new if all(c in s.columns for c in cols_new) else cols_old

    if score_cols == cols_old:
        # normalize naming to Squad for the output
        s = s.rename(columns={"Score Effectif": "Score Squad"})
        r = r.rename(columns={"Score Effectif": "Score Squad"})
        score_cols = cols_new

    keep = ["team", "league", "league_rank", "rank_percentile", *score_cols, "dominant_axis"]

    s = s[keep].rename(
        columns={
            "Score Squad": "Squad_STRUCT",
            "Score Finances": "Finances_STRUCT",
            "Score Engagement": "Engagement_STRUCT",
            "dominant_axis": "dominant_axis_STRUCT",
        }
    )

    r = r[keep].rename(
        columns={
            "Score Squad": "Squad_REAL",
            "Score Finances": "Finances_REAL",
            "Score Engagement": "Engagement_REAL",
            "dominant_axis": "dominant_axis_REAL",
        }
    )

    comp = s.merge(r, on=["team", "league", "league_rank", "rank_percentile"], how="inner")
    comp["delta_squad"] = comp["Squad_REAL"] - comp["Squad_STRUCT"]
    comp["delta_finances"] = comp["Finances_REAL"] - comp["Finances_STRUCT"]
    comp["delta_engagement"] = comp["Engagement_REAL"] - comp["Engagement_STRUCT"]

    # Sort by rank_percentile descending
    comp_sorted = comp.sort_values("rank_percentile", ascending=False).copy()

    # Text report: Top K
    top_n_print = min(TOP_K_CLUBS_REPORT, len(comp_sorted))
    topn_print = comp_sorted.head(top_n_print)

    print("\n==============================")
    print(f"STRUCT vs REAL — {split_label} — TEST season={season} — TOP {top_n_print} (observed success)")
    print("==============================")
    for _, r in topn_print.iterrows():
        print(
            f"- {r['team']} | rank={r['rank_percentile']:.3f} | "
            f"dom: STRUCT={r['dominant_axis_STRUCT']} / REAL={r['dominant_axis_REAL']}"
        )
        print(
            f"  deltas: squad={r['delta_squad']:+.3f}, "
            f"finances={r['delta_finances']:+.3f}, "
            f"engagement={r['delta_engagement']:+.3f}"
        )

    # Radar Charts for ALL clubs (not just top 4)
    if PLOT_CFG.get("radar_charts", True):
        from src.evaluation import plot_radar_struct_vs_real
        show_figs = bool(PLOT_CFG.get("show_figs", True))
        
        # Iterate over ALL sorted clubs
        for _, r in comp_sorted.iterrows():
            vals_struct = [
                float(r["Squad_STRUCT"]),
                float(r["Finances_STRUCT"]),
                float(r["Engagement_STRUCT"]),
            ]
            vals_real = [
                float(r["Squad_REAL"]),
                float(r["Finances_REAL"]),
                float(r["Engagement_REAL"]),
            ]
            
            # Create club-specific subdirectory in results/Figures/{ClubName}
            club_name = str(r["team"])
            safe_club = re.sub(r"[^A-Za-z0-9]+", "_", club_name)
            club_dir = out_dir / "Figures" / safe_club
            os.makedirs(club_dir, exist_ok=True)

            plot_radar_struct_vs_real(
                values_struct=vals_struct,
                values_real=vals_real,
                club_name=club_name,
                season=season,
                out_dir=club_dir,
                show=show_figs,
            )

    os.makedirs(out_dir, exist_ok=True)
    safe_split = _safe_slug(split_label)
    comp.to_csv(out_dir / f"compare_struct_vs_real_{safe_split}_season_{season}.csv", index=False)
    # topn.to_csv(...) -> Save the full sorted list instead
    comp_sorted.to_csv(out_dir / f"compare_struct_vs_real_ALL_SORTED_{safe_split}_season_{season}.csv", index=False)

def _is_removed_feature(col: str) -> bool:
    """Remove both base features and lagged versions (e.g., foo_lag1)."""
    return _base_feat_name(col) in REMOVED_FEATURES

def _sanitize_filename(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(s))

# -------------------------
# CV fold report (kept in models to avoid circular imports)
# -------------------------
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import r2_score, mean_absolute_error

def _freeze_if_gridsearch(pipe: Pipeline) -> Pipeline:
    """If pipeline ends with GridSearchCV, replace it with fitted best_estimator_."""
    if isinstance(pipe, Pipeline) and isinstance(pipe.named_steps.get("m", None), GridSearchCV):
        gs = pipe.named_steps["m"]
        if not hasattr(gs, "best_estimator_"):
            raise ValueError("GridSearchCV must be fitted before freezing.")
        best_est = clone(gs.best_estimator_)
        pre = clone(pipe.named_steps["pre"])
        return Pipeline([("pre", pre), ("m", best_est)])
    return pipe

def cv_fold_report_walkforward(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    seasons: pd.Series,
    cv_splits,
) -> pd.DataFrame:
    rows = []
    frozen_pipe = _freeze_if_gridsearch(pipe)

    for i, (tr, va) in enumerate(cv_splits):
        m = clone(frozen_pipe)
        m.fit(X.iloc[tr], y.iloc[tr])
        pred = m.predict(X.iloc[va])
        seasons_va = sorted(set(seasons.iloc[va].astype(int).tolist()))

        rows.append({
            "fold": i + 1,
            "val_seasons": "-".join(map(str, seasons_va)),
            "r2": float(r2_score(y.iloc[va], pred)),
            "mae": float(mean_absolute_error(y.iloc[va], pred)),
            "spearman": safe_spearman(y.iloc[va], pred),
        })

    return pd.DataFrame(rows)

def fit_best_model_on_train_eval_on_test(
    train: pd.DataFrame,
    test_all: pd.DataFrame,
    include_league: bool = True,
):
    y_col = "rank_percentile"

    # --- Feature lists (built on TRAIN only)
    num_cols, cat_cols = build_feature_lists(
        train, include_league=include_league, include_context=False
    )

    # Enforce manual removals (also removes lagged versions)
    num_cols = [c for c in num_cols if not _is_removed_feature(c)]
    cat_cols = [c for c in cat_cols if not _is_removed_feature(c)]

    X_cols = num_cols + cat_cols
    X_train = train.reindex(columns=X_cols).copy()
    y_train = train[y_col].copy()

    X_test = test_all.reindex(columns=X_cols).copy()
    y_test = test_all[y_col].copy()

    train_cv = train.reset_index(drop=True).copy()
    X_train = X_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    # Drop numeric features entirely missing in TRAIN (avoids sklearn warnings)
    all_nan_num = [c for c in num_cols if (c in X_train.columns and X_train[c].isna().all())]
    if all_nan_num:
        print(f"[INFO] Dropping all-NaN numeric features in TRAIN: {all_nan_num}")
        num_cols = [c for c in num_cols if c not in all_nan_num]

        X_cols = num_cols + cat_cols
        X_train = X_train.reindex(columns=X_cols).copy()
        X_test = X_test.reindex(columns=X_cols).copy()

    # --- Walk-forward CV splits (time-aware)
    cv_splits = make_walk_forward_cv_splits(train_cv, season_col="season", min_train_seasons=2)
    try:
        train_seasons_sorted = sorted(train["season"].dropna().astype(int).unique().tolist())
        walk_val_seasons = train_seasons_sorted[2:] if len(train_seasons_sorted) > 2 else train_seasons_sorted[-1:]
        print(f"[CV] Walk-forward splits: {len(cv_splits)} | validation seasons={walk_val_seasons}")
    except Exception:
        print(f"[CV] Walk-forward splits: {len(cv_splits)}")

    if len(cv_splits) == 0:
        seasons = sorted(train_cv["season"].dropna().astype(int).unique().tolist())
        if len(seasons) >= 2:
            tr_idx = train_cv.index[train_cv["season"].astype(int) < max(seasons)].to_numpy()
            va_idx = train_cv.index[train_cv["season"].astype(int) == max(seasons)].to_numpy()
            cv_splits = [(tr_idx, va_idx)]
        else:
            cv_splits = [(train_cv.index.to_numpy(), train_cv.index.to_numpy())]

    pre = make_preprocessor(num_cols, cat_cols)

    # =========================
    # Candidate models
    # =========================
    base_models = {
        "DummyMean": DummyRegressor(strategy="mean"),
        "ExtraTrees": ExtraTreesRegressor(
            n_estimators=800,
            random_state=SEED,
            min_samples_leaf=2,
            n_jobs=N_JOBS,
        ),
        "HistGB": HistGradientBoostingRegressor(random_state=SEED),
    }

    ridge_gs = GridSearchCV(
        Ridge(),
        param_grid={"alpha": np.logspace(-4, 4, 50)},
        scoring="r2",
        cv=cv_splits,
        n_jobs=N_JOBS,
    )

    enet_gs = GridSearchCV(
        ElasticNet(max_iter=20000, random_state=SEED),
        param_grid={"alpha": np.logspace(-4, 2, 30), "l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]},
        scoring="r2",
        cv=cv_splits,
        n_jobs=N_JOBS,
    )

    gs_models = {"Ridge_GS": ridge_gs, "ElasticNet_GS": enet_gs}

    print("\nModels compared:", ", ".join(list(base_models.keys()) + list(gs_models.keys())))
    print("\n--- Model selection (time-aware walk-forward CV on TRAIN) ---")

    model_rows = []
    best_name, best_pipe, best_cv = None, None, -np.inf

    # -------------------------
    # 1) Non-grid models
    # -------------------------
    for name, model in base_models.items():
        pipe = model if isinstance(model, Pipeline) else Pipeline([("pre", pre), ("m", model)])

        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv_splits, scoring="r2")
        cv_mean = float(np.nanmean(cv_scores))
        cv_std = float(np.nanstd(cv_scores))

        print(f"{name:15} | CV R²={cv_mean: .3f} ± {cv_std:.3f}")

        pipe.fit(X_train, y_train)
        pred_test = pipe.predict(X_test)

        r2 = float(r2_score(y_test, pred_test))
        mae = float(mean_absolute_error(y_test, pred_test))
        sp = safe_spearman(y_test, pred_test)

        model_rows.append(
            {
                "model": name,
                "cv_r2_mean": cv_mean,
                "cv_r2_std": cv_std,
                "test_r2": r2,
                "test_mae": mae,
                "test_spearman": sp,
            }
        )

        if cv_mean > best_cv:
            best_cv, best_name, best_pipe = cv_mean, name, pipe

    # -------------------------
    # 2) GridSearch models (fit once on TRAIN)
    # -------------------------
    for name, gs in gs_models.items():
        pipe_gs = Pipeline([("pre", pre), ("m", gs)])
        pipe_gs.fit(X_train, y_train)

        cv_mean = float(pipe_gs.named_steps["m"].best_score_)
        best_idx = pipe_gs.named_steps["m"].best_index_
        cv_std = float(pipe_gs.named_steps["m"].cv_results_["std_test_score"][best_idx])

        pred_test = pipe_gs.predict(X_test)

        r2 = float(r2_score(y_test, pred_test))
        mae = float(mean_absolute_error(y_test, pred_test))
        sp = safe_spearman(y_test, pred_test)

        print(f"{name:15} | CV R²={cv_mean: .3f} ± {cv_std:.3f}")

        model_rows.append(
            {
                "model": name,
                "cv_r2_mean": cv_mean,
                "cv_r2_std": cv_std,
                "test_r2": r2,
                "test_mae": mae,
                "test_spearman": sp,
            }
        )

        if cv_mean > best_cv:
            best_cv, best_name, best_pipe = cv_mean, name, pipe_gs

    # =========================
    # Refit best + summary (ONCE)
    # =========================
    if best_pipe is None:
        raise RuntimeError("No model selected (best_pipe is None). Check data / features.")

    best_pipe.fit(X_train, y_train)
    pred_best = best_pipe.predict(X_test)

    r2_best = float(r2_score(y_test, pred_best))
    mae_best = float(mean_absolute_error(y_test, pred_best))
    sp_best = safe_spearman(y_test, pred_best)

    print(
        f"\nBest model (by CV): {best_name} | CV R²={best_cv:.3f} | "
        f"TEST R²={r2_best:.3f} | TEST MAE={mae_best:.3f} | TEST Spearman={sp_best:.3f}"
    )

    out_dir = RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    folds_df = cv_fold_report_walkforward(best_pipe, X_train, y_train, train_cv["season"], cv_splits)
    # Fold-by-fold CV is a diagnostic; keep it out of the default run output.
    # Removed cv_folds_* CSV export to keep results minimal (see repo policy).

    # -------------------------
    # Permutation importance (TEST)
    # -------------------------
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        n_repeats=30,
        random_state=SEED,
        scoring="r2",
    )

    imp_input_test = pd.Series(perm.importances_mean, index=X_cols).sort_values(ascending=False)
    imp_std = pd.Series(perm.importances_std, index=X_cols).sort_values(ascending=False)

    # Remove league + removed features from "drivers"
    drop_idx = {"league"}
    drop_idx |= {c for c in imp_input_test.index if _is_removed_feature(c)}

    imp_drivers_raw = imp_input_test.drop(index=list(drop_idx), errors="ignore")
    imp_std_drivers = imp_std.drop(index=list(drop_idx), errors="ignore")

    imp_drivers_test = imp_drivers_raw[imp_drivers_raw > 0]
    if imp_drivers_test.empty:
        print("[WARN] No positive permutation importances on TEST; using raw importances for axes/profiles.")
        imp_drivers_test = imp_drivers_raw.copy()

    # -------------------------
    # Train-only internal validation importance (last TRAIN season)
    # -------------------------
    imp_drivers_val = None

    train_seasons = sorted(train["season"].astype(int).unique().tolist())
    if len(train_seasons) >= 2:
        val_season = max(train_seasons)
        train_sub = train[train["season"].astype(int) < val_season].copy()
        val_df = train[train["season"].astype(int) == val_season].copy()

        if (not train_sub.empty) and (not val_df.empty):
            frozen_pipe = best_pipe
            if isinstance(best_pipe, Pipeline) and isinstance(best_pipe.named_steps.get("m", None), GridSearchCV):
                best_est = best_pipe.named_steps["m"].best_estimator_
                frozen_pipe = Pipeline([("pre", pre), ("m", clone(best_est))])

            pipe_val = clone(frozen_pipe)
            pipe_val.fit(train_sub[X_cols], train_sub[y_col])

            perm_val = permutation_importance(
                pipe_val,
                val_df[X_cols],
                val_df[y_col],
                n_repeats=30,
                random_state=SEED,
                scoring="r2",
            )

            imp_input_val = pd.Series(perm_val.importances_mean, index=X_cols).sort_values(ascending=False)
            imp_drivers_val = imp_input_val.drop(index=list(drop_idx), errors="ignore")

            sign_map_trainonly = compute_sign_map_from_train(train_sub, X_cols, y_col=y_col)
        else:
            sign_map_trainonly = compute_sign_map_from_train(train, X_cols, y_col=y_col)
    else:
        sign_map_trainonly = compute_sign_map_from_train(train, X_cols, y_col=y_col)

    model_results_df = pd.DataFrame(model_rows).sort_values(["cv_r2_mean", "test_r2"], ascending=False)

    return (
        best_name,
        best_pipe,
        X_cols,
        imp_input_test,
        imp_drivers_test,
        model_results_df,
        imp_drivers_val,
        sign_map_trainonly,
        imp_std_drivers,
    )

def report_for_season(
    pipe: Pipeline,
    X_cols: List[str],
    df_season: pd.DataFrame,
    imp_drivers_test: pd.Series,  # diagnostics
    imp_weights: pd.Series,  # TRAIN-only if available
    season: int,
    label: str,
    df_panel_all: pd.DataFrame,
    mode_name: str,
    split_label: str,
    sign_map: Optional[Dict[str, int]] = None,
    top_k_clubs: int = 10,
    top_vars_per_axis: int = 3,
) -> None:
    out_dir = RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    # --- Predict
    X = df_season.reindex(columns=X_cols).copy()
    pred = pipe.predict(X)

    res = df_season[["team", "league", "league_rank", "rank_percentile"]].copy()
    res["estimated"] = pred
    res["error"] = res["estimated"] - res["rank_percentile"]

    # --- Metrics
    r2 = float(r2_score(res["rank_percentile"], res["estimated"]))
    mae = float(mean_absolute_error(res["rank_percentile"], res["estimated"]))
    sp = safe_spearman(res["rank_percentile"], res["estimated"])

    print(f"\n### {label} — TEST season={season}")
    print(f"R²={r2:.3f} | MAE={mae:.3f} | Spearman={sp:.3f}")
    print(res.sort_values("estimated", ascending=False).to_string(index=False))

    # --- Axis scores (club-level)
    score_df = weighted_axis_scores(df_panel_all, imp_weights, target_year=season, sign_map=sign_map)
    if score_df is None or score_df.empty:
        print("[WARN] score_df is empty -> skipping club profiles.")
        return

    # Enforce removals if any removed score columns exist (defensive)
    for c in list(score_df.columns):
        if _is_removed_feature(c):
            score_df = score_df.drop(columns=[c], errors="ignore")

    # --- Merge results + scores
    res2 = res.merge(score_df, on="team", how="left")

    # Determine dominant axis using standardized SCORE_COLS
    axis_score_cols = [c for c in SCORE_COLS if c in res2.columns]
    if len(axis_score_cols) != 3:
        print(f"[WARN] Missing axis score columns in res2: expected {SCORE_COLS}, got {axis_score_cols}")

    # Map score col -> axis label
    score_to_axis = {
        "Score Squad": "Squad",
        "Score Finances": "Finances",
        "Score Engagement": "Engagement",
    }
    res2["dominant_axis"] = res2[axis_score_cols].idxmax(axis=1).map(score_to_axis)

    # Store for STRUCT vs REAL comparisons
    CLUB_SCORES_BY_MODE[(mode_name, season, split_label)] = res2.copy()

    # Print all clubs sorted by observed success
    clubs_sorted = res2.sort_values("rank_percentile", ascending=False).copy()
    clubs_list = clubs_sorted.head(top_k_clubs)["team"].tolist()

    print(f"\n--- ALL CLUBS (observed) — TEST season={season} ---")
    show_cols = [
        "team",
        "league",
        "league_rank",
        "rank_percentile",
        "estimated",
        "error",
        *axis_score_cols,
        "dominant_axis",
        "dominance_gap",
    ]
    show_cols = [c for c in show_cols if c in clubs_sorted.columns]
    print(clubs_sorted[show_cols].to_string(index=False, float_format="%.3f"))

    # Export full table
    safe_label = _sanitize_filename(label)
    clubs_sorted.to_csv(out_dir / f"ALL14_test_season_{season}_{safe_label}.csv", index=False)

    # ==========================
    # CLUB PROFILES — contributions
    # ==========================
    dfy = df_panel_all[df_panel_all["season"] == season].copy()
    feats = [c for c in imp_weights.index if (c in dfy.columns) and (not _is_removed_feature(c))]
    if not feats:
        print("\n[WARN] No usable drivers found in df_panel_all for club profiling.")
        return

    Z = _safe_zscore(dfy, feats)

    # Apply same sign convention as axis scoring
    if sign_map is None:
        sign = pd.Series({c: FEATURE_SIGN.get(_base_feat_name(c), +1) for c in feats})
    else:
        sign = pd.Series({c: sign_map.get(c, FEATURE_SIGN.get(_base_feat_name(c), +1)) for c in feats})

    Z = Z.mul(sign, axis=1)
    w = imp_weights.reindex(feats).fillna(0.0).abs().astype(float)

    print("\n==============================")
    print(f"CLUB PROFILES — TEST season={season} (Top clubs by observed success)")
    print("==============================")

    profiles_rows = []
    insights_rows = []

    for club in clubs_list:
        row_idx = dfy.index[dfy["team"] == club]
        if len(row_idx) == 0:
            continue
        i = row_idx[0]
        club_row = res2[res2["team"] == club].iloc[0]

        # Axis order by dominance (score)
        axis_order = club_row[axis_score_cols].sort_values(ascending=False).index.tolist()
        axis_order = [score_to_axis.get(a, a.replace("Score ", "")) for a in axis_order]
        dom_axis = score_to_axis.get(club_row[axis_score_cols].idxmax(), club_row[axis_score_cols].idxmax())

        # Build contributions
        contribs = []
        for c in feats:
            ax = _axis_of_feature_v2(c)
            # Compatibility: if older code returns "Effectif", treat it as "Squad"
            if ax == "Effectif":
                ax = "Squad"
            if ax == "Other":
                continue
            contribs.append((ax, c, float(Z.loc[i, c]), float(w[c])))

        dfc = pd.DataFrame(contribs, columns=["axis", "feature", "z", "w_abs"])
        if dfc.empty:
            continue

        # Squad subblocks for interpretation
        dfc["subblock"] = dfc.apply(
            lambda r: effectif_subblock(r["feature"]) if r["axis"] == "Squad" else r["axis"],
            axis=1,
        )

        # Normalize weights inside each axis
        dfc["w_norm"] = 0.0
        for ax in axis_order:
            m = dfc["axis"] == ax
            ssum = dfc.loc[m, "w_abs"].sum()
            dfc.loc[m, "w_norm"] = dfc.loc[m, "w_abs"] / (ssum if ssum != 0 else 1.0)

        dfc["contribution"] = dfc["z"] * dfc["w_norm"]

        # Store for export (long)
        for ax in axis_order:
            if ax != "Squad":
                sub = (
                    dfc[dfc["axis"] == ax]
                    .assign(abs_c=lambda d: d["contribution"].abs())
                    .sort_values("abs_c", ascending=False)
                    .head(top_vars_per_axis)
                    .copy()
                )
                for rk, (_, rr) in enumerate(sub.iterrows(), start=1):
                    profiles_rows.append(
                        {
                            "season": season,
                            "mode": mode_name,
                            "split": split_label,
                            "team": club,
                            "rank_percentile": float(club_row["rank_percentile"]),
                            "axis": ax,
                            "var_rank_in_axis": rk,
                            "feature": rr["feature"],
                            "contribution": float(rr["contribution"]),
                            "z": float(rr["z"]),
                        }
                    )
                continue

            # Squad -> two sub-blocks
            for sb in ["Squad — Value & Composition", "Squad — Usage & Management"]:
                sub = (
                    dfc[(dfc["axis"] == "Squad") & (dfc["subblock"] == sb)]
                    .assign(abs_c=lambda d: d["contribution"].abs())
                    .sort_values("abs_c", ascending=False)
                    .head(top_vars_per_axis)
                    .copy()
                )
                for rk, (_, rr) in enumerate(sub.iterrows(), start=1):
                    profiles_rows.append(
                        {
                            "season": season,
                            "mode": mode_name,
                            "split": split_label,
                            "team": club,
                            "rank_percentile": float(club_row["rank_percentile"]),
                            "axis": sb,
                            "var_rank_in_axis": rk,
                            "feature": rr["feature"],
                            "contribution": float(rr["contribution"]),
                            "z": float(rr["z"]),
                        }
                    )

        # Console summary
        print(f"\n--- {club} ---")
        print(f"Observed rank percentile = {club_row['rank_percentile']:.3f} | Dominant axis = {dom_axis}")

        top_global = (
            dfc.assign(abs_c=dfc["contribution"].abs())
            .sort_values("abs_c", ascending=False)
            .head(3)
        )
        print(" Top 3 global drivers:")
        for _, r in top_global.iterrows():
            print(f" - [{r['axis']}] {r['feature']}: contrib={r['contribution']:+.3f} (z={r['z']:+.2f})")

        insight = {
            "season": season,
            "mode": mode_name,
            "split": split_label,
            "team": club,
            "rank_percentile": float(club_row["rank_percentile"]),
            "dominant_axis": dom_axis,
        }
        for c in axis_score_cols:
            insight[c] = float(club_row.get(c, np.nan))
        for ax in ["Squad", "Finances", "Engagement"]:
            sub = (
                dfc[(dfc["axis"] == ax) & (dfc["contribution"] > 0)]
                .sort_values("contribution", ascending=False)
                .head(2)
                .reset_index(drop=True)
            )
            ax_slug = ax.lower()
            for i in range(2):
                if i < len(sub):
                    r = sub.iloc[i]
                    insight[f"{ax_slug}_pos{i+1}_feature"] = r["feature"]
                    insight[f"{ax_slug}_pos{i+1}_contribution"] = float(r["contribution"])
                    insight[f"{ax_slug}_pos{i+1}_z"] = float(r["z"])
                else:
                    insight[f"{ax_slug}_pos{i+1}_feature"] = None
                    insight[f"{ax_slug}_pos{i+1}_contribution"] = np.nan
                    insight[f"{ax_slug}_pos{i+1}_z"] = np.nan
        insights_rows.append(insight)

        for ax in ["Squad", "Finances", "Engagement"]:
            sub = (
                dfc[(dfc["axis"] == ax) & (dfc["contribution"] > 0)]
                .sort_values("contribution", ascending=False)
                .head(2)
            )
            print(f" {ax}: top positive drivers")
            if sub.empty:
                print(" - <none>")
                continue
            for _, r in sub.iterrows():
                print(f" - {r['feature']}: contrib={r['contribution']:+.3f} (z={r['z']:+.2f})")

    # Export profiles (long)
    profiles_df = pd.DataFrame(profiles_rows)
    if profiles_df.empty:
        print("[WARN] profiles_df is empty -> no club profile export.")
        return

    profiles_path = out_dir / f"club_profiles_top{top_k_clubs}_season_{season}_{safe_label}.csv"
    profiles_df.to_csv(profiles_path, index=False)
    print(f"[OK] Export club profiles -> {profiles_path}")

    # Export club insights table (top drivers + axis scores)
    insights_df = pd.DataFrame(insights_rows)
    if not insights_df.empty:
        insights_path = out_dir / f"REPORT_club_insights_top{top_k_clubs}_season_{season}_{safe_label}.csv"
        insights_df.to_csv(insights_path, index=False)
        print(f"[OK] Export club insights table -> {insights_path}")

    # Export report table (wide): top variables per axis as columns
    tmp = profiles_df.copy()
    tmp["col"] = tmp["axis"] + "_var" + tmp["var_rank_in_axis"].astype(str)

    wide = (
        tmp.pivot_table(
            index=["season", "mode", "split", "team", "rank_percentile"],
            columns="col",
            values="feature",
            aggfunc="first",
        )
        .reset_index()
    )

    scores = res2[["team", *axis_score_cols, "dominant_axis"]].copy()
    report_tbl = wide.merge(scores, on="team", how="left").sort_values("rank_percentile", ascending=False)

    report_path = out_dir / f"REPORT_top{top_k_clubs}_axes_topvars_season_{season}_{safe_label}.csv"
    report_tbl.to_csv(report_path, index=False)
    print(f"[OK] Export REPORT table -> {report_path}")
