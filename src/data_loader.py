# src/data_loader.py
from __future__ import annotations

import os
import re
import zipfile
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Iterable, Union

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import OneHotEncoder

# =========================================================
# 1) CONFIG (paths)
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]  #
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"

REVENUES_CSV = RAW_DIR / "revenues_clubs.csv"
SOCIAL_CSV = RAW_DIR / "social_media_total_followers.csv"

ZIP_FILES = {
    "perf": RAW_DIR / "kagglezip1.zip",
    "players": RAW_DIR / "kagglezip2.zip",
    "finances": RAW_DIR / "kagglezip3.zip",
}

TARGET_CLUBS = [
    "Arsenal",
    "Atletico de Madrid",
    "Bayern Munich",
    "Borussia Dortmund",
    "Chelsea",
    "FC Barcelona",
    "Inter Milan",
    "Juventus",
    "Liverpool",
    "Man United",
    "Manchester City",
    "Paris SG",
    "Real Madrid",
    "Tottenham Hotspur",
]

TOP_K_CLUBS_REPORT = 14
TOP_VARS_PER_AXIS = 3
OTHER_WARN_THRESHOLD = 25.0

# =========================================================
# AXES: explicit mapping (recommended for interpretability)
# =========================================================
AXIS_FEATURES = {
    "Squad": [
        "log_total_mv",
        "log_avg_mv",
        "top3_mv_share",
        "gini_mv",
        "avg_age",
        "std_age",
        "num_nationalities",
        "used_players",
        "players_3150",
        "players_1800",
        "avg_minutes_per_used_player",
        "herfindahl_minutes",
        "pct_minutes_GK",
        "pct_minutes_DEF",
        "pct_minutes_MID",
        "pct_minutes_ATT",
        "pct_minutes_U23",
        "pct_minutes_30plus",
        "continuity_minutes_share",
        "pct_left_foot",
        "pct_right_foot",
        "pct_both_foot",
        "n_managers",
        "manager_primary_share",
        "manager_change_flag",
        "pct_returning_players_mv",
        "pct_new_players_mv",
        "n_players_mv",
    ],
    "Finances": [
        "log_revenue",
        "log_spending",
        "log_income",
        "log_net_spend",
        "pct_free_in",
        "pct_free_out",
        "avg_age_in",
        "avg_age_out",
        "spending_to_revenue",
        "income_to_revenue",
        "net_spend_to_revenue",
        "n_in_transfers",
        "n_out_transfers",
    ],
    "Engagement": [
        "avg_attendance_used",
        "fill_rate_used",
        "soldout_rate_used",
        "missing_rate_used",
        "log_followers_total",
        "followers_yoy_abs",
        "followers_yoy_pct",
        "log_stadium_seats",],}

# =========================================================
# FEATURE POLARITY: +1 = higher is better ; -1 = higher is worse
# (used to orient axis scores)
# =========================================================
FEATURE_SIGN = {
    # Engagement
    "avg_attendance_used": +1,
    "fill_rate_used": +1,
    "soldout_rate_used": +1,
    "log_followers_total": +1,
    "followers_yoy_abs": +1,
    "followers_yoy_pct": +1,
    "missing_rate_used": -1,
    "pct_attendance_missing": -1,
    "report_policy_share": -1,
    "report_closed_raw_share": -1,
    # Squad
    "log_total_mv": +1,
    "log_avg_mv": +1,
    "continuity_minutes_share": +1,
    "n_managers": -1,
    "herfindahl_minutes": -1,
    "gini_mv": -1,
    # Finances
    "log_revenue": +1,
    "log_spending": +1,
    "log_income": +1,
    "log_net_spend": +1,
    "n_in_transfers": +1,
    "n_out_transfers": +1,
}

# =========================================================
# PLOTS CONFIG (reduced output)
# =========================================================
PLOT_CFG = {
    "axis_struct_vs_real": True,  # core figure (OFFICIAL split only)
    "axis_correlation": True,
    "official_top_drivers": True,
    "official_real_vs_estimated": True,
    "covid_proof": False,
    "covid_proof_by_club": False,
    "covid_heatmap": False,
    "save_figs": True,
    "show_figs": False,
    "stability_plot": False,
    "league_only_baseline": True,
    "rolling_stability": False,
    "spearman_vs_mae": False,
    "abs_error": False,
    "axis_heatmap": False,
}

# =========================================================
# SPLITS (single source of truth)
# =========================================================
SPLIT_CFG = {
    "OFFICIAL": [
        ([2017, 2018, 2019, 2020], [2021])  # train -> test (next season)
    ],
    "ROLLING": [
        ([2017, 2018, 2019], [2020]),
        ([2017, 2018, 2019, 2020], [2021]),
    ],
}

# =========================================================
# LAG FEATURES (ANNEX)
# =========================================================
LAG_CFG = {
    "enabled": False,  # True = enable lag-1 annex
    "lag": 1,  # lag-1
    "mode": "lag_only",  # "lag_only" or "lag_plus"
    "run_only_annex": False,  # False = also run the main model (no lag)
    "label_suffix": "ANNEX_LAG1",
}

TEAM_NAME_MAPPING = {
    "Arsenal": "Arsenal",
    "Arsenal FC": "Arsenal",
    "FC Arsenal": "Arsenal",
    "Arsenal Football Club": "Arsenal",
    "Atletico de Madrid": "Atletico de Madrid",
    "Atlético de Madrid": "Atletico de Madrid",
    "Atlético Madrid": "Atletico de Madrid",
    "Atletico Madrid": "Atletico de Madrid",
    "Ath Madrid": "Atletico de Madrid",
    "Club Atlético de Madrid S.A.D.": "Atletico de Madrid",
    "Bayern Munich": "Bayern Munich",
    "FC Bayern München": "Bayern Munich",
    "Bayern Munchen": "Bayern Munich",
    "fc-bayern-munchen": "Bayern Munich",
    "Borussia Dortmund": "Borussia Dortmund",
    "Dortmund": "Borussia Dortmund",
    "Chelsea": "Chelsea",
    "Chelsea FC": "Chelsea",
    "FC Chelsea": "Chelsea",
    "Chelsea Football Club": "Chelsea",
    "FC Barcelona": "FC Barcelona",
    "Barcelona": "FC Barcelona",
    "Futbol Club Barcelona": "FC Barcelona",
    "Inter Milan": "Inter Milan",
    "FC Internazionale Milano": "Inter Milan",
    "Inter": "Inter Milan",
    "Inter Mailand": "Inter Milan",
    "Football Club Internazionale Milano S.p.A.": "Inter Milan",
    "Juventus": "Juventus",
    "Juventus FC": "Juventus",
    "Juventus Turin": "Juventus",
    "Juventus Football Club": "Juventus",
    "Liverpool": "Liverpool",
    "Liverpool FC": "Liverpool",
    "FC Liverpool": "Liverpool",
    "Liverpool Football Club": "Liverpool",
    "Man United": "Man United",
    "Manchester United": "Man United",
    "Manchester Utd": "Man United",
    "Man Utd": "Man United",
    "manchester-united": "Man United",
    "Manchester United Football Club": "Man United",
    "Manchester City": "Manchester City",
    "Man City": "Manchester City",
    "Manchester City Football Club": "Manchester City",
    "Paris SG": "Paris SG",
    "Paris Saint-Germain": "Paris SG",
    "FC Paris Saint-Germain": "Paris SG",
    "PSG": "Paris SG",
    "Paris S-G": "Paris SG",
    "Paris Saint-Germain Football Club": "Paris SG",
    "Real Madrid": "Real Madrid",
    "Real Madrid CF": "Real Madrid",
    "real-madrid": "Real Madrid",
    "Real Madrid Club de Fútbol": "Real Madrid",
    "Tottenham Hotspur": "Tottenham Hotspur",
    "Tottenham": "Tottenham Hotspur",
    "Tottenham Hotspur FC": "Tottenham Hotspur",
    "Tottenham Hotspur Football Club": "Tottenham Hotspur",
}

# Pre-COVID baseline seasons (used for STRUCT and shock computation)
PRE_COVID_SEASONS = [2017, 2018]

# Closed-doors cutoff date (for season 2019 == 2019-2020)
COVID_CUTOFF = "2020-03-01"

# =========================================================
# 2) UTILS
# =========================================================

def _ensure_exists(p: Union[str, Path], what: str = "path") -> Path:
    """Raise a clear error if a required file/folder is missing."""
    p = Path(p)
    if not p.exists():
        raise FileNotFoundError(f"Missing {what}: {p}")
    return p

def _first_existing(candidates: Iterable[Union[str, Path]]) -> Path:
    """Return the first existing path among candidates (or the first one if none exist)."""
    cand = [Path(c) for c in candidates]
    for p in cand:
        if p.exists():
            return p
    return cand[0]

def _label_bars(ax, fmt="{:.0f}%"):
    for p in ax.patches:
        h = p.get_height()
        if np.isfinite(h) and h != 0:
            ax.annotate(
                fmt.format(h),
                (p.get_x() + p.get_width() / 2, h),
                ha="center",
                va="bottom",
                xytext=(0, 3),
                textcoords="offset points",
                fontsize=9,
            )

def debug_seasons(df: pd.DataFrame, name: str, season_col: str = "season") -> None:
    if df is None or df.empty or season_col not in df.columns:
        print(f"[{name}] seasons: <missing/empty>")
        return

    s = (
        pd.to_numeric(df[season_col], errors="coerce")
        .dropna()
        .astype(int)
        .unique()
        .tolist()
    )
    if not s:
        print(f"[{name}] seasons: <none>")
        return

    s = sorted(s)
    print(f"[{name}] seasons: min={s[0]} max={s[-1]} n={len(s)} sample={s[:3]}...{s[-3:]}")

def extract_zip_file(zip_path: Path, extract_to: Path) -> None:
    zip_path = Path(zip_path)
    if not zip_path.exists():
        print(f"[WARNING] Missing zip file: {zip_path}")
        return

    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_to)

    try:
        display_path = extract_to.relative_to(PROJECT_ROOT)
    except ValueError:
        display_path = extract_to
    print(f"[OK] Extracted {zip_path.name} -> {display_path}")

def standardize_names(df: pd.DataFrame, col_name: str) -> pd.DataFrame:
    if col_name in df.columns:
        df[col_name] = df[col_name].astype(str).replace(TEAM_NAME_MAPPING)
        df.loc[df[col_name].isin(["nan", "None"]), col_name] = np.nan
    return df

def parse_currency(val) -> float:
    if val is None:
        return 0.0
    s = str(val).strip()
    if s in {"", "-", "?", "nan", "None"}:
        return 0.0

    s = s.replace("€", "").replace("£", "").replace("$", "").replace(" ", "").lower()

    # Common suffixes: "mio"/"tsd" (DE) or "m"/"k" (EN)
    mult = 1.0
    if "mio" in s:
        mult = 1_000_000
    elif "tsd" in s:
        mult = 1_000
    elif s.endswith("m"):
        mult = 1_000_000
        s = s[:-1]
    elif s.endswith("k"):
        mult = 1_000
        s = s[:-1]

    m = re.search(r"([\d\.,]+)", s)
    if not m:
        return 0.0
    num = m.group(1)

    # Handle "10,5" vs "10.5"
    if num.count(",") == 1 and num.count(".") == 0:
        num = num.replace(",", ".")
    else:
        num = num.replace(",", "")

    try:
        return float(num) * mult
    except ValueError:
        return 0.0

def _safe_zscore(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    X = (
        df[cols]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
    )
    mean = X.mean().fillna(0.0)
    std = X.std(ddof=0).replace(0, 1.0).fillna(1.0)
    Z = (X - mean) / std
    return Z.replace([np.inf, -np.inf], 0.0).fillna(0.0)

def make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def gini_coef(x: np.ndarray) -> float:
    """Gini on values >= 0. Returns 0 if all zeros, NaN if empty."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    if np.all(x == 0):
        return 0.0
    x = np.sort(x)
    n = x.size
    cumx = np.cumsum(x)
    g = (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n
    return float(g)

def get_split_years(split_cfg: Dict[str, List[Tuple[List[int], List[int]]]]) -> List[int]:
    years = set()
    for splits in split_cfg.values():
        for tr, te in splits:
            years.update(tr)
            years.update(te)
    return sorted(years)

def filter_by_seasons(df: pd.DataFrame, seasons: List[int], season_col: str = "season") -> pd.DataFrame:
    if df is None or df.empty:
        return df
    if season_col not in df.columns:
        return df

    tmp = df.copy()
    tmp[season_col] = pd.to_numeric(tmp[season_col], errors="coerce").astype("Int64")
    tmp = tmp.dropna(subset=[season_col])
    tmp[season_col] = tmp[season_col].astype(int)
    return tmp[tmp[season_col].isin(seasons)].copy()

def add_lag_features_by_team(
    df: pd.DataFrame,
    group_col: str = "team",
    time_col: str = "season",
    cols_to_lag: Optional[List[str]] = None,
    lag: int = 1,
    drop_contemporaneous: bool = False,
) -> pd.DataFrame:
    """Adds lagged features per club (time shift). No leakage: season=t uses only season=t-lag for the same club."""
    if df is None or df.empty:
        return df

    out = df.copy()
    out[time_col] = pd.to_numeric(out[time_col], errors="coerce").astype("Int64")
    out = out.dropna(subset=[time_col]).copy()
    out[time_col] = out[time_col].astype(int)

    if cols_to_lag is None:
        exclude = {
            "season",
            "team",
            "rank_percentile",
            "league_rank",
            "points",
            "gf",
            "ga",
            "goal_difference",
            "matches_played",
            "estimated",
            "error",
        }
        cols_to_lag = [
            c
            for c in out.columns
            if (c not in exclude)
            and pd.api.types.is_numeric_dtype(out[c])
            and (not str(c).lower().startswith("report_"))
            and (not str(c).lower().endswith("_baseline"))
        ]

    out = out.sort_values([group_col, time_col]).copy()
    for c in cols_to_lag:
        out[f"{c}_lag{lag}"] = out.groupby(group_col)[c].shift(lag)

    if drop_contemporaneous:
        out = out.drop(columns=cols_to_lag, errors="ignore")

    return out

def safe_spearman(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    if y_true.size < 2:
        return np.nan
    if np.nanstd(y_true) == 0 or np.nanstd(y_pred) == 0:
        return np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        corr = spearmanr(y_true, y_pred).correlation

    return float(corr) if corr is not None else np.nan

def compute_sign_map_from_train(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    y_col: str = "rank_percentile",
) -> Dict[str, int]:
    """
    Computes a (+1/-1) sign for each numeric feature using Spearman correlation on TRAIN.
    Default: +1 if undefined/unstable.
    Returned keys match the feature names in feature_cols (including any _lagK suffix).
    """
    sign_map: Dict[str, int] = {}
    y = pd.to_numeric(train_df[y_col], errors="coerce").values

    for c in feature_cols:
        if c == "league":
            continue
        s = pd.to_numeric(train_df[c], errors="coerce").values
        mask = np.isfinite(y) & np.isfinite(s)

        if mask.sum() < 6:
            sign_map[c] = +1
            continue

        rho = safe_spearman(y[mask], s[mask])
        if rho is None or (not np.isfinite(rho)) or rho == 0:
            sign_map[c] = +1
        else:
            sign_map[c] = +1 if rho > 0 else -1

    return sign_map

def _base_feat_name(c: str) -> str:
    """Removes _lagK suffix for axis/sign mapping."""
    return re.sub(r"_lag\d+$", "", str(c))

def _axis_of_feature_v2(c: str) -> str:
    b = _base_feat_name(c)
    if b in AXIS_FEATURES["Squad"]:
        return "Squad"
    if b in AXIS_FEATURES["Finances"]:
        return "Finances"
    if b in AXIS_FEATURES["Engagement"]:
        return "Engagement"
    return "Other"

def make_walk_forward_cv_splits(df_train, season_col="season", min_train_seasons=2):
    seasons = sorted(df_train[season_col].dropna().astype(int).unique().tolist())
    df_train = df_train.reset_index(drop=True)

    splits = []
    for i in range(min_train_seasons, len(seasons)):
        train_seasons = seasons[:i]
        val_season = seasons[i]

        tr_idx = np.where(df_train[season_col].astype(int).isin(train_seasons))[0]
        va_idx = np.where(df_train[season_col].astype(int).eq(val_season))[0]

        if len(tr_idx) < 10 or len(va_idx) < 5:
            continue
        splits.append((tr_idx, va_idx))

    return splits

def keyset(df: pd.DataFrame, keys=("team", "season")) -> set:
    if df is None or df.empty:
        return set()
    return set(map(tuple, df[list(keys)].dropna().values.tolist()))

def report_merge_losses(
    df_dict: Dict[str, pd.DataFrame],
    keys=("team", "season"),
    out_path: Optional[Path] = None,
    verbose: bool = True,
):
    """
    Compares available (team,season) keys per source + the intersection.
    Outputs: n_keys, missing_vs_intersection, extra_vs_intersection.
    """
    ks = {name: keyset(df, keys) for name, df in df_dict.items()}
    inter = set.intersection(*ks.values()) if ks else set()

    rows = []
    for name, s in ks.items():
        rows.append(
            {
                "source": name,
                "n_keys": len(s),
                "missing_vs_intersection": len(inter - s),
                "extra_vs_intersection": len(s - inter),
            }
        )

    rep = pd.DataFrame(rows).sort_values("source")

    if verbose:
        print("\n[MERGE DIAG] Key coverage by source (team-season):")
        print(rep.to_string(index=False))

    for name, s in ks.items():
        missing = list(inter - s)
        if missing and verbose:
            print(f"[MERGE DIAG] {name} missing {len(missing)} keys (sample 10): {missing[:10]}")

    # Removed merge_diag_* CSV export to keep results minimal (see repo policy).

    return rep, inter

def keep_axis_features(df: pd.DataFrame, axis_name: str, keep_league: bool = False) -> pd.DataFrame:
    keep = ["team", "season"]
    if keep_league and "league" in df.columns:
        keep += ["league"]
    keep += AXIS_FEATURES.get(axis_name, [])
    keep = [c for c in keep if c in df.columns]

    out = df[keep].copy()

    # safety: remove duplicates
    if {"team", "season"}.issubset(out.columns):
        out = out.drop_duplicates(subset=["team", "season"])

    return out

def export_feature_audit(df: pd.DataFrame, name: str, out_dir: Path, keys=("team", "season"), max_unique: int = 50):
    if df is None or df.empty:
        print(f"[WARN] Feature audit skipped: {name} is empty.")
        return

    os.makedirs(out_dir, exist_ok=True)
    rows = []
    n = len(df)

    for c in df.columns:
        if c in keys:
            continue

        s = df[c]
        miss_pct = float(s.isna().mean() * 100.0)

        if pd.api.types.is_numeric_dtype(s):
            v = pd.to_numeric(s, errors="coerce")
            var = float(np.nanvar(v.values)) if np.isfinite(v).any() else 0.0
            nunique = int(pd.Series(v).nunique(dropna=True))
        else:
            var = np.nan
            nunique = int(s.nunique(dropna=True))

        rows.append(
            {
                "dataset": name,
                "feature": c,
                "dtype": str(s.dtype),
                "missing_pct": miss_pct,
                "n_unique": nunique,
                "variance": var,
                "is_constant": int(
                    (nunique <= 1)
                    or (pd.api.types.is_numeric_dtype(s) and var == 0.0)
                ),
            }
        )

    audit = pd.DataFrame(rows).sort_values(["missing_pct", "is_constant"], ascending=[False, False])
    audit.to_csv(out_dir / f"feature_audit_{name}.csv", index=False)
    print(f"[OK] Feature audit -> {out_dir / f'feature_audit_{name}.csv'}")

def _tm_table_path(tm_dir: Path, stem: str) -> Path:
    """
    Transfermarkt tables can be stored as 'clubs' (no extension) or 'clubs.csv'.
    This helper returns the first existing path, else raises a clear error.
    """
    p1 = tm_dir / stem
    p2 = tm_dir / f"{stem}.csv"
    if p1.exists():
        return p1
    if p2.exists():
        return p2
    raise FileNotFoundError(f"Missing Transfermarkt table '{stem}' (expected {p1} or {p2})")

# -------------------------
# 3) AXIS 1 — PERFORMANCE (TARGET)
# -------------------------
def process_axis1_performance(file_path: Path) -> pd.DataFrame:
    usecols = ["Division", "HomeTeam", "AwayTeam", "FTHome", "FTAway", "MatchDate"]
    df = (
        pd.read_csv(file_path, low_memory=False, usecols=usecols)
        .rename(
            columns={
                "Division": "league",
                "HomeTeam": "home_team",
                "AwayTeam": "away_team",
                "FTHome": "home_goals",
                "FTAway": "away_goals",
                "MatchDate": "match_date",
            }
        )
    )

    df["match_date"] = pd.to_datetime(df["match_date"], errors="coerce")
    df = df.dropna(subset=["match_date", "league"])

    # Season = starting year (July pivot)
    df["season"] = (
        df["match_date"]
        .dt.year.where(df["match_date"].dt.month >= 7, df["match_date"].dt.year - 1)
        .astype(int)
    )

    df = standardize_names(df, "home_team")
    df = standardize_names(df, "away_team")

    home_pts = np.where(
        df["home_goals"] > df["away_goals"],
        3,
        np.where(df["home_goals"] < df["away_goals"], 0, 1),
    )
    away_pts = np.where(
        df["away_goals"] > df["home_goals"],
        3,
        np.where(df["away_goals"] < df["home_goals"], 0, 1),
    )

    home = pd.DataFrame(
        {
            "season": df["season"],
            "league": df["league"],
            "team": df["home_team"],
            "points": home_pts,
            "gf": df["home_goals"],
            "ga": df["away_goals"],
            "matches_played": 1,
        }
    )
    away = pd.DataFrame(
        {
            "season": df["season"],
            "league": df["league"],
            "team": df["away_team"],
            "points": away_pts,
            "gf": df["away_goals"],
            "ga": df["home_goals"],
            "matches_played": 1,
        }
    )

    long_df = pd.concat([home, away], ignore_index=True)
    tbl = long_df.groupby(["season", "league", "team"], as_index=False).sum()
    tbl["goal_difference"] = tbl["gf"] - tbl["ga"]

    tbl = tbl.sort_values(
        ["season", "league", "points", "goal_difference", "gf"],
        ascending=[True, True, False, False, False],
    )
    tbl["league_rank"] = tbl.groupby(["season", "league"]).cumcount() + 1
    nteams = tbl.groupby(["season", "league"])["team"].transform("nunique")

    # Target: league percentile (champion=1.0)
    tbl["rank_percentile"] = np.where(
        nteams > 1,
        1 - (tbl["league_rank"] - 1) / (nteams - 1),
        1.0,
    )

    tbl = (
        keep_axis_features(tbl, "Performance", keep_league=True)
        if "Performance" in AXIS_FEATURES
        else tbl
    )
    return tbl

# -------------------------
# 4) AXIS 2 — SQUAD
# -------------------------
def process_axis2_squad(tm_dir: Path) -> pd.DataFrame:
    clubs = pd.read_csv(_tm_table_path(tm_dir, "clubs"), low_memory=False)
    players = pd.read_csv(_tm_table_path(tm_dir, "players"), low_memory=False)
    vals = pd.read_csv(_tm_table_path(tm_dir, "player_valuations"), low_memory=False)
    games = pd.read_csv(_tm_table_path(tm_dir, "games"), low_memory=False)
    appearances = pd.read_csv(_tm_table_path(tm_dir, "appearances"), low_memory=False)
    club_games = pd.read_csv(_tm_table_path(tm_dir, "club_games"), low_memory=False)

    clubs = standardize_names(clubs, "name")
    target_clubs_df = (
        clubs[clubs["name"].isin(TARGET_CLUBS)][["club_id", "name"]]
        .drop_duplicates()
    )

    # Base team-season (club appears in domestic league season)
    games["season"] = pd.to_numeric(games["season"], errors="coerce")
    if "competition_type" in games.columns:
        games = games[games["competition_type"] == "domestic_league"].copy()

    base_home = games.merge(
        target_clubs_df,
        left_on="home_club_id",
        right_on="club_id",
        how="inner",
    )[["season", "name"]]
    base_away = games.merge(
        target_clubs_df,
        left_on="away_club_id",
        right_on="club_id",
        how="inner",
    )[["season", "name"]]
    base = pd.concat([base_home, base_away], ignore_index=True).dropna(subset=["season"])
    base = base.drop_duplicates(subset=["season", "name"]).rename(columns={"name": "team"})
    base["season"] = base["season"].astype(int)

    # ---------- (1) MARKET VALUES ----------
    vals = vals.merge(target_clubs_df, left_on="current_club_id", right_on="club_id", how="inner")
    vals["date"] = pd.to_datetime(vals["date"], errors="coerce")
    vals = vals.dropna(subset=["date"])

    vals["season"] = vals["date"].dt.year.where(vals["date"].dt.month >= 7, vals["date"].dt.year - 1)
    vals["season"] = pd.to_numeric(vals["season"], errors="coerce").astype("Int64")
    vals = vals.sort_values("date").groupby(["name", "season", "player_id"], as_index=False).last()

    # Squad turnover (valued roster, not match appearances)
    roster = vals[["name", "season", "player_id"]].drop_duplicates().rename(columns={"name": "team"}).copy()
    prev_roster = roster.copy()
    prev_roster["season"] = prev_roster["season"] + 1
    prev_roster["was_here_prev"] = 1

    cur_roster = roster.merge(prev_roster, on=["team", "season", "player_id"], how="left")
    cur_roster["was_here_prev"] = cur_roster["was_here_prev"].fillna(0).astype(int)

    turnover = (
        cur_roster.groupby(["team", "season"])
        .agg(
            pct_returning_players_mv=("was_here_prev", "mean"),
            n_players_mv=("player_id", "nunique"),
        )
        .reset_index()
    )
    turnover["pct_new_players_mv"] = 1.0 - turnover["pct_returning_players_mv"]

    players["date_of_birth"] = pd.to_datetime(players.get("date_of_birth"), errors="coerce")
    players_subset = players[["player_id", "date_of_birth", "country_of_citizenship", "foot", "position"]].copy()
    vals = vals.merge(players_subset, on="player_id", how="left")

    vals["age"] = (vals["date"] - vals["date_of_birth"]).dt.days / 365.25

    squad_mv = (
        vals.groupby(["name", "season"])
        .agg(
            squad_size=("player_id", "nunique"),
            total_mv=("market_value_in_eur", "sum"),
            avg_mv=("market_value_in_eur", "mean"),
            avg_age=("age", "mean"),
            std_age=("age", "std"),
            num_nationalities=("country_of_citizenship", "nunique"),
        )
        .reset_index()
        .rename(columns={"name": "team"})
    )
    squad_mv["season"] = pd.to_numeric(squad_mv["season"], errors="coerce").astype("Int64")
    squad_mv["log_total_mv"] = np.log1p(pd.to_numeric(squad_mv["total_mv"], errors="coerce").clip(lower=0))
    squad_mv["log_avg_mv"] = np.log1p(pd.to_numeric(squad_mv["avg_mv"], errors="coerce").clip(lower=0))
    squad_mv = squad_mv.drop(columns=["total_mv", "avg_mv"], errors="ignore")

    def _top3_share(s: pd.Series) -> float:
        x = pd.to_numeric(s, errors="coerce").fillna(0.0).values
        tot = x.sum()
        if tot <= 0:
            return 0.0
        top3 = np.sort(x)[-3:].sum()
        return float(top3 / tot)

    mv_extra = (
        vals.groupby(["name", "season"])
        .agg(
            top3_mv_share=("market_value_in_eur", _top3_share),
            gini_mv=("market_value_in_eur", lambda s: gini_coef(pd.to_numeric(s, errors="coerce").fillna(0.0).values)),
        )
        .reset_index()
        .rename(columns={"name": "team"})
    )
    mv_extra["season"] = pd.to_numeric(mv_extra["season"], errors="coerce").astype("Int64")

    # ---------- (2) MINUTES (compute internally, but DO NOT export total_minutes / top11) ----------
    g_season = games[["game_id", "season"]].copy()
    g_season["season"] = pd.to_numeric(g_season["season"], errors="coerce").astype("Int64")

    app = appearances.merge(g_season, on="game_id", how="left").dropna(subset=["season"])
    app["season"] = app["season"].astype(int)
    app = (
        app.merge(target_clubs_df, left_on="player_club_id", right_on="club_id", how="inner")
        .rename(columns={"name": "team"})
    )

    mins_player = app.groupby(["team", "season", "player_id"], as_index=False)["minutes_played"].sum()
    mins_player["minutes_played"] = pd.to_numeric(mins_player["minutes_played"], errors="coerce").fillna(0)
    mins_player = mins_player[mins_player["minutes_played"] > 0].copy()

    mins_agg = (
        mins_player.groupby(["team", "season"])
        .agg(
            total_minutes=("minutes_played", "sum"),
            used_players=("player_id", "nunique"),
        )
        .reset_index()
    )

    thr = (
        mins_player.assign(
            ge3150=(mins_player["minutes_played"] >= 3150).astype(int),
            ge1800=(mins_player["minutes_played"] >= 1800).astype(int),
        )
        .groupby(["team", "season"])
        .agg(players_3150=("ge3150", "sum"), players_1800=("ge1800", "sum"))
        .reset_index()
    )

    mins_features = mins_agg.merge(thr, on=["team", "season"], how="left")
    mins_features["avg_minutes_per_used_player"] = mins_features["total_minutes"] / mins_features["used_players"].replace(0, np.nan)

    # Herfindahl concentration of minutes (requires total_minutes internally)
    tmp = mins_player.merge(mins_agg[["team", "season", "total_minutes"]], on=["team", "season"], how="left")
    tmp["share_minutes"] = tmp["minutes_played"] / tmp["total_minutes"].replace(0, np.nan)

    herf = (
        tmp.groupby(["team", "season"])
        .agg(
            herfindahl_minutes=("share_minutes", lambda s: float(np.nansum((pd.to_numeric(s, errors="coerce").fillna(0.0).values) ** 2)))
        )
        .reset_index()
    )

    # % minutes by position
    pos = mins_player.merge(players_subset[["player_id", "position", "date_of_birth"]], on="player_id", how="left")
    pos["position"] = pos["position"].astype(str).str.strip()
    pos_sum = pos.groupby(["team", "season", "position"], as_index=False)["minutes_played"].sum()

    pos_piv = pos_sum.pivot_table(
        index=["team", "season"],
        columns="position",
        values="minutes_played",
        aggfunc="sum",
        fill_value=0.0,
    )
    total_m = pos_piv.sum(axis=1).replace(0, np.nan)
    pos_pct = (pos_piv.div(total_m, axis=0) * 100.0).fillna(0.0).reset_index()

    for col, newcol in [
        ("Goalkeeper", "pct_minutes_GK"),
        ("Defender", "pct_minutes_DEF"),
        ("Midfield", "pct_minutes_MID"),
        ("Attack", "pct_minutes_ATT"),
    ]:
        pos_pct[newcol] = pos_pct[col] if col in pos_pct.columns else 0.0

    pos_pct = pos_pct[["team", "season", "pct_minutes_GK", "pct_minutes_DEF", "pct_minutes_MID", "pct_minutes_ATT"]].copy()

    # % minutes U23 and 30+ season_end
    season_end = pd.to_datetime((pos["season"] + 1).astype(str) + "-06-30", errors="coerce")
    dob = pd.to_datetime(pos["date_of_birth"], errors="coerce")
    pos["age_season_end"] = (season_end - dob).dt.days / 365.25

    age_grp = pos.merge(mins_agg[["team", "season", "total_minutes"]], on=["team", "season"], how="left")
    age_grp["is_u23"] = (age_grp["age_season_end"] < 23).astype(int)
    age_grp["is_30p"] = (age_grp["age_season_end"] >= 30).astype(int)

    def _sum_where(df, flag):
        return df.loc[df[flag] == 1].groupby(["team", "season"])["minutes_played"].sum()

    u23 = _sum_where(age_grp, "is_u23")
    p30 = _sum_where(age_grp, "is_30p")
    totm = age_grp.groupby(["team", "season"])["total_minutes"].first()

    age_out = (
        pd.DataFrame(
            {
                "pct_minutes_U23": (u23 / totm.replace(0, np.nan) * 100.0),
                "pct_minutes_30plus": (p30 / totm.replace(0, np.nan) * 100.0),
            }
        )
        .fillna(0.0)
        .reset_index()
    )

    # continuity_minutes_share
    prev = mins_player[["team", "season", "player_id"]].drop_duplicates().copy()
    prev["season"] = prev["season"] + 1
    prev["played_prev"] = 1

    cur = mins_player.merge(prev, on=["team", "season", "player_id"], how="left")
    cur["played_prev"] = cur["played_prev"].fillna(0).astype(int)

    cur = cur.merge(mins_agg[["team", "season", "total_minutes"]], on=["team", "season"], how="left")
    cont_val = cur[cur["played_prev"] == 1].groupby(["team", "season"])["minutes_played"].sum()
    total_val = cur.groupby(["team", "season"])["total_minutes"].first()

    cont = (
        pd.DataFrame({"continuity_minutes_share": (cont_val / total_val.replace(0, np.nan))})
        .fillna(0.0)
        .reset_index()
    )

    # ---------- (3) FOOTEDNESS ----------
    foot_df = (
        mins_player[["team", "season", "player_id"]]
        .drop_duplicates()
        .merge(players_subset[["player_id", "foot"]], on="player_id", how="left")
    )
    foot_df["foot"] = foot_df["foot"].astype(str).str.lower()
    foot_df = foot_df[foot_df["foot"].isin(["left", "right", "both"])].copy()

    foot_counts = foot_df.groupby(["team", "season"])["foot"].value_counts().unstack(fill_value=0).reset_index()
    foot_counts = foot_counts.reindex(columns=["team", "season", "left", "right", "both"], fill_value=0)

    known = foot_counts[["left", "right", "both"]].sum(axis=1).replace(0, np.nan)
    foot_counts["pct_left_foot"] = foot_counts["left"] / known * 100.0
    foot_counts["pct_right_foot"] = foot_counts["right"] / known * 100.0
    foot_counts["pct_both_foot"] = foot_counts["both"] / known * 100.0

    foot_pcts = foot_counts[["team", "season", "pct_left_foot", "pct_right_foot", "pct_both_foot"]].copy()
    foot_pcts[["pct_left_foot", "pct_right_foot", "pct_both_foot"]] = foot_pcts[["pct_left_foot", "pct_right_foot", "pct_both_foot"]].fillna(0.0)

    # ---------- (4) MANAGERS (remove manager_entropy from exported features) ----------
    cg = club_games.merge(g_season, on="game_id", how="left").dropna(subset=["season"])
    cg["season"] = cg["season"].astype(int)
    cg = cg.merge(target_clubs_df, on="club_id", how="inner").rename(columns={"name": "team"})

    manager_col = (
        "own_manager_name" if "own_manager_name" in cg.columns else
        ("manager_name" if "manager_name" in cg.columns else None)
    )

    if manager_col is None:
        n_mgr = base[["team", "season"]].copy()
        n_mgr["n_managers"] = np.nan
        n_mgr["manager_change_flag"] = np.nan

        mgr_stab = base[["team", "season"]].copy()
        mgr_stab["manager_primary_share"] = np.nan
    else:
        n_mgr = (
            cg.groupby(["team", "season"])[manager_col]
            .nunique(dropna=True)
            .reset_index()
            .rename(columns={manager_col: "n_managers"})
        )
        n_mgr["manager_change_flag"] = (n_mgr["n_managers"].fillna(0) > 1).astype(int)

        mgr_counts = (
            cg.groupby(["team", "season", manager_col])
            .size()
            .reset_index(name="n_games")
        )
        tot = mgr_counts.groupby(["team", "season"])["n_games"].sum().reset_index(name="n_total_games")
        mgr_counts = mgr_counts.merge(tot, on=["team", "season"], how="left")
        mgr_counts["p"] = mgr_counts["n_games"] / mgr_counts["n_total_games"].replace(0, np.nan)

        primary = (
            mgr_counts.sort_values(["team", "season", "p"], ascending=[True, True, False])
            .groupby(["team", "season"], as_index=False)
            .first()[["team", "season", "p"]]
            .rename(columns={"p": "manager_primary_share"})
        )
        mgr_stab = primary

    # ---------- (5) FINAL MERGE ----------
    out = base.merge(squad_mv, on=["team", "season"], how="left")
    out = out.merge(mv_extra, on=["team", "season"], how="left")

    # Export only the requested minutes features (no total_minutes / no top11)
    out = out.merge(
        mins_features[["team", "season", "used_players", "avg_minutes_per_used_player", "players_3150", "players_1800"]],
        on=["team", "season"],
        how="left",
    )
    out = out.merge(herf, on=["team", "season"], how="left")
    out = out.merge(pos_pct, on=["team", "season"], how="left")
    out = out.merge(age_out, on=["team", "season"], how="left")
    out = out.merge(cont, on=["team", "season"], how="left")
    out = out.merge(foot_pcts, on=["team", "season"], how="left")
    out = out.merge(n_mgr, on=["team", "season"], how="left")
    out = out.merge(mgr_stab, on=["team", "season"], how="left")
    out = out.merge(turnover, on=["team", "season"], how="left")

    out["season"] = pd.to_numeric(out["season"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["season"]).copy()
    out["season"] = out["season"].astype(int)

    dups = out.duplicated(subset=["team", "season"]).sum()
    if dups:
        print(f"[WARN] process_axis2_squad duplicates for team-season: {dups}")
    out = out.drop_duplicates(subset=["team", "season"])

    out = keep_axis_features(out, "Squad", keep_league=False)
    return out


# -------------------------
# 5) AXIS 3 — FINANCES (+ revenues)
# -------------------------
def process_axis3_revenues(revenues_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(revenues_csv, low_memory=False)
    df = standardize_names(df, "team")
    df["season"] = pd.to_numeric(df["season"], errors="coerce").astype("Int64")

    if "revenue_eur" not in df.columns:
        if "revenue_m_eur" in df.columns:
            df["revenue_eur"] = pd.to_numeric(df["revenue_m_eur"], errors="coerce") * 1_000_000
        else:
            df["revenue_eur"] = np.nan

    df["revenue_eur"] = pd.to_numeric(df["revenue_eur"], errors="coerce")
    if "log_revenue" not in df.columns:
        df["log_revenue"] = np.log1p(df["revenue_eur"].clip(lower=0))

    df = df[df["team"].isin(TARGET_CLUBS)].copy()
    df = df.dropna(subset=["season"]).copy()
    df["season"] = df["season"].astype(int)
    return df[["season", "team", "revenue_eur", "log_revenue"]]

def process_axis3_finances(transfers_file: Path, revenues_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(transfers_file, low_memory=False)

    season_col = "Performance_Year" if "Performance_Year" in df.columns else "Transfer_Window"
    df["season"] = pd.to_numeric(df[season_col], errors="coerce")

    df["fee_clean"] = df["Transfer_Fee"].apply(parse_currency).astype(float)
    df["age_num"] = pd.to_numeric(df.get("Age"), errors="coerce")

    df = df.dropna(subset=["season"]).copy()
    df["season"] = df["season"].astype(int)

    df = standardize_names(df, "Club_Joined")
    df = standardize_names(df, "Club_Left")

    in_df = df[df["Club_Joined"].isin(TARGET_CLUBS)].copy()
    in_df["is_free"] = (in_df["fee_clean"].fillna(0.0) == 0.0).astype(int)

    # NOTE: removed max_fee_in + per-transfer metrics by request
    spend = (
        in_df.groupby(["season", "Club_Joined"])
        .agg(
            spending=("fee_clean", "sum"),
            n_in_transfers=("fee_clean", "size"),
            pct_free_in=("is_free", "mean"),
            avg_fee_in=("fee_clean", "mean"),
            avg_age_in=("age_num", "mean"),
        )
        .reset_index()
        .rename(columns={"Club_Joined": "team"})
    )

    out_df = df[df["Club_Left"].isin(TARGET_CLUBS)].copy()
    out_df["is_free"] = (out_df["fee_clean"].fillna(0.0) == 0.0).astype(int)

    # NOTE: removed max_fee_out + per-transfer metrics by request
    income = (
        out_df.groupby(["season", "Club_Left"])
        .agg(
            income=("fee_clean", "sum"),
            n_out_transfers=("fee_clean", "size"),
            pct_free_out=("is_free", "mean"),
            avg_fee_out=("fee_clean", "mean"),
            avg_age_out=("age_num", "mean"),
        )
        .reset_index()
        .rename(columns={"Club_Left": "team"})
    )

    fin = pd.merge(spend, income, on=["season", "team"], how="outer").fillna(0.0)
    fin["net_spend"] = fin["spending"] - fin["income"]

    for col in ["spending", "income", "net_spend"]:
        fin[f"log_{col}"] = np.log1p(fin[col].clip(lower=0))

    fin = fin.merge(process_axis3_revenues(revenues_csv), on=["season", "team"], how="left")

    # Ratios vs revenue (cross-club comparability)
    rev = fin["revenue_eur"].replace(0, np.nan)
    fin["spending_to_revenue"] = fin["spending"] / rev
    fin["income_to_revenue"] = fin["income"] / rev
    fin["net_spend_to_revenue"] = fin["net_spend"] / rev

    fin = fin.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    fin["season"] = pd.to_numeric(fin["season"], errors="coerce").astype("Int64")
    fin = fin.dropna(subset=["season"]).copy()
    fin["season"] = fin["season"].astype(int)

    fin = keep_axis_features(fin, "Finances", keep_league=False)
    return fin


# -------------------------
# 6) AXIS 4 — ENGAGEMENT (STRUCT vs REAL)
# -------------------------
def process_axis4_engagement_covid_safe(
    games_file: Path,
    clubs_file: Path,
    social_csv: Path,
    covid_threshold: float = 0.20,
    domestic_only: bool = True,
    soldout_thr: float = 0.95,
    mode: str = "struct",
    covid_cutoff: str = COVID_CUTOFF,
    pre_covid_seasons: List[int] = PRE_COVID_SEASONS,
    min_season: Optional[int] = None,
    max_season: Optional[int] = None,
    return_full: bool = True,
) -> pd.DataFrame:
    assert mode in {"struct", "observed"}, "mode must be 'struct' or 'observed'"

    games = pd.read_csv(games_file, low_memory=False)
    clubs = pd.read_csv(clubs_file, low_memory=False)
    clubs = standardize_names(clubs, "name")

    # stadium_seats is used internally to compute fill rates, but will not be exported as a feature
    target_clubs = clubs[clubs["name"].isin(TARGET_CLUBS)][["club_id", "name", "stadium_seats"]].drop_duplicates()

    g = (
        games.merge(target_clubs, left_on="home_club_id", right_on="club_id", how="inner")
        .rename(columns={"name": "team"})
    )

    g["attendance"] = pd.to_numeric(g["attendance"], errors="coerce")
    g["attendance_raw"] = g["attendance"].copy()

    g["season"] = pd.to_numeric(g["season"], errors="coerce").astype("Int64")

    if "date" in g.columns:
        g["date"] = pd.to_datetime(g["date"], errors="coerce")
    else:
        g["date"] = pd.NaT

    if domestic_only and "competition_type" in g.columns:
        g = g[g["competition_type"] == "domestic_league"].copy()

    g["season"] = g["season"].astype(int)
    if (min_season is not None) and (max_season is not None):
        g = g[g["season"].astype(int).between(min_season, max_season)].copy()

    cutoff = pd.Timestamp(covid_cutoff)
    covid_window = g["season"].astype(int).isin([2019, 2020])

    raw_closed = (g["attendance_raw"].isna() | (g["attendance_raw"].fillna(0) == 0))

    if g["date"].notna().any():
        mask_2019_from_cutoff = (g["season"].astype(int) == 2019) & (g["date"] >= cutoff)
        mask_2020_all = (g["season"].astype(int) == 2020)
        policy_window = mask_2019_from_cutoff | mask_2020_all
    else:
        policy_window = covid_window

    g["closed_doors_policy"] = (raw_closed & policy_window).astype(int)

    g["attendance_fixed"] = g["attendance"].copy()
    mask_closed_policy = policy_window & raw_closed

    g["attendance_raw_report"] = g["attendance_raw"].copy()
    g.loc[mask_closed_policy & g["attendance_raw_report"].isna(), "attendance_raw_report"] = 0.0
    g.loc[mask_closed_policy & g["attendance_fixed"].isna(), "attendance_fixed"] = 0.0

    g["attendance"] = g["attendance_fixed"]

    season_stats = (
        g.groupby("season")
        .agg(pct_zero_or_nan=("attendance", lambda s: float(np.mean(s.isna() | (s.fillna(0) == 0)))))
        .reset_index()
    )
    covid_seasons = set(
        season_stats.loc[season_stats["pct_zero_or_nan"] >= covid_threshold, "season"]
        .dropna()
        .astype(int)
        .tolist()
    )

    print(f"[INFO] ({mode}) COVID-like seasons (threshold={covid_threshold:.0%}): {sorted(covid_seasons)}")
    if mode == "struct":
        print("[HANDLING] STRUCT: attendance/fill/soldout/missing are adjusted using pre-COVID baselines when policy_share>0.")
    else:
        print("[HANDLING] OBSERVED: uses observed attendance/fill/soldout/missing (no baseline adjustment).")
    print("[NOTE] COVID-like seasons are flagged for interpretation/sensitivity; split remains time-ordered (no leakage).")

    g["closed_raw_flag"] = (g["attendance_raw"].isna() | (g["attendance_raw"].fillna(0) == 0)).astype(int)
    g["attendance_is_missing"] = (g["attendance"].isna() | (g["attendance"].fillna(0) == 0)).astype(int)

    g["fill_rate_game"] = g["attendance"] / g["stadium_seats"].replace(0, np.nan)
    g["soldout_game"] = (g["fill_rate_game"] >= soldout_thr).astype(int)

    # NOTE: removed attendance std and fill_rate std entirely (raw + used)
    att = (
        g.groupby(["season", "team"])
        .agg(
            avg_attendance=("attendance", "mean"),
            pct_attendance_missing=("attendance_is_missing", "mean"),
            avg_fill_rate=("fill_rate_game", "mean"),
            soldout_rate=("soldout_game", "mean"),
            stadium_seats=("stadium_seats", "first"),
            n_home_games_used=("fill_rate_game", "size"),
            report_policy_share=("closed_doors_policy", "mean"),
            report_closed_raw_share=("closed_raw_flag", "mean"),
            report_avg_attendance_raw=("attendance_raw_report", "mean"),
        )
        .reset_index()
    )

    att["log_stadium_seats"] = np.log1p(
        pd.to_numeric(att["stadium_seats"], errors="coerce").fillna(0.0).clip(lower=0)
    )
    att["covid_season"] = att["season"].astype(int).isin(covid_seasons).astype(int)

    # Pre-COVID baselines (no time leakage)
    baseline_cols = ["avg_attendance", "pct_attendance_missing", "avg_fill_rate", "soldout_rate"]
    base_src = att[att["season"].astype(int).isin(pre_covid_seasons)].copy()

    baseline = base_src.groupby("team")[baseline_cols].mean().reset_index()
    baseline = baseline.rename(columns={c: f"{c}_baseline" for c in baseline_cols})

    att = att.merge(baseline, on="team", how="left")
    for c in baseline_cols:
        att[f"{c}_baseline"] = att[f"{c}_baseline"].fillna(att[c])

    att["avg_fill_rate_baseline"] = att["avg_fill_rate_baseline"].replace(0, np.nan).fillna(att["avg_fill_rate"])
    att["avg_attendance_baseline"] = att["avg_attendance_baseline"].fillna(att["avg_attendance"])

    # STRUCT vs OBSERVED usable model features
    p = att["report_policy_share"].clip(0, 1).fillna(0.0)
    if mode == "struct":
        att["avg_attendance_used"] = (1 - p) * att["avg_attendance"] + p * att["avg_attendance_baseline"]
        att["fill_rate_used"] = (1 - p) * att["avg_fill_rate"] + p * att["avg_fill_rate_baseline"]
        att["soldout_rate_used"] = (1 - p) * att["soldout_rate"] + p * att["soldout_rate_baseline"]
        att["missing_rate_used"] = (1 - p) * att["pct_attendance_missing"] + p * att["pct_attendance_missing_baseline"]
    else:
        att["avg_attendance_used"] = att["avg_attendance"].fillna(0.0)
        att["fill_rate_used"] = att["avg_fill_rate"].fillna(0.0)
        att["soldout_rate_used"] = att["soldout_rate"].fillna(0.0)
        att["missing_rate_used"] = att["pct_attendance_missing"].fillna(0.0)

    att["capacity_ratio_vs_baseline"] = att["avg_fill_rate"] / att["avg_fill_rate_baseline"].replace(0, np.nan)

    shock_season_ok = ~att["season"].astype(int).isin(pre_covid_seasons)
    shock_condition = (
        (att["report_policy_share"] > 0)
        | (att["covid_season"] == 1)
        | (att["capacity_ratio_vs_baseline"] < 0.95)
    )
    mask_shock = shock_season_ok & shock_condition

    att["attendance_shock"] = 0.0
    att.loc[mask_shock, "attendance_shock"] = (
        (att.loc[mask_shock, "avg_attendance_baseline"] - att.loc[mask_shock, "avg_attendance"])
        .clip(lower=0)
        .fillna(0.0)
    )

    att["fill_rate_shock"] = 0.0
    att.loc[mask_shock, "fill_rate_shock"] = (
        (att.loc[mask_shock, "avg_fill_rate_baseline"] - att.loc[mask_shock, "avg_fill_rate"])
        .clip(lower=0)
        .fillna(0.0)
    )

    # Social
    social = pd.read_csv(social_csv, low_memory=False)
    social = standardize_names(social, "team")
    social["season"] = pd.to_numeric(social["season"], errors="coerce").astype("Int64")
    social["total_social_m"] = pd.to_numeric(social["total_social_m"], errors="coerce")

    social = social.rename(columns={"total_social_m": "followers_total_m"})
    social["log_followers_total"] = np.log1p((social["followers_total_m"].clip(lower=0)) * 1_000_000)
    social = social[social["team"].isin(TARGET_CLUBS)][
        ["season", "team", "followers_total_m", "log_followers_total"]
    ].copy()
    social = social.dropna(subset=["season"]).copy()
    social["season"] = social["season"].astype(int)

    out = att.merge(social, on=["season", "team"], how="left").sort_values(["team", "season"]).copy()
    out["followers_yoy_abs"] = out.groupby("team")["followers_total_m"].diff()
    out["followers_yoy_pct"] = out["followers_yoy_abs"] / out.groupby("team")["followers_total_m"].shift(1).replace(0, np.nan)
    out["followers_yoy_abs"] = out["followers_yoy_abs"].fillna(0.0)
    out["followers_yoy_pct"] = out["followers_yoy_pct"].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # Drop stadium_seats from exported features (requested)
    out = out.drop(columns=["stadium_seats"], errors="ignore")

    out["season"] = pd.to_numeric(out["season"], errors="coerce").astype("Int64")
    out = out.dropna(subset=["season"]).copy()
    out["season"] = out["season"].astype(int)

    out_full = out.copy()
    out_model = keep_axis_features(out_full, "Engagement", keep_league=False)
    return out_full if return_full else out_model
