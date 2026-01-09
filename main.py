
from pathlib import Path
import io
from contextlib import redirect_stdout, nullcontext
import warnings
import numpy as np
import pandas as pd
import os

SEED = int(os.environ.get("SEED", "42"))

warnings.filterwarnings(
    "ignore",
    message="`sklearn.utils.parallel.delayed` should be used with `sklearn.utils.parallel.Parallel`.*",
    category=UserWarning,
)

from src.data_loader import (
    extract_zip_file,
    _ensure_exists,
    _first_existing,
    _tm_table_path,
    process_axis1_performance,
    process_axis2_squad,
    process_axis3_finances,
    process_axis4_engagement_covid_safe,
    keep_axis_features,
    filter_by_seasons,
    debug_seasons,
    get_split_years,
    report_merge_losses,
    SPLIT_CFG,
    LAG_CFG,
    COVID_CUTOFF,
    PRE_COVID_SEASONS,
    TARGET_CLUBS,
    PLOT_CFG,
    _axis_of_feature_v2,
    add_lag_features_by_team,  )

from src.models import (
    rolling_backtest,
    build_feature_lists,
    compare_struct_real,  
    AXIS_ROWS,
    CLUB_SCORES_BY_MODE,
    IMPS_BY_MODE_SPLIT,)

from src.evaluation import (
    plot_axis_compare_struct_real,
    plot_axis_correlation_struct_vs_real,
    plot_top_drivers_struct_vs_real,
    plot_covid_proof,
    plot_covid_proof_by_club,
    plot_driver_stability,
    plot_covid_heatmap_ratio_vs_baseline,
    driver_stability_table,
    plot_actual_vs_estimated_struct_vs_real,)

def main():
    np.random.seed(SEED)

    PROJECT_ROOT = Path(__file__).resolve().parent   # if main.py is at the repo root
    RAW_DIR = PROJECT_ROOT / "data" / "raw"
    out_dir = PROJECT_ROOT / "results"

    os.makedirs(out_dir, exist_ok=True)
    clean_results = os.environ.get("CLEAN_RESULTS", "1").lower() in {"1", "true", "yes"}
    if clean_results:
        import shutil

        for sub in ["Figures", "Reports", "Data", "Debug"]:
            p = out_dir / sub
            if p.exists():
                shutil.rmtree(p, ignore_errors=True)
        for f in out_dir.iterdir():
            if f.is_file():
                try:
                    f.unlink()
                except Exception as e:
                    print(f"[WARN] Could not delete {f.name}: {e}")

    REVENUES_CSV = RAW_DIR / "revenues_clubs.csv"
    SOCIAL_CSV = RAW_DIR / "social_media_total_followers.csv"

    paths = {
    "perf": RAW_DIR / "kagglezip1",
    "players": RAW_DIR / "kagglezip2",
    "finances": RAW_DIR / "kagglezip3",}

    # Keep OFFICIAL + STRUCT vs REAL only (robustness via COVID-adjusted engagement).
    run_annex_no_league = False
    run_rolling = bool(PLOT_CFG.get("rolling_stability", False))
    run_lag_annex = False

    quiet_logs = os.environ.get("QUIET_LOGS", "0").lower() in {"1", "true", "yes"}

    def _quiet_ctx():
        return redirect_stdout(io.StringIO()) if quiet_logs else nullcontext()

    # --- Extraction
    if not (paths["perf"] / "Matches.csv").exists():
        extract_zip_file(str(RAW_DIR / "kagglezip1.zip"), paths["perf"])
    else:
        print("[OK] Extracted kagglezip1.zip -> data/raw/kagglezip1")

    if not (paths["finances"] / "All_Trans_2000_2024.csv").exists():
        extract_zip_file(str(RAW_DIR / "kagglezip3.zip"), paths["finances"])
    else:
        print("[OK] Extracted kagglezip3.zip -> data/raw/kagglezip3")

    if not (paths["players"] / "games.csv").exists() and not (paths["players"] / "dcereijo-player-scores" / "games.csv").exists():
        extract_zip_file(str(RAW_DIR / "kagglezip2.zip"), paths["players"])
    else:
        print("[OK] Extracted kagglezip2.zip -> data/raw/kagglezip2")

    perf_file = _ensure_exists(paths["perf"] / "Matches.csv", "performance file (Matches.csv)")
    players_dir = _first_existing([paths["players"] / "dcereijo-player-scores", paths["players"]])
    players_dir = _ensure_exists(players_dir, "player-scores folder")

    transfers_file = _first_existing([
        paths["finances"] / "All_Trans_2000_2024.csv",
        PROJECT_ROOT / "All_Trans_2000_2024.csv"
    ])
    transfers_file = _ensure_exists(transfers_file, "transfers file (All_Trans_2000_2024.csv)")

    show_figs = bool(PLOT_CFG.get("show_figs", True))
    save_figs = bool(PLOT_CFG.get("save_figs", True))

    split_years = get_split_years(SPLIT_CFG)
    min_season, max_season = min(split_years), max(split_years)

    official_splits = SPLIT_CFG["OFFICIAL"]
    rolling_splits = SPLIT_CFG["ROLLING"]

    # --- Axes 1-3
    df1 = process_axis1_performance(perf_file)
    df2 = process_axis2_squad(players_dir)
    df3 = process_axis3_finances(transfers_file, REVENUES_CSV)

    df1 = filter_by_seasons(df1, split_years)
    df2 = filter_by_seasons(df2, split_years)
    df3 = filter_by_seasons(df3, split_years)

    debug_seasons(df1, "AXIS1 perf")
    debug_seasons(df2, "AXIS2 squad")
    debug_seasons(df3, "AXIS3 finances")

    # --- Axis 4 paths: ensure games/clubs (csv or no extension)
    games_path = _tm_table_path(players_dir, "games")
    clubs_path = _tm_table_path(players_dir, "clubs")

    df4_struct_full = process_axis4_engagement_covid_safe(
        games_path,
        clubs_path,
        SOCIAL_CSV,
        covid_threshold=0.20,
        mode="struct",
        covid_cutoff=COVID_CUTOFF,
        pre_covid_seasons=PRE_COVID_SEASONS,
        min_season=min_season,
        max_season=max_season,
        return_full=True,
    )

    df4_real_full = process_axis4_engagement_covid_safe(
        games_path,
        clubs_path,
        SOCIAL_CSV,
        covid_threshold=0.20,
        mode="observed",
        covid_cutoff=COVID_CUTOFF,
        pre_covid_seasons=PRE_COVID_SEASONS,
        min_season=min_season,
        max_season=max_season,
        return_full=True,
    )

    df4_struct_full = filter_by_seasons(df4_struct_full, split_years)
    df4_real_full = filter_by_seasons(df4_real_full, split_years)
    debug_seasons(df4_struct_full, "AXIS4 engagement (STRUCT)")
    debug_seasons(df4_real_full, "AXIS4 engagement (REAL)")

    df4_struct = keep_axis_features(df4_struct_full, "Engagement", keep_league=False)
    df4_real = keep_axis_features(df4_real_full, "Engagement", keep_league=False)

    rolling_imps_by_mode = {}
    official_metrics_by_mode = {}

    for mode_name, df4 in [
        ("STRUCT (no-Covid baseline)", df4_struct),
        ("REAL (observed attendance)", df4_real),
    ]:
        if quiet_logs:
            labels = ["OFFICIAL"]
            if run_annex_no_league:
                labels.append("ANNEX_NO_LEAGUE")
            if run_rolling:
                labels.append("ROLLING")
            if run_lag_annex:
                labels.append("LAG_ANNEX")
            print(f"\n[RUN] {mode_name} ({'/'.join(labels)})")

        report_merge_losses(
            {"axis1_perf": df1, "axis2_squad": df2, "axis3_fin": df3, "axis4_eng": df4},
            keys=("team", "season"),
            out_path=None,
            verbose=False,
        )

        panel = (
            df1.merge(df2, on=["team", "season"], how="inner")
            .merge(df3, on=["team", "season"], how="inner")
            .merge(df4, on=["team", "season"], how="inner")
        ).drop_duplicates(subset=["team", "season"]).copy()

        panel = filter_by_seasons(panel, split_years)
        train_years, test_years = official_splits[0]
        counts = panel.groupby("season")["team"].nunique()
        expected = set(TARGET_CLUBS)

        def _counts_str(seasons):
            return ", ".join(f"{s}={int(counts.get(int(s), 0))}" for s in seasons)

        print(
            f"[CHECK] {mode_name}: TRAIN seasons clubs (expected {len(TARGET_CLUBS)}): "
            f"{_counts_str(train_years)}"
        )
        print(
            f"[CHECK] {mode_name}: TEST seasons clubs (expected {len(TARGET_CLUBS)}): "
            f"{_counts_str(test_years)}"
        )

        for s in list(train_years) + list(test_years):
            clubs_s = set(panel.loc[panel["season"] == int(s), "team"].dropna().unique().tolist())
            missing = sorted(expected - clubs_s)
            if missing:
                print(f"[CHECK] {mode_name}: season {s} missing clubs: {missing}")

        # Optional lag annex
        panel_lag = None
        if LAG_CFG.get("enabled", False):
            lag = int(LAG_CFG.get("lag", 1))
            lag_mode = str(LAG_CFG.get("mode", "lag_only")).lower()
            num_cols_tmp, _ = build_feature_lists(panel)  # returns (num, cat)
            panel_lag = add_lag_features_by_team(
                panel,
                group_col="team",
                time_col="season",
                cols_to_lag=num_cols_tmp,
                lag=lag,
                drop_contemporaneous=(lag_mode == "lag_only"),
            )

        if not LAG_CFG.get("run_only_annex", False):
            with _quiet_ctx():
                metrics_official, _ = rolling_backtest(
                    panel, mode_name, splits=official_splits, label="OFFICIAL", include_league=True
                )
                official_metrics_by_mode[mode_name] = metrics_official
                if run_annex_no_league:
                    rolling_backtest(panel, mode_name, splits=official_splits, label="ANNEX_NO_LEAGUE", include_league=False)
                if run_rolling:
                    _, imps_roll = rolling_backtest(panel, mode_name, splits=rolling_splits, label="ROLLING", include_league=True)
                    rolling_imps_by_mode[mode_name] = imps_roll

        if panel_lag is not None and run_lag_annex:
            annex_label = f"{LAG_CFG.get('label_suffix','ANNEX_LAG')}_{LAG_CFG.get('mode','lag_only')}"
            with _quiet_ctx():
                rolling_backtest(panel_lag, mode_name, splits=official_splits, label=annex_label, include_league=True)

    # Comparaison STRUCT vs REAL (OFFICIAL)
    official_test_season = official_splits[0][1][0]
    compare_struct_real(season=official_test_season, split_label="OFFICIAL", out_dir=out_dir)

    # ==========================
    # FINAL REPORT FIGURES (PACK)
    # ==========================
    print("\n=== REPORT FIGURES (PACK) ===")

    axis_rows_official = [r for r in AXIS_ROWS if r.get("label") == "OFFICIAL"]
    axis_rows_rolling = [r for r in AXIS_ROWS if r.get("label") == "ROLLING"]

    def _max_y(rows):
        df = pd.DataFrame(rows)
        if df.empty:
            return 0.0
        cols = [c for c in ["Squad_pct", "Finances_pct", "Engagement_pct"] if c in df.columns]
        if not cols:
            return 0.0
        return float(np.nanmax(df[cols].to_numpy()))

    ymax_global = max(_max_y(axis_rows_official), _max_y(axis_rows_rolling))
    ymax_global = max(10.0, ymax_global * 1.15)

    split_label = "OFFICIAL"
    key_struct = ("STRUCT (no-Covid baseline)", int(official_test_season), split_label)
    key_real = ("REAL (observed attendance)", int(official_test_season), split_label)

    if PLOT_CFG.get("axis_struct_vs_real", True):
        plot_axis_compare_struct_real(
            axis_rows_official,
            title="Axis importance — STRUCT vs REAL",
            subtitle="OFFICIAL split | higher = more explanatory",
            savepath=(out_dir / "FIG_axis_struct_vs_real_OFFICIAL.png") if save_figs else None,
            show=show_figs,
            ymax_fixed=ymax_global,
        )
        if run_rolling and axis_rows_rolling:
            plot_axis_compare_struct_real(
                axis_rows_rolling,
                title="ANNEX — Axis importance — STRUCT vs REAL",
                subtitle="ROLLING splits | higher = more explanatory",
                savepath=(out_dir / "ANNEX_axis_struct_vs_real_ROLLING.png") if save_figs else None,
                show=show_figs,
                ymax_fixed=ymax_global,
            )

    if PLOT_CFG.get("axis_correlation", True):
        if key_struct in CLUB_SCORES_BY_MODE and key_real in CLUB_SCORES_BY_MODE:
            plot_axis_correlation_struct_vs_real(
                df_struct=CLUB_SCORES_BY_MODE[key_struct],
                df_real=CLUB_SCORES_BY_MODE[key_real],
                title="Axis correlation with success — STRUCT vs REAL",
                subtitle=f"OFFICIAL test {official_test_season} | right = positive, left = negative",
                savepath=(out_dir / f"FIG_axis_corr_struct_vs_real_OFFICIAL_{official_test_season}.png") if save_figs else None,
                show=show_figs,
                method="spearman",
            )
        else:
            print("[WARN] Missing STRUCT/REAL tables for axis correlation plot.")

    if axis_rows_official:
        axis_tbl = pd.DataFrame(axis_rows_official)
        axis_tbl = axis_tbl[["mode", "label", "test_years", "Squad_pct", "Finances_pct", "Engagement_pct"]].copy()
        axis_tbl[["Squad_pct", "Finances_pct", "Engagement_pct"]] = axis_tbl[
            ["Squad_pct", "Finances_pct", "Engagement_pct"]
        ].round(1)
        axis_tbl_path = out_dir / f"REPORT_axis_importance_STRUCT_vs_REAL_OFFICIAL_{official_test_season}.csv"
        axis_tbl.to_csv(axis_tbl_path, index=False)
        print(f"[OK] Export REPORT axis importance table -> {axis_tbl_path}")

    if run_rolling and PLOT_CFG.get("stability_plot", True):
        imps_struct = rolling_imps_by_mode.get("STRUCT (no-Covid baseline)", {})
        stab_df = driver_stability_table(imps_struct)
        if not stab_df.empty:
            stab_df.to_csv(out_dir / "ANNEX_driver_stability_spearman_pairs_STRUCT.csv", index=False)
            print("\n[STABILITY] Spearman(importances) across consecutive rolling tests (STRUCT):")
            print(stab_df.to_string(index=False))

    # Error distribution by league removed by request.
    # Top drivers STRUCT vs REAL (OFFICIAL)
    if PLOT_CFG.get("official_top_drivers", True):
        try:
            test_str = "-".join(map(str, official_splits[0][1]))
            imp_key_struct = ("STRUCT (no-Covid baseline)", "OFFICIAL", test_str)
            imp_key_real = ("REAL (observed attendance)", "OFFICIAL", test_str)
            imp_struct = IMPS_BY_MODE_SPLIT.get(imp_key_struct)
            imp_real = IMPS_BY_MODE_SPLIT.get(imp_key_real)

            def _fallback(mode_name: str):
                matches = [k for k in IMPS_BY_MODE_SPLIT.keys() if k[0] == mode_name and k[1] == "OFFICIAL"]
                if len(matches) == 1:
                    k = matches[0]
                    return IMPS_BY_MODE_SPLIT[k], k[2]
                return None, None

            test_str_struct = test_str
            test_str_real = test_str
            if imp_struct is None:
                imp_struct, test_str_struct = _fallback("STRUCT (no-Covid baseline)")
            if imp_real is None:
                imp_real, test_str_real = _fallback("REAL (observed attendance)")

            if imp_struct is None or imp_real is None:
                raise KeyError(
                    f"Missing importances for OFFICIAL split. Available keys: {list(IMPS_BY_MODE_SPLIT.keys())}"
                )

            test_str_used = test_str_struct if test_str_struct == test_str_real else f"{test_str_struct}/{test_str_real}"
            test_str_slug = test_str_used.replace("/", "_")
            savepath = (out_dir / f"FIG_top_drivers_STRUCT_vs_REAL_test_{test_str_slug}.png") if save_figs else None
            plot_top_drivers_struct_vs_real(
                imp_struct=imp_struct,
                imp_real=imp_real,
                title="Top drivers — STRUCT vs REAL",
                subtitle=f"OFFICIAL test {test_str_used} | higher = more explanatory",
                top_n=12,
                savepath=savepath,
                show=show_figs,
            )
            if savepath is not None and not savepath.exists():
                print(f"[WARN] Top drivers figure was not saved: {savepath}")

            def _top_drivers_table(imp: pd.Series, mode_label: str, top_n: int = 10) -> pd.DataFrame:
                s = imp.dropna().sort_values(ascending=False).head(top_n)
                df = s.reset_index()
                df.columns = ["feature", "importance"]
                df["axis"] = df["feature"].apply(_axis_of_feature_v2)
                df["mode"] = mode_label
                df["rank"] = np.arange(1, len(df) + 1)
                df["importance"] = df["importance"].round(3)
                return df[["mode", "rank", "axis", "feature", "importance"]]

            top_tbl = pd.concat(
                [
                    _top_drivers_table(imp_struct, "STRUCT"),
                    _top_drivers_table(imp_real, "REAL"),
                ],
                ignore_index=True,
            )
            top_tbl_path = out_dir / f"REPORT_top_drivers_STRUCT_vs_REAL_OFFICIAL_{test_str_slug}.csv"
            top_tbl.to_csv(top_tbl_path, index=False)
            print(f"[OK] Export REPORT top drivers table -> {top_tbl_path}")
        except Exception as e:
            print(f"[WARN] Could not build STRUCT vs REAL top drivers comparison: {e}")

    if PLOT_CFG.get("covid_proof", False):
        plot_covid_proof(
            df4_real_full,
            "ANNEX — COVID proof — OBSERVED (observed attendance)",
            savepath=(out_dir / "ANNEX_covid_proof_OBSERVED.png") if save_figs else None,
            show=show_figs,
            as_index=True,
        )

    if PLOT_CFG.get("covid_proof_by_club", False):
        plot_covid_proof_by_club(
            df4_struct_full,
            title="ANNEX — COVID proof by club — STRUCT (counterfactual no-Covid)",
            clubs=TARGET_CLUBS,
            savepath=(out_dir / "ANNEX_covid_proof_by_club_STRUCT.png") if save_figs else None,
            show=show_figs,
            as_index=True,
            ncols=3,
        )

    if run_rolling and PLOT_CFG.get("stability_plot", True):
        imps_struct = rolling_imps_by_mode.get("STRUCT (no-Covid baseline)", {})
        plot_driver_stability(
            imps_struct,
            title="Driver stability across rolling tests (STRUCT)",
            top_n=15,
            savepath=(out_dir / "FIG_driver_stability_STRUCT.png") if save_figs else None,
            show=show_figs,
        )
        if save_figs:
            fig_path = out_dir / "FIG_driver_stability_STRUCT.png"
            if fig_path.exists():
                print(f"[OK] Saved stability figure -> {fig_path}")

    if PLOT_CFG.get("covid_heatmap", False):
        plot_covid_heatmap_ratio_vs_baseline(
            df4_real_full,
            title="ANNEX — COVID impact (REAL): attendance ratio vs baseline (□ = restrictions)",
            savepath=(out_dir / "ANNEX_covid_heatmap_REAL_ratio_vs_baseline.png") if save_figs else None,
            show=show_figs,
            clubs=TARGET_CLUBS,
        )

    # Observed vs Estimated (STRUCT vs REAL)
    if PLOT_CFG.get("official_real_vs_estimated", True):
        if key_struct in CLUB_SCORES_BY_MODE and key_real in CLUB_SCORES_BY_MODE:
            savepath = (out_dir / f"FIG_actual_vs_est_STRUCT_vs_REAL_season_{official_test_season}.png") if save_figs else None
            plot_actual_vs_estimated_struct_vs_real(
                df_struct=CLUB_SCORES_BY_MODE[key_struct],
                df_real=CLUB_SCORES_BY_MODE[key_real],
                season=int(official_test_season),
                title="Observed vs Estimated",
                subtitle=f"OFFICIAL split | closer = better",
                savepath=savepath,
                show=show_figs,
                label_top_k=6,
            )
            if savepath is not None and not savepath.exists():
                print(f"[WARN] Observed vs Estimated figure was not saved: {savepath}")
        else:
            print("[WARN] Missing STRUCT/REAL tables in CLUB_SCORES_BY_MODE for observed-vs-est comparison.")

    # ==========================
    # RUN SUMMARY (EXPLANATORY)
    # ==========================
    summary_lines = []
    print("\n=== RUN SUMMARY (EXPLANATORY) ===")
    summary_lines.append("=== RUN SUMMARY (EXPLANATORY) ===")
    train_years, test_years = official_splits[0]
    train_str = ", ".join(map(str, train_years))
    test_str = ", ".join(map(str, test_years))
    summary_lines.append("Goal: identify which structural factors are associated with success (explanatory modeling).")
    print(summary_lines[-1])
    summary_lines.append(
        "Scope: 14 clubs across domestic championships; target = rank percentile within each championship (normalized to compare clubs)."
    )
    print(summary_lines[-1])
    summary_lines.append("Emphasis: feature importance and interpretability (not forecasting).")
    print(summary_lines[-1])
    summary_lines.append(
        f"Split: TRAIN [{train_str}] -> TEST [{test_str}] "
        "(year denotes season start, e.g., 2017 = 2017-2018)."
    )
    print(summary_lines[-1])
    summary_lines.append("Model selection uses walk-forward CV on TRAIN; fold-by-fold scores are diagnostic (annex/logs).")
    print(summary_lines[-1])

    def _axis_share_mean(rows, key):
        vals = [r.get(key) for r in rows if r.get(key) is not None]
        if not vals:
            return float("nan")
        return float(np.nanmean(vals))

    def _top_drivers(mode_name, split_label, test_season, top_n=15):
        key = (mode_name, split_label, str(test_season))
        imp = IMPS_BY_MODE_SPLIT.get(key)
        if imp is None or imp.empty:
            return None
        s = imp.abs().sort_values(ascending=False).head(top_n)
        return list(s.items())

    for mode_name in ["STRUCT (no-Covid baseline)", "REAL (observed attendance)"]:
        metrics_df = official_metrics_by_mode.get(mode_name)
        row = None
        if metrics_df is not None and not metrics_df.empty:
            row = metrics_df.loc[metrics_df["test_season"] == int(official_test_season)]
            row = row.iloc[-1] if not row.empty else None

        axis_rows_mode = [
            r for r in AXIS_ROWS
            if (r.get("label") == "OFFICIAL") and (r.get("mode") == mode_name)
        ]
        squad_pct = _axis_share_mean(axis_rows_mode, "Squad_pct")
        fin_pct = _axis_share_mean(axis_rows_mode, "Finances_pct")
        eng_pct = _axis_share_mean(axis_rows_mode, "Engagement_pct")

        summary_lines.append(f"\n{mode_name}")
        print(summary_lines[-1])
        if row is not None:
            summary_lines.append(
                f"  Test season {official_test_season}: "
                f"R²={row['r2']:.3f} | MAE={row['mae']:.3f} | Spearman={row['spearman']:.3f}"
            )
            print(summary_lines[-1])
        else:
            summary_lines.append("  Test season metrics: <missing>")
            print(summary_lines[-1])

        if np.isfinite([squad_pct, fin_pct, eng_pct]).all():
            summary_lines.append(
                "  Axis importance (mean % share): "
                f"Squad={squad_pct:.1f}% | Finances={fin_pct:.1f}% | Engagement={eng_pct:.1f}%"
            )
            print(summary_lines[-1])
        else:
            summary_lines.append("  Axis importance (mean % share): <missing>")
            print(summary_lines[-1])

        drivers = _top_drivers(mode_name, "OFFICIAL", official_test_season, top_n=15)
        if drivers:
            summary_lines.append("  Top drivers (perm. importance):")
            print(summary_lines[-1])
            for name, val in drivers:
                line = f"    - {name} ({val:.3f})"
                summary_lines.append(line)
                print(line)
        else:
            summary_lines.append("  Top drivers (perm. importance): <missing>")
            print(summary_lines[-1])

    summary_path = out_dir / "REPORT_run_summary.txt"
    summary_path.write_text("\n".join(summary_lines) + "\n")

    # --- Organization of Results ---
    import shutil

    # Define subdirectories
    dirs = {
        "Figures": out_dir / "Figures",
        "Reports": out_dir / "Reports",
        "Data": out_dir / "Data",
        "Debug": out_dir / "Debug",
    }

    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    # Move files
    for f in out_dir.iterdir():
        if f.is_dir():
            continue
        
        name = f.name
        dest = None

        if name.endswith(".png"):
            dest = dirs["Figures"]
        elif name.startswith("REPORT_") or name.startswith("compare_"):
            dest = dirs["Reports"]
        elif any(x in name for x in ["merge_diag", "cv_folds", "metrics_", "axis_scores"]):
            dest = dirs["Debug"]
        elif name.endswith(".csv"):
            dest = dirs["Data"]
        
        if dest:
            try:
                shutil.move(str(f), str(dest / name))
                # print(f"Moved {name} -> {dest.name}/")
            except Exception as e:
                print(f"Could not move {name}: {e}")

    # Open all generated images (from the new folder)
    # [DISABLED by request]
    # if save_figs:
    #     print("\n=== OPENING GENERATED FIGURES ===")
    #     import platform
    #     import subprocess
    #
    #     images = list(dirs["Figures"].glob("*.png"))
    #     if not images:
    #         print("No images found in Figures directory.")
    #     else:
    #         system_platform = platform.system().lower()
    #         for img in images:
    #             try:
    #                 if system_platform == "windows":
    #                     os.startfile(img)
    #                 elif system_platform == "darwin":  # macOS
    #                     subprocess.run(["open", str(img)], check=False)
    #                 else:  # linux
    #                     subprocess.run(["xdg-open", str(img)], check=False)
    #                 print(f"Opened: {img.name}")
    #             except Exception as e:
    #                 print(f"Could not open {img.name}: {e}")


if __name__ == "__main__":
    main()
