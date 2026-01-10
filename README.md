# The Structure of Success: Football Club Analytics

This project studies which structural factors are associated with success in football clubs. It compares 14 European clubs across four dimensions: performance, squad structure, finances, and engagement (attendance and social media). The work is framed as explanatory modeling with a time-ordered train/test split.

## Research Question
Which structural features are most strongly associated with success, and how do the four axes compare in importance?

## Requirements
- Python 3.10+
- `requirements.txt` is the source of truth for dependencies.
- Conda is not used; `environment.yml` is kept for reference but not required.

## Setup (pip)
Note: the virtual environment is not included in this repo; create it locally before installing requirements.
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run
Important: Do not run the project until all required data files are placed in `data/raw/`
(the three Kaggle ZIPs and the two CSVs from Google Drive listed below).
```bash
python main.py
```

## Run Checklist
- Python 3.10+ installed (use `python3` if `python` is unavailable).
- Dependencies installed: `pip install -r requirements.txt`.
- Data present in `data/raw/`:
  - `kagglezip1.zip`, `kagglezip2.zip`, `kagglezip3.zip`
  - `revenues_clubs.csv`, `social_media_total_followers.csv`
  - Download the Kaggle ZIPs from the links below, rename them as above, and place them in `data/raw/`.
  - Download the two CSVs from Google Drive and place them in `data/raw/`:
    https://drive.google.com/drive/folders/1G-fkBO0Tq-aVUJ7ikvMWZ9AZUIHwc17h?usp=drive_link

## Data
Data should be downloaded into `data/raw/`:
- ZIP sources: `kagglezip1.zip`, `kagglezip2.zip`, `kagglezip3.zip`
- Additional CSVs (manually sourced with citations):
  - `revenues_clubs.csv`
  - `social_media_total_followers.csv`
  - Download link (Google Drive): https://drive.google.com/drive/folders/1G-fkBO0Tq-aVUJ7ikvMWZ9AZUIHwc17h?usp=drive_link

The pipeline will extract the ZIPs into `data/raw/kagglezip*/` if needed.
Sources and citations for the CSV files are listed in the Data Sources section below.

## Data Sources
- `kagglezip1.zip`: Club Football Match Data 2000-2025 — https://www.kaggle.com/datasets/adamgbor/club-football-match-data-2000-2025
- `kagglezip2.zip`: Player Scores — https://www.kaggle.com/datasets/davidcariboo/player-scores
- `kagglezip3.zip`: Football Transfer Model 2000-2024 — https://www.kaggle.com/datasets/alexandergandji/football-transfer-model-2000-2024



- `revenues_clubs.csv` sources:
  - Deloitte Sports Business Group. (2019, January). Deloitte Football Money League 2019: Bullseye. Deloitte. https://www.deloitte.com/content/dam/assets-zone2/uk/en/docs/services/financial-advisory/2023/deloitte-uk-deloitte-football-money-league-2019.pdf
  - Deloitte Sports Business Group. (2020, January). Deloitte Football Money League 2020: Eye on the prize. Deloitte. https://www.deloitte.com/content/dam/assets-zone2/uk/en/docs/services/financial-advisory/2023/deloitte-uk-deloitte-football-money-league-2020.pdf
  - Deloitte Sports Business Group. (2021, January). Deloitte Football Money League 2021: Testing times. Deloitte. https://www.deloitte.com/content/dam/assets-zone2/uk/en/docs/services/financial-advisory/2023/deloitte-uk-deloitte-football-money-league-2021.pdf
  - Deloitte Sports Business Group. (2022, March). Deloitte Football Money League 2022: Restart. Deloitte. https://www.deloitte.com/content/dam/assets-zone2/uk/en/docs/services/financial-advisory/2023/deloitte-uk-dfml22.pdf
  - Deloitte. (2023, January 20). Deloitte Football Money League 2023: Get up, stand up. Deloitte (Italy). https://www.deloitte.com/it/it/Industries/tmt/analysis/deloitte-football-money-league-2023.html
- `social_media_total_followers.csv` sources:
  - Conviva. (2022). 2022 European Football Social Report. Conviva. https://www.conviva.ai/wp-content/uploads/2022/06/Conviva-European-Football-Report.pdf
  - RESULT Sports. (2022). Global Football Digital Benchmark (GFDB) 2022. RESULT Sports. https://result-sports.com/wp-content/uploads/GFDB2022-Master-HighRes-2.pdf
- `revenues_clubs.csv`: sources are listed in the `source` column.
- `social_media_total_followers.csv`: sources are listed in the `source` column.

## Reproducibility
The code uses a fixed random seed for model training and permutation importance
(`SEED` is propagated to model `random_state`).
- Default: `SEED=42`
- Override with: `SEED=123 python main.py`

## Outputs
Results are written to `results/`, then organized into:
- `results/Figures/`
- `results/Reports/`
- `results/Data/`

Core outputs (examples):
- `results/Reports/REPORT_run_summary.txt`
- `results/Reports/REPORT_axis_importance_STRUCT_vs_REAL_OFFICIAL_2021.csv`
- `results/Reports/REPORT_top_drivers_STRUCT_vs_REAL_OFFICIAL_2021.csv`
- `results/Reports/REPORT_top14_axes_topvars_season_2021_*.csv`
- `results/Reports/REPORT_club_insights_top14_season_2021_*.csv`
- `results/Reports/compare_struct_vs_real_OFFICIAL_season_2021.csv`
- `results/Data/club_profiles_top14_season_2021_*.csv`
- `results/Figures/FIG_axis_struct_vs_real_OFFICIAL.png`
- `results/Figures/FIG_top_drivers_STRUCT_vs_REAL_test_2021.png`
- `results/Figures/FIG_actual_vs_est_STRUCT_vs_REAL_season_2021.png`

## Repository Structure
├── README.md
├── PROPOSAL.md
├── requirements.txt
├── environment.yml
├── main.py
├── run_project.command
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── models.py
│   └── evaluation.py
├── data/
│   └── raw/
├── results/
└── notebooks/

Folders kept in Git with `.gitkeep` are intentionally empty placeholders; place downloaded datasets in `data/raw/`, generated outputs in `results/`, and optional notebooks in `notebooks/`.
