# TODO: EDA & Preprocessing (`Social_media_impact_on_life.csv`)

## Setup
- [x] Add `notebooks/lib/download_dataset.py` so the dataset can be downloaded into `data/` with either option:
  ```bash
  python -m notebooks.lib.download_dataset     # Option A: one command
  kaggle datasets download -d harishyadav0506/impact-of-social-media-on-life -p data --unzip   # Option B: manual
  ```
  - [x] Document both options in `data/README.md`
- [x] Generate the shared split once: `python -m notebooks.lib.splitting`
- [x] Create `notebooks/student_impact_eda.ipynb` (run from repo root)

## Data quality
- [ ] Check shape, dtypes, and that `student_id` is unique and dropped
- [ ] Handle missing values: `perceived_stress_score` (46), `academic_performance_gpa` (85)
- [ ] Validate value ranges and categorical levels against `config.py`

## Target
- [ ] Plot class imbalance (Beneficial ~82%, Neutral ~15%, Negative ~4%)
- [ ] Pick an imbalance strategy and metrics (macro-F1, per-class recall, confusion matrix)

## Feature analysis
- [ ] Plot distributions; flag outliers and rare categories (e.g. LinkedIn, Tablet, Non-Binary)
- [ ] Compare each feature against the target
- [ ] Correlation heatmap; check `mental_health_index` / `perceived_stress_score` for target leakage
- [ ] (Optional) Engineer features, e.g. total weekly hours, sleep deficit

## Preprocessing
- [ ] Finalise feature groups and encoding choices in `notebooks/lib/config.py`
- [ ] Decide on scaling and outlier handling
- [ ] Build with `create_preprocessor`, fit on train only, confirm no NaNs in output

## Train/serve consistency
- [ ] Map API `Late_Night_Usage` `"Yes"`/`"No"` to `True`/`False`
- [ ] Match API PascalCase field names to lowercase training columns

## Wrap-up
- [ ] Summarise EDA findings and preprocessing decisions in the notebook


# Check with Saurav
- [ ] pip install happens in both Dockerfile and devcontainer.json
- [ ] Dockerfile -> Dev and Prod images
  - [ ] ipykernel vs FastAPI
- [ ] removed trailing comma at line 17.
- [ ] Clean up devcontainer.json, mount and mount host folder to workspaceFolder to , 
