# India Wind Energy Intelligence System

**Data-driven spatial siting and predictive operational safety control for wind energy infrastructure in India using classical machine learning** (Python, scikit-learn, Streamlit).

The project combines two classical machine-learning pipelines with an interactive Streamlit dashboard (`data/dashboard/app.py`):

| | Pipeline A — Site Suitability | Pipeline B — Operational Safety |
|---|---|---|
| **Core Question** | *Where* in India is land suitable for wind farms? | *When* should a turbine brake pre-emptively? |
| **Data** | NIWE 150 m wind atlas (`19.48M` points) + SRTM 1″ terrain + ESA WorldCover 2021 | ERA5 hourly reanalysis `2010–2024` at `12` Indian sites (via Open-Meteo) |
| **ML Approach** | Feature engineering → PCA (`4` components, `99.64%` var) → **K-Means** (`k = 5`) & **DBSCAN** | **Logistic Regression, SVM (RBF), Random Forest** + GridSearchCV & recall tuning |
| **Output** | 5-tier India suitability map & `256` candidate `0.1°` areas | Next-hour **RUN** / **PRE-EMPTIVE BRAKE** decision & storm replay |

---

## Current Project Phase & Results

All data integration, feature engineering, model training, evaluation, and dashboard deployment steps are **complete**:

| Phase | Notebook / Component | Status | Verified Output Summary |
|---|---|---|---|
| 1. NIWE cleaning & EDA | `notebook/01_niwe_data_cleaning_and_eda.ipynb` | Complete | Quality checks across `19,475,568` NIWE 150 m points |
| 2. Terrain & land-cover pilot | `notebook/02_terrain_landcover_pilot_N22E070.ipynb` | Complete | Pilot workflow validated on tile `N22E070` |
| 3. Nationwide spatial integration | `notebook/03_india_terrain_landcover_integration.ipynb` | Complete | All NIWE tiles merged with SRTM DEM & ESA WorldCover |
| 4. Feature engineering & PCA | `notebook/04_feature_engineering_and_pca.ipynb` | Complete | `14,788,718` (`75.93%`) eligible points; `5` features → `4` PCs (`99.64%` var) |
| 5. Site suitability clustering | `notebook/05_site_suitability_clustering.ipynb` | Complete | K-Means (`k = 5`, silhouette `0.338`); `256` candidate `0.1°` cells; DBSCAN cross-check (`5` clusters, `1.13%` noise) |
| 6. ERA5 weather download | `notebook/06_era5_weather_data_download.ipynb` | Complete | `1,577,952` hourly rows across `12` sites (`2010–2024`), zero missing hours |
| 7. Turbine safety classification | `notebook/07_turbine_safety_classification.ipynb` | Complete | Trained LogReg, SVM, Random Forest (`29` features); held-out test (`2022–2024`) & regional bias checks |
| 8. Interactive Streamlit dashboard | `data/dashboard/app.py` | Complete | 5-page Streamlit UI backed by `data/dashboard/app_data/` and ready for Streamlit Cloud |

### Key Quantitative Findings

- **Pipeline A (Site Suitability):**
  - `24.04%` of India grid points are excluded by physical/land-cover constraints (water, built-up land, wetlands/mangroves, snow/ice, or slope `> 15°`), and `0.03%` have no data.
  - Across the eligible points, K-Means (`k = 5` on PCA components, `ARI = 0.976` vs standardized features) maps **`1.05%` Very high**, **`19.53%` High**, **`8.72%` Moderate**, and **`46.63%` Low** suitability, identifying **`256` candidate `0.1°` cells** (`≥ 50%` Very high points).
- **Pipeline B (Operational Safety — Held-Out Test Years `2022–2024`, `315,636` hours / `205` hazardous hours at `≥ 16.0 m/s`):**
  - **Random Forest** (best model on validation F2): **`91.2%` Recall**, **`68.5%` Precision**, **`0.855` F2**, **`0.871` PR-AUC**, and **`50.0%` storm-onset recall** (vs **`0.0%` onset recall** for the persistence baseline).
  - **Logistic Regression**: `89.3%` Recall, `66.3%` Precision, `0.835` F2, `0.889` PR-AUC, `31.25%` onset recall.
  - **SVM (RBF kernel)**: `68.8%` Recall, `50.5%` Precision, `0.641` F2, `0.549` PR-AUC, `43.75%` onset recall.

---

## Running the Streamlit Dashboard

The dashboard reads lightweight precomputed summaries, parquet tables, and `.joblib` models from `data/dashboard/app_data/`, so it runs directly without requiring the raw multi-GB datasets.

### Run Locally

```bash
pip install -r requirements.txt
streamlit run data/dashboard/app.py
```

*(Set the `WIND_APP_DATA` environment variable if reading app artifacts from a custom directory.)*

### Streamlit Cloud Deployment

- **Main file path:** `data/dashboard/app.py`
- **Dependencies:** `requirements.txt` at repository root (`joblib`, `numpy`, `pandas`, `plotly`, `scikit-learn`, `streamlit`, `pyarrow`).

### Dashboard Pages

1. **🏠 Overview** — End-to-end 3-step project workflow, KPI cards, Pipeline A & B summaries, test-period model comparison, and methodology reference.
2. **🗺️ Site Suitability Map** — Interactive 32,153-cell (`0.1°`) map of India with variable coloring, constraint toggles, full-resolution raster preview, and downloadable top candidate areas CSV.
3. **⛰️ Terrain & Land Cover** — Box plots and scatter analysis across suitability tiers, ESA WorldCover composition, K-Means cluster profiles, PCA explained variance, and `k`-selection silhouette curves.
4. **⚡ Operational Safety** — Live scenario simulator (with *Calm day*, *Strong monsoon*, and *Cyclone approach* presets) predicting next-hour **RUN** vs **PRE-EMPTIVE BRAKE**, plus historical test-period storm replay.
5. **📊 Model Performance** — Held-out test metrics, confusion matrices, Precision–Recall / ROC curves, per-site geographic recall heatmap, leave-one-zone-out cross-validation, top feature importances, and tuning details.

---

## Repository Structure

```text
Wind_Energy_ML/
├── README.md
├── requirements.txt                           # Runtime dependencies for Streamlit Cloud & local app
├── notebook/                                  # End-to-end ML pipeline notebooks (01–07)
│   ├── 01_niwe_data_cleaning_and_eda.ipynb
│   ├── 02_terrain_landcover_pilot_N22E070.ipynb
│   ├── 03_india_terrain_landcover_integration.ipynb
│   ├── 04_feature_engineering_and_pca.ipynb
│   ├── 05_site_suitability_clustering.ipynb
│   ├── 06_era5_weather_data_download.ipynb
│   └── 07_turbine_safety_classification.ipynb
└── data/
    ├── dashboard/
    │   ├── app.py                             # Main Streamlit dashboard application
    │   └── app_data/                          # Lightweight tables, JSON summaries, map & .joblib models
    ├── models/                                # Saved feature pipeline, K-Means & turbine safety models
    ├── results/                               # Detailed CSV tables, JSON summaries & figures (04–07)
    ├── terrain/                               # Pilot outputs & SRTM tile inventory
    ├── niwe_by_tile/                          # NIWE points split by 1° tile
    ├── era5/                                  # Downloaded ERA5 site weather & metadata
    ├── features/                              # Engineered clustering features (gitignored large parquet)
    ├── integrated/                            # Integrated nationwide parquet (gitignored)
    ├── raw/                                   # Raw NIWE CSV (gitignored) & metadata
    ├── processed/, srtm/, worldcover/, cache/ # Intermediate/cached geospatial assets
```

---

## Reproducing the Notebooks

To re-run the full training pipeline (e.g., in Google Colab with Google Drive mounted), execute the notebooks in `notebook/` in order:

1. `01_niwe_data_cleaning_and_eda.ipynb` → cleans & validates NIWE 150 m records.
2. `02_terrain_landcover_pilot_N22E070.ipynb` → validates terrain/WorldCover extraction on tile `N22E070`.
3. `03_india_terrain_landcover_integration.ipynb` → resumable integration across all tiles (`niwe_by_tile/` → `integrated/`).
4. `04_feature_engineering_and_pca.ipynb` → applies exclusion rules, log transforms, redundancy removal, scaling, and PCA.
5. `05_site_suitability_clustering.ipynb` → runs K-Means & DBSCAN, scores candidate areas, and exports dashboard siting data.
6. `06_era5_weather_data_download.ipynb` → resumable hourly weather download (`2010–2024`, `12` Indian wind sites).
7. `07_turbine_safety_classification.ipynb` → engineers `29` temporal/physical features, runs GridSearchCV, calibrates recall thresholds, evaluates geographic bias, and exports models + metrics to `data/dashboard/app_data/`.

*(Pipeline B notebooks `06–07` are independent of `03–05` and can be run separately.)*

---

## Key Methodological Decisions

- **Land cover and slope as constraints, not clustering features:** Points dominated by water, wetland/mangrove, built-up areas, snow/ice, or steep terrain (`> 15°`) are excluded rather than distorting wind-quality clusters.
- **Exact WorldCover aggregation per NIWE cell:** Each `0.004°` NIWE cell aligns with `48 × 48` ESA WorldCover pixels, giving exact land-cover percentages.
- **Collinearity filtering (`|r| > 0.95`):** Redundant variables (`weibull_a`, `air_density`, `log_elevation_std_500m`) are dropped before PCA.
- **Chronological split & recall-first tuning:** Operational safety uses a strict time split (`2010–2019` train, `2020–2021` validation, `2022–2024` test), optimizes **F2 score** during GridSearchCV, and tunes decision thresholds for **≥ 90% recall** on validation.
- **ERA5 spatial smoothing adjustment:** Because ERA5 averages wind over ~30 km cells, `25.0 m/s` turbine cut-out speeds are rare in hourly reanalysis; `16.0 m/s` is selected as the highest threshold preserving sufficient storm hours across every split.
- **Geographic bias verification:** Evaluated per site and with leave-one-zone-out (LOZO) retraining.

---

## Data Sources

- **NIWE** — National Institute of Wind Energy, *Indian Wind Atlas at 150 m* (wind speed, Weibull A/k, air density, wind power density).
- **NASA SRTM** — 1 arc-second Digital Elevation Model (via AWS Terrain Tiles).
- **ESA WorldCover** — Zanaga, D. et al. (2022). *ESA WorldCover 10 m 2021 v200*. `doi:10.5281/zenodo.7254221` (CC BY 4.0).
- **ERA5** — Hersbach, H. et al. (2020). *The ERA5 global reanalysis*. QJRMS 146:1999–2049; accessed via Open-Meteo.com Historical Weather API (CC BY 4.0).
- **scikit-learn** — Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12:2825–2830.
