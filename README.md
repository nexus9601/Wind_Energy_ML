# India Wind Energy Intelligence System

**Data-driven spatial siting for wind energy infrastructure in India using classical machine learning** (Python, scikit-learn, Streamlit).

The project implements an end-to-end site suitability ML pipeline paired with an interactive Streamlit dashboard (`data/dashboard/app.py`):

| | Site Suitability Pipeline |
|---|---|
| **Core Question** | *Where* in India is land suitable for wind farms? |
| **Data** | NIWE 150 m wind atlas (`19.48M` points) + SRTM 1″ terrain + ESA WorldCover 2021 |
| **ML Approach** | Feature engineering → PCA (`4` components, `99.64%` var) → **K-Means** (`k = 5`) & **DBSCAN** |
| **Output** | 5-tier India suitability map & `256` candidate `0.1°` areas |

---

## Current Project Phase & Results

All data integration, feature engineering, clustering, evaluation, and dashboard deployment steps are **complete**:

| Phase | Notebook / Component | Status | Verified Output Summary |
|---|---|---|---|
| 1. NIWE cleaning & EDA | `notebook/01_niwe_data_cleaning_and_eda.ipynb` | Complete | Quality checks across `19,475,568` NIWE 150 m points |
| 2. Terrain & land-cover pilot | `notebook/02_terrain_landcover_pilot_N22E070.ipynb` | Complete | Pilot workflow validated on tile `N22E070` |
| 3. Nationwide spatial integration | `notebook/03_india_terrain_landcover_integration.ipynb` | Complete | All NIWE tiles merged with SRTM DEM & ESA WorldCover |
| 4. Feature engineering & PCA | `notebook/04_feature_engineering_and_pca.ipynb` | Complete | `14,788,718` (`75.93%`) eligible points; `5` features → `4` PCs (`99.64%` var) |
| 5. Site suitability clustering | `notebook/05_site_suitability_clustering.ipynb` | Complete | K-Means (`k = 5`, silhouette `0.338`); `256` candidate `0.1°` cells; DBSCAN cross-check (`5` clusters, `1.13%` noise) |
| 6. Interactive Streamlit dashboard | `data/dashboard/app.py` | Complete | 3-page Streamlit UI backed by `data/dashboard/app_data/` |

### Key Quantitative Findings

- **Physical & land-cover exclusions:** `24.04%` of India grid points are excluded by constraints (water, built-up land, wetlands/mangroves, snow/ice, or slope `> 15°`), and `0.03%` have no data.
- **Suitability tiers:** Across the `75.93%` eligible points (`14,788,718` points), K-Means (`k = 5` on PCA components, `ARI = 0.976` vs standardized features) maps **`1.05%` Very high**, **`19.53%` High**, **`8.72%` Moderate**, and **`46.63%` Low** suitability, identifying **`256` candidate `0.1°` cells** (`≥ 50%` Very high points).

---

## Running the Streamlit Dashboard

The dashboard reads lightweight precomputed summaries and parquet/CSV tables from `data/dashboard/app_data/`, so it runs directly without requiring the raw multi-GB datasets.

### Run Locally

```bash
pip install streamlit plotly pandas numpy pyarrow
streamlit run data/dashboard/app.py
```

*(Set the `WIND_APP_DATA` environment variable if reading app artifacts from a custom directory.)*

### Streamlit Cloud Deployment

- **Main file path:** `data/dashboard/app.py`

### Dashboard Pages

1. **🏠 Overview** — End-to-end 3-step project workflow, KPI cards, India suitability tier share chart, map preview, and methodology reference.
2. **🗺️ Site Suitability Map** — Interactive 32,153-cell (`0.1°`) map of India with variable coloring, constraint toggles, full-resolution raster preview, and downloadable top candidate areas CSV.
3. **⛰️ Terrain & Land Cover** — Box plots and scatter analysis across suitability tiers, ESA WorldCover composition, K-Means cluster profiles, PCA explained variance, and `k`-selection silhouette curves.

---

## Repository Structure

```text
Wind_Energy_ML/
├── README.md
├── notebook/                                  # End-to-end ML pipeline notebooks (01–05)
│   ├── 01_niwe_data_cleaning_and_eda.ipynb
│   ├── 02_terrain_landcover_pilot_N22E070.ipynb
│   ├── 03_india_terrain_landcover_integration.ipynb
│   ├── 04_feature_engineering_and_pca.ipynb
│   └── 05_site_suitability_clustering.ipynb
└── data/
    ├── dashboard/
    │   ├── app.py                             # Main Streamlit dashboard application
    │   └── app_data/                          # Lightweight tables, JSON summaries & suitability map
    ├── models/                                # Saved feature pipeline & K-Means suitability model
    ├── results/                               # Detailed CSV tables, JSON summaries & figures (04–05)
    ├── terrain/                               # Pilot outputs & SRTM tile inventory
    ├── niwe_by_tile/                          # NIWE points split by 1° tile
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

---

## Key Methodological Decisions

- **Land cover and slope as constraints, not clustering features:** Points dominated by water, wetland/mangrove, built-up areas, snow/ice, or steep terrain (`> 15°`) are excluded rather than distorting wind-quality clusters.
- **Exact WorldCover aggregation per NIWE cell:** Each `0.004°` NIWE cell aligns with `48 × 48` ESA WorldCover pixels, giving exact land-cover percentages.
- **Collinearity filtering (`|r| > 0.95`):** Redundant variables (`weibull_a`, `air_density`, `log_elevation_std_500m`) are dropped before PCA.

---

## Data Sources

- **NIWE** — National Institute of Wind Energy, *Indian Wind Atlas at 150 m* (wind speed, Weibull A/k, air density, wind power density).
- **NASA SRTM** — 1 arc-second Digital Elevation Model (via AWS Terrain Tiles).
- **ESA WorldCover** — Zanaga, D. et al. (2022). *ESA WorldCover 10 m 2021 v200*. `doi:10.5281/zenodo.7254221` (CC BY 4.0).
- **scikit-learn** — Pedregosa, F. et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR 12:2825–2830.
