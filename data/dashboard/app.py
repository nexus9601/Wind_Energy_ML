"""
India Wind Energy Intelligence Dashboard
=======================================

Streamlit dashboard for the project "Data-driven spatial siting and predictive operational safety
control for wind energy infrastructure in India using classical machine learning".

It only reads the small files that notebooks 05 and 07 write to  <project>/data/dashboard/app_data/ .
(Set the environment variable WIND_APP_DATA to use another folder.)

Run locally:   pip install -r requirements.txt   then   streamlit run app.py
Run in Colab:  see notebook 08_run_dashboard.ipynb
"""
import json
import os
from datetime import date, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st


# ═══════════════════════════════════════════════════════════════════════════════
# Page configuration
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="India Wind Energy Intelligence",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme-adaptive CSS (works cleanly in both Light & Dark Streamlit themes) ──
st.markdown("""
<style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2.5rem; }

    /* Polished metric cards */
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.04);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.84rem !important;
        opacity: 0.78;
    }
    [data-testid="stMetricValue"] { font-weight: 700 !important; }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #163e5c 0%, #2471a3 60%, #2e86c1 100%);
        padding: 2rem 2.25rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 14px rgba(22, 62, 92, 0.18);
    }
    .hero-banner h1 {
        color: #ffffff;
        margin: 0;
        font-size: 2.05rem;
        font-weight: 750;
        letter-spacing: -0.02em;
        border: none;
        padding: 0;
    }
    .hero-banner p {
        color: #d6eaf8;
        font-size: 1.02rem;
        margin: 0.55rem 0 0;
        line-height: 1.5;
        max-width: 58rem;
    }

    /* Workflow step cards */
    .step-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-top: 3px solid #2e86c1;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        height: 100%;
    }
    .step-card .step-tag {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #2e86c1;
        margin-bottom: 0.25rem;
    }
    .step-card .step-title {
        font-size: 1.0rem;
        font-weight: 650;
        color: var(--text-color);
        margin-bottom: 0.3rem;
    }
    .step-card p {
        font-size: 0.87rem;
        color: var(--text-color);
        opacity: 0.82;
        margin: 0;
        line-height: 1.45;
    }

    /* Pipeline cards */
    .pipeline-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.20);
        border-radius: 10px;
        padding: 1.35rem 1.45rem 1rem;
        margin-bottom: 0.65rem;
    }
    .pipeline-card.blue  { border-left: 5px solid #2e86c1; }
    .pipeline-card.amber { border-left: 5px solid #e67e22; }
    .pipeline-card h3 {
        margin: 0 0 0.35rem;
        font-size: 1.18rem;
        color: var(--text-color);
        border: none;
        padding: 0;
    }
    .pipeline-card .question {
        font-style: italic;
        opacity: 0.80;
        margin: 0 0 0.65rem;
        font-size: 0.94rem;
    }
    .pipeline-card ul {
        margin: 0;
        padding-left: 1.2rem;
        line-height: 1.75;
        font-size: 0.92rem;
        opacity: 0.90;
    }

    /* Sidebar spacing */
    section[data-testid="stSidebar"] > div:first-child { padding-top: 1rem; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"]      { border-radius: 6px 6px 0 0; padding: 8px 20px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Paths and constants
# ═══════════════════════════════════════════════════════════════════════════════
APP_DIR = Path(__file__).resolve().parent


def _find_data_dir():
    if os.environ.get("WIND_APP_DATA"):
        return Path(os.environ["WIND_APP_DATA"])
    for cand in [APP_DIR / "app_data", APP_DIR.parent / "dashboard" / "app_data",
                 APP_DIR.parent / "data" / "dashboard" / "app_data",
                 APP_DIR.parent / "data" / "dashboard_app_data"]:
        if cand.is_dir():
            return cand
    return APP_DIR / "app_data"


DATA = _find_data_dir()

FILES = {
    "suitability_png": "suitability_map.png",
    "test_predictions": "test_predictions.parquet",
    "curves": "curves_test.csv",
}

CATEGORY_ORDER = ["Very high", "High", "Moderate", "Low", "Excluded (constraint)", "No data"]
CATEGORY_COLORS = {
    "Very high": "#08519c", "High": "#3182bd", "Moderate": "#9ecae1",
    "Low": "#e6d38a", "Excluded (constraint)": "#bdbdbd", "No data": "#f0f0f0",
}
MODEL_FILES = {
    "Logistic Regression": "logistic_regression",
    "SVM (RBF kernel)": "svm_rbf",
    "Random Forest": "random_forest",
}
MODEL_COLORS = {
    "Persistence baseline": "#7f8c8d",
    "Logistic Regression": "#2E86C1",
    "SVM (RBF kernel)": "#E67E22",
    "Random Forest": "#27AE60",
}
METRIC_LABELS = {
    "recall": "Recall",
    "onset_recall": "Onset Recall",
    "precision": "Precision",
    "f1": "F1 Score",
    "f2": "F2 Score",
    "pr_auc": "PR-AUC",
}
FEATURE_LABELS = {
    "wind_speed": "Wind speed at 150 m (m/s)",
    "wind_power_density": "Wind power density (W/m²)",
    "elevation_m": "Elevation (m)",
    "slope_deg": "Terrain slope (°)",
    "elevation_std_500m": "Elevation roughness — 500 m std (m)",
    "air_density": "Air density (kg/m³)",
    "weibull_k": "Weibull shape factor (k)",
    "cropland_pct": "Cropland (%)",
    "bare_pct": "Bare / sparse vegetation (%)",
    "water_pct": "Water (%)",
    "builtup_pct": "Built-up (%)",
}
LANDCOVER_LABELS = {
    "cropland_pct": "Cropland",
    "bare_pct": "Bare / sparse",
    "shrub_pct": "Shrubland",
    "grass_pct": "Grassland",
    "tree_pct": "Tree cover",
    "builtup_pct": "Built-up",
    "water_pct": "Water",
}
HUB_HEIGHT_M = 150

# ── Consistent, theme-adaptive Plotly styling ─────────────────────────────────
_PLOTLY_DEFAULTS = dict(
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=13),
    plot_bgcolor="rgba(128, 128, 128, 0.05)",
    paper_bgcolor="rgba(0, 0, 0, 0)",
    margin=dict(l=45, r=20, t=50, b=40),
    title_font_size=16,
    title_x=0.0,
)


def styled_fig(fig, **overrides):
    """Apply the project-wide Plotly theme and return the figure."""
    layout_cfg = {**_PLOTLY_DEFAULTS, **overrides}
    fig.update_layout(**layout_cfg)
    return fig


# ═══════════════════════════════════════════════════════════════════════════════
# Data-loading helpers  (logic unchanged)
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False)
def load_table(name):
    path = DATA / name
    if not path.exists():
        return None
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_json(name):
    path = DATA / name
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_resource(show_spinner=False)
def load_model(slug):
    path = DATA / "models" / f"{slug}.joblib"
    return joblib.load(path) if path.exists() else None


def missing(what, notebook):
    st.info(
        f"**{what}** is not available yet.  \n"
        f"Run notebook **{notebook}** first — it writes the required file to "
        f"`data/dashboard/app_data/`.  \n"
        f"Currently reading from: `{DATA}`",
        icon="ℹ️",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Feature computation  (logic unchanged)
# ═══════════════════════════════════════════════════════════════════════════════
def shear_alpha(ws10, ws100):
    if ws10 > 0.5 and ws100 > 0.5:
        return float(np.clip(np.log(ws100 / ws10) / np.log(10), 0.0, 0.6))
    return 1 / 7


def build_feature_row(inp, history=None):
    alpha = shear_alpha(inp["ws10"], inp["ws100"])
    factor = (HUB_HEIGHT_M / 100) ** alpha
    ws150 = inp["ws100"] * factor
    lag = [inp[f"ws100_lag{i}"] * factor for i in (1, 2, 3)]
    if history and "ws150_last6" in history:
        last6 = np.asarray(history["ws150_last6"], dtype=float)
        lag = list(last6[-2::-1][:3])
    else:
        last6 = np.array([lag[2], lag[2], lag[2], lag[1], lag[0], ws150])
    rho = inp["pressure_sfc_hpa"] * 100 / (287.05 * (inp["temp_c"] + 273.15))
    rad = np.deg2rad(inp["wd100"])
    hour = inp["hour_utc"]
    row = {
        "ws10": inp["ws10"], "ws100": inp["ws100"], "ws150": ws150, "gust10": inp["gust10"],
        "gust_factor": min(inp["gust10"] / max(inp["ws10"], 0.5), 5.0), "shear_alpha": alpha,
        "air_density": rho, "dynamic_pressure": 0.5 * rho * ws150 ** 2, "temp_c": inp["temp_c"],
        "rh_pct": inp["rh_pct"], "pressure_msl_hpa": inp["pressure_msl_hpa"],
        "precip_mm": inp["precip_mm"],
        "wd100_sin": np.sin(rad), "wd100_cos": np.cos(rad),
        "ws150_lag1": lag[0], "ws150_lag2": lag[1], "ws150_lag3": lag[2],
        "ws150_change_1h": ws150 - lag[0], "ws150_change_3h": ws150 - lag[2],
        "ws150_max_6h": float(last6.max()), "ws150_std_6h": float(np.std(last6, ddof=1)),
        "gust10_max_3h": max(inp["gust10_max_3h"], inp["gust10"]),
        "pressure_change_3h": inp["pressure_msl_hpa"] - inp["pressure_msl_3h_ago"],
        "pressure_change_6h": inp["pressure_msl_hpa"] - inp["pressure_msl_6h_ago"],
        "precip_sum_3h": max(inp["precip_sum_3h"], inp["precip_mm"]),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month_sin": np.sin(2 * np.pi * (inp["month"] - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (inp["month"] - 1) / 12),
    }
    return pd.DataFrame([row])


def model_score(bundle, X):
    model = bundle["model"]
    X = X[bundle["features"]]
    return float(
        model.predict_proba(X)[0, 1]
        if hasattr(model, "predict_proba")
        else model.decision_function(X)[0]
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Pages
# ═══════════════════════════════════════════════════════════════════════════════

# ── 0. Overview ───────────────────────────────────────────────────────────────
def page_overview():
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🌬️ India Wind Energy Intelligence</h1>
            <p>
                An end-to-end classical machine learning platform answering two core questions for
                India's wind sector: <strong>where</strong> to build new wind farms and
                <strong>when</strong> to pre-emptively brake turbines ahead of hazardous winds.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    clus = load_json("clustering_summary.json")
    safe = load_json("safety_summary.json")
    cat_sum = load_table("suitability_category_summary.csv")

    # ── End-to-end workflow at a glance ───────────────────────────────────────
    pts_label = (f"{cat_sum['points'].sum() / 1e6:.2f}M grid points"
                 if cat_sum is not None else "NIWE 150 m atlas")
    hrs_label = (f"{sum(safe['rows'].values()) / 1e6:.2f}M hourly records"
                 if safe and "rows" in safe else "15 yrs hourly weather")

    s1, s2, s3 = st.columns(3)
    s1.markdown(
        f"""
        <div class="step-card">
            <div class="step-tag">Step 1 · Data Fusion</div>
            <div class="step-title">Spatial + Weather Integration</div>
            <p>Combined <strong>{pts_label}</strong> (NIWE, SRTM terrain, ESA WorldCover) and
            <strong>{hrs_label}</strong> across 12 Indian wind zones (2010–2024).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s2.markdown(
        """
        <div class="step-card" style="border-top-color:#e67e22;">
            <div class="step-tag" style="color:#e67e22;">Step 2 · Classical ML</div>
            <div class="step-title">Clustering &amp; Classification</div>
            <p><strong>PCA + K-Means / DBSCAN</strong> ranks land into 5 suitability tiers.
            <strong>LogReg, SVM, Random Forest</strong> learn storm-onset precursors.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s3.markdown(
        """
        <div class="step-card" style="border-top-color:#27ae60;">
            <div class="step-tag" style="color:#27ae60;">Step 3 · Decision Support</div>
            <div class="step-title">Siting Map &amp; Brake Control</div>
            <p>Pinpoints high-yield candidate zones for planners and triggers next-hour
            <strong>RUN</strong> or <strong>PRE-EMPTIVE BRAKE</strong> alerts for operators.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")

    # ── Key-results KPI ribbon ────────────────────────────────────────────────
    if clus or safe:
        k1, k2, k3, k4 = st.columns(4)
        if clus:
            share = clus["category_share_pct"]
            k1.metric("Suitability Clusters", f"{clus['k']} tiers",
                      help=f"K-Means clustering on {clus['representation'].upper()} features")
            k2.metric("High-Potential Area",
                      f"{share.get('Very high', 0) + share.get('High', 0):.1f}%",
                      help="Share of all NIWE points rated 'Very high' or 'High'")
        if safe:
            best = safe["best_model"]
            m = safe["test_metrics"][best]
            k3.metric("Best Safety Model", best,
                      help="Selected on validation F2 score (recall weighted 2×)")
            k4.metric("Hazard Recall (Test)", f"{m['recall']:.1%}",
                      help="Share of actual hazardous hours caught on held-out 2022–2024 data")
        st.markdown("")

    # ── Two pipeline cards ────────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(
            """
            <div class="pipeline-card blue">
                <h3>🗺️ Pipeline A — Site Suitability</h3>
                <p class="question">Where in India should new wind farms be built?</p>
                <ul>
                    <li><strong>NIWE 150 m Wind Atlas:</strong> wind speed, power density, Weibull k</li>
                    <li><strong>SRTM Terrain:</strong> elevation, slope, 500 m roughness</li>
                    <li><strong>ESA WorldCover:</strong> excludes water, built-up, steep (&gt; 15°) land</li>
                    <li><strong>PCA → K-Means + DBSCAN:</strong> classifies sites into suitability tiers</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if clus:
            with st.container(border=True):
                a, b = st.columns(2)
                a.metric("Candidate Areas", f"{clus['candidate_areas']:,}",
                         help="0.1° grid cells with ≥ 50% 'Very high' suitability")
                b.metric("Silhouette Score", f"{clus['silhouette']:.3f}",
                         help="Cluster separation quality (higher is better, max 1.0)")
                st.caption(
                    f"DBSCAN cross-check: **{clus['dbscan']['clusters']} clusters**, "
                    f"**{clus['dbscan']['noise_pct']:.1f}%** noise points"
                )
        else:
            missing("Clustering summary", "05_site_suitability_clustering")

    with c2:
        st.markdown(
            """
            <div class="pipeline-card amber">
                <h3>⚡ Pipeline B — Operational Safety</h3>
                <p class="question">When should a turbine brake pre-emptively?</p>
                <ul>
                    <li><strong>ERA5 Hourly Weather:</strong> wind, gusts, pressure, temp, precip</li>
                    <li><strong>29 Engineered Features:</strong> 1–6 h wind lags, pressure drops, shear α</li>
                    <li><strong>3 ML Classifiers:</strong> Logistic Regression, SVM (RBF), Random Forest</li>
                    <li><strong>Next-Hour Output:</strong> <strong>RUN</strong> vs <strong>PRE-EMPTIVE BRAKE</strong></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if safe:
            best = safe["best_model"]
            m = safe["test_metrics"][best]
            with st.container(border=True):
                a, b = st.columns(2)
                a.metric("Precision (Test)", f"{m['precision']:.1%}",
                         help="Of all BRAKE alerts issued, how many were followed by real hazards")
                b.metric("Hazard Threshold", f"{safe['hazard_threshold_ms']} m/s",
                         help="Next-hour 150 m wind ≥ this value counts as hazardous")
                if "onset_recall" in m and m["onset_recall"] == m["onset_recall"]:
                    st.caption(
                        f"⚡ Storm-onset hours caught: **{m['onset_recall']:.1%}** "
                        f"(naive persistence baseline: **0%**)"
                    )
                st.caption(
                    f"Held-out test years: **{safe['split']['test'][0]}–{safe['split']['test'][1]}** · "
                    f"Reference turbine cut-out: {safe['reference_cut_out_ms']} m/s"
                )
        else:
            missing("Safety model summary", "07_turbine_safety_classification")

    # ── Model comparison chart ────────────────────────────────────────────────
    if safe:
        tm = load_table("metrics_test.csv")
        if tm is not None:
            st.markdown("#### Safety Model Comparison — Held-Out Test Period")
            metric_cols = [c for c in ["recall", "onset_recall", "precision", "pr_auc"] if c in tm]
            long = tm.melt(id_vars="model", value_vars=metric_cols, var_name="Metric")
            long["Metric"] = long["Metric"].map(lambda x: METRIC_LABELS.get(x, x))
            fig = px.bar(
                long, x="Metric", y="value", color="model", barmode="group",
                height=360, color_discrete_map=MODEL_COLORS,
                labels={"value": "Score", "model": "Model"},
            )
            styled_fig(
                fig, yaxis_title="Score", yaxis_tickformat=".0%",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=""),
            )
            st.plotly_chart(fig, width="stretch")
            st.caption(
                "Note: **Onset Recall** measures how often a model catches the *first* hazardous "
                "hour of a storm (when the current hour is still calm). Persistence scores 0% by "
                "definition because it only reacts after high wind has already arrived."
            )

    # ── Map preview ───────────────────────────────────────────────────────────
    if (DATA / FILES["suitability_png"]).exists():
        with st.expander("🗺️ India Wind Suitability Map Preview", expanded=False):
            st.image(
                str(DATA / FILES["suitability_png"]),
                caption="Full-resolution wind energy suitability map of India (open Section 1 for the interactive map)",
                width="stretch",
            )

    # ── About / methodology ───────────────────────────────────────────────────
    with st.expander("📖 Project Methodology & Design Choices"):
        st.markdown(
            """
**Research goal:** Combine classical unsupervised and supervised machine learning to guide both
*long-term site selection* and *hour-ahead turbine safety protection* across India.

| Aspect | Pipeline A (Site Suitability) | Pipeline B (Operational Safety) |
|--------|------------------------------|--------------------------------|
| **Core Question** | Where should wind farms be built? | When should turbines brake before a storm? |
| **Input Data** | NIWE 150 m atlas + SRTM 1″ DEM + ESA WorldCover 2021 | ERA5 hourly reanalysis (2010–2024, 12 sites) |
| **Feature Strategy** | Physical wind & terrain features; exclusions kept separate | Wind shear α, air density ρ, 1–6 h lags & pressure trends |
| **Algorithms** | PCA → K-Means (k = 5) & DBSCAN | Logistic Regression, RBF SVM, Random Forest + GridSearchCV |
| **Validation** | Silhouette score & cluster profiles | Chronological split (2010–19 train / 20–21 val / 22–24 test) |

**Why these choices matter:**
- **Constraints separated from clustering:** Water bodies, built-up areas, wetlands, snow/ice, and steep slopes (> 15°) are masked out rather than distorting wind-quality clusters.
- **Safety-first threshold tuning:** Decision thresholds are calibrated on validation years for **≥ 90% recall** using the **F2 score** (missing a storm is more costly than a false alarm).
- **ERA5 spatial smoothing adjustment:** Because ERA5 averages winds over a ~30 km grid cell, 25 m/s turbine cut-out gusts rarely appear directly in hourly averages; training uses the highest candidate threshold (`16.0 m/s`) that preserves sufficient storm events across all splits.
            """
        )


# ── 1. Suitability Map ───────────────────────────────────────────────────────
def page_map():
    st.markdown("## 🗺️ Wind Farm Site Suitability")
    st.caption(
        "Explore 32,153 aggregated 0.1° grid cells across India combining NIWE 150 m wind speed, "
        "SRTM terrain slope/elevation, and ESA WorldCover constraints."
    )
    st.divider()

    grid = load_table("suitability_grid_0p1deg.parquet")
    if grid is None:
        missing("The suitability grid", "05_site_suitability_clustering")
        return

    options = {
        "Suitability (dominant category)": "dominant",
        "Wind speed at 150 m (m/s)": "wind_speed",
        "Wind power density (W/m²)": "wind_power_density",
        "Share 'Very high' (%)": "pct_very_high",
        "Elevation (m)": "elevation_m",
        "Slope (°)": "slope_deg",
        "Water (%)": "water_pct",
        "Cropland (%)": "cropland_pct",
    }

    c1, c2 = st.columns([3.4, 1.1])
    with c2:
        st.markdown("##### Map Controls")
        choice = st.selectbox("Colour the map by", list(options))
        hide_excluded = st.toggle("Hide excluded / no-data", value=False)
        basemap = st.toggle("Show background map", value=True,
                            help="Uses OpenStreetMap/Carto tiles (requires internet)")

    col = options[choice]
    g = grid.copy()
    g["dominant"] = g["dominant"].astype(str)
    if hide_excluded:
        g = g[g["dominant"].isin(CATEGORY_ORDER[:4])]

    hover = {
        "wind_speed": ":.2f", "wind_power_density": ":.0f",
        "slope_deg": ":.1f", "pct_very_high": ":.0f",
        "cell_lat": ":.2f", "cell_lon": ":.2f",
    }

    if basemap:
        plot_fn, kwargs = px.scatter_map, dict(
            lat="cell_lat", lon="cell_lon", zoom=3.6, center={"lat": 22.5, "lon": 80.5}
        )
    else:
        plot_fn, kwargs = px.scatter, dict(x="cell_lon", y="cell_lat")

    if col == "dominant":
        fig = plot_fn(
            g, color="dominant", color_discrete_map=CATEGORY_COLORS,
            category_orders={"dominant": CATEGORY_ORDER},
            hover_data=hover, height=700, **kwargs,
        )
    else:
        lo, hi = np.nanpercentile(g[col], [2, 98])
        fig = plot_fn(
            g, color=col, color_continuous_scale="Viridis", range_color=(lo, hi),
            hover_data=hover, height=700, labels={col: choice}, **kwargs,
        )

    fig.update_traces(marker={"size": 4})
    if basemap:
        fig.update_layout(
            map_style="carto-positron",
            margin={"l": 0, "r": 0, "t": 0, "b": 0},
            legend={"title": "Suitability", "yanchor": "top", "y": 0.98, "x": 0.01},
        )
    else:
        fig.update_layout(
            margin={"l": 55, "r": 15, "t": 15, "b": 45},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(128,128,128,0.05)",
            legend={"title": "Suitability"},
        )
        fig.update_yaxes(scaleanchor="x", title="Latitude (°N)")
        fig.update_xaxes(title="Longitude (°E)")
    c1.plotly_chart(fig, width="stretch")

    summary = load_table("suitability_category_summary.csv")
    if summary is not None:
        with c2:
            st.markdown("##### Category Share")
            s = (
                summary.set_index("suitability")
                .reindex(CATEGORY_ORDER)
                .dropna(subset=["share_pct"])
                .reset_index()
            )
            st.dataframe(
                s[["suitability", "share_pct", "mean_wind_speed"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "suitability": st.column_config.TextColumn("Tier"),
                    "share_pct": st.column_config.NumberColumn("Share %", format="%.2f%%"),
                    "mean_wind_speed": st.column_config.NumberColumn("Avg Wind", format="%.1f m/s"),
                },
            )

    png = DATA / FILES["suitability_png"]
    if png.exists():
        with st.expander("📸 Full-resolution raster map (~400 m per pixel)"):
            st.image(str(png), width="stretch")

    top = load_table("top_candidate_areas.csv")
    if top is not None:
        st.markdown("#### 🏆 Top Candidate Areas")
        st.caption("0.1° grid cells with ≥ 50% 'Very high' suitability points, ranked by wind power density.")
        cols = [c for c in [
            "rank", "cell_lat", "cell_lon", "wind_speed", "wind_power_density",
            "slope_deg", "elevation_m", "cropland_pct", "pct_very_high",
        ] if c in top.columns]
        st.dataframe(
            top[cols],
            hide_index=True,
            width="stretch",
            column_config={
                "rank": st.column_config.NumberColumn("Rank", format="%d"),
                "cell_lat": st.column_config.NumberColumn("Lat (°N)", format="%.2f"),
                "cell_lon": st.column_config.NumberColumn("Lon (°E)", format="%.2f"),
                "wind_speed": st.column_config.NumberColumn("Wind 150 m (m/s)", format="%.2f"),
                "wind_power_density": st.column_config.NumberColumn("WPD (W/m²)", format="%.0f"),
                "slope_deg": st.column_config.NumberColumn("Slope (°)", format="%.1f"),
                "elevation_m": st.column_config.NumberColumn("Elevation (m)", format="%.0f"),
                "cropland_pct": st.column_config.NumberColumn("Cropland (%)", format="%.1f"),
                "pct_very_high": st.column_config.NumberColumn("Very High (%)", format="%.1f"),
            },
        )
        st.download_button(
            "📥 Download candidate areas (CSV)",
            top.to_csv(index=False),
            "top_candidate_areas.csv",
            mime="text/csv",
        )


# ── 2. Terrain & Land Cover ──────────────────────────────────────────────────
def page_terrain():
    st.markdown("## ⛰️ Terrain, Land Cover & Clustering")
    st.caption(
        "Understand what distinguishes each suitability tier: wind resources, terrain steepness, "
        "land-cover mix, and how PCA + K-Means selected 5 clusters."
    )
    st.divider()

    sample = load_table("terrain_landcover_sample.parquet")
    profiles = load_table("cluster_profiles.csv")
    if sample is None:
        missing("The terrain / land-cover sample", "05_site_suitability_clustering")
        return

    sample = sample.copy()
    sample["suitability"] = pd.Categorical(
        sample["suitability"].astype(str), categories=CATEGORY_ORDER
    )
    numeric = [c for c in FEATURE_LABELS if c in sample.columns]

    # ── Distribution analysis ─────────────────────────────────────────────────
    st.markdown("#### Feature Distributions by Suitability Category")
    c1, c2 = st.columns(2)
    var = c1.selectbox(
        "Inspect variable",
        numeric,
        index=numeric.index("slope_deg") if "slope_deg" in numeric else 0,
        format_func=lambda k: FEATURE_LABELS.get(k, k),
    )
    s = sample[sample["suitability"].isin(CATEGORY_ORDER[:5])]

    fig = px.box(
        s, x="suitability", y=var, color="suitability",
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"suitability": CATEGORY_ORDER}, points=False,
        labels={"suitability": "Suitability Tier", var: FEATURE_LABELS.get(var, var)},
    )
    styled_fig(fig, showlegend=False, title=f"{FEATURE_LABELS.get(var, var)} across tiers", height=420)
    c1.plotly_chart(fig, width="stretch")

    s2 = s.sample(min(len(s), 15_000), random_state=0)
    fig = px.scatter(
        s2, x="slope_deg", y="wind_speed", color="suitability",
        color_discrete_map=CATEGORY_COLORS,
        category_orders={"suitability": CATEGORY_ORDER}, opacity=0.5,
        labels={"slope_deg": "Terrain Slope (°)", "wind_speed": "Wind Speed 150 m (m/s)",
                "suitability": "Tier"},
    )
    styled_fig(fig, title="Wind speed vs terrain slope (15,000-point sample)", height=420)
    fig.update_traces(marker={"size": 3})
    c2.plotly_chart(fig, width="stretch")

    # ── Land-cover composition ────────────────────────────────────────────────
    st.markdown("#### Land-Cover Composition")
    st.caption("Average ESA WorldCover 2021 land-cover percentages per suitability category.")
    lc_cols = [c for c in LANDCOVER_LABELS if c in sample.columns]
    comp = (
        s.groupby("suitability", observed=True)[lc_cols].mean().reset_index()
        .melt(id_vars="suitability", var_name="Land Cover", value_name="Mean %")
    )
    comp["Land Cover"] = comp["Land Cover"].map(lambda c: LANDCOVER_LABELS.get(c, c))
    fig = px.bar(
        comp, x="suitability", y="Mean %", color="Land Cover",
        category_orders={"suitability": CATEGORY_ORDER},
        labels={"suitability": "Suitability Tier"},
    )
    styled_fig(fig, title="Average land-cover mix per suitability tier", height=400)
    st.plotly_chart(fig, width="stretch")

    # ── Cluster profiles ──────────────────────────────────────────────────────
    if profiles is not None:
        st.markdown("#### K-Means Cluster Profiles")
        st.caption(
            "Clusters are ranked by median wind power density (WPD) and mapped to suitability tiers."
        )
        cols = [c for c in [
            "cluster", "tier", "points", "share_pct", "wind_speed", "median_wpd",
            "weibull_k", "air_density", "elevation_m", "slope_deg",
            "elevation_std_500m", "cropland_pct", "complex_terrain",
        ] if c in profiles.columns]
        st.dataframe(
            profiles[cols].sort_values("median_wpd", ascending=False),
            hide_index=True,
            width="stretch",
            column_config={
                "cluster": st.column_config.NumberColumn("Cluster", format="%d"),
                "tier": st.column_config.TextColumn("Assigned Tier"),
                "points": st.column_config.NumberColumn("NIWE Points", format="%d"),
                "share_pct": st.column_config.NumberColumn("Share (%)", format="%.2f%%"),
                "wind_speed": st.column_config.NumberColumn("Wind (m/s)", format="%.2f"),
                "median_wpd": st.column_config.NumberColumn("Median WPD", format="%.1f W/m²"),
                "weibull_k": st.column_config.NumberColumn("Weibull k", format="%.2f"),
                "air_density": st.column_config.NumberColumn("Air Density", format="%.3f"),
                "elevation_m": st.column_config.NumberColumn("Elev (m)", format="%.0f"),
                "slope_deg": st.column_config.NumberColumn("Slope (°)", format="%.2f"),
                "elevation_std_500m": st.column_config.NumberColumn("Roughness (m)", format="%.2f"),
                "cropland_pct": st.column_config.NumberColumn("Cropland (%)", format="%.1f"),
                "complex_terrain": st.column_config.CheckboxColumn("Complex Terrain"),
            },
        )

    # ── PCA & K-selection ─────────────────────────────────────────────────────
    col1, col2 = st.columns(2)
    with col1:
        var_tab = load_table("pca_explained_variance.csv")
        if var_tab is not None:
            st.markdown("#### PCA Explained Variance")
            fig = go.Figure()
            fig.add_bar(
                x=var_tab["component"], y=var_tab["explained_variance_ratio"],
                name="Individual", marker_color="#2E86C1",
            )
            fig.add_scatter(
                x=var_tab["component"], y=var_tab["cumulative"],
                name="Cumulative", mode="lines+markers",
                line=dict(color="#E67E22", width=2),
            )
            styled_fig(fig, yaxis_tickformat=".0%", yaxis_title="Variance Explained", height=380)
            st.plotly_chart(fig, width="stretch")

    with col2:
        kmet = load_table("kmeans_k_selection.csv")
        if kmet is not None:
            st.markdown("#### Silhouette Score vs Number of Clusters (k)")
            fig = px.line(
                kmet, x="k", y="silhouette", color="representation", markers=True,
                labels={"k": "Number of Clusters (k)", "silhouette": "Silhouette Score",
                        "representation": "Feature Space"},
            )
            styled_fig(fig, title="Standardised features vs PCA components", height=380)
            st.plotly_chart(fig, width="stretch")


# ── 3. Operational Safety ────────────────────────────────────────────────────
PRESETS = {
    "☀️ Calm day": dict(
        ws10=3.0, ws100=5.0, gust10=5.5, wd100=230, temp_c=29.0, rh_pct=65.0,
        pressure_msl_hpa=1008.0, pressure_sfc_hpa=1000.0, precip_mm=0.0,
        ws100_lag1=5.0, ws100_lag2=5.2, ws100_lag3=5.1, gust10_max_3h=6.0,
        pressure_msl_3h_ago=1008.5, pressure_msl_6h_ago=1008.8, precip_sum_3h=0.0,
    ),
    "🌧️ Strong monsoon": dict(
        ws10=9.0, ws100=14.0, gust10=15.0, wd100=250, temp_c=27.0, rh_pct=80.0,
        pressure_msl_hpa=1002.0, pressure_sfc_hpa=995.0, precip_mm=1.0,
        ws100_lag1=13.5, ws100_lag2=13.0, ws100_lag3=12.8, gust10_max_3h=16.0,
        pressure_msl_3h_ago=1002.3, pressure_msl_6h_ago=1002.5, precip_sum_3h=2.5,
    ),
    "🌀 Cyclone approach": dict(
        ws10=18.0, ws100=26.0, gust10=33.0, wd100=120, temp_c=26.0, rh_pct=94.0,
        pressure_msl_hpa=978.0, pressure_sfc_hpa=975.0, precip_mm=12.0,
        ws100_lag1=23.0, ws100_lag2=20.0, ws100_lag3=17.5, gust10_max_3h=30.0,
        pressure_msl_3h_ago=984.0, pressure_msl_6h_ago=990.0, precip_sum_3h=28.0,
    ),
}


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = float(v)


def page_safety():
    st.markdown("## ⚡ Turbine Operational Safety")
    st.caption(
        "Interactive next-hour hazard predictor: decide whether a turbine can **RUN** safely or "
        "should trigger a **PRE-EMPTIVE BRAKE** based on live atmospheric conditions and recent trends."
    )
    st.divider()

    safe = load_json("safety_summary.json")
    available = {n: load_model(s) for n, s in MODEL_FILES.items()}
    available = {n: b for n, b in available.items() if b is not None}
    if not available:
        missing("The trained safety models", "07_turbine_safety_classification")
        return

    best = (
        safe["best_model"]
        if safe and safe["best_model"] in available
        else next(iter(available))
    )
    names = list(available)

    # ── Model selector ────────────────────────────────────────────────────────
    with st.container(border=True):
        mc1, mc2 = st.columns([1.2, 2])
        model_name = mc1.selectbox(
            "Classification Model", names, index=names.index(best),
            help="Best model chosen on validation F2 score (recall-focused)",
        )
        bundle = available[model_name]
        trained_with = bundle.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            mc2.warning(
                f"Trained with scikit-learn **{trained_with}**, but **{sklearn.__version__}** "
                f"is installed. Install matching scikit-learn (`pip install scikit-learn=={trained_with}`) "
                "if prediction errors occur."
            )
        mc2.markdown(
            f"**Hazard definition:** next-hour 150 m wind ≥ **{bundle['hazard_threshold_ms']} m/s**  \n"
            f"**Decision threshold:** `{bundle['threshold']:.4g}` ({bundle['score_type']}, "
            "calibrated for ≥ 90% recall)"
        )

    tab_live, tab_replay = st.tabs(
        ["🎛️  Live Scenario Simulator", "📼  Replay Historical Storm"]
    )

    # ── Tab 1: live prediction ────────────────────────────────────────────────
    with tab_live:
        first_preset = list(PRESETS.keys())[0]
        for k, v in PRESETS[first_preset].items():
            st.session_state.setdefault(f"in_{k}", float(v))

        st.markdown("**Try a quick weather preset** — or adjust any sensor value below:")
        b1, b2, b3, _ = st.columns([1, 1, 1, 3])
        for col_btn, name in zip([b1, b2, b3], PRESETS):
            col_btn.button(name, on_click=apply_preset, args=(name,), width="stretch")

        # Placeholder rendered at the top; populated right after reading inputs
        result_box = st.container(border=True)

        with st.expander("🌡️ Weather & Trend Inputs", expanded=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**🌬️ Wind (current hour)**")
                ws10 = st.number_input("Wind speed at 10 m (m/s)", 0.0, 80.0,
                                       key="in_ws10", step=0.5)
                ws100 = st.number_input("Wind speed at 100 m (m/s)", 0.0, 90.0,
                                        key="in_ws100", step=0.5)
                gust10 = st.number_input("Max 10 m gust (m/s)", 0.0, 100.0,
                                         key="in_gust10", step=0.5)
                wd100 = st.number_input("Wind direction at 100 m (°)", 0.0, 360.0,
                                        key="in_wd100", step=10.0)
            with c2:
                st.markdown("**🌡️ Atmosphere (current hour)**")
                temp_c = st.number_input("Temperature at 2 m (°C)", -40.0, 55.0,
                                         key="in_temp_c", step=0.5)
                rh = st.number_input("Relative humidity (%)", 0.0, 100.0,
                                     key="in_rh_pct", step=1.0)
                p_msl = st.number_input("MSL pressure (hPa)", 880.0, 1060.0,
                                        key="in_pressure_msl_hpa", step=0.5)
                p_sfc = st.number_input("Surface pressure (hPa)", 500.0, 1060.0,
                                        key="in_pressure_sfc_hpa", step=0.5)
                precip = st.number_input("Precipitation (mm/h)", 0.0, 300.0,
                                         key="in_precip_mm", step=0.5)
            with c3:
                st.markdown("**📈 Recent Trend (1–6 h)**")
                lag1 = st.number_input("100 m wind 1 h ago (m/s)", 0.0, 90.0,
                                       key="in_ws100_lag1", step=0.5)
                lag2 = st.number_input("100 m wind 2 h ago (m/s)", 0.0, 90.0,
                                       key="in_ws100_lag2", step=0.5)
                lag3 = st.number_input("100 m wind 3 h ago (m/s)", 0.0, 90.0,
                                       key="in_ws100_lag3", step=0.5)
                gmax = st.number_input("Max gust last 3 h (m/s)", 0.0, 100.0,
                                       key="in_gust10_max_3h", step=0.5)
                p3 = st.number_input("MSL pressure 3 h ago (hPa)", 880.0, 1060.0,
                                     key="in_pressure_msl_3h_ago", step=0.5)
                p6 = st.number_input("MSL pressure 6 h ago (hPa)", 880.0, 1060.0,
                                     key="in_pressure_msl_6h_ago", step=0.5)
                psum = st.number_input("Precip sum last 3 h (mm)", 0.0, 500.0,
                                       key="in_precip_sum_3h", step=0.5)

            st.divider()
            d1, d2 = st.columns(2)
            day = d1.date_input("Date (for seasonal cycle)", value=date(2024, 7, 15))
            hour_ist = d2.slider("Hour of day (IST, converted to UTC)", 0, 23, 14)
            hour_utc = float(np.floor((hour_ist - 5.5) % 24))

        inp = dict(
            ws10=ws10, ws100=ws100, gust10=gust10, wd100=wd100,
            temp_c=temp_c, rh_pct=rh, pressure_msl_hpa=p_msl, pressure_sfc_hpa=p_sfc,
            precip_mm=precip, ws100_lag1=lag1, ws100_lag2=lag2, ws100_lag3=lag3,
            gust10_max_3h=gmax, pressure_msl_3h_ago=p3, pressure_msl_6h_ago=p6,
            precip_sum_3h=psum, hour_utc=hour_utc, month=day.month,
        )
        X = build_feature_row(inp)
        score = model_score(bundle, X)
        brake = score >= bundle["threshold"]

        # ── Render prediction result ──────────────────────────────────────────
        with result_box:
            r1, r2 = st.columns([1.25, 2])
            with r1:
                if brake:
                    st.markdown(
                        """
                        <div style="background:linear-gradient(135deg,#e74c3c,#c0392b);
                                    color:#fff;padding:1.35rem;border-radius:10px;text-align:center;
                                    margin-bottom:0.75rem;">
                            <div style="font-size:2.3rem;line-height:1.1;">⚠️</div>
                            <h2 style="margin:.35rem 0 .2rem;color:#fff;border:none;padding:0;font-size:1.35rem;">
                                PRE-EMPTIVE BRAKE</h2>
                            <p style="margin:0;color:#fadbd8;font-size:.9rem;">
                                Hazardous wind expected within the next hour</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        """
                        <div style="background:linear-gradient(135deg,#27ae60,#229954);
                                    color:#fff;padding:1.35rem;border-radius:10px;text-align:center;
                                    margin-bottom:0.75rem;">
                            <div style="font-size:2.3rem;line-height:1.1;">✅</div>
                            <h2 style="margin:.35rem 0 .2rem;color:#fff;border:none;padding:0;font-size:1.35rem;">
                                RUN NORMALLY</h2>
                            <p style="margin:0;color:#d5f5e3;font-size:.9rem;">
                                No hazardous wind expected in the next hour</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.metric(
                    "Hazard Score",
                    f"{score:.3f}",
                    delta=f"{score - bundle['threshold']:+.3f} vs threshold",
                    delta_color="inverse",
                )
            with r2:
                row = X.iloc[0]
                st.markdown("**Derived Turbine Telemetry**")
                a, b = st.columns(2)
                c, d = st.columns(2)
                a.metric("Hub-height Wind (150 m)", f"{row['ws150']:.1f} m/s",
                         help="Extrapolated from 100 m using the power-law shear profile")
                b.metric("Wind Shear α", f"{row['shear_alpha']:.3f}",
                         help="Vertical wind shear exponent between 10 m and 100 m")
                c.metric("Gust Factor", f"{row['gust_factor']:.2f}",
                         help="Ratio of 10 m peak gust to mean 10 m wind")
                d.metric("Wind Load ½ρv²", f"{row['dynamic_pressure']:.0f} Pa",
                         help="Aerodynamic pressure acting on turbine blades at 150 m")
                st.caption(
                    "Hub-height wind is extrapolated via v₁₅₀ = v₁₀₀ · (150/100)^α.  "
                    "Values 4–5 h ago are approximated using the 3 h ago input."
                )

        with result_box.expander("📋 Inspect all 29 computed model features"):
            st.dataframe(X.T.rename(columns={0: "Value"}).round(4), width="stretch")

    # ── Tab 2: historical replay ──────────────────────────────────────────────
    with tab_replay:
        preds = load_table(FILES["test_predictions"])
        if preds is None:
            missing("Test-period predictions", "07_turbine_safety_classification")
            return
        slug = MODEL_FILES[model_name]
        score_col = f"score_{slug}"
        preds = preds.copy()
        preds["time"] = pd.to_datetime(preds["time"])
        preds["day"] = preds["time"].dt.floor("D")
        events = (
            preds.groupby(["site", "day"])["ws150"].max().reset_index()
            .sort_values("ws150", ascending=False)
            .drop_duplicates("site").head(12)
        )
        events["label"] = events.apply(
            lambda r: f"{r['site']} — {r['day']:%d %b %Y} (peak {r['ws150']:.1f} m/s)",
            axis=1,
        )

        st.markdown("**Replay a real storm from the held-out 2022–2024 test period**")
        pick = st.selectbox("Strongest event per site (test years)",
                            events["label"].tolist())
        ev = events[events["label"] == pick].iloc[0]
        win = preds[
            (preds["site"] == ev["site"])
            & preds["time"].between(ev["day"] - timedelta(days=2),
                                    ev["day"] + timedelta(days=2))
        ]
        alarm = win[score_col] >= bundle["threshold"]

        fig = go.Figure()
        fig.add_scatter(
            x=win["time"], y=win["ws150"],
            name="Hub-height wind (m/s)",
            line={"color": "#2E86C1", "width": 2.2},
        )
        fig.add_hline(
            y=bundle["hazard_threshold_ms"], line_dash="dash",
            line_color="#C44E52", annotation_text="Hazard threshold",
        )
        fig.add_scatter(
            x=win.loc[alarm, "time"], y=win.loc[alarm, "ws150"],
            mode="markers", name="BRAKE predicted",
            marker={"color": "#E67E22", "size": 7, "symbol": "diamond"},
        )
        fig.add_scatter(
            x=win["time"], y=win[score_col], name="Hazard score",
            yaxis="y2", line={"color": "#95a5a6", "width": 1.2, "dash": "dot"},
        )
        styled_fig(
            fig, height=480,
            yaxis={"title": "Wind speed (m/s)"},
            yaxis2={"title": "Hazard score", "overlaying": "y",
                    "side": "right", "showgrid": False},
            legend={"orientation": "h", "y": -0.18},
            title=f"{ev['site']}: actual hub-height wind and {model_name} alarms (UTC)",
        )
        st.plotly_chart(fig, width="stretch")

        actual = win["target"].to_numpy() == 1
        pred = alarm.to_numpy()
        a, b, c = st.columns(3)
        a.metric("⏱️ Hazardous Hours", int(actual.sum()),
                 help="Actual hours in this 5-day window where next-hour wind hit the threshold")
        b.metric("✅ Caught by Model", int((actual & pred).sum()),
                 help="Hazardous hours correctly flagged in advance")
        c.metric("⚠️ False Alarms", int((~actual & pred).sum()),
                 help="Safe hours where a precautionary brake was predicted")


# ── 4. Model Performance ─────────────────────────────────────────────────────
def page_performance():
    st.markdown("## 📊 Model Performance & Validation")
    st.caption(
        "Evaluation of all safety classifiers on held-out 2022–2024 test years, regional bias "
        "checks across India, and top predictive weather features."
    )
    st.divider()

    safe = load_json("safety_summary.json")
    test = load_table("metrics_test.csv")
    if test is None or safe is None:
        missing("Model metrics", "07_turbine_safety_classification")
        return

    # ── Test-period overview ──────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Held-Out Test Period", f"{safe['split']['test'][0]}–{safe['split']['test'][1]}")
    k2.metric("Hazardous Hours", f"{safe['hazard_hours']['test']:,}",
              help="Hours with next-hour 150 m wind ≥ hazard threshold")
    k3.metric("Total Test Hours", f"{safe['rows']['test']:,}")
    k4.metric("Best Overall Model", safe["best_model"],
              help="Selected by validation F2 score")
    st.markdown("")

    # ── Metrics table ─────────────────────────────────────────────────────────
    st.markdown("#### Test-Period Classification Metrics")
    cols = [c for c in [
        "model", "threshold", "recall", "onset_recall", "precision",
        "f1", "f2", "accuracy", "roc_auc", "pr_auc", "tp", "fn", "fp",
    ] if c in test.columns]
    num = [c for c in cols if c not in ("model", "tp", "fn", "fp")]
    fmt = {c: "{:.3f}" for c in num}
    fmt["threshold"] = "{:.4g}"
    st.dataframe(
        test[cols].style
        .format(fmt, na_rep="–")
        .highlight_max(
            subset=[c for c in ["recall", "onset_recall", "f2", "pr_auc"] if c in cols],
            color="#c7e9c0",
        ),
        hide_index=True,
        width="stretch",
        column_config={
            "model": "Model",
            "threshold": "Threshold",
            "recall": "Recall",
            "onset_recall": "Onset Recall",
            "precision": "Precision",
            "f1": "F1",
            "f2": "F2",
            "accuracy": "Accuracy",
            "roc_auc": "ROC-AUC",
            "pr_auc": "PR-AUC",
            "tp": "TP",
            "fn": "FN (Missed)",
            "fp": "FP (False Alarm)",
        },
    )
    st.caption(
        "💡 **Why Recall, Onset Recall, F2 & PR-AUC matter:** Hazardous storms are rare (< 0.1% of "
        "hours), so always predicting RUN yields > 99.9% accuracy while missing every storm. "
        "**Onset recall** measures how often a model catches the first hazardous hour of a storm "
        "(where persistence scores **0%**)."
    )

    # ── Bar chart ─────────────────────────────────────────────────────────────
    metric_cols = [c for c in ["recall", "onset_recall", "precision", "f1", "pr_auc"] if c in test.columns]
    long = test.melt(id_vars="model", value_vars=metric_cols, var_name="Metric")
    long["Metric"] = long["Metric"].map(lambda x: METRIC_LABELS.get(x, x))
    fig = px.bar(
        long, x="Metric", y="value", color="model", barmode="group",
        color_discrete_map=MODEL_COLORS,
        labels={"value": "Score", "model": "Model"},
    )
    styled_fig(
        fig, title="Test-year metrics comparison", height=380,
        yaxis_title="Score", yaxis_tickformat=".0%",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=""),
    )
    st.plotly_chart(fig, width="stretch")

    # ── Confusion matrix & curves ─────────────────────────────────────────────
    c1, c2 = st.columns(2)
    cms = safe.get("confusion_matrices_test", {})
    if cms:
        with c1:
            st.markdown("#### Confusion Matrix")
            cm_name = st.selectbox(
                "Model", list(cms),
                index=(list(cms).index(safe["best_model"])
                       if safe["best_model"] in cms else 0),
                key="cm_model",
            )
            cm = np.array(cms[cm_name])
            fig = px.imshow(
                cm, text_auto=",d",
                x=["Predicted RUN", "Predicted BRAKE"],
                y=["Actual RUN", "Actual BRAKE"],
                color_continuous_scale="Blues",
                labels={"x": "Predicted", "y": "Actual"},
            )
            styled_fig(fig, coloraxis_showscale=False, height=380, title=cm_name)
            st.plotly_chart(fig, width="stretch")
            st.caption(
                f"Caught storms (TP): **{cm[1, 1]:,}** · Missed storms (FN): **{cm[1, 0]:,}** · "
                f"False alarms (FP): **{cm[0, 1]:,}**"
            )

    curves = load_table(FILES["curves"])
    if curves is not None:
        with c2:
            st.markdown("#### Precision–Recall & ROC Curves")
            kind = st.radio(
                "Curve type", ["Precision–Recall", "ROC"],
                horizontal=True, label_visibility="collapsed",
            )
            k = "pr" if kind.startswith("Precision") else "roc"
            fig = px.line(
                curves[curves["curve"] == k], x="x", y="y", color="model",
                labels={
                    "x": "Recall" if k == "pr" else "False Positive Rate",
                    "y": "Precision" if k == "pr" else "True Positive Rate",
                    "model": "Model",
                },
                color_discrete_map=MODEL_COLORS,
            )
            styled_fig(fig, title=f"{kind} curves (test period)", height=380)
            st.plotly_chart(fig, width="stretch")

    # ── Regional performance ──────────────────────────────────────────────────
    st.markdown("#### 🌍 Regional Performance (Geographic Generalization)")
    st.caption(
        "Hazard recall per site across India's wind zones — checking whether the models suffer "
        "from geographic bias."
    )
    per_site = load_table("metrics_per_site_test.csv")
    if per_site is not None:
        piv = per_site.pivot_table(index=["zone", "site"], columns="model", values="recall")
        piv.index = [f"{s} ({z})" for z, s in piv.index]
        fig = px.imshow(
            piv, text_auto=".2f", color_continuous_scale="RdYlGn",
            zmin=0, zmax=1, aspect="auto",
        )
        styled_fig(
            fig, title="Recall per site on test years (blank = zero hazardous hours)",
            height=max(320, len(piv) * 34),
        )
        st.plotly_chart(fig, width="stretch")

    lozo = load_table("leave_one_zone_out.csv")
    if lozo is not None and len(lozo):
        with st.expander(f"🧭 Leave-one-zone-out cross-validation ({safe['best_model']})"):
            st.caption(
                "Model retrained from scratch excluding each geographic zone, then tested on that "
                "unseen zone to verify regional transferability."
            )
            st.dataframe(lozo.round(3), hide_index=True, width="stretch")

    # ── Feature importance ────────────────────────────────────────────────────
    st.markdown("#### 🔍 Feature Importance")
    imp = load_table("feature_importance.csv")
    if imp is not None:
        combos = (
            imp[["model", "method"]].drop_duplicates()
            .apply(lambda r: f"{r['model']} — {r['method']}", axis=1)
            .tolist()
        )
        pick = st.selectbox("Model & importance method", combos)
        m, meth = pick.split(" — ", 1)
        g = imp[(imp["model"] == m) & (imp["method"] == meth)].copy()
        g = g.reindex(g["importance"].abs().sort_values().index).tail(15)
        fig = px.bar(
            g, x="importance", y="feature", orientation="h",
            color_discrete_sequence=["#2E86C1"],
            labels={"importance": "Importance", "feature": "Feature"},
        )
        styled_fig(fig, title=f"Top 15 predictive features — {m} ({meth})", height=430)
        st.plotly_chart(fig, width="stretch")

    # ── Details in expanders ──────────────────────────────────────────────────
    with st.expander("📐 How the Hazard Threshold Was Selected"):
        thr = load_table("threshold_selection.csv")
        if thr is not None:
            st.dataframe(thr, hide_index=True, width="stretch")
        st.markdown(
            f"Training threshold: **{safe['hazard_threshold_ms']} m/s** — the highest candidate "
            "that leaves enough hazardous hours in every period. The 25 m/s reference cut-out "
            "is rare in ERA5 hourly averages because ERA5 smooths local peaks over a ~30 km "
            "grid cell."
        )

    with st.expander("⚙️ GridSearchCV Hyperparameter Tuning Results"):
        gs = load_table("gridsearch_results.csv")
        if gs is not None:
            st.dataframe(gs, hide_index=True, width="stretch")


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar & navigation
# ═══════════════════════════════════════════════════════════════════════════════
PAGES = {
    "🏠  Overview":             page_overview,
    "🗺️  Site Suitability Map": page_map,
    "⛰️  Terrain & Land Cover": page_terrain,
    "⚡  Operational Safety":   page_safety,
    "📊  Model Performance":    page_performance,
}

with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center;padding:.35rem 0 .75rem;">
            <div style="font-size:2.4rem;line-height:1.1;">🌬️</div>
            <h2 style="margin:.25rem 0 0;font-size:1.25rem;color:inherit;border:none;padding:0;">
                Wind Energy<br>Intelligence
            </h2>
            <p style="margin:.25rem 0 0;font-size:.78rem;opacity:.7;">
                India Spatial Siting &amp; Safety ML
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")

    st.divider()

    with st.expander("ℹ️ Dashboard Guide", expanded=False):
        st.markdown(
            """
1. **Overview** — Project workflow & key findings
2. **Site Suitability Map** — Interactive wind potential map
3. **Terrain & Land Cover** — Clustering & land-use insights
4. **Operational Safety** — Live & historical storm predictor
5. **Model Performance** — Validation metrics & bias checks
            """
        )

    st.divider()
    st.caption("**Data Sources**")
    st.caption("NIWE 150 m Wind Atlas · SRTM 1″ DEM · ESA WorldCover 2021 · ERA5 (via Open-Meteo)")
    st.caption(f"📂 `{DATA}`")

PAGES[page]()
