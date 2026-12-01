"""
India Wind Energy Intelligence Dashboard
=======================================

Streamlit dashboard for the project "Data-driven spatial siting for wind energy infrastructure
in India using classical machine learning".

It only reads the compact files that notebook 05 writes to  <project>/data/dashboard/app_data/ .
(Set the environment variable WIND_APP_DATA to use another folder.)

Run locally:   streamlit run data/dashboard/app.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
}

CATEGORY_ORDER = ["Very high", "High", "Moderate", "Low", "Excluded (constraint)", "No data"]
CATEGORY_COLORS = {
    "Very high": "#08519c", "High": "#3182bd", "Moderate": "#9ecae1",
    "Low": "#e6d38a", "Excluded (constraint)": "#bdbdbd", "No data": "#f0f0f0",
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


def missing(what, notebook):
    st.info(
        f"**{what}** is not available yet.  \n"
        f"Run notebook **{notebook}** first — it writes the required file to "
        f"`data/dashboard/app_data/`.  \n"
        f"Currently reading from: `{DATA}`",
        icon="ℹ️",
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
                An end-to-end classical machine learning platform identifying <strong>where</strong> in India
                new wind farms should be built using wind resource, terrain, and land-cover data.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    clus = load_json("clustering_summary.json")
    cat_sum = load_table("suitability_category_summary.csv")

    # ── End-to-end workflow at a glance ───────────────────────────────────────
    pts_label = (f"{cat_sum['points'].sum() / 1e6:.2f}M grid points"
                 if cat_sum is not None else "NIWE 150 m atlas")

    s1, s2, s3 = st.columns(3)
    s1.markdown(
        f"""
        <div class="step-card">
            <div class="step-tag">Step 1 · Data Fusion</div>
            <div class="step-title">Spatial Data Integration</div>
            <p>Combined <strong>{pts_label}</strong> from the NIWE 150 m wind atlas with
            NASA SRTM 1″ elevation/slope and ESA WorldCover 2021 land cover.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s2.markdown(
        """
        <div class="step-card" style="border-top-color:#e67e22;">
            <div class="step-tag" style="color:#e67e22;">Step 2 · Classical ML</div>
            <div class="step-title">Feature Engineering &amp; Clustering</div>
            <p>Excluded physical/land-cover constraints, reduced correlated features with
            <strong>PCA</strong>, and clustered sites via <strong>K-Means</strong> &amp; <strong>DBSCAN</strong>.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    s3.markdown(
        """
        <div class="step-card" style="border-top-color:#27ae60;">
            <div class="step-tag" style="color:#27ae60;">Step 3 · Decision Support</div>
            <div class="step-title">India Suitability Mapping</div>
            <p>Ranks eligible terrain into <strong>5 suitability tiers</strong> and pinpoints
            high-yield <strong>0.1° candidate areas</strong> across India.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("")

    # ── Key-results KPI ribbon ────────────────────────────────────────────────
    if clus:
        share = clus["category_share_pct"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Suitability Clusters", f"{clus['k']} tiers",
                  help=f"K-Means clustering on {clus['representation'].upper()} features")
        k2.metric("High-Potential Area",
                  f"{share.get('Very high', 0) + share.get('High', 0):.1f}%",
                  help="Share of all NIWE points rated 'Very high' or 'High'")
        k3.metric("Candidate Areas", f"{clus['candidate_areas']:,}",
                  help="0.1° grid cells with ≥ 50% 'Very high' suitability")
        k4.metric("Silhouette Score", f"{clus['silhouette']:.3f}",
                  help="Cluster separation quality (higher is better, max 1.0)")
        st.markdown("")

    # ── Site Suitability pipeline summary ─────────────────────────────────────
    st.markdown(
        """
        <div class="pipeline-card blue">
            <h3>🗺️ Wind Farm Site Suitability Pipeline</h3>
            <p class="question">Where in India should new wind farms be built?</p>
            <ul>
                <li><strong>NIWE 150 m Wind Atlas:</strong> wind speed, wind power density, Weibull shape factor (k)</li>
                <li><strong>SRTM 1″ Terrain:</strong> elevation, slope, and 500 m terrain roughness</li>
                <li><strong>ESA WorldCover 2021:</strong> excludes water, built-up land, wetlands/mangroves, snow/ice, and steep (&gt; 15°) terrain</li>
                <li><strong>PCA → K-Means + DBSCAN:</strong> classifies eligible points into suitability tiers</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if clus:
        st.caption(
            f"DBSCAN cross-check: **{clus['dbscan']['clusters']} clusters**, "
            f"**{clus['dbscan']['noise_pct']:.1f}%** noise points"
        )
    else:
        missing("Clustering summary", "05_site_suitability_clustering")

    # ── Category share chart ──────────────────────────────────────────────────
    if cat_sum is not None:
        st.markdown("#### India Grid Share by Suitability Category")
        s = (
            cat_sum.set_index("suitability")
            .reindex(CATEGORY_ORDER)
            .dropna(subset=["share_pct"])
            .reset_index()
        )
        fig = px.bar(
            s, x="suitability", y="share_pct", color="suitability",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"suitability": CATEGORY_ORDER},
            text=s["share_pct"].map(lambda v: f"{v:.1f}%"),
            labels={"suitability": "Suitability Tier", "share_pct": "Share of Grid Points (%)"},
            height=360,
        )
        fig.update_traces(textposition="outside")
        styled_fig(fig, showlegend=False, yaxis_title="Share of India Points (%)")
        st.plotly_chart(fig, width="stretch")

    # ── Map preview ───────────────────────────────────────────────────────────
    if (DATA / FILES["suitability_png"]).exists():
        with st.expander("🗺️ India Wind Suitability Map Preview", expanded=False):
            st.image(
                str(DATA / FILES["suitability_png"]),
                caption="Full-resolution wind energy suitability map of India (open Site Suitability Map for the interactive view)",
                width="stretch",
            )

    # ── About / methodology ───────────────────────────────────────────────────
    with st.expander("📖 Project Methodology & Design Choices"):
        st.markdown(
            """
**Research goal:** Apply classical unsupervised machine learning to guide long-term wind farm
site selection across India using wind resource, terrain, and land-cover constraints.

| Aspect | Site Suitability Pipeline |
|--------|---------------------------|
| **Core Question** | Where should wind farms be built? |
| **Input Data** | NIWE 150 m atlas + SRTM 1″ DEM + ESA WorldCover 2021 |
| **Feature Strategy** | Physical wind & terrain features; exclusion constraints kept separate |
| **Algorithms** | PCA → K-Means (k = 5) & DBSCAN |
| **Validation** | Silhouette score, cluster profiles & DBSCAN cross-check |

**Why these choices matter:**
- **Constraints separated from clustering:** Water bodies, built-up areas, wetlands, snow/ice, and steep slopes (> 15°) are masked out rather than distorting wind-quality clusters.
- **Exact WorldCover aggregation per NIWE cell:** Each `0.004°` NIWE grid cell aligns with `48 × 48` ESA WorldCover pixels, giving exact land-cover percentages.
- **Collinearity filtering (`|r| > 0.95`):** Redundant features (`weibull_a`, `air_density`, `log_elevation_std_500m`) are removed before PCA and clustering.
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


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar & navigation
# ═══════════════════════════════════════════════════════════════════════════════
PAGES = {
    "🏠  Overview":             page_overview,
    "🗺️  Site Suitability Map": page_map,
    "⛰️  Terrain & Land Cover": page_terrain,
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
                India Wind Farm Site Suitability ML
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
            """
        )

    st.divider()
    st.caption("**Data Sources**")
    st.caption("NIWE 150 m Wind Atlas · SRTM 1″ DEM · ESA WorldCover 2021")
    st.caption(f"📂 `{DATA}`")

PAGES[page]()
