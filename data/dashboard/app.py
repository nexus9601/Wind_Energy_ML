"""
India Wind Energy Intelligence Dashboard
=======================================

Streamlit dashboard for "Data-driven spatial siting for wind energy infrastructure
in India using classical machine learning".

Reads lightweight precomputed summaries and tables written by notebook 05 to
`<project>/data/dashboard/app_data/` (override via WIND_APP_DATA).

Run locally:
    streamlit run data/dashboard/app.py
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
# Page configuration & visual system
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="India Wind Energy Intelligence",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container {
        max-width: 1380px;
        padding-top: 1.4rem;
        padding-bottom: 3rem;
    }

    /* Consistent typography & subtle page headers */
    .page-eyebrow {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #2471a3;
        margin-bottom: 0.2rem;
    }
    .page-title {
        font-size: 1.85rem;
        font-weight: 750;
        letter-spacing: -0.02em;
        line-height: 1.15;
        margin: 0 0 0.35rem;
        color: var(--text-color);
    }
    .page-subtitle {
        font-size: 0.96rem;
        color: var(--text-color);
        opacity: 0.76;
        margin: 0 0 1.1rem;
        max-width: 56rem;
        line-height: 1.48;
    }

    /* Hero banner (Overview) */
    .hero-banner {
        background: linear-gradient(135deg, #0f2c47 0%, #1b4f72 52%, #2471a3 100%);
        padding: 1.75rem 2rem 1.55rem;
        border-radius: 14px;
        margin-bottom: 1.15rem;
        box-shadow: 0 6px 20px rgba(15, 44, 71, 0.16);
    }
    .hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #9ed2f6;
        margin-bottom: 0.3rem;
    }
    .hero-banner h1 {
        color: #ffffff;
        margin: 0;
        font-size: 1.95rem;
        font-weight: 750;
        letter-spacing: -0.02em;
        border: none;
        padding: 0;
    }
    .hero-banner p {
        color: #dceefa;
        font-size: 0.98rem;
        margin: 0.45rem 0 0.9rem;
        line-height: 1.5;
        max-width: 54rem;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .hero-pill {
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        background: rgba(255, 255, 255, 0.13);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #eff7fd;
        font-size: 0.78rem;
        font-weight: 500;
    }

    /* Polished metric cards */
    [data-testid="stMetric"] {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.03);
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        opacity: 0.78;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.72rem !important;
        font-weight: 750 !important;
        letter-spacing: -0.02em;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.80rem !important;
    }

    /* Workflow & tier summary cards */
    .info-card {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-top: 3px solid #2471a3;
        border-radius: 10px;
        padding: 0.95rem 1.1rem;
        height: 100%;
    }
    .info-card .card-tag {
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #2471a3;
        margin-bottom: 0.25rem;
    }
    .info-card .card-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: var(--text-color);
        margin-bottom: 0.3rem;
    }
    .info-card p {
        font-size: 0.85rem;
        color: var(--text-color);
        opacity: 0.82;
        margin: 0;
        line-height: 1.45;
    }

    /* Clean insight callout strip */
    .callout-strip {
        background: var(--secondary-background-color);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-left: 4px solid #2471a3;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.35rem 0 0.85rem;
        font-size: 0.88rem;
        line-height: 1.48;
        color: var(--text-color);
    }

    /* Section labels */
    .section-heading {
        font-size: 1.08rem;
        font-weight: 700;
        color: var(--text-color);
        margin: 0.35rem 0 0.15rem;
        letter-spacing: -0.01em;
    }
    .section-caption {
        font-size: 0.84rem;
        color: var(--text-color);
        opacity: 0.72;
        margin: 0 0 0.65rem;
    }

    /* Sidebar polish & pill-like nav */
    section[data-testid="stSidebar"] > div:first-child {
        padding-top: 1.15rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] {
        gap: 0.35rem;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label {
        background: transparent;
        border: 1px solid transparent;
        border-radius: 9px;
        padding: 0.5rem 0.75rem;
        margin: 0;
        width: 100%;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
        background: rgba(128, 128, 128, 0.10);
    }
    section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
        background: rgba(36, 113, 163, 0.14);
        border-color: rgba(36, 113, 163, 0.38);
        font-weight: 650;
    }

    .sidebar-brand {
        padding: 0.15rem 0.25rem 0.55rem;
    }
    .sidebar-brand-title {
        font-size: 1.12rem;
        font-weight: 750;
        letter-spacing: -0.01em;
        color: var(--text-color);
        margin: 0;
        line-height: 1.25;
    }
    .sidebar-brand-sub {
        font-size: 0.78rem;
        color: var(--text-color);
        opacity: 0.68;
        margin: 0.2rem 0 0;
    }
    .sidebar-stat-box {
        background: var(--background-color);
        border: 1px solid rgba(128, 128, 128, 0.16);
        border-radius: 10px;
        padding: 0.7rem 0.85rem;
        font-size: 0.81rem;
        line-height: 1.6;
    }
    .sidebar-stat-row {
        display: flex;
        justify-content: space-between;
        gap: 0.5rem;
    }
    .sidebar-stat-label {
        opacity: 0.72;
    }
    .sidebar-stat-val {
        font-weight: 650;
    }

    /* Tabs spacing */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        margin-bottom: 0.6rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.45rem 0.95rem;
        font-weight: 600;
        font-size: 0.90rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════════
# Paths, palettes & labels
# ═══════════════════════════════════════════════════════════════════════════════
APP_DIR = Path(__file__).resolve().parent


def _find_data_dir():
    if os.environ.get("WIND_APP_DATA"):
        return Path(os.environ["WIND_APP_DATA"])
    for cand in [
        APP_DIR / "app_data",
        APP_DIR.parent / "dashboard" / "app_data",
        APP_DIR.parent / "data" / "dashboard" / "app_data",
        APP_DIR.parent / "data" / "dashboard_app_data",
    ]:
        if cand.is_dir():
            return cand
    return APP_DIR / "app_data"


DATA = _find_data_dir()
SUITABILITY_PNG = "suitability_map.png"

CATEGORY_ORDER = [
    "Very high",
    "High",
    "Moderate",
    "Low",
    "Excluded (constraint)",
    "No data",
]
ELIGIBLE_TIERS = CATEGORY_ORDER[:4]

CATEGORY_COLORS = {
    "Very high": "#0b3c6f",
    "High": "#1f78b4",
    "Moderate": "#56b4d3",
    "Low": "#d4b44a",
    "Excluded (constraint)": "#8d99ae",
    "No data": "#cbd5e1",
}

FEATURE_LABELS = {
    "wind_speed": "Wind speed at 150 m (m/s)",
    "wind_power_density": "Wind power density (W/m²)",
    "elevation_m": "Elevation (m)",
    "slope_deg": "Terrain slope (°)",
    "elevation_std_500m": "Terrain roughness — 500 m std (m)",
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

LANDCOVER_COLORS = {
    "Cropland": "#e0a82e",
    "Bare / sparse": "#c8b08a",
    "Shrubland": "#8d9b52",
    "Grassland": "#70b77e",
    "Tree cover": "#2d6a4f",
    "Built-up": "#d95f59",
    "Water": "#2b8cbe",
}

PCA_FEATURE_NAMES = {
    "wind_speed": "Wind speed (150 m)",
    "log_wind_power_density": "Log wind power density",
    "weibull_k": "Weibull shape (k)",
    "elevation_m": "Elevation (m)",
    "log_slope_deg": "Log terrain slope",
}

STATIC_PLOT_CONFIG = {"displayModeBar": False}
INTERACTIVE_PLOT_CONFIG = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

_PLOTLY_DEFAULTS = dict(
    font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12.5),
    plot_bgcolor="rgba(128, 128, 128, 0.04)",
    paper_bgcolor="rgba(0, 0, 0, 0)",
    margin=dict(l=48, r=20, t=46, b=42),
    title_font=dict(size=14.5),
    title_x=0.0,
)


def styled_fig(fig, **overrides):
    """Apply consistent layout styling to a Plotly figure."""
    fig.update_layout(**{**_PLOTLY_DEFAULTS, **overrides})
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128, 128, 128, 0.12)", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128, 128, 128, 0.12)", zeroline=False)
    return fig


def render_page_header(eyebrow, title, subtitle):
    """Render a consistent header block across analytical pages."""
    st.markdown(
        f"""
        <div class="page-eyebrow">{eyebrow}</div>
        <div class="page-title">{title}</div>
        <div class="page-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title, caption=None):
    """Render a clean section heading and optional muted caption."""
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="section-caption">{caption}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Data-loading helpers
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
        f"**{what}** is not available yet. Run notebook **{notebook}** first to generate "
        f"dashboard artifacts in `data/dashboard/app_data/`.",
        icon="ℹ️",
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Page 1: Overview
# ═══════════════════════════════════════════════════════════════════════════════
def page_overview():
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-eyebrow">Decision Support · Site Suitability</div>
            <h1>India Wind Energy Intelligence</h1>
            <p>
                Classical machine learning workflow identifying <strong>where</strong> across India
                land is physically suitable and wind-rich for utility-scale wind farms.
            </p>
            <div class="hero-pills">
                <span class="hero-pill">NIWE 150 m Wind Atlas</span>
                <span class="hero-pill">NASA SRTM 1″ Terrain</span>
                <span class="hero-pill">ESA WorldCover 2021</span>
                <span class="hero-pill">PCA → K-Means (k = 5) &amp; DBSCAN</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    clus = load_json("clustering_summary.json")
    cat_sum = load_table("suitability_category_summary.csv")
    profiles = load_table("cluster_profiles.csv")

    # ── KPI Ribbon ────────────────────────────────────────────────────────────
    if cat_sum is not None and clus:
        total_pts = int(cat_sum["points"].sum())
        eligible_pts = int(
            cat_sum.loc[cat_sum["suitability"].isin(ELIGIBLE_TIERS), "points"].sum()
        )
        eligible_pct = eligible_pts / total_pts * 100
        top_pts = int(
            cat_sum.loc[cat_sum["suitability"].isin(["Very high", "High"]), "points"].sum()
        )
        share = clus["category_share_pct"]
        top_pct = share.get("Very high", 0) + share.get("High", 0)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "NIWE Grid Points",
            f"{total_pts / 1e6:.2f}M",
            delta=f"{eligible_pct:.1f}% eligible ({eligible_pts / 1e6:.2f}M)",
            delta_color="off",
            help="Total 0.004° NIWE 150 m atlas points screened across India",
        )
        k2.metric(
            "High & Very High Share",
            f"{top_pct:.1f}%",
            delta=f"{top_pts / 1e6:.2f}M high-potential points",
            delta_color="normal",
            help="Combined share of all NIWE points classified as Very high or High",
        )
        k3.metric(
            "Prime Candidate Cells",
            f"{clus['candidate_areas']:,}",
            delta="0.1° cells (≥ 50% Very high)",
            delta_color="off",
            help="Aggregated 0.1° cells dominated by Very high suitability points",
        )
        k4.metric(
            "Cluster Silhouette (k=5)",
            f"{clus['silhouette']:.3f}",
            delta=f"ARI {clus['ari_scaled_vs_pca']:.3f} vs scaled",
            delta_color="off",
            help=f"DBSCAN cross-check: {clus['dbscan']['clusters']} clusters, {clus['dbscan']['noise_pct']:.1f}% noise",
        )
    elif not clus:
        missing("Clustering summary", "05_site_suitability_clustering")

    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)

    # ── Core 2-column executive view: Suitability breakdown + Map preview ─────
    left, right = st.columns([1.3, 1.0], gap="large")

    with left:
        with st.container(border=True):
            render_section_header(
                "National Grid Share by Suitability Category",
                "Distribution of all 19.48M screened NIWE points across 4 eligible tiers and physical exclusions.",
            )
            if cat_sum is not None:
                s = (
                    cat_sum.set_index("suitability")
                    .reindex(CATEGORY_ORDER)
                    .dropna(subset=["share_pct"])
                    .reset_index()
                )
                s["label_text"] = s.apply(
                    lambda r: f"{r['share_pct']:.2f}%  ({r['points'] / 1e6:.2f}M)"
                    if r["points"] >= 100_000
                    else f"{r['share_pct']:.2f}%  ({int(r['points']):,})",
                    axis=1,
                )
                fig = px.bar(
                    s,
                    x="share_pct",
                    y="suitability",
                    orientation="h",
                    color="suitability",
                    color_discrete_map=CATEGORY_COLORS,
                    category_orders={"suitability": CATEGORY_ORDER},
                    text="label_text",
                    labels={"share_pct": "Share of Grid Points (%)", "suitability": ""},
                    height=330,
                )
                fig.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate="<b>%{y}</b><br>Share: %{x:.2f}%<extra></extra>",
                )
                styled_fig(
                    fig,
                    showlegend=False,
                    margin=dict(l=10, r=95, t=12, b=36),
                    xaxis_range=[0, max(s["share_pct"]) * 1.28],
                    xaxis_title="Share of India Grid Points (%)",
                    yaxis_title="",
                )
                fig.update_yaxes(showgrid=False)
                st.plotly_chart(fig, width="stretch", config=STATIC_PLOT_CONFIG)

                excluded_pct = float(
                    s.loc[s["suitability"] == "Excluded (constraint)", "share_pct"].sum()
                )
                st.caption(
                    f"**Exclusion screen:** {excluded_pct:.2f}% of grid points are masked out by water, "
                    "built-up areas, wetlands/mangroves, snow/ice, or slopes > 15° before clustering."
                )

    with right:
        with st.container(border=True):
            render_section_header(
                "National Suitability Map",
                "Full-resolution (~400 m) spatial classification. Open Site Suitability Map to filter and inspect cells.",
            )
            png_path = DATA / SUITABILITY_PNG
            if png_path.exists():
                st.image(str(png_path), width="stretch")
            else:
                missing("Suitability map preview", "05_site_suitability_clustering")

    # ── Pipeline at a glance (3 concise steps) ────────────────────────────────
    st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)
    render_section_header("Pipeline Workflow", "Three stages convert multi-source geospatial grids into ranked wind siting tiers.")
    pts_label = (
        f"{cat_sum['points'].sum() / 1e6:.2f}M grid points"
        if cat_sum is not None
        else "NIWE 150 m atlas"
    )
    c1, c2, c3 = st.columns(3, gap="medium")
    c1.markdown(
        f"""
        <div class="info-card">
            <div class="card-tag">Stage 1 · Data Fusion</div>
            <div class="card-title">Spatial Integration</div>
            <p>Merged <strong>{pts_label}</strong> from the NIWE 150 m wind atlas with
            NASA SRTM 1″ elevation/slope and exact 48×48 ESA WorldCover 2021 land-cover shares.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c2.markdown(
        """
        <div class="info-card" style="border-top-color:#d9822b;">
            <div class="card-tag" style="color:#d9822b;">Stage 2 · Classical ML</div>
            <div class="card-title">Constraints &amp; PCA + K-Means</div>
            <p>Masked non-buildable terrain, removed collinear inputs (|r| &gt; 0.95), compressed
            5 features to <strong>4 PCs (99.6% var)</strong>, and trained K-Means (k = 5).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c3.markdown(
        """
        <div class="info-card" style="border-top-color:#27855b;">
            <div class="card-tag" style="color:#27855b;">Stage 3 · Siting Output</div>
            <div class="card-title">Tier Ranking &amp; Candidate Grid</div>
            <p>Mapped clusters by median wind power density into <strong>4 eligible tiers</strong>
            and aggregated <strong>32,153 cells (0.1°)</strong> to highlight candidate hubs.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Eligible Tier Quick Reference ─────────────────────────────────────────
    if cat_sum is not None:
        st.markdown("<div style='height:0.7rem'></div>", unsafe_allow_html=True)
        render_section_header(
            "Suitability Tier Characteristics",
            "Comparison of eligible categories reveals a clear separation between high-altitude ridges and lowland wind corridors.",
        )
        elig_df = (
            cat_sum.set_index("suitability")
            .reindex(ELIGIBLE_TIERS)
            .dropna(subset=["share_pct"])
            .reset_index()
        )
        tier_notes = {
            "Very high": "High-altitude Himalayan/Ladakh plateaus (~4,895 m avg elevation)",
            "High": "Lowland & coastal commercial corridors (e.g., Tamil Nadu, Gujarat)",
            "Moderate": "Transition hills & mixed tree/grassland terrain (~8.7° avg slope)",
            "Low": "Gentle cropland plains & sheltered interiors with lower wind speeds",
        }
        cols = st.columns(len(elig_df), gap="medium")
        for col_ui, (_, row) in zip(cols, elig_df.iterrows()):
            tier = row["suitability"]
            accent = CATEGORY_COLORS.get(tier, "#2471a3")
            elev_txt = ""
            if profiles is not None and tier in profiles["tier"].values:
                sub_p = profiles[profiles["tier"] == tier]
                weighted_elev = (sub_p["elevation_m"] * sub_p["points"]).sum() / sub_p["points"].sum()
                elev_txt = f" · {weighted_elev:,.0f} m elev"
            col_ui.markdown(
                f"""
                <div class="info-card" style="border-top-color:{accent};">
                    <div class="card-tag" style="color:{accent};">{tier}</div>
                    <div class="card-title">{row['mean_wind_speed']:.2f} m/s · {row['mean_wpd']:.0f} W/m²</div>
                    <p><strong>{row['share_pct']:.2f}%</strong> of grid · {row['mean_slope']:.1f}° slope{elev_txt}<br>
                    <span style="opacity:0.78;">{tier_notes.get(tier, '')}</span></p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Concise Methodology Reference ─────────────────────────────────────────
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    with st.expander("Methodology & Technical Choices", expanded=False):
        st.markdown(
            """
| Aspect | Implementation |
|---|---|
| **Data Sources** | NIWE 150 m Wind Atlas (`19.48M` pts) · SRTM 1″ DEM · ESA WorldCover 2021 (`10 m`) |
| **Exclusion Mask** | Water, built-up land, wetlands/mangroves, permanent snow/ice, or slope `> 15°` (`24.04%` masked; `0.03%` missing) |
| **Feature Selection** | Retained `5` features (`wind_speed`, `log_wind_power_density`, `weibull_k`, `elevation_m`, `log_slope_deg`); dropped collinear `weibull_a`, `air_density`, `log_elevation_std_500m` (`|r| > 0.95`) |
| **Clustering & Validation** | 4 PCA components (`99.64%` variance) → K-Means (`k = 5`, silhouette `0.338`, `ARI = 0.976` vs scaled) + DBSCAN (`5` clusters, `1.13%` noise) |
            """
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Page 2: Site Suitability Map
# ═══════════════════════════════════════════════════════════════════════════════
def page_map():
    render_page_header(
        "Spatial Explorer",
        "Site Suitability Map",
        "Inspect 32,153 aggregated 0.1° cells across India by suitability tier, wind potential, terrain, and land cover.",
    )

    grid = load_table("suitability_grid_0p1deg.parquet")
    if grid is None:
        missing("The suitability grid", "05_site_suitability_clustering")
        return

    options = {
        "Suitability tier (dominant)": "dominant",
        "Wind speed at 150 m (m/s)": "wind_speed",
        "Wind power density (W/m²)": "wind_power_density",
        "Share 'Very high' (%)": "pct_very_high",
        "Share 'High' (%)": "pct_high",
        "Elevation (m)": "elevation_m",
        "Terrain slope (°)": "slope_deg",
        "Cropland (%)": "cropland_pct",
        "Water (%)": "water_pct",
    }

    # ── Clean Top Control Bar ─────────────────────────────────────────────────
    with st.container(border=True):
        ctrl1, ctrl2, ctrl3 = st.columns([1.6, 2.0, 0.95], gap="medium")
        with ctrl1:
            choice = st.selectbox("Color cells by", list(options), key="map_color_by")
        with ctrl2:
            tier_preset = st.segmented_control(
                "Filter suitability tiers",
                ["All cells", "Eligible only", "High & Very high", "Very high only"],
                default="All cells",
                required=True,
                key="map_tier_filter",
                width="stretch",
            )
        with ctrl3:
            st.markdown("<div style='height:0.2rem'></div>", unsafe_allow_html=True)
            basemap = st.toggle(
                "Background map",
                value=True,
                help="Overlay Carto Positron geographic basemap (requires internet)",
            )

    col = options[choice]
    g = grid.copy()
    g["dominant"] = g["dominant"].astype(str)

    if tier_preset == "Eligible only":
        g = g[g["dominant"].isin(ELIGIBLE_TIERS)]
    elif tier_preset == "High & Very high":
        g = g[g["dominant"].isin(["Very high", "High"])]
    elif tier_preset == "Very high only":
        g = g[g["dominant"] == "Very high"]

    if g.empty:
        st.warning("No grid cells match the selected filter.")
        return

    # ── Live Filtered Summary Strip ───────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cells Shown", f"{len(g):,}", delta=f"{len(g) / len(grid) * 100:.1f}% of India grid", delta_color="off")
    m2.metric("Mean Wind Speed", f"{g['wind_speed'].mean():.2f} m/s")
    m3.metric("Mean Power Density", f"{g['wind_power_density'].mean():.0f} W/m²")
    m4.metric("Median Terrain Slope", f"{g['slope_deg'].median():.1f}°")

    st.markdown("<div style='height:0.45rem'></div>", unsafe_allow_html=True)

    # ── Main Interactive Map + Companion Tier Breakdown ───────────────────────
    map_col, side_col = st.columns([2.75, 1.25], gap="medium")

    with map_col:
        with st.container(border=True):
            custom_cols = [
                "cell_lat", "cell_lon", "dominant", "wind_speed",
                "wind_power_density", "elevation_m", "slope_deg",
                "pct_very_high", "pct_high",
            ]
            hover_tpl = (
                "<b>%{customdata[0]:.2f}°N, %{customdata[1]:.2f}°E</b><br>"
                "Dominant tier: <b>%{customdata[2]}</b><br>"
                "Wind 150 m: %{customdata[3]:.2f} m/s · WPD: %{customdata[4]:.0f} W/m²<br>"
                "Elevation: %{customdata[5]:,.0f} m · Slope: %{customdata[6]:.1f}°<br>"
                "Very high: %{customdata[7]:.0f}% · High: %{customdata[8]:.0f}%<extra></extra>"
            )

            if basemap:
                plot_fn, pos_kwargs = px.scatter_map, dict(
                    lat="cell_lat", lon="cell_lon", zoom=3.65, center={"lat": 22.4, "lon": 81.0}
                )
            else:
                plot_fn, pos_kwargs = px.scatter, dict(x="cell_lon", y="cell_lat")

            if col == "dominant":
                fig = plot_fn(
                    g,
                    color="dominant",
                    color_discrete_map=CATEGORY_COLORS,
                    category_orders={"dominant": CATEGORY_ORDER},
                    custom_data=custom_cols,
                    height=630,
                    **pos_kwargs,
                )
            else:
                lo, hi = np.nanpercentile(g[col], [2, 98])
                if col == "elevation_m":
                    lo = max(0.0, float(lo))
                if hi <= lo:
                    hi = lo + 1.0
                fig = plot_fn(
                    g,
                    color=col,
                    color_continuous_scale="YlGnBu" if col != "slope_deg" else "Cividis",
                    range_color=(lo, hi),
                    custom_data=custom_cols,
                    height=630,
                    labels={col: choice},
                    **pos_kwargs,
                )

            fig.update_traces(marker={"size": 4.5, "opacity": 0.88}, hovertemplate=hover_tpl)

            if basemap:
                fig.update_layout(
                    map_style="carto-positron",
                    paper_bgcolor="rgba(0,0,0,0)",
                    margin={"l": 0, "r": 0, "t": 40 if col == "dominant" else 8, "b": 0},
                    legend=dict(
                        title="",
                        orientation="h",
                        yanchor="bottom",
                        y=1.01,
                        xanchor="left",
                        x=0.0,
                        itemsizing="constant",
                    ),
                    coloraxis_colorbar=dict(title=choice.split("(")[0].strip(), thickness=14, len=0.72),
                )
            else:
                styled_fig(
                    fig,
                    margin={"l": 52, "r": 16, "t": 44 if col == "dominant" else 16, "b": 44},
                    legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, x=0.0, itemsizing="constant"),
                    coloraxis_colorbar=dict(title=choice.split("(")[0].strip(), thickness=14, len=0.72),
                )
                fig.update_yaxes(scaleanchor="x", title="Latitude (°N)")
                fig.update_xaxes(title="Longitude (°E)")

            st.plotly_chart(fig, width="stretch", config=INTERACTIVE_PLOT_CONFIG)

    with side_col:
        with st.container(border=True):
            render_section_header(
                "Selection Breakdown",
                "Tier share and mean wind speed within the current filter.",
            )
            counts = (
                g.groupby("dominant", as_index=False)
                .agg(cells=("dominant", "size"), avg_wind=("wind_speed", "mean"), avg_wpd=("wind_power_density", "mean"))
            )
            counts["share_pct"] = counts["cells"] / len(g) * 100
            counts["dominant"] = pd.Categorical(counts["dominant"], categories=CATEGORY_ORDER, ordered=True)
            counts = counts.sort_values("dominant")

            mini = px.bar(
                counts,
                x="share_pct",
                y="dominant",
                orientation="h",
                color="dominant",
                color_discrete_map=CATEGORY_COLORS,
                category_orders={"dominant": CATEGORY_ORDER},
                text=counts["share_pct"].map(lambda v: f"{v:.1f}%"),
                height=250,
            )
            mini.update_traces(
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{y}</b>: %{x:.1f}%<extra></extra>",
            )
            styled_fig(
                mini,
                showlegend=False,
                margin=dict(l=6, r=46, t=6, b=24),
                xaxis_range=[0, max(counts["share_pct"]) * 1.3],
                xaxis_title="Cells (%)",
                yaxis_title="",
            )
            mini.update_yaxes(showgrid=False)
            st.plotly_chart(mini, width="stretch", config=STATIC_PLOT_CONFIG)

            st.dataframe(
                counts[["dominant", "cells", "avg_wind", "avg_wpd"]],
                hide_index=True,
                width="stretch",
                column_config={
                    "dominant": st.column_config.TextColumn("Tier"),
                    "cells": st.column_config.NumberColumn("Cells", format="%d"),
                    "avg_wind": st.column_config.NumberColumn("Wind", format="%.1f m/s"),
                    "avg_wpd": st.column_config.NumberColumn("WPD", format="%.0f"),
                },
            )

            st.markdown(
                """
                <div class="callout-strip" style="margin-top:0.65rem;margin-bottom:0;">
                    <strong>Geography note:</strong> <em>Very high</em> cells concentrate along
                    4,600–5,600 m Himalayan ridges, whereas <em>High</em> cells capture India's
                    mainland wind corridors (Tamil Nadu, Gujarat, Maharashtra, Karnataka).
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Bottom Explorer Tabs: Candidate Areas, Lowland Corridors, Full Raster ─
    st.markdown("<div style='height:0.55rem'></div>", unsafe_allow_html=True)
    tab_cand, tab_lowland, tab_raster = st.tabs([
        "Top Candidate Areas (Very High)",
        "Lowland Wind Corridors (High)",
        "Full-Resolution Raster (~400 m)",
    ])

    with tab_cand:
        top = load_table("top_candidate_areas.csv")
        if top is not None:
            st.markdown(
                """
                <div class="callout-strip">
                    <strong>256 candidate 0.1° grid cells</strong> have ≥ 50% <em>Very high</em> points
                    (top 50 shown below, ranked by wind power density). All lie in high-altitude
                    Himalayan &amp; Ladakh plateaus (4,660–5,608 m elevation).
                </div>
                """,
                unsafe_allow_html=True,
            )
            cols = [c for c in [
                "rank", "cell_lat", "cell_lon", "wind_speed", "wind_power_density",
                "slope_deg", "elevation_m", "pct_very_high",
            ] if c in top.columns]
            st.dataframe(
                top[cols],
                hide_index=True,
                width="stretch",
                height=360,
                column_config={
                    "rank": st.column_config.NumberColumn("Rank", format="%d"),
                    "cell_lat": st.column_config.NumberColumn("Lat (°N)", format="%.2f"),
                    "cell_lon": st.column_config.NumberColumn("Lon (°E)", format="%.2f"),
                    "wind_speed": st.column_config.NumberColumn("Wind 150 m (m/s)", format="%.2f"),
                    "wind_power_density": st.column_config.NumberColumn("WPD (W/m²)", format="%.0f"),
                    "slope_deg": st.column_config.NumberColumn("Slope (°)", format="%.1f"),
                    "elevation_m": st.column_config.NumberColumn("Elevation (m)", format="%,.0f"),
                    "pct_very_high": st.column_config.NumberColumn("Very High (%)", format="%.1f%%"),
                },
            )
            st.download_button(
                "Download Top 50 Candidate Areas (CSV)",
                top.to_csv(index=False),
                "top_candidate_areas.csv",
                mime="text/csv",
            )
        else:
            missing("Top candidate areas", "05_site_suitability_clustering")

    with tab_lowland:
        lowland = grid[(grid["dominant"] == "High") & (grid["elevation_m"] < 1500)].copy()
        if not lowland.empty:
            st.markdown(
                f"""
                <div class="callout-strip">
                    <strong>{len(lowland):,} mainland 0.1° cells</strong> fall in the <em>High</em> tier
                    below 1,500 m elevation (mean slope {lowland['slope_deg'].mean():.1f}°, mean wind
                    {lowland['wind_speed'].mean():.2f} m/s) — highlighting practical peninsular and
                    western wind corridors.
                </div>
                """,
                unsafe_allow_html=True,
            )
            top_n = st.select_slider("Rows to display", options=[25, 50, 100], value=50, key="lowland_n")
            lowland_top = lowland.sort_values("wind_power_density", ascending=False).head(top_n).copy()
            lowland_top.insert(0, "rank", range(1, len(lowland_top) + 1))
            show_cols = [
                "rank", "cell_lat", "cell_lon", "wind_speed", "wind_power_density",
                "elevation_m", "slope_deg", "cropland_pct", "pct_high",
            ]
            st.dataframe(
                lowland_top[show_cols],
                hide_index=True,
                width="stretch",
                height=360,
                column_config={
                    "rank": st.column_config.NumberColumn("Rank", format="%d"),
                    "cell_lat": st.column_config.NumberColumn("Lat (°N)", format="%.2f"),
                    "cell_lon": st.column_config.NumberColumn("Lon (°E)", format="%.2f"),
                    "wind_speed": st.column_config.NumberColumn("Wind 150 m (m/s)", format="%.2f"),
                    "wind_power_density": st.column_config.NumberColumn("WPD (W/m²)", format="%.0f"),
                    "elevation_m": st.column_config.NumberColumn("Elevation (m)", format="%,.0f"),
                    "slope_deg": st.column_config.NumberColumn("Slope (°)", format="%.1f"),
                    "cropland_pct": st.column_config.NumberColumn("Cropland (%)", format="%.1f%%"),
                    "pct_high": st.column_config.NumberColumn("High Share (%)", format="%.1f%%"),
                },
            )
            st.download_button(
                f"Download Top {top_n} Lowland Wind Corridors (CSV)",
                lowland_top.to_csv(index=False),
                f"lowland_high_corridors_top{top_n}.csv",
                mime="text/csv",
            )

    with tab_raster:
        png = DATA / SUITABILITY_PNG
        if png.exists():
            st.caption("Full-resolution (~400 m per pixel) India wind energy suitability map exported from notebook 05.")
            st.image(str(png), width="stretch")
        else:
            missing("Full-resolution raster map", "05_site_suitability_clustering")


# ═══════════════════════════════════════════════════════════════════════════════
# Page 3: Terrain, Land Cover & Clustering
# ═══════════════════════════════════════════════════════════════════════════════
def page_terrain():
    render_page_header(
        "Diagnostic Analysis",
        "Terrain, Land Cover & Clustering",
        "Inspect feature separation across suitability tiers, land-cover composition, K-Means cluster profiles, and PCA validation.",
    )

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

    tab_dist, tab_lc, tab_pca = st.tabs([
        "Feature Distributions",
        "Land Cover & Cluster Profiles",
        "PCA & Clustering Validation",
    ])

    # ── Tab 1: Feature Distributions ──────────────────────────────────────────
    with tab_dist:
        with st.container(border=True):
            c_var, c_clip, c_excl = st.columns([1.8, 1.1, 1.1], gap="medium")
            with c_var:
                var = st.selectbox(
                    "Variable for tier comparison",
                    numeric,
                    index=numeric.index("wind_speed") if "wind_speed" in numeric else 0,
                    format_func=lambda k: FEATURE_LABELS.get(k, k),
                )
            with c_clip:
                st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
                clip_outliers = st.toggle(
                    "Zoom to 1st–99th pct",
                    value=True,
                    help="Keeps exact boxplot medians/quartiles while hiding extreme outlier compression",
                )
            with c_excl:
                st.markdown("<div style='height:0.3rem'></div>", unsafe_allow_html=True)
                show_excluded = st.toggle(
                    "Include excluded points",
                    value=True,
                    help="Compare eligible tiers against physically constrained points",
                )

        tiers_shown = CATEGORY_ORDER[:5] if show_excluded else ELIGIBLE_TIERS
        s = sample[sample["suitability"].isin(tiers_shown)]

        left, right = st.columns(2, gap="medium")
        with left:
            with st.container(border=True):
                render_section_header(
                    f"{FEATURE_LABELS.get(var, var)} by Tier",
                    "Box medians and interquartile ranges across suitability categories.",
                )
                fig_box = px.box(
                    s,
                    x="suitability",
                    y=var,
                    color="suitability",
                    color_discrete_map=CATEGORY_COLORS,
                    category_orders={"suitability": tiers_shown},
                    points=False,
                    labels={"suitability": "", var: FEATURE_LABELS.get(var, var)},
                    height=410,
                )
                styled_fig(
                    fig_box,
                    showlegend=False,
                    margin=dict(l=52, r=16, t=36, b=42),
                )
                if clip_outliers:
                    lo, hi = np.nanpercentile(s[var].dropna(), [1, 99])
                    if var == "elevation_m":
                        lo = max(0.0, float(lo))
                    if hi > lo:
                        pad = (hi - lo) * 0.06
                        fig_box.update_yaxes(range=[max(0.0, lo - pad) if lo >= 0 else lo - pad, hi + pad])
                st.plotly_chart(fig_box, width="stretch", config=STATIC_PLOT_CONFIG)

        with right:
            with st.container(border=True):
                render_section_header(
                    "Wind Speed vs. Terrain Slope",
                    "15,000-point random sample showing the 15° slope exclusion boundary.",
                )
                s2 = s.sample(min(len(s), 15_000), random_state=0)
                fig_scat = px.scatter(
                    s2,
                    x="slope_deg",
                    y="wind_speed",
                    color="suitability",
                    color_discrete_map=CATEGORY_COLORS,
                    category_orders={"suitability": tiers_shown},
                    opacity=0.45,
                    labels={
                        "slope_deg": "Terrain Slope (°)",
                        "wind_speed": "Wind Speed 150 m (m/s)",
                        "suitability": "",
                    },
                    height=410,
                )
                fig_scat.update_traces(marker={"size": 3.5})
                fig_scat.add_vline(
                    x=15.0,
                    line_width=1.8,
                    line_dash="dash",
                    line_color="#e74c3c",
                    annotation_text="15° slope limit",
                    annotation_position="top right",
                    annotation_font_color="#e74c3c",
                )
                styled_fig(
                    fig_scat,
                    margin=dict(l=52, r=16, t=36, b=42),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.01,
                        xanchor="left",
                        x=0.0,
                        itemsizing="constant",
                    ),
                )
                st.plotly_chart(fig_scat, width="stretch", config=INTERACTIVE_PLOT_CONFIG)

    # ── Tab 2: Land Cover & Cluster Profiles ──────────────────────────────────
    with tab_lc:
        with st.container(border=True):
            render_section_header(
                "Land-Cover Composition by Suitability Category",
                "Mean ESA WorldCover 2021 shares across sampled NIWE cells (0.004° resolution).",
            )
            lc_cols = [c for c in LANDCOVER_LABELS if c in sample.columns]
            s_lc = sample[sample["suitability"].isin(CATEGORY_ORDER[:5])]
            comp = (
                s_lc.groupby("suitability", observed=True)[lc_cols]
                .mean()
                .reset_index()
                .melt(id_vars="suitability", var_name="Land Cover", value_name="Mean %")
            )
            comp["Land Cover"] = comp["Land Cover"].map(lambda c: LANDCOVER_LABELS.get(c, c))

            fig_lc = px.bar(
                comp,
                x="Mean %",
                y="suitability",
                color="Land Cover",
                orientation="h",
                color_discrete_map=LANDCOVER_COLORS,
                category_orders={
                    "suitability": CATEGORY_ORDER[:5],
                    "Land Cover": list(LANDCOVER_COLORS.keys()),
                },
                labels={"suitability": "", "Mean %": "Mean Land-Cover Share (%)"},
                height=340,
            )
            fig_lc.update_traces(
                hovertemplate="<b>%{y}</b> · %{fullData.name}: %{x:.1f}%<extra></extra>"
            )
            styled_fig(
                fig_lc,
                barmode="stack",
                margin=dict(l=16, r=20, t=42, b=38),
                xaxis_range=[0, 100.5],
                legend=dict(
                    title="",
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0.0,
                ),
            )
            fig_lc.update_yaxes(showgrid=False)
            st.plotly_chart(fig_lc, width="stretch", config=STATIC_PLOT_CONFIG)

        if profiles is not None:
            with st.container(border=True):
                render_section_header(
                    "K-Means Cluster Profiles (k = 5)",
                    "Clusters are ordered by median wind power density (WPD). Clusters 0 and 1 both map to 'Low' (forested valleys vs. calm cropland plains).",
                )
                cols = [c for c in [
                    "cluster", "tier", "share_pct", "points", "wind_speed", "median_wpd",
                    "weibull_k", "elevation_m", "slope_deg", "cropland_pct",
                ] if c in profiles.columns]
                st.dataframe(
                    profiles[cols].sort_values("median_wpd", ascending=False),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "cluster": st.column_config.NumberColumn("Cluster", format="%d"),
                        "tier": st.column_config.TextColumn("Assigned Tier"),
                        "share_pct": st.column_config.NumberColumn("Eligible Share", format="%.1f%%"),
                        "points": st.column_config.NumberColumn("NIWE Points", format="%d"),
                        "wind_speed": st.column_config.NumberColumn("Wind (m/s)", format="%.2f"),
                        "median_wpd": st.column_config.NumberColumn("Median WPD", format="%.0f W/m²"),
                        "weibull_k": st.column_config.NumberColumn("Weibull k", format="%.2f"),
                        "elevation_m": st.column_config.NumberColumn("Elevation (m)", format="%,.0f"),
                        "slope_deg": st.column_config.NumberColumn("Slope (°)", format="%.2f"),
                        "cropland_pct": st.column_config.NumberColumn("Cropland (%)", format="%.1f%%"),
                    },
                )

    # ── Tab 3: PCA & Validation ───────────────────────────────────────────────
    with tab_pca:
        r1_left, r1_right = st.columns(2, gap="medium")

        with r1_left:
            var_tab = load_table("pca_explained_variance.csv")
            if var_tab is not None:
                with st.container(border=True):
                    render_section_header(
                        "PCA Explained Variance",
                        "First 4 components capture 99.64% of variance across the 5 retained features.",
                    )
                    cum_labels = [
                        "" if idx == 0 else f"{v * 100:.1f}%"
                        for idx, v in enumerate(var_tab["cumulative"])
                    ]
                    fig_var = go.Figure()
                    fig_var.add_bar(
                        x=var_tab["component"],
                        y=var_tab["explained_variance_ratio"],
                        name="Individual",
                        marker_color="#1f78b4",
                        text=var_tab["explained_variance_ratio"].map(lambda v: f"{v * 100:.1f}%"),
                        textposition="outside",
                    )
                    fig_var.add_scatter(
                        x=var_tab["component"],
                        y=var_tab["cumulative"],
                        name="Cumulative",
                        mode="lines+markers+text",
                        text=cum_labels,
                        textposition="top center",
                        line=dict(color="#d9822b", width=2.5),
                        marker=dict(size=7),
                    )
                    styled_fig(
                        fig_var,
                        yaxis_tickformat=".0%",
                        yaxis_range=[0, 1.16],
                        yaxis_title="Variance Explained",
                        height=355,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.0),
                        margin=dict(l=52, r=16, t=38, b=32),
                    )
                    st.plotly_chart(fig_var, width="stretch", config=STATIC_PLOT_CONFIG)

        with r1_right:
            loadings = load_table("pca_loadings.csv")
            if loadings is not None:
                with st.container(border=True):
                    render_section_header(
                        "PCA Feature Loadings (PC1–PC4)",
                        "Correlation weights showing wind dominance on PC1 and terrain on PC2.",
                    )
                    feat_col = loadings.columns[0]
                    pc_cols = [c for c in ["PC1", "PC2", "PC3", "PC4"] if c in loadings.columns]
                    mat = loadings.set_index(feat_col)[pc_cols]
                    mat.index = [PCA_FEATURE_NAMES.get(idx, idx) for idx in mat.index]
                    fig_load = px.imshow(
                        mat,
                        color_continuous_scale="RdBu_r",
                        zmin=-0.8,
                        zmax=0.8,
                        text_auto=".2f",
                        aspect="auto",
                        height=355,
                    )
                    styled_fig(
                        fig_load,
                        margin=dict(l=145, r=20, t=38, b=32),
                        coloraxis_colorbar=dict(title="Loading", thickness=12, len=0.78),
                    )
                    fig_load.update_xaxes(showgrid=False)
                    fig_load.update_yaxes(showgrid=False)
                    st.plotly_chart(fig_load, width="stretch", config=STATIC_PLOT_CONFIG)

        r2_left, r2_right = st.columns(2, gap="medium")

        with r2_left:
            kmet = load_table("kmeans_k_selection.csv")
            if kmet is not None:
                with st.container(border=True):
                    render_section_header(
                        "K-Means Cluster Selection (k = 2 to 10)",
                        "Silhouette peaks at k = 5 (0.338) in both PCA and standardized feature spaces.",
                    )
                    kd = kmet.copy()
                    kd["Feature Space"] = kd["representation"].map(
                        {"pca": "PCA (4 components)", "scaled": "Standardized (5 features)"}
                    ).fillna(kd["representation"])
                    fig_k = px.line(
                        kd,
                        x="k",
                        y="silhouette",
                        color="Feature Space",
                        color_discrete_map={
                            "PCA (4 components)": "#1f78b4",
                            "Standardized (5 features)": "#d9822b",
                        },
                        markers=True,
                        labels={"k": "Number of Clusters (k)", "silhouette": "Silhouette Score"},
                        height=330,
                    )
                    best_pca = kd[(kd["representation"] == "pca") & (kd["k"] == 5)]
                    if not best_pca.empty:
                        best_y = float(best_pca["silhouette"].iloc[0])
                        fig_k.add_scatter(
                            x=[5],
                            y=[best_y],
                            mode="markers",
                            marker=dict(size=13, color="#2e86c1", symbol="star", line=dict(width=1, color="#ffffff")),
                            name="Selected k = 5",
                            showlegend=False,
                        )
                        fig_k.add_annotation(
                            x=5,
                            y=best_y,
                            text=f"Selected k = 5 ({best_y:.3f})",
                            showarrow=True,
                            arrowhead=2,
                            arrowcolor="#2e86c1",
                            ay=-26,
                            font=dict(size=11.5, color="#2e86c1"),
                        )
                    styled_fig(
                        fig_k,
                        margin=dict(l=52, r=16, t=38, b=36),
                        yaxis_range=[0.19, 0.38],
                        legend=dict(title="", orientation="h", yanchor="bottom", y=1.02, x=0.0),
                    )
                    fig_k.update_xaxes(dtick=1)
                    st.plotly_chart(fig_k, width="stretch", config=STATIC_PLOT_CONFIG)

        with r2_right:
            db = load_table("dbscan_parameter_grid.csv")
            if db is not None:
                with st.container(border=True):
                    render_section_header(
                        "DBSCAN Cross-Check Grid",
                        "Sensitivity sweep confirming low noise (1.13%) at the selected eps factor = 1.5, min_samples = 8.",
                    )
                    db_show = db[[
                        "eps_factor", "min_samples", "clusters",
                        "meaningful_clusters", "noise_pct", "silhouette_non_noise",
                    ]].copy()
                    st.dataframe(
                        db_show,
                        hide_index=True,
                        width="stretch",
                        height=330,
                        column_config={
                            "eps_factor": st.column_config.NumberColumn("Eps Factor", format="%.2f×"),
                            "min_samples": st.column_config.NumberColumn("Min Samples", format="%d"),
                            "clusters": st.column_config.NumberColumn("Clusters", format="%d"),
                            "meaningful_clusters": st.column_config.NumberColumn("Major", format="%d"),
                            "noise_pct": st.column_config.NumberColumn("Noise (%)", format="%.2f%%"),
                            "silhouette_non_noise": st.column_config.NumberColumn("Silhouette", format="%.3f"),
                        },
                    )


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar & navigation
# ═══════════════════════════════════════════════════════════════════════════════
PAGES = {
    "Overview": page_overview,
    "Site Suitability Map": page_map,
    "Terrain & Land Cover": page_terrain,
}

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-title">🌬️ India Wind Siting</div>
            <div class="sidebar-brand-sub">Spatial ML Decision Dashboard</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.divider()

    page = st.radio("Navigate", list(PAGES), label_visibility="collapsed")

    st.divider()

    cat_sum_sb = load_table("suitability_category_summary.csv")
    clus_sb = load_json("clustering_summary.json")
    if cat_sum_sb is not None and clus_sb is not None:
        total_m = cat_sum_sb["points"].sum() / 1e6
        elig_pct_sb = (
            cat_sum_sb.loc[cat_sum_sb["suitability"].isin(ELIGIBLE_TIERS), "points"].sum()
            / cat_sum_sb["points"].sum()
            * 100
        )
        st.markdown(
            f"""
            <div class="sidebar-stat-box">
                <div class="sidebar-stat-row">
                    <span class="sidebar-stat-label">NIWE Points</span>
                    <span class="sidebar-stat-val">{total_m:.2f}M</span>
                </div>
                <div class="sidebar-stat-row">
                    <span class="sidebar-stat-label">Eligible Share</span>
                    <span class="sidebar-stat-val">{elig_pct_sb:.1f}%</span>
                </div>
                <div class="sidebar-stat-row">
                    <span class="sidebar-stat-label">Candidate Cells</span>
                    <span class="sidebar-stat-val">{clus_sb['candidate_areas']:,}</span>
                </div>
                <div class="sidebar-stat-row">
                    <span class="sidebar-stat-label">Model</span>
                    <span class="sidebar-stat-val">PCA + K-Means (k={clus_sb['k']})</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)

    st.caption("**Data Sources**")
    st.caption("NIWE 150 m Atlas · NASA SRTM 1″ DEM · ESA WorldCover 2021")

PAGES[page]()
