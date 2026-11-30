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
from datetime import date, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sklearn
import streamlit as st

APP_DIR = Path(__file__).resolve().parent

# Notebooks 05 and 07 write to  <DATA_DIR>/dashboard/app_data/  and this file lives in  <DATA_DIR>/dashboard/ ,
# so the data folder sits right next to app.py. Older layouts are tried as fall-backs.
def _find_data_dir():
    if os.environ.get("WIND_APP_DATA"):
        return Path(os.environ["WIND_APP_DATA"])
    for cand in [APP_DIR / "app_data", APP_DIR.parent / "dashboard" / "app_data",
                 APP_DIR.parent / "data" / "dashboard" / "app_data", APP_DIR.parent / "data" / "dashboard_app_data"]:
        if cand.is_dir():
            return cand
    return APP_DIR / "app_data"


DATA = _find_data_dir()

# File names exactly as written by notebooks 05 and 07
FILES = {
    "suitability_png": "suitability_map.png",              # notebook 05, cell 22
    "test_predictions": "test_predictions.parquet",        # notebook 07, cell 34
    "curves": "curves_test.csv",                           # notebook 07, cell 34
}

CATEGORY_ORDER = ["Very high", "High", "Moderate", "Low", "Excluded (constraint)", "No data"]
CATEGORY_COLORS = {"Very high": "#08519c", "High": "#3182bd", "Moderate": "#9ecae1", "Low": "#e6d38a",
                   "Excluded (constraint)": "#bdbdbd", "No data": "#f0f0f0"}
SHORT_NAMES = {"Logistic Regression": "LogReg", "SVM (RBF kernel)": "SVM", "Random Forest": "Random Forest"}
MODEL_FILES = {"Logistic Regression": "logistic_regression", "SVM (RBF kernel)": "svm_rbf",
               "Random Forest": "random_forest"}
HUB_HEIGHT_M = 150

st.set_page_config(page_title="India Wind Energy Intelligence", layout="wide")


# --------------------------------------------------------------------------------------------------
# Data loading helpers
# --------------------------------------------------------------------------------------------------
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
    st.info(f"{what} is not available yet. Run notebook **{notebook}** first; it writes the file to "
            f"`data/dashboard/app_data/` (currently reading `{DATA}`).")


# --------------------------------------------------------------------------------------------------
# Feature computation for a single prediction (same formulas as notebook 07)
# --------------------------------------------------------------------------------------------------
def shear_alpha(ws10, ws100):
    if ws10 > 0.5 and ws100 > 0.5:
        return float(np.clip(np.log(ws100 / ws10) / np.log(10), 0.0, 0.6))
    return 1 / 7


def build_feature_row(inp, history=None):
    """
    inp: dict with current-hour values (ws10, ws100, wd100, gust10, temp_c, rh_pct, pressure_msl_hpa,
         pressure_sfc_hpa, precip_mm, hour_utc, month) and recent values (ws100_lag1..3, gust10_max_3h,
         pressure_msl_3h_ago, pressure_msl_6h_ago, precip_sum_3h).
    history: optional dict with exact 'ws150_last6' (6 values, oldest→current) to override the
         approximation used in the form.
    """
    alpha = shear_alpha(inp["ws10"], inp["ws100"])
    factor = (HUB_HEIGHT_M / 100) ** alpha
    ws150 = inp["ws100"] * factor
    lag = [inp[f"ws100_lag{i}"] * factor for i in (1, 2, 3)]
    if history and "ws150_last6" in history:
        last6 = np.asarray(history["ws150_last6"], dtype=float)
        lag = list(last6[-2::-1][:3])
    else:
        last6 = np.array([lag[2], lag[2], lag[2], lag[1], lag[0], ws150])   # hours 4–5 ago ≈ 3 h ago
    rho = inp["pressure_sfc_hpa"] * 100 / (287.05 * (inp["temp_c"] + 273.15))
    rad = np.deg2rad(inp["wd100"])
    hour = inp["hour_utc"]
    row = {
        "ws10": inp["ws10"], "ws100": inp["ws100"], "ws150": ws150, "gust10": inp["gust10"],
        "gust_factor": min(inp["gust10"] / max(inp["ws10"], 0.5), 5.0), "shear_alpha": alpha,
        "air_density": rho, "dynamic_pressure": 0.5 * rho * ws150 ** 2, "temp_c": inp["temp_c"],
        "rh_pct": inp["rh_pct"], "pressure_msl_hpa": inp["pressure_msl_hpa"], "precip_mm": inp["precip_mm"],
        "wd100_sin": np.sin(rad), "wd100_cos": np.cos(rad),
        "ws150_lag1": lag[0], "ws150_lag2": lag[1], "ws150_lag3": lag[2],
        "ws150_change_1h": ws150 - lag[0], "ws150_change_3h": ws150 - lag[2],
        "ws150_max_6h": float(last6.max()), "ws150_std_6h": float(np.std(last6, ddof=1)),
        "gust10_max_3h": max(inp["gust10_max_3h"], inp["gust10"]),
        "pressure_change_3h": inp["pressure_msl_hpa"] - inp["pressure_msl_3h_ago"],
        "pressure_change_6h": inp["pressure_msl_hpa"] - inp["pressure_msl_6h_ago"],
        "precip_sum_3h": max(inp["precip_sum_3h"], inp["precip_mm"]),
        "hour_sin": np.sin(2 * np.pi * hour / 24), "hour_cos": np.cos(2 * np.pi * hour / 24),
        "month_sin": np.sin(2 * np.pi * (inp["month"] - 1) / 12),
        "month_cos": np.cos(2 * np.pi * (inp["month"] - 1) / 12),
    }
    return pd.DataFrame([row])


def model_score(bundle, X):
    model = bundle["model"]
    X = X[bundle["features"]]
    return float(model.predict_proba(X)[0, 1] if hasattr(model, "predict_proba") else model.decision_function(X)[0])


# --------------------------------------------------------------------------------------------------
# Pages
# --------------------------------------------------------------------------------------------------
def page_overview():
    st.title("India Wind Energy Intelligence Dashboard")
    st.markdown(
        "Two classical machine-learning pipelines for India's wind sector:\n\n"
        "* **Pipeline A — site suitability:** NIWE 150 m wind atlas + SRTM terrain + ESA WorldCover land "
        "cover → feature engineering and PCA → K-Means / DBSCAN → suitability map.\n"
        "* **Pipeline B — operational safety:** ERA5 hourly weather → Logistic Regression / SVM / Random "
        "Forest → next-hour **RUN** or **PRE-EMPTIVE BRAKE**.")
    clus, safe = load_json("clustering_summary.json"), load_json("safety_summary.json")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Site suitability")
        if clus:
            share = clus["category_share_pct"]
            a, b, c = st.columns(3)
            a.metric("Clusters (k)", clus["k"], help=f"Features: {clus['representation']}")
            b.metric("Very high + High", f"{share.get('Very high', 0) + share.get('High', 0):.1f} %",
                     help="Share of all NIWE points")
            c.metric("Candidate areas", clus["candidate_areas"], help="0.1° cells with ≥ 50 % 'Very high'")
            st.caption(f"Silhouette {clus['silhouette']:.3f} · DBSCAN: {clus['dbscan']['clusters']} clusters, "
                       f"{clus['dbscan']['noise_pct']:.1f} % noise")
            if (DATA / FILES["suitability_png"]).exists():
                st.image(str(DATA / FILES["suitability_png"]), caption="Suitability map (details in section 1)",
                         width="stretch")
        else:
            missing("Clustering summary", "05_site_suitability_clustering")
    with c2:
        st.subheader("Operational safety")
        if safe:
            best = safe["best_model"]
            m = safe["test_metrics"][best]
            a, b, c = st.columns(3)
            a.metric("Best model", SHORT_NAMES.get(best, best), help=best)
            b.metric("Recall (hazard)", f"{m['recall']:.1%}")
            c.metric("Precision", f"{m['precision']:.1%}")
            st.caption(f"Hazard = hub-height (150 m) wind ≥ {safe['hazard_threshold_ms']} m/s in the next hour · "
                       f"test years {safe['split']['test'][0]}–{safe['split']['test'][1]} · "
                       f"reference cut-out {safe['reference_cut_out_ms']} m/s")
            if "onset_recall" in m and m["onset_recall"] == m["onset_recall"]:
                st.caption(f"Storm-onset hours caught: {m['onset_recall']:.1%} (persistence baseline: 0 %)")
            tm = load_table("metrics_test.csv")
            if tm is not None:
                long = tm.melt(id_vars="model", value_vars=[c for c in ["recall", "precision", "pr_auc"] if c in tm],
                               var_name="metric")
                st.plotly_chart(px.bar(long, x="metric", y="value", color="model", barmode="group", height=330,
                                       title="Test-year performance"), width="stretch")
        else:
            missing("Safety model summary", "07_turbine_safety_classification")


def page_map():
    st.title("India wind-farm site suitability")
    grid = load_table("suitability_grid_0p1deg.parquet")
    if grid is None:
        missing("The suitability grid", "05_site_suitability_clustering")
        return
    options = {"Suitability (dominant category)": "dominant", "Wind speed at 150 m (m/s)": "wind_speed",
               "Wind power density (W/m²)": "wind_power_density", "Share 'Very high' (%)": "pct_very_high",
               "Elevation (m)": "elevation_m", "Slope (°)": "slope_deg", "Water (%)": "water_pct",
               "Cropland (%)": "cropland_pct"}
    c1, c2 = st.columns([3, 1])
    choice = c2.selectbox("Colour the map by", list(options))
    hide_excluded = c2.checkbox("Hide excluded / no-data cells", value=False)
    basemap = c2.checkbox("Background map (needs internet)", value=True)
    col = options[choice]
    g = grid.copy()
    g["dominant"] = g["dominant"].astype(str)
    if hide_excluded:
        g = g[g["dominant"].isin(CATEGORY_ORDER[:4])]
    hover = {"wind_speed": ":.2f", "wind_power_density": ":.0f", "slope_deg": ":.1f", "pct_very_high": ":.0f",
             "cell_lat": ":.2f", "cell_lon": ":.2f"}
    if basemap:
        plot, kwargs = px.scatter_map, dict(lat="cell_lat", lon="cell_lon", zoom=3.6, center={"lat": 22.5, "lon": 80.5})
    else:
        plot, kwargs = px.scatter, dict(x="cell_lon", y="cell_lat")
    if col == "dominant":
        fig = plot(g, color="dominant", color_discrete_map=CATEGORY_COLORS, category_orders={"dominant": CATEGORY_ORDER},
                   hover_data=hover, height=720, **kwargs)
    else:
        lo, hi = np.nanpercentile(g[col], [2, 98])
        fig = plot(g, color=col, color_continuous_scale="Viridis", range_color=(lo, hi), hover_data=hover,
                   height=720, **kwargs)
    fig.update_traces(marker={"size": 4})
    fig.update_layout(margin={"l": 0, "r": 0, "t": 0, "b": 0},
                      legend={"title": "Suitability", "yanchor": "top", "y": 0.98, "x": 0.01})
    if basemap:
        fig.update_layout(map_style="carto-positron")
    else:
        fig.update_yaxes(scaleanchor="x", title="Latitude (°N)")
        fig.update_xaxes(title="Longitude (°E)")
    c1.plotly_chart(fig, width="stretch")

    summary = load_table("suitability_category_summary.csv")
    if summary is not None:
        c2.markdown("**Share of all NIWE points**")
        s = summary.set_index("suitability")["share_pct"].reindex(CATEGORY_ORDER).dropna()
        c2.dataframe(s.round(2).rename("%"), width="stretch")

    png = DATA / FILES["suitability_png"]
    if png.exists():
        with st.expander("Full-resolution raster map (one pixel per NIWE point, ~400 m)"):
            st.image(str(png), width="stretch")

    top = load_table("top_candidate_areas.csv")
    if top is not None:
        st.subheader("Top candidate areas (0.1° cells, ≥ 50 % 'Very high', ranked by wind power density)")
        cols = ["rank", "cell_lat", "cell_lon", "wind_speed", "wind_power_density", "slope_deg", "elevation_m",
                "cropland_pct", "pct_very_high"]
        st.dataframe(top[[c for c in cols if c in top.columns]].round(2), hide_index=True,
                     width="stretch")
        st.download_button("Download candidate areas (CSV)", top.to_csv(index=False), "top_candidate_areas.csv")


def page_terrain():
    st.title("Terrain, land cover and clusters")
    sample = load_table("terrain_landcover_sample.parquet")
    profiles = load_table("cluster_profiles.csv")
    if sample is None:
        missing("The terrain / land-cover sample", "05_site_suitability_clustering")
        return
    sample = sample.copy()
    sample["suitability"] = pd.Categorical(sample["suitability"].astype(str), categories=CATEGORY_ORDER)
    numeric = ["wind_speed", "wind_power_density", "elevation_m", "slope_deg", "elevation_std_500m",
               "air_density", "weibull_k", "cropland_pct", "bare_pct", "water_pct", "builtup_pct"]
    numeric = [c for c in numeric if c in sample.columns]

    c1, c2 = st.columns(2)
    var = c1.selectbox("Variable", numeric, index=numeric.index("slope_deg") if "slope_deg" in numeric else 0)
    s = sample[sample["suitability"].isin(CATEGORY_ORDER[:5])]
    fig = px.box(s, x="suitability", y=var, color="suitability", color_discrete_map=CATEGORY_COLORS,
                 category_orders={"suitability": CATEGORY_ORDER}, points=False)
    fig.update_layout(showlegend=False, title=f"{var} by suitability category")
    c1.plotly_chart(fig, width="stretch")

    s2 = s.sample(min(len(s), 15_000), random_state=0)
    fig = px.scatter(s2, x="slope_deg", y="wind_speed", color="suitability", color_discrete_map=CATEGORY_COLORS,
                     category_orders={"suitability": CATEGORY_ORDER}, opacity=0.5,
                     title="Wind speed vs terrain slope (15 000 random points)")
    fig.update_traces(marker={"size": 3})
    c2.plotly_chart(fig, width="stretch")

    lc_cols = [c for c in ["cropland_pct", "bare_pct", "shrub_pct", "grass_pct", "tree_pct", "builtup_pct",
                           "water_pct"] if c in sample.columns]
    comp = s.groupby("suitability", observed=True)[lc_cols].mean().reset_index().melt(
        id_vars="suitability", var_name="land cover", value_name="mean %")
    fig = px.bar(comp, x="suitability", y="mean %", color="land cover", category_orders={"suitability": CATEGORY_ORDER},
                 title="Average land-cover composition (ESA WorldCover) per category")
    st.plotly_chart(fig, width="stretch")

    if profiles is not None:
        st.subheader("K-Means cluster profiles")
        cols = [c for c in ["cluster", "tier", "points", "share_pct", "wind_speed", "median_wpd", "weibull_k",
                            "air_density", "elevation_m", "slope_deg", "elevation_std_500m", "cropland_pct",
                            "complex_terrain"] if c in profiles.columns]
        st.dataframe(profiles[cols].sort_values("median_wpd", ascending=False).round(2), hide_index=True,
                     width="stretch")

    c1, c2 = st.columns(2)
    var_tab = load_table("pca_explained_variance.csv")
    if var_tab is not None:
        fig = go.Figure()
        fig.add_bar(x=var_tab["component"], y=var_tab["explained_variance_ratio"], name="Individual")
        fig.add_scatter(x=var_tab["component"], y=var_tab["cumulative"], name="Cumulative", mode="lines+markers")
        fig.update_layout(title="PCA explained variance", yaxis_tickformat=".0%")
        c1.plotly_chart(fig, width="stretch")
    kmet = load_table("kmeans_k_selection.csv")
    if kmet is not None:
        fig = px.line(kmet, x="k", y="silhouette", color="representation", markers=True,
                      title="K-Means: silhouette score vs k (standardised features vs PCA)")
        c2.plotly_chart(fig, width="stretch")


PRESETS = {
    "Calm day": dict(ws10=3.0, ws100=5.0, gust10=5.5, wd100=230, temp_c=29.0, rh_pct=65.0, pressure_msl_hpa=1008.0,
                     pressure_sfc_hpa=1000.0, precip_mm=0.0, ws100_lag1=5.0, ws100_lag2=5.2, ws100_lag3=5.1,
                     gust10_max_3h=6.0, pressure_msl_3h_ago=1008.5, pressure_msl_6h_ago=1008.8, precip_sum_3h=0.0),
    "Strong monsoon wind": dict(ws10=9.0, ws100=14.0, gust10=15.0, wd100=250, temp_c=27.0, rh_pct=80.0,
                                pressure_msl_hpa=1002.0, pressure_sfc_hpa=995.0, precip_mm=1.0, ws100_lag1=13.5,
                                ws100_lag2=13.0, ws100_lag3=12.8, gust10_max_3h=16.0, pressure_msl_3h_ago=1002.3,
                                pressure_msl_6h_ago=1002.5, precip_sum_3h=2.5),
    "Approaching cyclone": dict(ws10=18.0, ws100=26.0, gust10=33.0, wd100=120, temp_c=26.0, rh_pct=94.0,
                                pressure_msl_hpa=978.0, pressure_sfc_hpa=975.0, precip_mm=12.0, ws100_lag1=23.0,
                                ws100_lag2=20.0, ws100_lag3=17.5, gust10_max_3h=30.0, pressure_msl_3h_ago=984.0,
                                pressure_msl_6h_ago=990.0, precip_sum_3h=28.0),
}


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[f"in_{k}"] = float(v)


def page_safety():
    st.title("Turbine operational safety — next-hour prediction")
    safe = load_json("safety_summary.json")
    available = {n: load_model(s) for n, s in MODEL_FILES.items()}
    available = {n: b for n, b in available.items() if b is not None}
    if not available:
        missing("The trained safety models", "07_turbine_safety_classification")
        return
    best = safe["best_model"] if safe and safe["best_model"] in available else next(iter(available))
    names = list(available)
    model_name = st.selectbox("Model", names, index=names.index(best),
                              help="The best model was chosen on the validation years (F2 score).")
    bundle = available[model_name]
    trained_with = bundle.get("sklearn_version")
    if trained_with and trained_with != sklearn.__version__:
        st.warning(f"Models were trained with scikit-learn {trained_with}, but {sklearn.__version__} is installed. "
                   f"Install the same version (pip install scikit-learn=={trained_with}) to avoid errors.")
    st.caption(f"Hazard definition: hub-height ({bundle['hub_height_m']} m) wind ≥ {bundle['hazard_threshold_ms']} m/s "
               f"in the next hour · decision threshold {bundle['threshold']:.4g} ({bundle['score_type']}) tuned for "
               f"≥ 90 % recall on validation years.")

    tab_live, tab_replay = st.tabs(["Enter current conditions", "Replay a historical storm"])
    with tab_live:
        for k, v in PRESETS["Calm day"].items():
            st.session_state.setdefault(f"in_{k}", float(v))
        st.markdown("Try a scenario, or type in your own readings:")
        b1, b2, b3, _ = st.columns([1, 1, 1, 3])
        for col, name in zip([b1, b2, b3], PRESETS):
            col.button(name, on_click=apply_preset, args=(name,), width="stretch")
        result_box = st.container(border=True)      # filled after the inputs below are read

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Wind (current hour)**")
            ws10 = st.number_input("Wind speed at 10 m (m/s)", 0.0, 80.0, key="in_ws10", step=0.5)
            ws100 = st.number_input("Wind speed at 100 m (m/s)", 0.0, 90.0, key="in_ws100", step=0.5)
            gust10 = st.number_input("Max 10 m gust in the last hour (m/s)", 0.0, 100.0, key="in_gust10", step=0.5)
            wd100 = st.number_input("Wind direction at 100 m (°)", 0.0, 360.0, key="in_wd100", step=10.0)
        with c2:
            st.markdown("**Atmosphere (current hour)**")
            temp_c = st.number_input("Temperature at 2 m (°C)", -40.0, 55.0, key="in_temp_c", step=0.5)
            rh = st.number_input("Relative humidity (%)", 0.0, 100.0, key="in_rh_pct", step=1.0)
            p_msl = st.number_input("Mean-sea-level pressure (hPa)", 880.0, 1060.0, key="in_pressure_msl_hpa", step=0.5)
            p_sfc = st.number_input("Surface pressure (hPa)", 500.0, 1060.0, key="in_pressure_sfc_hpa", step=0.5)
            precip = st.number_input("Precipitation in the last hour (mm)", 0.0, 300.0, key="in_precip_mm", step=0.5)
        with c3:
            st.markdown("**Recent trend**")
            lag1 = st.number_input("100 m wind 1 h ago (m/s)", 0.0, 90.0, key="in_ws100_lag1", step=0.5)
            lag2 = st.number_input("100 m wind 2 h ago (m/s)", 0.0, 90.0, key="in_ws100_lag2", step=0.5)
            lag3 = st.number_input("100 m wind 3 h ago (m/s)", 0.0, 90.0, key="in_ws100_lag3", step=0.5)
            gmax = st.number_input("Max 10 m gust in the last 3 h (m/s)", 0.0, 100.0, key="in_gust10_max_3h", step=0.5)
            p3 = st.number_input("MSL pressure 3 h ago (hPa)", 880.0, 1060.0, key="in_pressure_msl_3h_ago", step=0.5)
            p6 = st.number_input("MSL pressure 6 h ago (hPa)", 880.0, 1060.0, key="in_pressure_msl_6h_ago", step=0.5)
            psum = st.number_input("Precipitation in the last 3 h (mm)", 0.0, 500.0, key="in_precip_sum_3h", step=0.5)
        d1, d2 = st.columns(2)
        day = d1.date_input("Date", value=date(2024, 7, 15))
        hour_ist = d2.slider("Hour of day (IST)", 0, 23, 14)
        # ERA5 (and the training data) are on whole UTC hours; IST = UTC + 5:30
        hour_utc = float(np.floor((hour_ist - 5.5) % 24))

        inp = dict(ws10=ws10, ws100=ws100, gust10=gust10, wd100=wd100, temp_c=temp_c, rh_pct=rh,
                   pressure_msl_hpa=p_msl, pressure_sfc_hpa=p_sfc, precip_mm=precip, ws100_lag1=lag1,
                   ws100_lag2=lag2, ws100_lag3=lag3, gust10_max_3h=gmax, pressure_msl_3h_ago=p3,
                   pressure_msl_6h_ago=p6, precip_sum_3h=psum, hour_utc=hour_utc, month=day.month)
        X = build_feature_row(inp)
        score = model_score(bundle, X)
        brake = score >= bundle["threshold"]

        r1, r2 = result_box.columns([1, 2])
        with r1:
            if brake:
                st.error("### PRE-EMPTIVE BRAKE\nHazardous hub-height wind expected within the next hour.")
            else:
                st.success("### RUN\nNo hazardous wind expected in the next hour.")
            st.metric("Hazard score", f"{score:.3f}", delta=f"{score - bundle['threshold']:+.3f} vs threshold",
                      delta_color="inverse")
        with r2:
            row = X.iloc[0]
            a, b, c, d = st.columns(4)
            a.metric("Hub-height wind (150 m)", f"{row['ws150']:.1f} m/s")
            b.metric("Wind shear α", f"{row['shear_alpha']:.2f}")
            c.metric("Gust factor", f"{row['gust_factor']:.2f}")
            d.metric("Wind load ½ρv²", f"{row['dynamic_pressure']:.0f} Pa")
            st.caption("Hub-height wind is extrapolated from the 10 m and 100 m winds with the power law "
                       "v₁₅₀ = v₁₀₀·1.5^α. Values 4–5 h ago are assumed equal to the value 3 h ago.")
        with result_box.expander("All model inputs"):
            st.dataframe(X.T.rename(columns={0: "value"}).round(4), width="stretch")

    with tab_replay:
        preds = load_table(FILES["test_predictions"])
        if preds is None:
            missing("Test-period predictions", "07_turbine_safety_classification")
            return
        slug = MODEL_FILES[model_name]
        col = f"score_{slug}"
        preds = preds.copy()
        preds["time"] = pd.to_datetime(preds["time"])
        preds["day"] = preds["time"].dt.floor("D")
        events = (preds.groupby(["site", "day"])["ws150"].max().reset_index()
                  .sort_values("ws150", ascending=False).drop_duplicates("site").head(12))
        events["label"] = events.apply(lambda r: f"{r['site']} — {r['day']:%d %b %Y} (peak {r['ws150']:.1f} m/s)", axis=1)
        pick = st.selectbox("Strongest event per site in the test years", events["label"].tolist())
        ev = events[events["label"] == pick].iloc[0]
        win = preds[(preds["site"] == ev["site"])
                    & preds["time"].between(ev["day"] - timedelta(days=2), ev["day"] + timedelta(days=2))]
        alarm = win[col] >= bundle["threshold"]
        fig = go.Figure()
        fig.add_scatter(x=win["time"], y=win["ws150"], name="Hub-height wind (m/s)", line={"color": "#08519c"})
        fig.add_hline(y=bundle["hazard_threshold_ms"], line_dash="dash", line_color="#C44E52",
                      annotation_text="hazard threshold")
        fig.add_scatter(x=win.loc[alarm, "time"], y=win.loc[alarm, "ws150"], mode="markers",
                        name="PRE-EMPTIVE BRAKE predicted", marker={"color": "#F28E2B", "size": 7})
        fig.add_scatter(x=win["time"], y=win[col], name="Hazard score", yaxis="y2", line={"color": "#999", "width": 1})
        fig.update_layout(height=480, yaxis={"title": "m/s"}, legend={"orientation": "h", "y": -0.2},
                          yaxis2={"title": "score", "overlaying": "y", "side": "right", "showgrid": False},
                          title=f"{ev['site']}: actual hub-height wind and model alarms (UTC)")
        st.plotly_chart(fig, width="stretch")
        actual = win["target"].to_numpy() == 1
        pred = alarm.to_numpy()
        a, b, c = st.columns(3)
        a.metric("Hazardous hours (next-hour)", int(actual.sum()))
        b.metric("Caught by the model", int((actual & pred).sum()))
        c.metric("False alarms", int((~actual & pred).sum()))


def page_performance():
    st.title("Model performance")
    safe = load_json("safety_summary.json")
    test = load_table("metrics_test.csv")
    if test is None or safe is None:
        missing("Model metrics", "07_turbine_safety_classification")
        return
    st.markdown(f"Test years **{safe['split']['test'][0]}–{safe['split']['test'][1]}** (never used for training or "
                f"threshold tuning) · {safe['hazard_hours']['test']:,} hazardous hours out of {safe['rows']['test']:,}.")
    cols = [c for c in ["model", "threshold", "recall", "onset_recall", "precision", "f1", "f2", "accuracy", "roc_auc",
                        "pr_auc", "tp", "fn", "fp"] if c in test.columns]
    num = [c for c in cols if c not in ("model", "tp", "fn", "fp")]
    fmt = {c: "{:.3f}" for c in num}
    fmt["threshold"] = "{:.4g}"
    st.dataframe(test[cols].style.format(fmt, na_rep="–")
                 .highlight_max(subset=[c for c in ["recall", "onset_recall", "f2", "pr_auc"] if c in cols],
                                color="#c7e9c0"),
                 hide_index=True, width="stretch")
    st.caption("Accuracy is shown for completeness but is misleading here: hazardous hours are rare, so predicting "
               "RUN all the time already gives very high accuracy. Recall, F2 and PR-AUC are the key metrics. "
               "**Onset recall** = share of storm-onset hours (hazard next hour, calm now) that were caught; the "
               "persistence baseline scores 0 on it by construction.")

    long = test.melt(id_vars="model", value_vars=["recall", "precision", "f1", "pr_auc"], var_name="metric")
    st.plotly_chart(px.bar(long, x="metric", y="value", color="model", barmode="group",
                           title="Test-year metrics by model"), width="stretch")

    c1, c2 = st.columns(2)
    cms = safe.get("confusion_matrices_test", {})
    if cms:
        name = c1.selectbox("Confusion matrix", list(cms), index=list(cms).index(safe["best_model"])
                            if safe["best_model"] in cms else 0)
        cm = np.array(cms[name])
        fig = px.imshow(cm, text_auto=",d", x=["RUN", "BRAKE"], y=["RUN", "BRAKE"], color_continuous_scale="Blues",
                        labels={"x": "Predicted", "y": "Actual"}, title=name)
        fig.update_layout(coloraxis_showscale=False)
        c1.plotly_chart(fig, width="stretch")
    curves = load_table(FILES["curves"])
    if curves is not None:
        kind = c2.radio("Curve", ["Precision–recall", "ROC"], horizontal=True)
        k = "pr" if kind.startswith("Precision") else "roc"
        fig = px.line(curves[curves["curve"] == k], x="x", y="y", color="model",
                      labels={"x": "Recall" if k == "pr" else "False positive rate",
                              "y": "Precision" if k == "pr" else "True positive rate"}, title=f"{kind} curves (test)")
        c2.plotly_chart(fig, width="stretch")

    st.subheader("Regional performance (geographic bias)")
    per_site = load_table("metrics_per_site_test.csv")
    if per_site is not None:
        piv = per_site.pivot_table(index=["zone", "site"], columns="model", values="recall")
        piv.index = [f"{s} ({z})" for z, s in piv.index]
        fig = px.imshow(piv, text_auto=".2f", color_continuous_scale="RdYlGn", zmin=0, zmax=1, aspect="auto",
                        title="Recall per site on the test years (blank = no hazardous hours)")
        st.plotly_chart(fig, width="stretch")
    lozo = load_table("leave_one_zone_out.csv")
    if lozo is not None and len(lozo):
        st.markdown(f"**Leave-one-zone-out** ({safe['best_model']} retrained without the zone, tested on it)")
        st.dataframe(lozo.round(3), hide_index=True, width="stretch")

    st.subheader("Feature importance")
    imp = load_table("feature_importance.csv")
    if imp is not None:
        combos = imp[["model", "method"]].drop_duplicates().apply(lambda r: f"{r['model']} — {r['method']}", axis=1).tolist()
        pick = st.selectbox("Importance type", combos)
        m, meth = pick.split(" — ", 1)
        g = imp[(imp["model"] == m) & (imp["method"] == meth)].copy()
        g = g.reindex(g["importance"].abs().sort_values().index).tail(15)
        st.plotly_chart(px.bar(g, x="importance", y="feature", orientation="h"), width="stretch")

    with st.expander("How the hazard threshold was chosen"):
        thr = load_table("threshold_selection.csv")
        if thr is not None:
            st.dataframe(thr, hide_index=True, width="stretch")
        st.markdown(f"Training threshold: **{safe['hazard_threshold_ms']} m/s** — the highest candidate that "
                    "leaves enough hazardous hours in every period. The 25 m/s reference cut-out is rare in ERA5 "
                    "hourly averages because ERA5 smooths local peaks over a ~30 km grid cell.")
    with st.expander("GridSearchCV results"):
        gs = load_table("gridsearch_results.csv")
        if gs is not None:
            st.dataframe(gs, hide_index=True, width="stretch")


PAGES = {
    "Overview": page_overview,
    "1 · Suitability map": page_map,
    "2 · Terrain and land cover": page_terrain,
    "3 · Operational safety": page_safety,
    "4 · Model performance": page_performance,
}

with st.sidebar:
    st.header("Wind Energy Intelligence")
    page = st.radio("Section", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.caption("Data: NIWE 150 m wind atlas · SRTM 1″ DEM · ESA WorldCover 2021 · ERA5 (via Open-Meteo)")
    st.caption(f"Reading files from `{DATA}`")

PAGES[page]()
