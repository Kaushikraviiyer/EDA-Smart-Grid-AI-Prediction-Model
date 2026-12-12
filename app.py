import os
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from tensorflow.keras.models import load_model

st.set_page_config(
    page_title="SmartGrid AI | Control Center",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#07111f; --panel:#0d1b2a; --panel2:#102337; --line:#1e354b; --text:#e8f1fa; --muted:#8ca5bb; --cyan:#43d9ff; --green:#52e0ae; --amber:#ffc857; --red:#ff5f73; }
.stApp { background: radial-gradient(ellipse at 15% 0%, #102b43 0%, #07111f 48%); color:var(--text); font-family:'Manrope',sans-serif; }
[data-testid="stHeader"] { background:transparent; }
[data-testid="stSidebar"] { background:#081522; border-right:1px solid var(--line); }
.block-container { padding-top:1.5rem; max-width:1600px; }
h1,h2,h3,p,label { color:var(--text); }
h1 { letter-spacing:-1.5px; font-weight:800; }
div[data-testid="stMetric"] { background:linear-gradient(135deg,#10263a,#0b1928); border:1px solid #203d54; padding:18px 20px; border-radius:16px; }
div[data-testid="stMetricLabel"] { color:#9bb2c6; }
div[data-testid="stMetricValue"] { color:#f1f8ff; }
.stButton button { border-radius:10px; border:1px solid #2b6077; background:linear-gradient(90deg,#0c7896,#155d85); color:white; font-weight:700; min-height:44px; }
.stButton button:hover { border-color:var(--cyan); color:white; }
div[data-testid="stTabs"] button { color:#a8bfd2; }
hr { border-color:#20364a; }
.small-muted { color:#8ca5bb; font-size:0.85rem; }
.pill { display:inline-block; padding:5px 10px; border-radius:999px; border:1px solid #24536a; background:#0d2b3d; color:#68ddff; font-size:12px; font-weight:700; }
.hero { background:linear-gradient(120deg,rgba(18,54,78,.92),rgba(9,23,38,.92)); border:1px solid #23445c; border-radius:20px; padding:22px 25px; margin-bottom:18px; }
</style>
""", unsafe_allow_html=True)

# ---------- Load artifacts ----------
@st.cache_resource(show_spinner="Loading the trained LSTM model...")
def get_model(path):
    return load_model(path, compile=False)

@st.cache_resource
def get_scaler(path):
    return joblib.load(path)

def first_existing(candidates):
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None

model_path = first_existing([
    os.path.join("validated_benchmark", "smart_grid_lstm_validated.keras"),
    "smart_grid_lstm_model.h5",
    os.path.join("models", "smart_grid_lstm_model.h5"),
    "/content/smart_grid_lstm_model.h5",
])
scaler_path = first_existing([
    os.path.join("validated_benchmark", "smart_grid_scaler_validated.pkl"),
    "smart_grid_scaler.pkl",
    os.path.join("models", "smart_grid_scaler.pkl"),
    "/content/smart_grid_scaler.pkl",
])

with st.sidebar:
    st.markdown("## ⚡ SMARTGRID AI")
    st.caption("PREDICTIVE GRID INTELLIGENCE")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Load Forecast", "Scenario Lab", "Model Comparison", "Alerts & Health"],
        index=0,
    )
    st.divider()
    st.markdown("**SYSTEM STATUS**")
    st.markdown("🟢 Dashboard interface online")
    st.markdown("🟡 Model connection checked at runtime")
    st.caption("Prototype • Not a utility control system")
    st.divider()
    st.caption("Tetouan City power-consumption dataset")

st.markdown('<div class="hero"><span class="pill">● AI GRID MONITORING</span><h1 style="margin:.6rem 0 .2rem 0">Smart Grid <span style="color:#43d9ff">AI</span></h1><p style="color:#a9c2d5;margin:0">Forecast demand. Explore grid stress. Surface risk before it escalates.</p></div>', unsafe_allow_html=True)

if model_path and scaler_path:
    try:
        model = get_model(model_path)
        scaler = get_scaler(scaler_path)
        artifacts_ready = True
        artifact_message = "Trained model and scaler loaded"
    except Exception as exc:
        artifacts_ready = False
        artifact_message = f"Artifact load error: {exc}"
else:
    artifacts_ready = False
    missing = []
    if not model_path: missing.append("smart_grid_lstm_model.h5")
    if not scaler_path: missing.append("smart_grid_scaler.pkl")
    artifact_message = "Missing: " + ", ".join(missing)

# ---------- Dataset ----------
@st.cache_data
def load_dataset():
    candidates = ["data.csv", "Tetuan City power consumption.csv", "power_consumption.csv"]
    for path in candidates:
        if os.path.isfile(path):
            try:
                df = pd.read_csv(path)
                df.columns = [str(c).strip() for c in df.columns]
                return df, path
            except Exception:
                pass
    return None, None

df, data_path = load_dataset()

def find_col(frame, options):
    lookup = {str(c).strip().lower(): c for c in frame.columns}
    for opt in options:
        if opt.lower() in lookup:
            return lookup[opt.lower()]
    for c in frame.columns:
        low = str(c).lower()
        if any(opt.lower() in low for opt in options):
            return c
    return None

time_col = find_col(df, ["datetime", "date time", "date"]) if df is not None else None
temp_col = find_col(df, ["temperature", "temp"]) if df is not None else None
zone1_col = find_col(df, ["Zone 1 Power Consumption"]) if df is not None else None
if df is not None:
    for c in df.columns:
        if c == time_col:
            df[c] = pd.to_datetime(df[c], errors="coerce")
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")

# The validated benchmark model was trained on the original 10-minute cadence
# using Temperature and Zone 1 Power Consumption (no synthetic EV feature).
load_col = zone1_col

def synthetic_history(n=24*7):
    idx = pd.date_range(end=pd.Timestamp.now().floor("10min"), periods=n, freq="10min")
    rng = np.random.default_rng(17)
    step = np.arange(n)
    hour = idx.hour.to_numpy() + idx.minute.to_numpy()/60.0
    daily = 30000 + 7000*np.sin((hour-7)*2*np.pi/24) + 2500*np.sin((hour-17)*4*np.pi/24)
    weekly = 1500*np.sin(step*2*np.pi/(24*6*7))
    noise = rng.normal(0, 900, n)
    load = np.maximum(1000, daily + weekly + noise)
    temp = 23 + 5*np.sin((hour-8)*2*np.pi/24) + rng.normal(0, 1.4, n)
    return pd.DataFrame({"DateTime":idx, "Temperature":temp, "Total_Load":load})

history = None
if df is not None and time_col is not None and temp_col is not None and load_col is not None:
    history = pd.DataFrame({
        "DateTime": df[time_col],
        "Temperature": df[temp_col],
        "Total_Load": df[load_col],
    }).dropna().sort_values("DateTime")
    history = history.drop_duplicates(subset=["DateTime"]).reset_index(drop=True)

if history is None or len(history) < 24:
    history = synthetic_history()
    history_source = "Illustrative demo data (dataset not detected in expected format)"
else:
    history_source = f"Dataset: {data_path} (10-minute observations; Zone 1 load)"

# Sidebar scenario controls
with st.sidebar:
    st.markdown("### SCENARIO CONTROLS")
    temperature_delta = st.slider("Temperature shift (°C)", -5.0, 12.0, 0.0, 0.5)
    ev_extra = st.slider("Simulated EV demand (%)", 0, 40, 0, 5)
    danger_threshold = st.number_input("Demand warning threshold", min_value=1.0, value=float(np.nanpercentile(history["Total_Load"], 95)), step=50.0)
    st.caption("Scenario changes are illustrative, not measured grid events.")

# Feature order inferred from the saved scaler: Temperature first, Load second.
# The app checks dimensional compatibility and never silently uses the wrong number of features.
def prepare_sequence(frame, temp_shift=0.0, ev_percent=0):
    recent = frame[["Temperature", "Total_Load"]].tail(24).copy()
    recent["Temperature"] = recent["Temperature"] + temp_shift
    recent["Total_Load"] = recent["Total_Load"] * (1 + ev_percent/100.0)
    values = recent[["Temperature", "Total_Load"]].to_numpy(dtype=float)
    scaled = scaler.transform(values)
    return scaled.reshape(1, 24, 2)

prediction = None
prediction_error = None
if artifacts_ready:
    try:
        if getattr(scaler, "n_features_in_", None) != 2:
            raise ValueError(f"Scaler expects {getattr(scaler, 'n_features_in_', 'unknown')} features, but app provides 2.")
        seq = prepare_sequence(history, temperature_delta, ev_extra)
        scaled_pred = np.asarray(model.predict(seq, verbose=0)).reshape(-1)
        # One output value is assumed to represent scaled Total_Load.
        # Inverse-transform only the load dimension, preserving temperature's scale.
        if scaled_pred.size != 1:
            raise ValueError(f"Expected one model output, received {scaled_pred.size}.")
        dummy = np.array([[history["Temperature"].iloc[-1], 0.0]], dtype=float)
        scaled_dummy = scaler.transform(dummy)
        scaled_dummy[0, 1] = scaled_pred[0]
        prediction = float(scaler.inverse_transform(scaled_dummy)[0, 1])
    except Exception as exc:
        prediction_error = str(exc)

# ---------- Helpers ----------
def line_chart(x, series, names, colors=None, height=330):
    fig = go.Figure()
    for i, (y, name) in enumerate(zip(series, names)):
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=name,
            line=dict(width=2.5, color=(colors[i] if colors else None)),
            fill="tozeroy" if i == 0 else None,
            fillcolor="rgba(67,217,255,0.07)" if i == 0 else None,
        ))
    fig.update_layout(
        height=height, margin=dict(l=8,r=8,t=24,b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#c7d8e6", family="Manrope"),
        legend=dict(orientation="h", y=1.12, x=0),
        xaxis=dict(showgrid=False, zeroline=False, color="#829bb0"),
        yaxis=dict(showgrid=True, gridcolor="rgba(120,160,190,.12)", zeroline=False, color="#829bb0"),
        hovermode="x unified",
    )
    return fig

def metric_load(value):
    return f"{value:,.1f}"

# ---------- Pages ----------
if page == "Overview":
    c1,c2,c3,c4 = st.columns(4)
    current_load = float(history["Total_Load"].iloc[-1])
    c1.metric("LATEST OBSERVED LOAD", metric_load(current_load), "dataset / demo history")
    c2.metric("NEXT-STEP FORECAST", metric_load(prediction) if prediction is not None else "Unavailable")
    if prediction is not None:
        risk = prediction >= danger_threshold
        c3.metric("DEMAND RISK", "ELEVATED" if risk else "WITHIN LIMIT", delta="Threshold comparison", delta_color="inverse" if risk else "normal")
    else:
        c3.metric("DEMAND RISK", "MODEL OFFLINE")
    c4.metric("TEMPERATURE", f"{history['Temperature'].iloc[-1]:.1f} °C", f"{temperature_delta:+.1f} °C scenario")
    st.markdown("### Grid demand profile")
    left,right = st.columns([1.7,1])
    with left:
        fig = line_chart(history["DateTime"].tail(72), [history["Total_Load"].tail(72)], ["Observed demand"], height=365)
        if prediction is not None:
            future_x = list(history["DateTime"].tail(1)) + [history["DateTime"].iloc[-1] + pd.Timedelta(minutes=10)]
            fig.add_trace(go.Scatter(x=future_x, y=[current_load, prediction], mode="lines+markers", name="Next-step forecast", line=dict(color="#ffc857",width=3,dash="dash"), marker=dict(size=7)))
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### System readiness")
        st.markdown(f"- **Model:** {'🟢 Loaded' if artifacts_ready else '🔴 Not loaded'}")
        st.markdown(f"- **Scaler:** {'🟢 Loaded' if artifacts_ready else '🔴 Not loaded'}")
        st.markdown(f"- **Data:** {history_source}")
        st.markdown(f"- **Updated:** {datetime.now().strftime('%H:%M:%S')}")
        if prediction_error:
            st.warning(f"Prediction could not be generated: {prediction_error}")
        st.info("Risk labels compare forecast demand with your chosen threshold; they do not guarantee blackout prediction.")
    st.markdown("### Demand pattern")
    hist = history.copy()
    hist["Hour"] = hist["DateTime"].dt.hour
    hourly = hist.groupby("Hour", as_index=False)["Total_Load"].mean()
    st.plotly_chart(line_chart(hourly["Hour"], [hourly["Total_Load"]], ["Average demand by hour"], height=260), use_container_width=True)

elif page == "Load Forecast":
    st.markdown("### Forecast workspace")
    st.write("The validated LSTM accepts the previous 24 observations (4 hours at 10-minute cadence) with temperature and Zone 1 load.")
    if prediction is not None:
        a,b,c = st.columns(3)
        a.metric("Predicted next-step load", metric_load(prediction))
        b.metric("Configured warning threshold", metric_load(danger_threshold))
        c.metric("Margin to threshold", metric_load(danger_threshold-prediction))
    else:
        st.warning("Forecast unavailable. Check the model/scaler paths and the prediction error on Overview.")
    fig = line_chart(history["DateTime"].tail(168), [history["Total_Load"].tail(168)], ["Observed load"], height=400)
    if prediction is not None:
        fig.add_trace(go.Scatter(x=[history["DateTime"].iloc[-1], history["DateTime"].iloc[-1]+pd.Timedelta(minutes=10)], y=[history["Total_Load"].iloc[-1], prediction], mode="lines+markers", name="Forecast", line=dict(color="#ffc857",dash="dash",width=3)))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Forecast is for the next 10-minute step. The validated model uses temperature and Zone 1 load; EV demand remains a separate illustrative scenario control.")

elif page == "Scenario Lab":
    st.markdown("### Scenario Lab")
    st.write("Adjust the controls in the sidebar to explore illustrative demand stress scenarios.")
    s1,s2,s3 = st.columns(3)
    s1.metric("Temperature shift", f"{temperature_delta:+.1f} °C")
    s2.metric("Additional EV demand", f"{ev_extra}%")
    s3.metric("Forecast under scenario", metric_load(prediction) if prediction is not None else "Unavailable")
    baseline_pred = None
    if artifacts_ready:
        try:
            base_seq = prepare_sequence(history, 0.0, 0)
            base_scaled = float(np.asarray(model.predict(base_seq, verbose=0)).reshape(-1)[0])
            dummy = scaler.transform(np.array([[history["Temperature"].iloc[-1], 0.0]], dtype=float))
            dummy[0,1] = base_scaled
            baseline_pred = float(scaler.inverse_transform(dummy)[0,1])
        except Exception:
            pass
    if prediction is not None and baseline_pred is not None:
        st.metric("Change vs baseline", f"{prediction-baseline_pred:+,.1f}", delta="Illustrative scenario effect")
    st.warning("Scenario controls alter model inputs for demonstration. They are not calibrated grid simulations.")
    scenario_df = history.tail(48).copy()
    scenario_df["Scenario load (illustrative)"] = scenario_df["Total_Load"] * (1+ev_extra/100)
    fig = line_chart(scenario_df["DateTime"], [scenario_df["Total_Load"], scenario_df["Scenario load (illustrative)"]], ["Historical load", "Load with EV uplift"], height=370)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Temperature shift is applied to the model input. EV uplift is applied to the load input as a simplified what-if assumption.")


elif page == "Model Comparison":
    st.markdown("### Model performance comparison")
    st.write(
        "This page evaluates the saved LSTM against a persistence baseline "
        "(the next prediction is simply the most recent observed load) on a "
        "chronological holdout from the available dataset."
    )

    st.info(
        "Benchmark note: this page evaluates the newly trained LSTM using a chronological "
        "80/20 split, with the scaler fitted on training rows only. The model uses "
        "temperature and Zone 1 power consumption at 10-minute intervals; EV effects "
        "remain illustrative and are not real EV measurements. Results are specific to "
        "this dataset and test window, and do not prove grid-level overload prevention."
    )

    max_rows = max(1, min(10484, len(history) - 145))
    test_rows = st.slider(
        "Number of most-recent holdout observations to evaluate",
        min_value=1,
        max_value=max_rows,
        value=min(10484, max_rows),
        step=1,
        help="Uses the observations immediately before each target to build a 24-step input sequence."
    )

    if not artifacts_ready:
        st.error("The saved model or scaler could not be loaded. Check the artifact paths.")
    elif len(history) < 30:
        st.error("At least 30 hourly observations are needed for this comparison.")
    else:
        try:
            ordered = history[["DateTime", "Temperature", "Total_Load"]].dropna().sort_values("DateTime").reset_index(drop=True)
            # Each target is predicted using only the previous 24 observations.
            # The test window is the most recent portion of the time-ordered data.
            seasonal_lag = 144  # 24 hours at 10-minute sampling
            start_target = max(seasonal_lag, len(ordered) - int(test_rows))
            actual_values = []
            persistence_values = []
            seasonal_values = []
            sequences = []
            target_times = []

            for target_idx in range(start_target, len(ordered)):
                window = ordered.loc[target_idx - 24:target_idx - 1, ["Temperature", "Total_Load"]].to_numpy(dtype=float)
                if window.shape != (24, 2):
                    continue
                sequences.append(scaler.transform(window))
                actual_values.append(float(ordered.loc[target_idx, "Total_Load"]))
                persistence_values.append(float(ordered.loc[target_idx - 1, "Total_Load"]))
                # Daily seasonal-naive benchmark: same time 24 hours earlier.
                seasonal_values.append(float(ordered.loc[target_idx - seasonal_lag, "Total_Load"]))
                target_times.append(ordered.loc[target_idx, "DateTime"])

            if not sequences:
                st.warning("No valid test sequences could be created.")
            else:
                x_test = np.asarray(sequences, dtype=float)
                t0 = time.perf_counter()
                scaled_outputs = np.asarray(model.predict(x_test, verbose=0)).reshape(-1)
                elapsed = time.perf_counter() - t0

                if len(scaled_outputs) != len(actual_values):
                    raise ValueError(
                        f"Expected {len(actual_values)} model outputs but received {len(scaled_outputs)}."
                    )

                # Inverse-transform only the load feature, keeping the temperature feature
                # at a valid scaled value for the fitted two-feature scaler.
                dummy = np.zeros((len(scaled_outputs), 2), dtype=float)
                # Feature order used by this app: Temperature, Total_Load.
                dummy[:, 0] = x_test[:, -1, 0]
                dummy[:, 1] = scaled_outputs
                lstm_predictions = scaler.inverse_transform(dummy)[:, 1]

                actual = np.asarray(actual_values, dtype=float)
                persistence = np.asarray(persistence_values, dtype=float)
                seasonal = np.asarray(seasonal_values, dtype=float)

                def calculate_metrics(y_true, y_pred):
                    error = y_true - y_pred
                    mae = float(np.mean(np.abs(error)))
                    rmse = float(np.sqrt(np.mean(error ** 2)))
                    return mae, rmse

                lstm_mae, lstm_rmse = calculate_metrics(actual, lstm_predictions)
                base_mae, base_rmse = calculate_metrics(actual, persistence)
                seasonal_mae, seasonal_rmse = calculate_metrics(actual, seasonal)
                avg_ms = elapsed * 1000.0 / len(actual)

                c1, c2, c3 = st.columns(3)
                c1.metric("Test observations", f"{len(actual):,}")
                c2.metric("LSTM MAE", f"{lstm_mae:,.2f}")
                c3.metric("Persistence MAE", f"{base_mae:,.2f}")

                c4, c5, c6 = st.columns(3)
                c4.metric("LSTM RMSE", f"{lstm_rmse:,.2f}")
                c5.metric("Persistence RMSE", f"{base_rmse:,.2f}")
                c6.metric("Seasonal-naive MAE", f"{seasonal_mae:,.2f}")
                st.metric("LSTM batch-average inference time", f"{avg_ms:.3f} ms/row")

                if base_mae > 0:
                    improvement = (base_mae - lstm_mae) / base_mae * 100.0
                    if improvement > 0:
                        st.success(f"LSTM MAE is {improvement:.2f}% lower than the persistence baseline on this holdout.")
                    elif improvement < 0:
                        st.warning(f"LSTM MAE is {abs(improvement):.2f}% higher than the persistence baseline on this holdout.")
                    else:
                        st.info("LSTM and persistence baseline have the same MAE on this holdout.")
                else:
                    st.info("Relative MAE improvement is not defined because the baseline MAE is zero.")

                comparison = pd.DataFrame({
                    "Model": ["Validated LSTM", "Persistence baseline", "Daily seasonal-naive (144 steps)"],
                    "MAE": [lstm_mae, base_mae, seasonal_mae],
                    "RMSE": [lstm_rmse, base_rmse, seasonal_rmse],
                })
                st.markdown("#### Metrics on the same chronological holdout")
                st.dataframe(comparison, use_container_width=True, hide_index=True)

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=target_times, y=actual, mode="lines", name="Actual load", line=dict(width=2)))
                fig.add_trace(go.Scatter(x=target_times, y=lstm_predictions, mode="lines", name="LSTM prediction", line=dict(width=2)))
                fig.add_trace(go.Scatter(x=target_times, y=persistence, mode="lines", name="Persistence baseline", line=dict(width=2, dash="dot")))
                fig.add_trace(go.Scatter(x=target_times, y=seasonal, mode="lines", name="Daily seasonal-naive (144 steps)", line=dict(width=2, dash="dash")))
                fig.update_layout(
                    height=420,
                    margin=dict(l=8, r=8, t=24, b=8),
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#c7d8e6", family="Manrope"),
                    legend=dict(orientation="h", y=1.12, x=0),
                    xaxis=dict(showgrid=False, color="#829bb0", title="Time"),
                    yaxis=dict(showgrid=True, gridcolor="rgba(120,160,190,.12)", color="#829bb0", title="Load"),
                    hovermode="x unified",
                )
                st.plotly_chart(fig, use_container_width=True)

                st.download_button(
                    "Download benchmark predictions (CSV)",
                    data=pd.DataFrame({
                        "DateTime": target_times,
                        "Actual_Load": actual,
                        "LSTM_Prediction": lstm_predictions,
                        "Persistence_Prediction": persistence,
                        "Daily_Seasonal_Naive_Prediction": seasonal,
                    }).to_csv(index=False).encode("utf-8"),
                    file_name="smart_grid_benchmark_results.csv",
                    mime="text/csv",
                )

                st.caption(
                    "Timing measures the batch model.predict call on the current machine; it is not a "
                    "hardware-independent speed guarantee. MAE/RMSE are in the dataset's load units. "
                    "Validate preprocessing and model-training splits before using these figures in the report."
                )
        except Exception as exc:
            st.error(f"Benchmark could not be completed: {exc}")
            st.caption("Check that the saved model predicts one scaled load value and that the scaler uses feature order [Temperature, Total_Load].")

elif page == "Alerts & Health":
    st.markdown("### Alerts & model health")
    if prediction is not None:
        if prediction >= danger_threshold:
            st.error(f"DEMAND THRESHOLD EXCEEDED — forecast {prediction:,.1f} vs threshold {danger_threshold:,.1f}.")
        else:
            st.success(f"Forecast is below the configured demand threshold: {prediction:,.1f} vs {danger_threshold:,.1f}.")
    else:
        st.warning("No model forecast available.")
    st.markdown("#### Artifact and input checks")
    checks = pd.DataFrame([
        {"Check":"Model file found","Status":"PASS" if model_path else "FAIL"},
        {"Check":"Scaler file found","Status":"PASS" if scaler_path else "FAIL"},
        {"Check":"Scaler has 2 features","Status":"PASS" if artifacts_ready and getattr(scaler,"n_features_in_",None)==2 else "FAIL"},
        {"Check":"Model input shape matches (24, 2)","Status":"PASS" if artifacts_ready and tuple(model.input_shape[1:])==(24,2) else "FAIL"},
        {"Check":"Dataset loaded from file","Status":"PASS" if data_path else "DEMO DATA"},
    ])
    st.dataframe(checks, use_container_width=True, hide_index=True)
    if prediction_error:
        st.code(prediction_error)
    st.caption("This prototype provides decision support only. It does not connect to or control physical grid equipment.")

st.divider()
st.caption("SMARTGRID AI • Academic prototype • Forecasts and scenario results require validation before operational use.")
