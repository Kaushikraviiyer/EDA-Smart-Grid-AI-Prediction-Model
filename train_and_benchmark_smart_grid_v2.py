"""
Reproducible Smart Grid LSTM training and benchmark script.

Assumptions:
- Tetouan dataset is sampled every 10 minutes.
- Uses Zone 1 power consumption and Temperature as the two model features.
- Forecast target is the next 10-minute Zone 1 load.
- Chronological split: first 80% train, last 20% test.
- Scaler is fitted on training rows only.
- This creates a NEW model and scaler; it does not overwrite existing artifacts.
"""
import os
import time
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

DATA_CANDIDATES = [
    "data.csv",
    "Tetuan City power consumption.csv",
]
OUTPUT_DIR = "validated_benchmark"
LOOKBACK = 24
SEASONAL_LAG = 144  # 24 hours at 10-minute sampling
TRAIN_FRACTION = 0.80
EPOCHS = 30
BATCH_SIZE = 64
SEED = 42

np.random.seed(SEED)

def find_dataset():
    for path in DATA_CANDIDATES:
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "Dataset not found. Put data.csv or 'Tetuan City power consumption.csv' "
        "in the same folder as this script."
    )

def find_col(df, candidates):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    for name in candidates:
        if name.lower() in lookup:
            return lookup[name.lower()]
    for col in df.columns:
        low = str(col).strip().lower()
        if any(name.lower() in low for name in candidates):
            return col
    return None

def metrics(actual, predicted):
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    data_path = find_dataset()
    raw = pd.read_csv(data_path)
    raw.columns = [str(c).strip() for c in raw.columns]

    time_col = find_col(raw, ["DateTime", "Date Time", "datetime"])
    temp_col = find_col(raw, ["Temperature"])
    load_col = find_col(raw, ["Zone 1 Power Consumption"])

    if not time_col or not temp_col or not load_col:
        raise ValueError(
            "Required columns not found. Expected DateTime, Temperature, "
            "and Zone 1 Power Consumption. Found: " + ", ".join(raw.columns)
        )

    df = pd.DataFrame({
        "DateTime": pd.to_datetime(raw[time_col], errors="coerce"),
        "Temperature": pd.to_numeric(raw[temp_col], errors="coerce"),
        "Load": pd.to_numeric(raw[load_col], errors="coerce"),
    }).dropna().sort_values("DateTime")
    df = df.drop_duplicates(subset=["DateTime"]).reset_index(drop=True)

    if len(df) < LOOKBACK + 20:
        raise ValueError(f"Not enough valid rows after cleaning: {len(df)}")

    # Chronological split by target rows. Test sequences can use preceding
    # training history as input, but their targets are strictly after split.
    split_idx = int(len(df) * TRAIN_FRACTION)
    if split_idx <= LOOKBACK or split_idx >= len(df) - 1:
        raise ValueError("Invalid chronological split.")

    scaler = MinMaxScaler()
    scaler.fit(df.loc[:split_idx - 1, ["Temperature", "Load"]].to_numpy())

    all_scaled = scaler.transform(df[["Temperature", "Load"]].to_numpy())
    X_train, y_train, X_test, y_test = [], [], [], []
    test_times, persistence, seasonal = [], [], []

    # For each target index, features are only the preceding LOOKBACK rows.
    for target_idx in range(LOOKBACK, len(df)):
        seq = all_scaled[target_idx - LOOKBACK:target_idx]
        if target_idx < split_idx:
            X_train.append(seq)
            y_train.append(all_scaled[target_idx, 1])
        else:
            X_test.append(seq)
            y_test.append(all_scaled[target_idx, 1])
            test_times.append(df.loc[target_idx, "DateTime"])
            persistence.append(df.loc[target_idx - 1, "Load"])
            # 144 steps = 24 hours at 10-minute cadence: same time previous day.
            seasonal.append(df.loc[target_idx - SEASONAL_LAG, "Load"])

    X_train = np.asarray(X_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)
    y_test = np.asarray(y_test, dtype=np.float32)

    model = Sequential([
        Input(shape=(LOOKBACK, 2)),
        LSTM(64, return_sequences=True),
        Dropout(0.2),
        LSTM(32),
        Dense(16, activation="relu"),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mse")
    early_stop = EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True
    )

    model.fit(
        X_train, y_train,
        validation_split=0.1,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        callbacks=[early_stop],
        verbose=1,
    )

    t0 = time.perf_counter()
    scaled_pred = model.predict(X_test, verbose=0).reshape(-1)
    elapsed = time.perf_counter() - t0

    # Inverse-transform load predictions using the fitted two-feature scaler.
    dummy_pred = np.zeros((len(scaled_pred), 2), dtype=float)
    dummy_pred[:, 0] = X_test[:, -1, 0]
    dummy_pred[:, 1] = scaled_pred
    pred_load = scaler.inverse_transform(dummy_pred)[:, 1]
    actual_load = scaler.inverse_transform(
        np.column_stack([X_test[:, -1, 0], y_test])
    )[:, 1]

    persistence = np.asarray(persistence, dtype=float)
    seasonal = np.asarray(seasonal, dtype=float)
    results = []
    for name, pred in [
        ("LSTM (new chronological training)", pred_load),
        ("Persistence (previous observation)", persistence),
        (f"Daily seasonal-naive ({SEASONAL_LAG} steps / 24 hours earlier)", seasonal),
    ]:
        row = {"Model": name, **metrics(actual_load, pred)}
        results.append(row)

    results_df = pd.DataFrame(results)
    predictions_df = pd.DataFrame({
        "DateTime": test_times,
        "Actual_Load": actual_load,
        "LSTM_Prediction": pred_load,
        "Persistence_Prediction": persistence,
        f"Daily_Seasonal_Naive_{SEASONAL_LAG}_Steps_Prediction": seasonal,
    })
    results_df.to_csv(os.path.join(OUTPUT_DIR, "metrics.csv"), index=False)
    predictions_df.to_csv(
        os.path.join(OUTPUT_DIR, "predictions.csv"), index=False
    )
    model.save(os.path.join(OUTPUT_DIR, "smart_grid_lstm_validated.keras"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "smart_grid_scaler_validated.pkl"))

    summary = {
        "dataset": data_path,
        "valid_rows": int(len(df)),
        "train_target_rows": int(len(X_train)),
        "test_target_rows": int(len(X_test)),
        "split_index": int(split_idx),
        "lookback_steps": LOOKBACK,
        "seasonal_baseline_lag_steps": SEASONAL_LAG,
        "sampling_interval": "10 minutes (as supplied; timestamps should be checked)",
        "feature_order": ["Temperature", "Load"],
        "target": "next 10-minute Zone 1 Power Consumption",
        "training_split_fraction": TRAIN_FRACTION,
        "scaler_fit_rows": int(split_idx),
        "batch_inference_ms_per_test_row": float(elapsed * 1000 / len(X_test)),
        "caveats": [
            "This is a newly trained benchmark model, not proof of the original model's training history.",
            "Verify timestamps are consistently spaced at 10-minute intervals.",
            "Zone 1 is used as the load target; no synthetic EV load is added.",
            "The daily seasonal-naive baseline uses the observation 144 steps (24 hours) earlier.",
        ],
    }
    with open(os.path.join(OUTPUT_DIR, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    plt.figure(figsize=(13, 5))
    plt.plot(test_times, actual_load, label="Actual load", linewidth=1.5)
    plt.plot(test_times, pred_load, label="LSTM", linewidth=1.2)
    plt.plot(test_times, persistence, label="Persistence", linewidth=1.0, alpha=0.8)
    plt.plot(test_times, seasonal, label=f"Daily seasonal-naive ({SEASONAL_LAG} steps)", linewidth=1.0, alpha=0.8)
    plt.title("Chronological holdout: actual vs predicted load")
    plt.xlabel("Date/time")
    plt.ylabel("Zone 1 power consumption")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "benchmark_plot.png"), dpi=160)
    plt.close()

    print("\n=== BENCHMARK RESULTS ===")
    print(results_df.to_string(index=False))
    print(f"\nTest observations: {len(X_test)}")
    print(f"Batch-average LSTM inference: {elapsed * 1000 / len(X_test):.3f} ms/row")
    print(f"Outputs saved in: {os.path.abspath(OUTPUT_DIR)}")
    print("NOTE: These results belong to the newly trained model and must not be mixed with earlier saved-model results.")

if __name__ == "__main__":
    main()
