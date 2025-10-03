import streamlit as st
import numpy as np
import joblib
from tensorflow.keras.models import load_model

# ✅ Set page config at the very top
st.set_page_config(page_title="🔋 EV Battery RUL Predictor", layout="centered")

# ✅ Load model and scaler
model_path = "C:\\Users\\User\\Downloads\\LSTM_MODEL.h5"
scaler_path = "scaler.pkl"

model = load_model(model_path, compile=False)
scaler = joblib.load(scaler_path)

# ✅ Title
st.title("🔋 EV Battery RUL & Health Predictor")
st.markdown("Enter current sensor values to predict **Remaining Useful Life (RUL)** and **State of Health (SoH)**.")

# ✅ Input columns
col1, col2 = st.columns(2)

with col1:
    voltage_measured = st.number_input("🔌 Voltage Measured (V)", 0.0, 5.0, 3.50, step=0.01)
    current_measured = st.number_input("⚡ Current Measured (A)", 0.0, 10.0, 1.20, step=0.01)
    temperature_measured = st.number_input("🌡 Temperature (°C)", 0.0, 100.0, 40.0, step=0.1)

with col2:
    current_load = st.number_input("🔋 Current Load (A)", 0.0, 10.0, 2.0, step=0.01)
    voltage_load = st.number_input("🔌 Voltage Load (V)", 0.0, 5.0, 3.60, step=0.01)

# ✅ Prediction
if st.button("🚀 Predict Battery Health"):
    input_data = np.array([[voltage_measured, current_measured, temperature_measured, current_load, voltage_load]])
    input_scaled = scaler.transform(input_data)

    # Simulate 10-step sequence by repeating last values
    input_sequence = np.tile(input_scaled, (10, 1)).reshape(1, 10, 5)

    # Predict RUL in seconds
    predicted_rul_seconds = float(model.predict(input_sequence)[0][0])
    predicted_rul_seconds = max(predicted_rul_seconds, 0)

    # Convert to cycles
    seconds_per_cycle = 360
    predicted_rul_cycles = predicted_rul_seconds / seconds_per_cycle

    # Estimate SoH
    max_rul = 7380  # based on NASA dataset
    soh = min(max((predicted_rul_seconds / max_rul) * 100, 0), 100)

    # SoH color indicator
    if soh > 75:
        soh_status = "🟢 Healthy"
    elif soh > 40:
        soh_status = "🟡 Moderate"
    else:
        soh_status = "🔴 Poor"

    # ✅ Display results
    st.info(f"🔁 RUL in Cycles: **{predicted_rul_cycles:.2f} cycles**")
    
    st.markdown(f"### 🔋 State of Health: **{soh:.2f}%** {soh_status}")
    st.progress(int(soh))
