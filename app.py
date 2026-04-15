import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# -------------------------
# CONFIG
# -------------------------
DATA_CSV = "data/GDD12_engineered_dataset.csv"
LOOKBACK = 24
HORIZON = 12

# -------------------------
# LOAD DATA
# -------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_CSV)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["location", "date"])

# -------------------------
# FORECAST
# -------------------------
def forecast(df, location, year, month):
    g = df[df["location"] == location]
    hist = g.tail(LOOKBACK)

    pred = hist["gw_mean"].values[-12:]

    future_dates = pd.date_range(
        start=pd.Timestamp(year=int(year), month=int(month), day=1),
        periods=HORIZON,
        freq="MS"
    )

    fc = pd.DataFrame({"date": future_dates, "pred_gw": pred})
    return hist, fc

# -------------------------
# UI
# -------------------------
st.set_page_config(layout="wide")
st.title("🌊 Groundwater Forecast and Sustainability System")

df = load_data()

location = st.selectbox("📍 Select Location", df["location"].unique())
year = st.number_input("📅 Select Year", 2020, 2035, 2026)
month = st.selectbox("🗓 Select Month", list(range(1, 13)))

if st.button("🔮 Run Prediction"):

    hist, fc = forecast(df, location, year, month)

    future_rain = hist["rain_sum"].values[-12:]

    combined = pd.DataFrame({
        "date": list(hist["date"]) + list(fc["date"]),
        "gw": list(hist["gw_mean"]) + list(fc["pred_gw"]),
        "rain": list(hist["rain_sum"]) + list(future_rain)
    })

    combined["sustainability"] = (
        combined["gw"].diff(3).fillna(0) +
        combined["rain"].rolling(6, min_periods=1).sum() /
        (combined["rain"].max() + 1e-9)
    )

    # -------------------------
    # 📌 SUMMARY
    # -------------------------
    st.subheader("📌 Summary of Prediction")

    avg_pred = float(np.mean(fc["pred_gw"]))
    trend = "Rising 📈" if fc["pred_gw"].iloc[-1] > fc["pred_gw"].iloc[0] else "Falling 📉"

    if avg_pred > df["gw_mean"].quantile(0.66):
        zone = "Safe ✅"
    elif avg_pred > df["gw_mean"].quantile(0.33):
        zone = "Warning ⚠️"
    else:
        zone = "Critical ❌"

    sus_score = float(combined["sustainability"].iloc[-1])
    if sus_score > 0.2:
        sustainability = "Sustainable 🌱"
    elif sus_score > -0.2:
        sustainability = "At Risk ⚠️"
    else:
        sustainability = "Unsustainable ❌"

    st.write(f"📅 Requested Start Date: {year}-{month:02d}-01")
    st.write("🧠 Prediction Mode: Future forecasting using historical seasonal patterns")
    st.write(f"📊 Data Used Up To: {hist['date'].max().date()}")

    st.write(f"🚦 Groundwater Zone: {zone}")
    st.write(f"📈 Trend Direction: {trend}")
    st.write(f"🌱 Sustainability Status: {sustainability}")
    st.write(f"💧 Avg Predicted Groundwater (12 months): {round(avg_pred,3)} meters")

    # Agriculture
    if "Safe" in zone:
        st.write("🌾 Recommended Crops: Paddy, Sugarcane, Banana")
        st.write("Reason: High water availability supports water-intensive crops without stress.")
    elif "Warning" in zone:
        st.write("🌽 Recommended Crops: Groundnut, Maize, Pulses")
        st.write("Reason: Moderate water availability suits crops with medium water requirements.")
    else:
        st.write("🌿 Recommended Crops: Millets, Low-water crops")
        st.write("Reason: These crops are drought-resistant and suitable for low groundwater levels.")

    # Real estate
    if "Safe" in zone:
        st.write("🏢 Real Estate: Suitable for development")
        st.write("Reason: Adequate groundwater ensures long-term water availability.")
    elif "Warning" in zone:
        st.write("🏢 Real Estate: Requires careful evaluation")
        st.write("Reason: Moderate groundwater may need water management planning.")
    else:
        st.write("🏢 Real Estate: High risk for development")
        st.write("Reason: Low groundwater levels may lead to water scarcity.")

    # Borewell
    if "Safe" in zone:
        st.write("🚰 Borewell: Feasible due to sufficient groundwater availability.")
    elif "Warning" in zone:
        st.write("🚰 Borewell: Possible with caution and proper management.")
    else:
        st.write("🚰 Borewell: Not recommended due to depletion risk.")

    # Insight
    st.write("🔍 Insight: The model predicts groundwater levels for the next 12 months using seasonal historical trends to support planning decisions.")

    # -------------------------
    # 📈 GRAPH 1
    # -------------------------
    st.subheader("📈 Groundwater Levels: Past vs Predicted Future")

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=hist["date"], y=hist["gw_mean"],
                             mode='lines+markers', name='Past Groundwater'))
    fig1.add_trace(go.Scatter(x=fc["date"], y=fc["pred_gw"],
                             mode='lines+markers', name='Predicted Groundwater'))

    fig1.update_layout(
        xaxis_title="Time (Months)",
        yaxis_title="Groundwater Level (meters)",
        hovermode="x unified"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # -------------------------
    # 🌧 GRAPH 2
    # -------------------------
    st.subheader("🌧 Rainfall vs Groundwater")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=combined["date"], y=combined["gw"],
                             mode='lines+markers', name='Groundwater (m)'))
    fig2.add_trace(go.Bar(x=combined["date"], y=combined["rain"],
                          name='Rainfall (mm)', opacity=0.5))

    fig2.update_layout(
        xaxis_title="Time (Months)",
        yaxis_title="Groundwater (line) and Rainfall (bars)",
        hovermode="x unified"
    )

    st.plotly_chart(fig2, use_container_width=True)

    # -------------------------
    # 🌱 GRAPH 3
    # -------------------------
    st.subheader("🌱 Sustainability Trend")

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=combined["date"], y=combined["sustainability"],
                             mode='lines+markers', name='Sustainability Score'))

    fig3.update_layout(
        xaxis_title="Time (Months)",
        yaxis_title="Sustainability Score",
        hovermode="x unified"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # -------------------------
    # DOWNLOAD
    # -------------------------
    st.download_button(
        "⬇ Download Forecast Data",
        data=fc.to_csv(index=False),
        file_name=f"{location}_{year}_{month}.csv"
    )