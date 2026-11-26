import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Utaselégedettség Előrejelző",
    page_icon="✈️",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/tree_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    explainer = shap.TreeExplainer(model)
    return model, scaler, explainer

model, scaler, explainer = load_artifacts()

st.title("✈️ Légitársasági Utaselégedettség Előrejelző")
st.markdown(
    "Állítsd be az utas profilját és a szolgáltatások értékeléseit! "
    "A modell megjósolja az elégedettséget, a **SHAP grafikon** pedig megmutatja, "
    "mely tényezők befolyásolták leginkább a döntést."
)

st.sidebar.header("👤 Utas profilja és járata")

gender = st.sidebar.selectbox("Nem", ["Female", "Male"])
customer_type = st.sidebar.selectbox("Ügyféltípus", ["Loyal Customer", "disloyal Customer"])
age = st.sidebar.slider("Életkor", 7, 85, 35)
travel_type = st.sidebar.selectbox("Utazás célja", ["Business travel", "Personal Travel"])
travel_class = st.sidebar.selectbox("Utazási osztály", ["Business", "Eco Plus", "Eco"])
flight_distance = st.sidebar.number_input("Repülési távolság (mérföld)", min_value=30, max_value=5000, value=1000, step=50)
dep_delay = st.sidebar.number_input("Indulási késés (perc)", min_value=0, max_value=1500, value=0, step=5)
arr_delay = st.sidebar.number_input("Érkezési késés (perc)", min_value=0, max_value=1500, value=0, step=5)

st.subheader("⭐ Szolgáltatások értékelése (0 = Nem értelmezhető / N/A, 1–5 = Értékelés)")

col1, col2, col3 = st.columns(3)

with col1:
    online_boarding = st.slider("Online boarding", 0, 5, 4)
    inflight_wifi = st.slider("Inflight wifi service", 0, 5, 3)
    online_booking = st.slider("Ease of Online booking", 0, 5, 3)
    time_convenient = st.slider("Departure/Arrival time convenient", 0, 5, 3)
    gate_location = st.slider("Gate location", 0, 5, 3)

with col2:
    entertainment = st.slider("Inflight entertainment", 0, 5, 4)
    seat_comfort = st.slider("Seat comfort", 0, 5, 4)
    leg_room = st.slider("Leg room service", 0, 5, 3)
    food_drink = st.slider("Food and drink", 0, 5, 3)
    cleanliness = st.slider("Cleanliness", 0, 5, 4)

with col3:
    onboard_service = st.slider("On-board service", 0, 5, 4)
    baggage_handling = st.slider("Baggage handling", 1, 5, 4)
    checkin_service = st.slider("Checkin service", 0, 5, 3)
    inflight_service = st.slider("Inflight service", 0, 5, 4)

input_data = pd.DataFrame([{
    'Gender': 0 if gender == 'Female' else 1,
    'Customer Type': 0 if customer_type == 'disloyal Customer' else 1,
    'Age': age,
    'Type of Travel': 0 if travel_type == 'Personal Travel' else 1,
    'Class': {'Eco': 0, 'Eco Plus': 1, 'Business': 2}[travel_class],
    'Flight Distance': flight_distance,
    'Inflight wifi service': inflight_wifi,
    'Departure/Arrival time convenient': time_convenient,
    'Ease of Online booking': online_booking,
    'Gate location': gate_location,
    'Food and drink': food_drink,
    'Online boarding': online_boarding,
    'Seat comfort': seat_comfort,
    'Inflight entertainment': entertainment,
    'On-board service': onboard_service,
    'Leg room service': leg_room,
    'Baggage handling': baggage_handling,
    'Checkin service': checkin_service,
    'Inflight service': inflight_service,
    'Cleanliness': cleanliness,
    'Departure Delay in Minutes': dep_delay,
    'Arrival Delay in Minutes': float(arr_delay)
}])

input_scaled = pd.DataFrame(
    scaler.transform(input_data),
    columns=input_data.columns
)

st.divider()

if st.button("🔮 Elégedettség előrejelzése", type="primary", use_container_width=True):
    pred = model.predict(input_scaled)[0]
    proba = model.predict_proba(input_scaled)[0][1]

    res_col1, res_col2 = st.columns([1, 2])

    with res_col1:
        st.subheader("Eredmény")
        if pred == 1:
            st.success(f"**Elégedett utas** 🎉")
        else:
            st.error(f"**Elégedetlen vagy semleges utas** 😐")

        st.metric(label="Elégedettség valószínűsége", value=f"{proba * 100:.1f}%")
        if travel_type == "Personal Travel":
            st.info(
                "ℹ️ **Megjegyzés:** A *Personal Travel* szegmensben az osztály-egyensúlytalanság "
                "miatt a modell konzervatívabb (F1-score: 0.69), így óvatosan értelmezendő."
            )

    with res_col2:
        st.subheader("Miért döntött így a modell? (SHAP)")
        shap_values = explainer(input_scaled)

        fig, ax = plt.subplots(figsize=(8, 4))
        shap.plots.waterfall(shap_values[0, :, 1], max_display=8, show=False)
        st.pyplot(plt.gcf())
        plt.clf()