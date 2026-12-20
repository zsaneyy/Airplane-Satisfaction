import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Utaselégedettség Előrejelző",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    model = joblib.load("models/tree_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    explainer = shap.TreeExplainer(model)
    return model, scaler, explainer

model, scaler, explainer = load_artifacts()

PRESETS = {
    "mintautas": {
        "gender": "Female", "customer_type": "Loyal Customer", "age": 40,
        "travel_type": "Business travel", "travel_class": "Business",
        "flight_distance": 1500, "dep_delay": 0, "arr_delay": 0,
        "online_boarding": 5, "inflight_wifi": 5, "online_booking": 5,
        "time_convenient": 4, "gate_location": 4, "entertainment": 5,
        "seat_comfort": 5, "leg_room": 5, "food_drink": 4, "cleanliness": 5,
        "onboard_service": 5, "baggage_handling": 5, "checkin_service": 5, "inflight_service": 5
    },
    "csalodott_business": {
        "gender": "Male", "customer_type": "disloyal Customer", "age": 34,
        "travel_type": "Business travel", "travel_class": "Business",
        "flight_distance": 1200, "dep_delay": 25, "arr_delay": 30,
        "online_boarding": 1, "inflight_wifi": 1, "online_booking": 2,
        "time_convenient": 3, "gate_location": 3, "entertainment": 2,
        "seat_comfort": 2, "leg_room": 3, "food_drink": 4, "cleanliness": 4,
        "onboard_service": 4, "baggage_handling": 4, "checkin_service": 2, "inflight_service": 4
    },
    "szemelyes_eco": {
        "gender": "Female", "customer_type": "Loyal Customer", "age": 28,
        "travel_type": "Personal Travel", "travel_class": "Eco",
        "flight_distance": 600, "dep_delay": 0, "arr_delay": 0,
        "online_boarding": 4, "inflight_wifi": 4, "online_booking": 4,
        "time_convenient": 4, "gate_location": 4, "entertainment": 4,
        "seat_comfort": 4, "leg_room": 4, "food_drink": 4, "cleanliness": 4,
        "onboard_service": 4, "baggage_handling": 4, "checkin_service": 4, "inflight_service": 4
    },
    "wifi_na": {
        "gender": "Male", "customer_type": "Loyal Customer", "age": 45,
        "travel_type": "Business travel", "travel_class": "Eco",
        "flight_distance": 900, "dep_delay": 0, "arr_delay": 0,
        "online_boarding": 4, "inflight_wifi": 0, "online_booking": 3,
        "time_convenient": 3, "gate_location": 3, "entertainment": 4,
        "seat_comfort": 4, "leg_room": 3, "food_drink": 3, "cleanliness": 4,
        "onboard_service": 4, "baggage_handling": 4, "checkin_service": 3, "inflight_service": 4
    }
}

for key, val in PRESETS["mintautas"].items():
    if key not in st.session_state:
        st.session_state[key] = val

def apply_preset(preset_name):
    for key, val in PRESETS[preset_name].items():
        st.session_state[key] = val

st.title("Légitársasági Utaselégedettség Előrejelző")
st.markdown(
    "Válassz egy gyors minta-utast, vagy állítsd be egyénileg a paramétereket! "
    "A modell megjósolja az elégedettséget, a **SHAP grafikon** pedig megmutatja a döntés okait."
)

st.markdown("**⚡ Gyors minta-utasok betöltése:**")
p_col1, p_col2, p_col3, p_col4 = st.columns(4)
with p_col1:
    st.button("💼 Elégedett Business", on_click=apply_preset, args=("mintautas",), use_container_width=True)
with p_col2:
    st.button("😤 Csalódott Business", on_click=apply_preset, args=("csalodott_business",), use_container_width=True)
with p_col3:
    st.button("🎒 Személyes út (Eco)", on_click=apply_preset, args=("szemelyes_eco",), use_container_width=True)
with p_col4:
    st.button("📶 Wi-Fi = 0 (N/A) teszt", on_click=apply_preset, args=("wifi_na",), use_container_width=True)

st.divider()

st.sidebar.header("👤 Utas profilja és járata")

gender = st.sidebar.selectbox("Nem", ["Female", "Male"], key="gender")
customer_type = st.sidebar.selectbox("Ügyféltípus", ["Loyal Customer", "disloyal Customer"], key="customer_type")
age = st.sidebar.slider("Életkor", 7, 85, key="age")
travel_type = st.sidebar.selectbox("Utazás célja", ["Business travel", "Personal Travel"], key="travel_type")
travel_class = st.sidebar.selectbox("Utazási osztály", ["Business", "Eco Plus", "Eco"], key="travel_class")
flight_distance = st.sidebar.number_input("Repülési távolság (mérföld)", min_value=30, max_value=5000, step=50, key="flight_distance")
dep_delay = st.sidebar.number_input("Indulási késés (perc)", min_value=0, max_value=1500, step=5, key="dep_delay")
arr_delay = st.sidebar.number_input("Érkezési késés (perc)", min_value=0, max_value=1500, step=5, key="arr_delay")

st.subheader("⭐ Szolgáltatások értékelése")
st.caption("0 = Nem értelmezhető (N/A)  |  1 = Nagyon gyenge  |  5 = Kiváló")

tab1, tab2, tab3 = st.tabs([
    "📱 Digitális élmény & Foglalás",
    "🛋️ Fedélzeti kényelem",
    "🧳 Kiszolgálás & Logisztika"
])

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        online_boarding = st.slider("Online boarding", 0, 5, key="online_boarding")
        inflight_wifi = st.slider("Inflight wifi service", 0, 5, key="inflight_wifi")
        online_booking = st.slider("Ease of Online booking", 0, 5, key="online_booking")
    with c2:
        time_convenient = st.slider("Departure/Arrival time convenient", 0, 5, key="time_convenient")
        gate_location = st.slider("Gate location", 0, 5, key="gate_location")

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        seat_comfort = st.slider("Seat comfort", 0, 5, key="seat_comfort")
        leg_room = st.slider("Leg room service", 0, 5, key="leg_room")
        entertainment = st.slider("Inflight entertainment", 0, 5, key="entertainment")
    with c2:
        food_drink = st.slider("Food and drink", 0, 5, key="food_drink")
        cleanliness = st.slider("Cleanliness", 0, 5, key="cleanliness")

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        onboard_service = st.slider("On-board service", 0, 5, key="onboard_service")
        inflight_service = st.slider("Inflight service", 0, 5, key="inflight_service")
    with c2:
        checkin_service = st.slider("Checkin service", 0, 5, key="checkin_service")
        baggage_handling = st.slider("Baggage handling", 1, 5, key="baggage_handling")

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

    with st.container(border=True):
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.subheader("Eredmény")
            if pred == 1:
                st.success("**Elégedett utas** 🎉")
            else:
                st.error("**Elégedetlen vagy semleges utas** 😐")

            st.metric(label="Elégedettség valószínűsége", value=f"{proba * 100:.1f}%")

            if travel_type == "Personal Travel":
                st.info(
                    "ℹ️ **Megjegyzés:** A *Personal Travel* szegmensben az osztály-egyensúlytalanság "
                    "miatt a modell konzervatívabb (F1-score: 0.69), így óvatosan értelmezendő."
                )

        with res_col2:
            st.subheader("Miért döntött így a modell?")
            shap_values = explainer(input_scaled)

            fig, ax = plt.subplots(figsize=(8, 4))
            shap.plots.waterfall(shap_values[0, :, 1], max_display=8, show=False)
            st.pyplot(plt.gcf())
            plt.clf()
