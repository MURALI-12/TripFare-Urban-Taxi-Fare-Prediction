import streamlit as st
import pandas as pd
import joblib


st.markdown('<h1>🚕 NYC TAXI FARE PREDICTOR 🚕</h1>', unsafe_allow_html=True)
st.markdown("Enter trip details below to estimate the total fare.")

model = joblib.load('best_fare_model_1.pkl')

vendor_id = st.selectbox("Vendor ID", [1, 2])
passenger_count = st.number_input("Passenger Count", min_value=1, max_value=6, value=1)
pickup_longitude = st.number_input("Pickup Longitude")
pickup_latitude = st.number_input("Pickup Latitude")
dropoff_longitude = st.number_input("Dropoff Longitude")
dropoff_latitude = st.number_input("Dropoff Latitude")
ratecode_id = st.selectbox("Rate Code", [1, 2, 3, 4, 5, 6])
store_flag = st.selectbox("Store and Forward Flag", ['N', 'Y'])
payment_type = st.selectbox("Payment Type", [1, 2, 3, 4])
trip_distance = st.number_input("Trip Distance (miles)")
pickup_hour = st.slider("Pickup Hour", min_value=0, max_value=23)
is_night = st.selectbox("Is Night?", [0, 1])


store_flag_encoded = 0 if store_flag == 'N' else 1


input_dict = {
    'VendorID': vendor_id,
    'passenger_count': passenger_count,
    'pickup_longitude': pickup_longitude,
    'pickup_latitude': pickup_latitude,
    'RatecodeID': ratecode_id,
    'store_and_fwd_flag': store_flag_encoded,
    'dropoff_longitude': dropoff_longitude,
    'dropoff_latitude': dropoff_latitude,
    'payment_type': payment_type,
    'trip_distance': trip_distance,
    'pickup_hour': pickup_hour,
    'is_night': is_night
}


if st.button("Predict Fare"):
    input_df = pd.DataFrame([input_dict])
    y_pred = model.predict(input_df)[0]
    st.success(f"💰 Estimated Total Fare: ${round(y_pred, 2)}")
