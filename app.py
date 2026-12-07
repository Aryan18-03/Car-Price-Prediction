
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# Load the saved model
model_data = joblib.load("car_price_model.pkl")

model = model_data["model"]
feature_columns = model_data["feature_columns"]

# Application title
st.title("🚗 Car Price Prediction")
st.write("Enter your car details to estimate its selling price.")

st.divider()

# Input fields
st.subheader("Car Details")

year = st.number_input(
    "Manufacturing Year",
    min_value=2000,
    max_value=2018,
    value=2015,
    step=1
)

present_price = st.number_input(
    "Present Price (in lakhs)",
    min_value=0.1,
    value=5.0,
    step=0.1
)

driven_kms = st.number_input(
    "Kilometres Driven",
    min_value=0,
    value=20000,
    step=1000
)

fuel_type = st.selectbox(
    "Fuel Type",
    ["Petrol", "Diesel", "CNG"]
)

selling_type = st.selectbox(
    "Seller Type",
    ["Dealer", "Individual"]
)

transmission = st.selectbox(
    "Transmission",
    ["Manual", "Automatic"]
)

owner = st.selectbox(
    "Previous Owners",
    [0, 1, 2, 3]
)

# Predict button
if st.button("Predict Car Price", use_container_width=True):

    # Calculate car age
    car_age = 2018 - year

    # Create input data
    input_data = pd.DataFrame([{
        "Year": year,
        "Present_Price": present_price,
        "Driven_kms": driven_kms,
        "Fuel_Type": fuel_type,
        "Selling_type": selling_type,
        "Transmission": transmission,
        "Owner": owner,
        "Car_Age": car_age
    }])

    # Convert categorical values into numerical columns
    input_data = pd.get_dummies(
        input_data,
        columns=["Fuel_Type", "Selling_type", "Transmission"]
    )

    # Match the training columns
    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict selling price
    prediction = model.predict(input_data)[0]

    # Display result
    st.success(
        f"Estimated Selling Price: ₹{prediction:.2f} Lakhs"
    )

