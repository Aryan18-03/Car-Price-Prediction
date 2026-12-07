
import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# Page configuration
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# Train the model using the dataset
@st.cache_resource
def train_model():

    df = pd.read_csv("car_data.csv")

    # Remove duplicate records
    df = df.drop_duplicates()

    # Create Car Age
    df["Car_Age"] = 2018 - df["Year"]

    # Separate input and target columns
    X = df.drop(["Selling_Price", "Car_Name"], axis=1)
    Y = df["Selling_Price"]

    # Convert categorical columns into numerical columns
    X = pd.get_dummies(
        X,
        columns=["Fuel_Type", "Selling_type", "Transmission"],
        dtype=int
    )

    # Train Linear Regression
    model = LinearRegression()
    model.fit(X, Y)

    return model, X.columns.tolist(), df


# Load trained model
try:
    model, feature_columns, df = train_model()
except FileNotFoundError:
    st.error("car_data.csv is missing. Please upload it to your GitHub repository.")
    st.stop()

# Application title
st.title("🚗 Car Price Prediction")

st.write(
    "Enter your car details below to estimate its selling price."
)

st.divider()

# Car details
st.subheader("Car Details")

year = st.number_input(
    "Manufacturing Year",
    min_value=int(df["Year"].min()),
    max_value=int(df["Year"].max()),
    value=int(df["Year"].median()),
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
    sorted(df["Fuel_Type"].dropna().unique())
)

selling_type = st.selectbox(
    "Seller Type",
    sorted(df["Selling_type"].dropna().unique())
)

transmission = st.selectbox(
    "Transmission",
    sorted(df["Transmission"].dropna().unique())
)

owner = st.selectbox(
    "Previous Owners",
    sorted(df["Owner"].dropna().unique())
)

st.divider()

# Prediction
if st.button("Predict Car Price", use_container_width=True):

    car_age = 2018 - year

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

    # Convert categorical data
    input_data = pd.get_dummies(
        input_data,
        columns=["Fuel_Type", "Selling_type", "Transmission"],
        dtype=int
    )

    # Match the training columns
    input_data = input_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict selling price
    prediction = model.predict(input_data)[0]

    st.success(
        f"Estimated Selling Price: ₹{prediction:.2f} Lakhs"
    )

    st.success(
        f"Estimated Selling Price: ₹{prediction:.2f} Lakhs"
    )

