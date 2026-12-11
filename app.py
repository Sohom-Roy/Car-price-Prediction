import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# IMPORTANT:
# Define the custom transformer before loading the model.
# This must match the class used when saving your model.

from sklearn.base import BaseEstimator, TransformerMixin

class OutlierHandler(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        Q1 = np.percentile(X, 25, axis=0)
        Q3 = np.percentile(X, 75, axis=0)

        IQR = Q3 - Q1

        self.lower_limit = Q1 - 1.5 * IQR
        self.upper_limit = Q3 + 1.5 * IQR

        return self

    def transform(self, X):
        return np.clip(
            X,
            self.lower_limit,
            self.upper_limit
        )


# Page configuration
st.set_page_config(
    page_title="Ford Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)


# Load trained model
@st.cache_resource
def load_model():
    model_path = "ford_car_price_model.pkl"

    if not os.path.exists(model_path):
        return None

    return joblib.load(model_path)


model = load_model()


# Application title
st.title("🚗 Ford Car Price Prediction")
st.write(
    "Predict the estimated market price of a Ford car "
    "using Machine Learning."
)

st.divider()


if model is None:
    st.error("Model file not found. Please add ford_car_price_model.pkl.")
    st.stop()


# Input section
st.subheader("Enter Car Details")

col1, col2 = st.columns(2)

with col1:

    car_model = st.selectbox(
        "Car Model",
        [
            "Fiesta", "Focus", "Kuga", "EcoSport",
            "C-MAX", "Ka+", "Mondeo", "B-MAX",
            "S-MAX", "Grand C-MAX", "Galaxy",
            "Edge", "KA", "Puma", "Tourneo Custom",
            "Grand Tourneo Connect", "Mustang",
            "Tourneo Connect", "Fusion", "Streetka",
            "Ranger", "Escort", "Transit Tourneo"
        ]
    )

    car_age = st.number_input(
        "Car Age (Years)",
        min_value=0,
        max_value=40,
        value=5
    )

    mileage = st.number_input(
        "Mileage",
        min_value=0,
        max_value=500000,
        value=30000
    )

    transmission = st.selectbox(
        "Transmission",
        ["Manual", "Automatic", "Semi-Auto"]
    )


with col2:

    fuel_type = st.selectbox(
        "Fuel Type",
        ["Petrol", "Diesel", "Hybrid", "Electric", "Other"]
    )

    tax = st.number_input(
        "Tax (£)",
        min_value=0,
        max_value=1000,
        value=150
    )

    mpg = st.number_input(
        "Miles Per Gallon (MPG)",
        min_value=0.0,
        max_value=200.0,
        value=55.0,
        step=0.1
    )

    engine_size = st.number_input(
        "Engine Size (Litres)",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1
    )


st.divider()


# Prediction button
if st.button("Predict Car Price", type="primary", use_container_width=True):

    # Prepare input DataFrame
    input_data = pd.DataFrame([{
        "model": car_model,
        "carAge": car_age,
        "mileage": mileage,
        "transmission": transmission,
        "fuelType": fuel_type,
        "tax": tax,
        "mpg": mpg,
        "engineSize": engine_size
    }])

    try:

        prediction = model.predict(input_data)[0]

        st.success("Prediction Completed!")

        st.subheader("Estimated Car Price")

        st.markdown(
            f"<h1 style='text-align:center;'>£{prediction:,.2f}</h1>",
            unsafe_allow_html=True
        )

        st.caption(
            "This is a machine learning estimate, "
            "not a guaranteed selling price."
        )

        with st.expander("View Submitted Car Details"):
            st.dataframe(input_data, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction Error: {e}")


st.divider()

st.caption(
    "Developed using Python, Scikit-learn, "
    "Linear Regression and Streamlit."
)
