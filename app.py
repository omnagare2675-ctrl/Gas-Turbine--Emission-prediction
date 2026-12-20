from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Data" / "raw" / "Gas_Turbine_Dataset.csv"
MODEL_DIR = BASE_DIR / "models"


# --------------------------------------------------
# 2. INPUT FEATURES
# --------------------------------------------------

FEATURES = [
    "AT", "AP", "AH", "AFDP", "GTEP",
    "TIT", "TAT", "TEY", "CDP"
]

INPUT_LABELS = {
    "AT": "Ambient Temperature (°C)",
    "AP": "Ambient Pressure (mbar)",
    "AH": "Ambient Humidity (%)",
    "AFDP": "Air Filter Differential Pressure (mbar)",
    "GTEP": "Gas Turbine Exhaust Pressure (mbar)",
    "TIT": "Turbine Inlet Temperature (°C)",
    "TAT": "Turbine Exhaust Temperature (°C)",
    "TEY": "Turbine Energy Yield (MWh)",
    "CDP": "Compressor Discharge Pressure (mbar)"
}

INPUT_DESCRIPTIONS = {
    "AT": "Temperature of the surrounding air.",
    "AP": "Atmospheric pressure around the turbine.",
    "AH": "Moisture level in the surrounding air.",
    "AFDP": "Pressure difference across the air filter.",
    "GTEP": "Pressure of the gas turbine exhaust.",
    "TIT": "Temperature of gases entering the turbine.",
    "TAT": "Temperature of gases leaving the turbine.",
    "TEY": "Energy output produced by the turbine.",
    "CDP": "Pressure of air after the compressor."
}


# --------------------------------------------------
# 3. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Gas Turbine Emission Prediction",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------------------------
# 4. LOAD DATASET & MODELS (AUTO-TRAIN IF MISSING)
# --------------------------------------------------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


@st.cache_resource
def load_or_train_models(_df):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    co_path = MODEL_DIR / "co_model.pkl"
    nox_path = MODEL_DIR / "nox_model.pkl"

    if co_path.exists() and nox_path.exists():
        co_model = joblib.load(co_path)
        nox_model = joblib.load(nox_path)
        return co_model, nox_model

    # Auto-train lightweight models if .pkl files are not uploaded
    X = _df[FEATURES]
    train_end = int(len(_df) * 0.85)

    co_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))
    ])
    nox_model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1))
    ])

    co_model.fit(X.iloc[:train_end], _df["CO"].iloc[:train_end])
    nox_model.fit(X.iloc[:train_end], _df["NOX"].iloc[:train_end])

    return co_model, nox_model


try:
    df = load_data()
    with st.spinner("Loading / training prediction models (first load takes ~15-30 seconds)..."):
        co_model, nox_model = load_or_train_models(df)

except FileNotFoundError as error:
    st.error(f"Required file not found: {error}")
    st.stop()

except Exception as error:
    st.error(f"Unable to load the models or dataset: {error}")
    st.stop()


# Check required dataset columns
missing_columns = [
    feature for feature in FEATURES if feature not in df.columns
]

if missing_columns:
    st.error(f"Missing dataset columns: {missing_columns}")
    st.stop()


# --------------------------------------------------
# 5. EMISSION THRESHOLDS
# --------------------------------------------------

CO_THRESHOLD = 10
NOX_THRESHOLD = 80


# --------------------------------------------------
# 6. DASHBOARD HEADER
# --------------------------------------------------

st.title("⚙️ Gas Turbine Emission Prediction System")

st.markdown(
    """
    This application predicts **Carbon Monoxide (CO)** and
    **Nitrogen Oxides (NOX)** emissions based on gas turbine
    operating conditions.

    Enter the sensor readings below to estimate emissions
    and check the predictions against the illustrative thresholds.
    """
)

st.info(
    "Note: CO and NOX thresholds are assignment defaults "
    "(CO = 10 mg/m³ and NOX = 80 mg/m³). "
    "They are illustrative values, not regulatory compliance limits."
)

st.divider()


# --------------------------------------------------
# 7. INPUT SECTION
# --------------------------------------------------

st.header("1. Turbine Operating Parameters")

st.write(
    "Enter the current operating conditions of the gas turbine."
)

input_values = {}

col1, col2 = st.columns(2)

for index, feature in enumerate(FEATURES):

    minimum = float(df[feature].min())
    maximum = float(df[feature].max())
    default = float(df[feature].median())

    with (col1 if index % 2 == 0 else col2):

        st.markdown(f"**{INPUT_LABELS[feature]}**")

        st.caption(INPUT_DESCRIPTIONS[feature])

        input_values[feature] = st.number_input(
            label=INPUT_LABELS[feature],
            min_value=minimum,
            max_value=maximum,
            value=default,
            format="%.2f",
            key=feature,
            label_visibility="collapsed"
        )


st.divider()


# --------------------------------------------------
# 8. PREDICTION
# --------------------------------------------------

st.header("2. Emission Prediction")

if st.button("Predict Emissions", type="primary", use_container_width=True):

    input_df = pd.DataFrame(
        [input_values],
        columns=FEATURES
    )

    try:

        co_prediction = float(co_model.predict(input_df)[0])
        nox_prediction = float(nox_model.predict(input_df)[0])

    except Exception as error:

        st.error(f"Prediction failed: {error}")
        st.stop()

    st.subheader("Predicted Emission Values")

    result1, result2 = st.columns(2)

    with result1:

        st.metric(
            label="Carbon Monoxide (CO)",
            value=f"{co_prediction:.2f} mg/m³"
        )

    with result2:

        st.metric(
            label="Nitrogen Oxides (NOX)",
            value=f"{nox_prediction:.2f} mg/m³"
        )


    # --------------------------------------------------
    # 9. THRESHOLD CHECK
    # --------------------------------------------------

    st.subheader("Emission Threshold Analysis")

    check1, check2 = st.columns(2)

    with check1:

        st.markdown("**Carbon Monoxide (CO)**")

        if co_prediction > CO_THRESHOLD:

            st.error(
                f"Above illustrative threshold of "
                f"{CO_THRESHOLD} mg/m³"
            )

        else:

            st.success(
                f"Within illustrative threshold of "
                f"{CO_THRESHOLD} mg/m³"
            )

    with check2:

        st.markdown("**Nitrogen Oxides (NOX)**")

        if nox_prediction > NOX_THRESHOLD:

            st.error(
                f"Above illustrative threshold of "
                f"{NOX_THRESHOLD} mg/m³"
            )

        else:

            st.success(
                f"Within illustrative threshold of "
                f"{NOX_THRESHOLD} mg/m³"
            )


    # --------------------------------------------------
    # 10. INPUT RANGE CHECK
    # --------------------------------------------------

    st.subheader("Input Range Analysis")

    st.write(
        "The entered values are checked against the "
        "minimum and maximum values in the dataset."
    )

    warnings = []

    for feature in FEATURES:

        minimum = float(df[feature].min())
        maximum = float(df[feature].max())
        value = input_values[feature]

        if value < minimum or value > maximum:

            warnings.append(
                f"{INPUT_LABELS[feature]} is outside the "
                f"dataset range ({minimum:.2f} to {maximum:.2f})."
            )

    if warnings:

        for warning in warnings:
            st.warning(warning)

    else:

        st.success(
            "All entered values are within the dataset ranges."
        )


    # --------------------------------------------------
    # 11. PREDICTION SUMMARY
    # --------------------------------------------------

    st.subheader("Prediction Summary")

    if (
        co_prediction <= CO_THRESHOLD
        and nox_prediction <= NOX_THRESHOLD
    ):

        st.success(
            "Both predicted emissions are within the "
            "illustrative thresholds."
        )

    else:

        st.warning(
            "One or more predicted emissions exceed "
            "the illustrative thresholds. Review the "
            "operating conditions."
        )


    st.caption(
        "These are model-based estimates, not direct sensor "
        "measurements or safety certifications. The predictions "
        "do not establish that an operating condition is safe "
        "or physically achievable."
    )


# --------------------------------------------------
# 12. FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Gas Turbine Emission Prediction System | "
    "Machine Learning Internship Project"
)
