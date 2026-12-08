import streamlit as st
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="AutoValue | Car Price Intelligence",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# PREMIUM UI THEME
# =========================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #080d18;
    --surface: #101827;
    --surface-2: #141f31;
    --stroke: rgba(148, 163, 184, .16);
    --muted: #9aa9bf;
    --white: #f8fafc;
    --blue: #60a5fa;
    --purple: #a78bfa;
}
.stApp {
    background:
      radial-gradient(ellipse at 8% 0%, rgba(37,99,235,.20), transparent 33%),
      radial-gradient(ellipse at 95% 8%, rgba(124,58,237,.16), transparent 30%),
      var(--bg);
    color: var(--white);
    font-family: 'DM Sans', sans-serif;
}
.block-container { max-width: 1240px; padding: 2rem 2rem 3rem; }
h1, h2, h3, p, label, span, div { font-family: 'DM Sans', sans-serif; }
.hero {
    position: relative; overflow: hidden;
    padding: 38px 42px; margin-bottom: 25px;
    border: 1px solid rgba(148,163,184,.19);
    border-radius: 26px;
    background: linear-gradient(115deg, rgba(17,36,67,.98), rgba(26,22,53,.96));
    box-shadow: 0 22px 65px rgba(0,0,0,.24);
}
.hero:after {
    content: ""; position: absolute; width: 360px; height: 360px;
    right: -100px; top: -190px; border-radius: 50%;
    background: radial-gradient(circle, rgba(96,165,250,.28), transparent 68%);
}
.eyebrow {
    color: #93c5fd; font-size: .72rem; font-weight: 800;
    letter-spacing: .18em; text-transform: uppercase; margin-bottom: 13px;
}
.hero-title {
    color: #fff; font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2.2rem, 4.6vw, 3.65rem); line-height: 1.04;
    font-weight: 700; letter-spacing: -.04em; margin: 0;
}
.hero-copy { color: #c2cde0; font-size: 1rem; line-height: 1.7; margin-top: 14px; max-width: 660px; }
.hero-tag {
    display: inline-flex; align-items: center; gap: 8px; margin-top: 20px;
    border: 1px solid rgba(96,165,250,.32); border-radius: 999px;
    background: rgba(59,130,246,.13); color: #bfdbfe;
    padding: 8px 13px; font-size: .78rem; font-weight: 700;
}
.section-title {
    color: #f8fafc; font-family: 'Space Grotesk', sans-serif;
    font-size: 1.24rem; font-weight: 700; margin: 5px 0 3px;
}
.section-subtitle { color: var(--muted); font-size: .86rem; margin-bottom: 17px; line-height: 1.5; }
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--stroke) !important; border-radius: 20px !important;
    background: linear-gradient(145deg, rgba(16,24,39,.96), rgba(13,22,39,.94));
}
div[data-testid="stNumberInput"] label, div[data-testid="stSelectbox"] label {
    color: #cbd5e1 !important; font-size: .82rem !important; font-weight: 600 !important;
}
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #0b1424 !important; color: #f8fafc !important;
    border-color: rgba(148,163,184,.23) !important; border-radius: 11px !important;
}
div[data-testid="stNumberInput"] button { color: #bfdbfe !important; }
div[data-testid="stFormSubmitButton"] > button {
    width: 100%; min-height: 3.15rem; border: 0; border-radius: 12px;
    color: white; font-weight: 800; font-size: .96rem;
    background: linear-gradient(100deg, #2563eb, #7c3aed);
    box-shadow: 0 9px 26px rgba(79,70,229,.28);
    transition: transform .18s ease, box-shadow .18s ease;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    color: white; transform: translateY(-2px); border: 0;
    box-shadow: 0 13px 30px rgba(79,70,229,.38);
}
.metric-card {
    border: 1px solid var(--stroke); border-radius: 17px;
    background: rgba(16,24,39,.82); padding: 17px 19px; min-height: 92px;
}
.metric-label { color: #94a3b8; font-size: .7rem; font-weight: 800; letter-spacing: .1em; text-transform: uppercase; }
.metric-value { color: #f8fafc; font-family: 'Space Grotesk',sans-serif; font-size: 1.18rem; font-weight: 700; margin-top: 8px; }
.vehicle-card {
    border: 1px solid var(--stroke); border-radius: 20px;
    padding: 17px; background: linear-gradient(145deg, rgba(16,24,39,.97), rgba(20,31,49,.94));
}
.result-card {
    border: 1px solid rgba(96,165,250,.34); border-radius: 20px;
    padding: 23px; margin-top: 17px;
    background: linear-gradient(115deg, rgba(30,64,175,.27), rgba(91,33,182,.23));
    box-shadow: 0 13px 34px rgba(30,64,175,.13);
}
.result-label { color: #bfdbfe; text-transform: uppercase; letter-spacing: .13em; font-size: .7rem; font-weight: 800; }
.result-value { color: white; font-family: 'Space Grotesk',sans-serif; font-size: clamp(2rem,4vw,2.65rem); font-weight: 700; margin-top: 8px; letter-spacing: -.04em; }
.result-note { color: #cbd5e1; font-size: .82rem; line-height: 1.5; margin-top: 7px; }
.small-note { color: #94a3b8; font-size: .77rem; line-height: 1.5; }
.footer { color: #64748b; font-size: .76rem; text-align: center; padding-top: 30px; }
div[data-testid="stImage"] img { border-radius: 14px; border: 1px solid rgba(148,163,184,.14); }
a { color: #93c5fd !important; }
@media (max-width: 760px) {
    .block-container { padding: 1rem 1rem 2rem; }
    .hero { padding: 25px 21px; border-radius: 20px; }
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA CLEANING AND MODEL TRAINING
# =========================================================
NUMERIC_FEATURES = ["Year", "Present_Price", "Driven_kms", "Owner", "Car_Age"]
CATEGORICAL_FEATURES = ["Car_Name", "Fuel_Type", "Selling_type", "Transmission"]
TARGET = "Selling_Price"
REFERENCE_YEAR = 2018


def train_model():
    data = pd.read_csv("car_data.csv")
    required = [
        "Car_Name", "Year", "Selling_Price", "Present_Price",
        "Driven_kms", "Fuel_Type", "Selling_type", "Transmission", "Owner"
    ]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    data = data[required].copy()
    data["Car_Name"] = data["Car_Name"].astype("string").str.strip()
    data = data.drop_duplicates()

    for column in ["Year", "Selling_Price", "Present_Price", "Driven_kms", "Owner"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    for column in ["Fuel_Type", "Selling_type", "Transmission"]:
        data[column] = data[column].astype("string").str.strip()

    data = data.dropna(subset=required)
    data = data[
        (data["Car_Name"] != "") &
        (data["Selling_Price"] > 0) &
        (data["Present_Price"] > 0) &
        (data["Driven_kms"] >= 0) &
        (data["Year"] > 0)
    ].copy()

    # Explicit car-only allowlist for this mixed car/motorcycle CSV.
    # Every option is an exact Car_Name value present in the source dataset.
    # Motorcycle names are deliberately excluded.
    CAR_NAME_ALLOWLIST = {
        "ritz", "sx4", "ciaz", "wagon r", "swift", "vitara brezza",
        "s cross", "alto 800", "ertiga", "dzire", "alto k10", "ignis",
        "baleno", "omni", "800", "fortuner", "innova", "corolla altis",
        "etios cross", "etios g", "etios liva", "corolla", "etios gd",
        "land cruiser", "camry", "i20", "grand i10", "i10", "eon",
        "xcent", "elantra", "creta", "verna", "city", "brio", "amaze",
        "jazz"
    }
    dataset_car_names = {
        str(name).strip() for name in data["Car_Name"].dropna().unique()
    }
    allowed_car_names = {
        name for name in dataset_car_names
        if name.casefold() in CAR_NAME_ALLOWLIST
    }
    data = data[data["Car_Name"].isin(allowed_car_names)].copy()

    if not allowed_car_names:
        raise ValueError("No approved car names were found in car_data.csv.")

    if len(allowed_car_names) != 37:
        raise ValueError(
            f"Expected 37 approved car models from car_data.csv, but found "
            f"{len(allowed_car_names)}. Please review the dataset and car allowlist."
        )

    if len(data) < 20:
        raise ValueError("Not enough valid car records are available to train the model.")

    data["Car_Age"] = REFERENCE_YEAR - data["Year"]

    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    evaluation_model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])
    evaluation_model.fit(X_train, y_train)
    test_predictions = evaluation_model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, test_predictions)),
        "rmse": float(mean_squared_error(y_test, test_predictions) ** 0.5),
        "r2": float(r2_score(y_test, test_predictions))
    }

    # Refit the final model on all eligible rows after measuring hold-out performance.
    pipeline.fit(X, y)

    return pipeline, data, metrics


try:
    model, df, model_metrics = train_model()
except FileNotFoundError:
    st.error("Dataset file car_data.csv was not found in the repository.")
    st.stop()
except Exception as error:
    st.error(f"Could not prepare the prediction model: {error}")
    st.stop()


# =========================================================
# HERO
# =========================================================
st.markdown("""
<div class="hero">
    <div class="eyebrow">Automotive intelligence · Machine learning</div>
    <h1 class="hero-title">Know what your<br>car could be worth.</h1>
    <div class="hero-copy">
        Explore an estimated resale value using your car's details and a
        Linear Regression model trained on the project dataset.
    </div>
    <div class="hero-tag">🚘 &nbsp; AUTO VALUE &nbsp; · &nbsp; CAR PRICE PREDICTION</div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# MODEL SNAPSHOT
# =========================================================
m1, m2, m3 = st.columns(3)
with m1:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Car records used</div><div class="metric-value">{len(df):,} records</div></div>',
        unsafe_allow_html=True
    )
with m2:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">Prediction algorithm</div><div class="metric-value">Linear Regression</div></div>',
        unsafe_allow_html=True
    )
with m3:
    r2_text = f"{model_metrics['r2']:.1%}" if pd.notna(model_metrics["r2"]) else "Unavailable"
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">Hold-out R² score</div><div class="metric-value">{r2_text}</div></div>',
        unsafe_allow_html=True
    )

st.caption(
    f"Dataset source: car_data.csv · {df['Car_Name'].nunique()} approved car models · "
    "Build: cars-only-v4"
)

with st.expander("Verify the exact car names available in the dataset"):
    st.caption("These are the exact Car_Name values retained from car_data.csv. No other names are added.")
    st.write(", ".join(sorted(df["Car_Name"].unique(), key=str.casefold)))

st.write("")


# =========================================================
# INPUTS AND VEHICLE SHOWCASE
# =========================================================
left, right = st.columns([1.12, 0.88], gap="large")

with left:
    st.markdown('<div class="section-title">Build your car profile</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Choose the vehicle and enter its details for an estimated resale value.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        with st.form("vehicle_estimator"):
            # Dropdown options are derived only from eligible car names in car_data.csv.
            vehicle_names = sorted(df["Car_Name"].unique(), key=str.casefold)
            vehicle_name = st.selectbox("Car make / model", vehicle_names, key="car_model_dropdown_v4")

            col1, col2 = st.columns(2)
            with col1:
                year = st.number_input(
                    "Manufacturing year",
                    min_value=int(df["Year"].min()),
                    max_value=int(df["Year"].max()),
                    value=int(df["Year"].median()),
                    step=1
                )
                present_price = st.number_input(
                    "Original / current price (₹ lakhs)",
                    min_value=max(0.1, float(df["Present_Price"].min())),
                    max_value=float(df["Present_Price"].max()),
                    value=float(df["Present_Price"].median()),
                    step=0.1
                )
                driven_kms = st.number_input(
                    "Kilometres driven",
                    min_value=0,
                    max_value=int(df["Driven_kms"].max()),
                    value=int(df["Driven_kms"].median()),
                    step=1000
                )
            with col2:
                fuel_type = st.selectbox("Fuel type", sorted(df["Fuel_Type"].unique()))
                selling_type = st.selectbox("Seller type", sorted(df["Selling_type"].unique()))
                transmission = st.selectbox("Transmission", sorted(df["Transmission"].unique()))
                owner = st.selectbox(
                    "Previous owners",
                    sorted(df["Owner"].astype(int).unique()),
                    format_func=lambda value: "First owner" if value == 0 else ("Second owner" if value == 1 else f"{value + 1}th owner")
                )

            submitted = st.form_submit_button("✨  Calculate estimated value")


with right:
    st.markdown('<div class="section-title">Your selected vehicle</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">A clean vehicle illustration is shown instead of an unverified stock photo.</div>', unsafe_allow_html=True)

    brand_lookup = {
        "ritz": "Maruti Suzuki", "sx4": "Maruti Suzuki", "ciaz": "Maruti Suzuki",
        "wagon r": "Maruti Suzuki", "swift": "Maruti Suzuki", "vitara brezza": "Maruti Suzuki",
        "s cross": "Maruti Suzuki", "alto 800": "Maruti Suzuki", "ertiga": "Maruti Suzuki",
        "dzire": "Maruti Suzuki", "alto k10": "Maruti Suzuki", "ignis": "Maruti Suzuki",
        "baleno": "Maruti Suzuki", "omni": "Maruti Suzuki", "800": "Maruti Suzuki",
        "fortuner": "Toyota", "innova": "Toyota", "corolla altis": "Toyota",
        "etios cross": "Toyota", "etios g": "Toyota", "etios liva": "Toyota",
        "corolla": "Toyota", "etios gd": "Toyota", "land cruiser": "Toyota", "camry": "Toyota",
        "i20": "Hyundai", "grand i10": "Hyundai", "i10": "Hyundai", "eon": "Hyundai",
        "xcent": "Hyundai", "elantra": "Hyundai", "creta": "Hyundai", "verna": "Hyundai",
        "city": "Honda", "brio": "Honda", "amaze": "Honda", "jazz": "Honda"
    }
    brand_name = brand_lookup.get(vehicle_name.casefold(), "Car")
    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;"><div style="font-size:1.22rem;font-weight:800;color:#f8fafc;">{vehicle_name.title()}</div><span style="font-size:.72rem;color:#bfdbfe;background:rgba(59,130,246,.14);border:1px solid rgba(96,165,250,.25);padding:6px 10px;border-radius:99px;">{brand_name}</span></div>',
            unsafe_allow_html=True
        )
        st.markdown(
            """
            <div style="height:245px;display:flex;align-items:center;justify-content:center;overflow:hidden;border-radius:16px;background:radial-gradient(ellipse at 50% 75%,rgba(59,130,246,.22),transparent 58%),linear-gradient(145deg,#101b2e,#17243b);border:1px solid rgba(148,163,184,.15);">
              <svg viewBox="0 0 620 280" role="img" aria-label="Stylized car illustration" style="width:100%;max-width:560px;height:auto;">
                <defs>
                  <linearGradient id="carbody" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#93c5fd"/><stop offset="1" stop-color="#6366f1"/></linearGradient>
                  <linearGradient id="glass" x1="0" x2="1"><stop offset="0" stop-color="#172554"/><stop offset="1" stop-color="#334155"/></linearGradient>
                </defs>
                <ellipse cx="310" cy="226" rx="220" ry="19" fill="#020617" opacity=".55"/>
                <path d="M108 188 L129 151 Q139 137 167 132 L226 122 L276 77 Q288 66 311 66 L401 69 Q423 71 438 91 L480 143 L516 155 Q535 161 540 180 L540 204 L91 204 L91 190 Q93 182 108 188Z" fill="url(#carbody)" stroke="#bfdbfe" stroke-width="3"/>
                <path d="M241 119 L286 80 Q294 75 310 75 L342 76 L342 121Z" fill="url(#glass)" stroke="#93c5fd" stroke-width="3"/>
                <path d="M355 76 L397 78 Q413 80 425 96 L445 122 L355 122Z" fill="url(#glass)" stroke="#93c5fd" stroke-width="3"/>
                <path d="M350 77 L350 148" stroke="#bfdbfe" stroke-width="3" opacity=".7"/>
                <path d="M130 158 L190 158" stroke="#dbeafe" stroke-width="7" stroke-linecap="round"/>
                <path d="M488 160 L519 169 L519 182 L489 182Z" fill="#fca5a5"/>
                <path d="M105 182 L132 182" stroke="#fef3c7" stroke-width="7" stroke-linecap="round"/>
                <circle cx="190" cy="205" r="34" fill="#080d18" stroke="#94a3b8" stroke-width="7"/><circle cx="190" cy="205" r="14" fill="#cbd5e1"/>
                <circle cx="442" cy="205" r="34" fill="#080d18" stroke="#94a3b8" stroke-width="7"/><circle cx="442" cy="205" r="14" fill="#cbd5e1"/>
                <path d="M93 205 H540" stroke="#64748b" stroke-width="2" opacity=".6"/>
              </svg>
            </div>
            <div style="display:flex;justify-content:space-between;gap:8px;margin-top:13px;color:#94a3b8;font-size:.76rem;"><span>Dataset-listed model</span><span>Illustrative graphic · not a vehicle photograph</span></div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('<div class="section-title" style="margin-top:20px;">Estimated valuation</div>', unsafe_allow_html=True)

    if submitted:
        input_row = pd.DataFrame([{
            "Year": year,
            "Present_Price": present_price,
            "Driven_kms": driven_kms,
            "Owner": owner,
            "Car_Age": REFERENCE_YEAR - year,
            "Car_Name": vehicle_name,
            "Fuel_Type": fuel_type,
            "Selling_type": selling_type,
            "Transmission": transmission
        }])

        prediction = float(model.predict(input_row)[0])
        prediction = max(0.0, prediction)

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimated resale price</div>
            <div class="result-value">₹ {prediction:,.2f} Lakhs</div>
            <div class="result-note">An indicative estimate from the trained model. Actual offers can vary by condition, city, service history and market demand.</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="result-card">
            <div class="result-label">Estimated resale price</div>
            <div class="result-value">₹ —</div>
            <div class="result-note">Complete the vehicle details and calculate an estimate to see the result here.</div>
        </div>
        """, unsafe_allow_html=True)


# =========================================================
# MODEL TRANSPARENCY
# =========================================================
with st.expander("About model performance and reliability"):
    st.write(
        "The app measures performance on a held-out test set before fitting the final model "
        "on all eligible car records. The displayed scores are test-set metrics, not a guarantee "
        "of the price for an individual vehicle."
    )
    q1, q2, q3 = st.columns(3)
    q1.metric("Test MAE", f"₹ {model_metrics['mae']:.2f} L")
    q2.metric("Test RMSE", f"₹ {model_metrics['rmse']:.2f} L")
    q3.metric("Test R²", f"{model_metrics['r2']:.3f}")
    st.caption(
        "The vehicle model is included as a categorical input. Automatic external photo retrieval has been disabled because matching image titles cannot confirm that the photograph actually shows the selected car."
    )


st.markdown("""
<div class="footer">
    AUTO VALUE · Built with Python, Streamlit and Scikit-learn<br>
    Educational machine-learning estimate · Not a certified vehicle appraisal.
</div>
""", unsafe_allow_html=True)
