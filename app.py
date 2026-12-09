import streamlit as st
import pandas as pd
import numpy as np
from scipy.optimize import lsq_linear

from sklearn.base import BaseEstimator, RegressorMixin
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
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800;900&family=Inter:wght@400;500;600;700;800&display=swap');
:root{--gold:#f5b82e;--gold2:#ffe08a;--ink:#070809;--panel:rgba(8,10,12,.88);--muted:#c2c0ba}
.stApp{background:#050607;color:#fff;font-family:Inter,sans-serif}
/* Hide Streamlit's built-in top-right toolbar, share, star, and menu controls. */
#MainMenu,header,[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stStatusWidget"],[data-testid="stAppDeployButton"],[data-testid="stHeaderActionElements"]{display:none!important;visibility:hidden!important;height:0!important;min-height:0!important}

.stApp:before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;background:linear-gradient(90deg,rgba(0,0,0,.82),rgba(0,0,0,.42) 54%,rgba(0,0,0,.72)),linear-gradient(0deg,rgba(0,0,0,.88),rgba(0,0,0,.12) 70%),url('https://images.unsplash.com/photo-1692632061047-83b215e63d0d?auto=format&fit=crop&w=2400&q=85');background-size:cover;background-position:center 28%;background-attachment:fixed;opacity:.62}
/* Compact, predictable spacing without browser zoom. */
.block-container{position:relative;z-index:1;max-width:1540px;padding:.18rem 1.15rem .45rem}
div[data-testid='stMainBlockContainer']{padding-top:.2rem!important;padding-bottom:.25rem!important}
.stVerticalBlock{gap:.58rem!important}
.stElementContainer{margin-bottom:0!important}
@media(min-width:1000px){
  .block-container{max-width:1540px!important;padding:.25rem 1.1rem .35rem!important}
  .stVerticalBlock{gap:.48rem!important}
  .hero{min-height:170px;padding:12px 24px;margin:0 0 7px}
  .hero-kicker{padding:4px 9px;margin-bottom:5px}
  .hero-copy{margin-top:3px}
  .hero-tag{margin-top:6px;padding:7px 11px}
  .panel{padding:7px 13px 9px;margin:3px 0 13px!important}
  .result-panel{padding:8px 13px;gap:13px;margin-top:2px}
  .car-art{height:170px!important}
  .metric-card{min-height:54px;padding:6px 10px}
  .footer{padding-top:1px}
}
@media(min-width:1000px) and (max-height:720px){
  .hero{min-height:145px;padding:9px 20px}
  .hero-copy{display:none}
  .panel{padding:6px 11px 8px;margin:2px 0 11px!important}
  .result-panel{padding:5px 10px;gap:9px}
  .car-art{height:170px!important}
  .metric-card{min-height:45px;padding:4px 8px}
  .stVerticalBlock{gap:.38rem!important}
}
h1,h2,h3,p,label,span,div{font-family:Inter,sans-serif}
.hero{position:relative;min-height:165px;display:flex;align-items:center;overflow:hidden;padding:12px 23px;margin-bottom:4px;border:0;border-radius:12px;background:linear-gradient(90deg,rgba(0,0,0,.84) 0%,rgba(0,0,0,.52) 39%,rgba(0,0,0,.02) 100%),url('https://static.wixstatic.com/media/c2fa02_e41bd381379146539e08ea678e10ad1f~mv2.jpg/v1/fill/w_1920%2Ch_1077%2Cal_c%2Cq_90%2Cusm_0.66_1.00_0.01%2Cenc_avif%2Cquality_auto/c2fa02_e41bd381379146539e08ea678e10ad1f~mv2.jpg');background-size:cover,cover;background-position:center 58%,center;background-repeat:no-repeat,no-repeat;background-color:#050607;box-shadow:0 22px 55px rgba(0,0,0,.45)}
.hero:after{content:"";position:absolute;inset:10px;border:1px solid rgba(245,184,46,.26);border-radius:8px;pointer-events:none}
.hero-content{position:relative;z-index:2;max-width:610px}
.hero-kicker{display:inline-block;color:#fff;background:linear-gradient(110deg,#f5b82e,#b87913);padding:5px 10px;font-size:.65rem;font-weight:900;letter-spacing:.12em;text-transform:uppercase;margin-bottom:6px;border-radius:3px}
.hero-title{color:#fff;font-family:'Barlow Condensed',sans-serif;font-size:clamp(2.1rem,3.4vw,3.2rem);line-height:.84;font-weight:900;letter-spacing:-.02em;text-transform:uppercase;margin:0;text-shadow:0 4px 22px #000}
.hero-title span{color:#ffc52e}
.hero-copy{color:#f0eee8;font-size:.73rem;line-height:1.2;margin-top:4px;max-width:520px;text-shadow:0 2px 9px #000}
.hero-tag{display:inline-flex;margin-top:9px;border:1px solid rgba(255,197,46,.65);border-radius:4px;background:rgba(0,0,0,.55);color:#ffe08a;padding:9px 13px;font-size:.76rem;font-weight:800;letter-spacing:.08em}
.panel{display:block;position:relative;z-index:2;box-sizing:border-box;width:100%;min-height:58px;border:1px solid rgba(255,195,55,.8);border-radius:10px;background:linear-gradient(120deg,rgba(17,17,16,.97),rgba(5,7,9,.97));box-shadow:0 0 16px rgba(245,184,46,.1);padding:8px 14px 10px;margin:4px 0 16px!important}
.panel-heading{font-family:'Barlow Condensed',sans-serif;color:#ffd15a;font-size:1.15rem;font-weight:800;margin:0}
.panel-sub{color:#e3dfd5;font-size:.65rem;margin:0}
.section-title{color:#ffe08a;font-family:'Barlow Condensed',sans-serif;font-size:1.55rem;font-weight:800;letter-spacing:.04em;text-transform:uppercase;margin:6px 0}
.section-subtitle{color:#c2c0ba;font-size:.82rem;margin-bottom:12px}
div[data-testid="stVerticalBlockBorderWrapper"]{border:1px solid rgba(245,184,46,.28)!important;border-radius:10px!important;background:linear-gradient(145deg,rgba(14,15,16,.96),rgba(4,5,6,.96))!important;box-shadow:0 12px 34px rgba(0,0,0,.28)}
div[data-testid="stNumberInput"] label,div[data-testid="stSelectbox"] label{color:#f6e7c0!important;font-size:.8rem!important;font-weight:700!important}
div[data-testid="stNumberInput"] input,div[data-testid="stSelectbox"] div[data-baseweb="select"]>div{background:linear-gradient(145deg,#242424,#101113)!important;color:#fff!important;border:1px solid rgba(245,184,46,.34)!important;border-radius:7px!important;min-height:34px}
div[data-testid="stNumberInput"] button{color:#f5c451!important}
div[data-testid="stSelectbox"] svg{fill:#f5c451!important}
div[data-testid="stExpander"] details{border:1px solid rgba(245,184,46,.35)!important;border-radius:9px!important;background:rgba(8,9,10,.94)!important}
div[data-testid="stExpander"] summary{color:#ffe08a!important;font-weight:800}
.result-panel{display:grid;grid-template-columns:minmax(0,.95fr) minmax(0,1.05fr) minmax(0,1fr);align-items:center;gap:clamp(10px,1.4vw,18px);width:100%;min-width:0;box-sizing:border-box;overflow:hidden;border:1px solid #e8a91b;border-radius:15px;background:linear-gradient(110deg,rgba(3,4,5,.97),rgba(18,17,14,.96),rgba(3,4,5,.97));box-shadow:0 0 24px rgba(245,184,46,.18);padding:10px 14px;margin-top:4px}
.result-panel>*{min-width:0;max-width:100%;box-sizing:border-box}
.car-art{display:block;width:100%;height:clamp(155px,15vw,190px);min-width:0;max-width:100%;object-fit:cover;object-position:center 56%;background:#08090a;border-radius:9px;border:1px solid rgba(245,184,46,.3);padding:0}
.result-panel>div:nth-child(2){min-width:0;overflow-wrap:anywhere}
.vehicle-summary{min-width:0;overflow-wrap:anywhere;word-break:normal}
.vehicle-summary div{max-width:100%}
@media(min-width:1000px) and (max-width:1250px){
  .result-panel{grid-template-columns:minmax(0,.9fr) minmax(0,1fr) minmax(0,1.1fr);gap:9px;padding:8px}
  .car-art{height:170px!important}
  .result-label{font-size:.65rem;padding:7px 8px}
  .vehicle-summary{font-size:.66rem}
}
@media(max-width:999px){
  .result-panel{grid-template-columns:minmax(0,1fr);gap:12px;padding:12px}
  .car-art{height:clamp(190px,38vw,280px)!important;object-fit:contain}
  .vehicle-summary{border-left:0;border-top:1px solid rgba(245,184,46,.45);padding:10px 0 0}
}
.result-label{display:inline-block;color:#17130a;background:linear-gradient(110deg,#ffe08a,#e7a91d);padding:8px 13px;border-radius:7px;font-size:.72rem;font-weight:900}
.result-value{font-family:'Barlow Condensed',sans-serif;color:#ffc52e;font-size:clamp(1.8rem,2.8vw,2.5rem);font-weight:900;line-height:1.05;margin-top:5px;overflow-wrap:anywhere}
.result-value span{color:#fff}
.result-note{color:#ddd8ca;font-size:.78rem;margin-top:6px}
.vehicle-summary{border-left:1px solid rgba(245,184,46,.55);padding-left:14px;color:#f3eee1;font-size:.7rem;line-height:1.45}
.vehicle-summary b{color:#ffd15a}
.metric-card{border:1px solid rgba(245,184,46,.48);border-radius:9px;background:linear-gradient(145deg,rgba(15,15,14,.96),rgba(3,4,5,.96));padding:5px 9px;min-height:51px;box-shadow:0 10px 25px rgba(0,0,0,.25)}
.metric-label{color:#d8cba7;font-size:.68rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase}
.metric-value{color:#ffe08a;font-family:'Barlow Condensed',sans-serif;font-size:1.05rem;font-weight:800;margin-top:3px}
div[data-testid="stMetric"]{background:rgba(8,9,10,.86);border:1px solid rgba(245,184,46,.3);border-radius:8px;padding:12px}
div[data-testid="stMetric"] label{color:#d7c89e!important}
div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#ffe08a!important}
.footer{color:#b29a60;font-size:.56rem;text-align:center;padding-top:2px;letter-spacing:.06em}
a{color:#f5c451!important}
@media(max-width:999px){.block-container{padding:.5rem}.hero{min-height:210px;background-position:68% 62%}.result-panel{grid-template-columns:1fr}.vehicle-summary{border-left:0;border-top:1px solid rgba(245,184,46,.45);padding:10px 0 0}.car-art{height:190px!important;object-fit:contain}}
@media(max-width:600px){.hero{padding:20px 16px;min-height:230px}.hero-title{font-size:2.8rem}.panel{padding:10px}.metric-card{margin-bottom:6px}}
@media(min-width:1000px) and (max-width:1180px){
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSelectbox"]){flex-wrap:wrap!important}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSelectbox"])>div{flex:1 1 30%!important;min-width:190px!important}
}
@media(max-width:999px){
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSelectbox"]){flex-wrap:wrap!important}
  div[data-testid="stHorizontalBlock"]:has(div[data-testid="stSelectbox"])>div{flex:1 1 45%!important;min-width:145px!important}
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA CLEANING AND MODEL TRAINING
# =========================================================
NUMERIC_FEATURES = ["Year", "Owner", "Car_Age"]
CATEGORICAL_FEATURES = ["Car_Name", "Fuel_Type", "Transmission"]
TARGET = "Selling_Price"
REFERENCE_YEAR = 2018


class OwnerMonotonicLinearRegression(BaseEstimator, RegressorMixin):
    """Linear regression with a non-positive coefficient for previous owners."""

    def fit(self, X, y):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        # Add an intercept. The numeric feature order is Year, Owner, Car_Age,
        # so Owner is column 2 after the intercept is added.
        design = np.column_stack([np.ones(X.shape[0]), X])
        lower_bounds = np.full(design.shape[1], -np.inf)
        upper_bounds = np.full(design.shape[1], np.inf)
        upper_bounds[2] = -0.01  # At least ₹1,000 lower per additional previous owner.

        result = lsq_linear(design, y, bounds=(lower_bounds, upper_bounds))
        if not result.success:
            raise RuntimeError(f"Could not fit the constrained model: {result.message}")
        self.coef_ = result.x
        return self

    def predict(self, X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=float)
        design = np.column_stack([np.ones(X.shape[0]), X])
        return design @ self.coef_


@st.cache_resource(show_spinner="Preparing the car price model...")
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
        ("regressor", OwnerMonotonicLinearRegression())
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    evaluation_model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", OwnerMonotonicLinearRegression())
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
  <div class="hero-content">
    <div class="hero-kicker">CodeAlpha Internship · Task 2</div>
    <h1 class="hero-title">CAR PRICE<br><span>PREDICTION</span></h1>
    <div style="font-size:1rem;font-weight:800;color:#fff;margin-top:5px;">Know the Value. <span style="color:#ffc52e">Drive Smarter.</span></div>
    <div class="hero-copy">Leverage Machine Learning to predict the resale price of your favourite car with an instant estimate.</div>
  </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# INPUTS AND VEHICLE SHOWCASE
# =========================================================
# =========================================================
# CAR DETAILS — FIVE PRIMARY INPUTS LIKE THE DESIGN MOCKUP
# =========================================================
st.markdown("""
<div class="panel">
  <div class="panel-heading">🚘 Car Details</div>
  <div class="panel-sub">Select the details below to get an instant price prediction.</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div style="height:8px;clear:both;"></div>', unsafe_allow_html=True)

vehicle_names = sorted(df["Car_Name"].unique(), key=str.casefold)
year_options = sorted(df["Year"].astype(int).unique(), reverse=True)
fuel_options = sorted(df["Fuel_Type"].unique())
transmission_options = sorted(df["Transmission"].unique())
owner_options = sorted(df["Owner"].astype(int).unique())

c1,c2,c3,c4,c5 = st.columns([1.25,1,1,1,1],gap="medium")
with c1:
    vehicle_name=st.selectbox("🚘 Select Car Model",vehicle_names,index=None,placeholder="Choose car model",key="car_model_dropdown_v8")
with c2:
    year=st.selectbox("▦ Year",year_options,index=None,placeholder="Choose year",key="year_v8")
with c3:
    fuel_type=st.selectbox("⛽ Fuel Type",fuel_options,index=None,placeholder="Choose fuel type",key="fuel_v8")
with c4:
    transmission=st.selectbox("⚙ Transmission",transmission_options,index=None,placeholder="Choose transmission",key="transmission_v8")
with c5:
    owner=st.selectbox("♟ Previous Owners",owner_options,index=None,placeholder="Choose owners",format_func=lambda value:str(value+1),key="owner_v8")

# Show a prediction only after all five details have been selected.
all_details_selected = all(value is not None for value in [vehicle_name, year, fuel_type, transmission, owner])

if all_details_selected:
    # Count dataset rows matching all five selected vehicle details.
    selected_vehicle_data = df[
        (df["Car_Name"] == vehicle_name) &
        (df["Year"].astype(int) == int(year)) &
        (df["Fuel_Type"] == fuel_type) &
        (df["Transmission"] == transmission) &
        (df["Owner"].astype(int) == int(owner))
    ]
    historical_match_count = len(selected_vehicle_data)

    input_row=pd.DataFrame([{
        "Year":year,
        "Owner":owner,
        "Car_Age":REFERENCE_YEAR-year,
        "Car_Name":vehicle_name,
        "Fuel_Type":fuel_type,
        "Transmission":transmission
    }])
    prediction=max(0.0,float(model.predict(input_row)[0]))
    brand_lookup={
        "ritz":"Maruti Suzuki","sx4":"Maruti Suzuki","ciaz":"Maruti Suzuki","wagon r":"Maruti Suzuki","swift":"Maruti Suzuki","vitara brezza":"Maruti Suzuki","s cross":"Maruti Suzuki","alto 800":"Maruti Suzuki","ertiga":"Maruti Suzuki","dzire":"Maruti Suzuki","alto k10":"Maruti Suzuki","ignis":"Maruti Suzuki","baleno":"Maruti Suzuki","omni":"Maruti Suzuki","800":"Maruti Suzuki","fortuner":"Toyota","innova":"Toyota","corolla altis":"Toyota","etios cross":"Toyota","etios g":"Toyota","etios liva":"Toyota","corolla":"Toyota","etios gd":"Toyota","land cruiser":"Toyota","camry":"Toyota","i20":"Hyundai","grand i10":"Hyundai","i10":"Hyundai","eon":"Hyundai","xcent":"Hyundai","elantra":"Hyundai","creta":"Hyundai","verna":"Hyundai","city":"Honda","brio":"Honda","amaze":"Honda","jazz":"Honda"
    }
    brand_name=brand_lookup.get(vehicle_name.casefold(),"Car")
    result_content = f"""
    <div class="result-panel">
      <img class="car-art" src="https://static.wixstatic.com/media/c2fa02_e41bd381379146539e08ea678e10ad1f~mv2.jpg/v1/fill/w_1920%2Ch_1077%2Cal_c%2Cq_90%2Cusm_0.66_1.00_0.01%2Cenc_avif%2Cquality_auto/c2fa02_e41bd381379146539e08ea678e10ad1f~mv2.jpg" alt="Luxury car" />
      <div>
        <div class="result-label">✦ &nbsp; Predicted Estimated Price</div>
        <div class="result-value">₹ {prediction:,.2f} <span>Lakhs</span></div>
        <div class="result-note">Model trained on 2018 data · {historical_match_count} matching record{'s' if historical_match_count != 1 else ''} for your selected details.</div>
      </div>
      <div class="vehicle-summary">
        <div style="color:#ffd15a;font-size:1rem;font-weight:900;margin-bottom:5px;">◉ &nbsp; Selected Vehicle</div>
        <div><b>Model</b>　:　{vehicle_name.title()} · {brand_name}</div>
        <div><b>Year</b>　　:　{year}</div>
        <div><b>Fuel</b>　　:　{fuel_type}</div>
        <div><b>Transmission</b> :　{transmission}</div>
        <div><b>Owners</b>　:　{owner+1}</div>
      </div>
    </div>
    """
else:
    result_content = """
    <div class="result-panel">
      <img class="car-art" src="https://static.wixstatic.com/media/c2fa02_e41bd381379146539e08ea678e10ad1f~mv2.jpg/v1/fill/w_1920%2Ch_1077%2Cal_c%2Cq_90%2Cusm_0.66_1.00_0.01%2Cenc_avif%2Cquality_auto/c2fa02_e41bd381379146539e08ea678e10ad1f~mv2.jpg" alt="Luxury car" />
      <div>
        <div class="result-label">✦ &nbsp; Predicted Estimated Price</div>
        <div class="result-value">Select details <span>to see price</span></div>
        <div class="result-note">Model trained on 2018 data · Choose all five vehicle details above to generate your price prediction.</div>
      </div>
    </div>
    """
st.markdown(result_content,unsafe_allow_html=True)
st.markdown("<div class=\"footer\">Historical dataset (2018 reference year) · Prices may differ from today’s market; actual resale value depends on condition, location and demand.</div>",unsafe_allow_html=True)


# =========================================================
# MODEL SNAPSHOT
# =========================================================
m1, m2, m3, m4 = st.columns(4,gap="medium")
with m1:
    r2_text = f"{model_metrics['r2'] * 100:.1f}%" if pd.notna(model_metrics["r2"]) else "N/A"
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">📈 R² Score</div><div class="metric-value">{r2_text}</div><div class="small-note">Test-set R² score</div></div>',
        unsafe_allow_html=True
    )
with m2:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">▤ Dataset</div><div class="metric-value">{df["Car_Name"].nunique()} Cars</div><div class="small-note">Approved car models</div></div>',
        unsafe_allow_html=True
    )
with m3:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">✥ Algorithm</div><div class="metric-value">Linear Regression</div><div class="small-note">Machine learning model</div></div>',
        unsafe_allow_html=True
    )
with m4:
    st.markdown(
        '<div class="metric-card"><div class="metric-label">⚡ Powered by</div><div class="metric-value">Streamlit</div><div class="small-note">Interactive web app</div></div>',
        unsafe_allow_html=True
    )

st.markdown("""
<div class="footer">DRIVE SMART · PYTHON · STREAMLIT · MACHINE LEARNING | EDUCATIONAL ESTIMATE, NOT A CERTIFIED APPRAISAL</div>
""", unsafe_allow_html=True)
