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
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800;900&family=Inter:wght@400;500;600;700;800&display=swap');
:root{--bg:#0b0c0e;--surface:#151719;--surface2:#1d2023;--stroke:rgba(255,255,255,.11);--muted:#a3a7ad;--white:#f5f5f2;--accent:#ff6b22;--accent2:#ff9a3c}
.stApp{background:radial-gradient(ellipse at 85% 0%,rgba(255,107,34,.12),transparent 30%),linear-gradient(180deg,#0b0c0e,#111315 58%,#0b0c0e);color:var(--white);font-family:Inter,sans-serif}
.block-container{max-width:1320px;padding:1.7rem 2rem 3rem}
h1,h2,h3,p,label,span,div{font-family:Inter,sans-serif}
.hero{position:relative;display:grid;grid-template-columns:1.05fr .95fr;align-items:center;gap:28px;overflow:hidden;padding:38px 42px;margin-bottom:25px;border:1px solid rgba(255,107,34,.38);border-radius:9px;background:radial-gradient(ellipse at 82% 55%,rgba(255,107,34,.17),transparent 38%),linear-gradient(110deg,#191b1d 0%,#101214 65%,#17191b 100%);box-shadow:0 24px 65px rgba(0,0,0,.4)}
.hero:after{content:"";position:absolute;width:430px;height:430px;right:-130px;top:-210px;border-radius:50%;border:1px solid rgba(255,107,34,.14);box-shadow:0 0 0 24px rgba(255,107,34,.025),0 0 0 52px rgba(255,107,34,.02);pointer-events:none}
.hero-content{position:relative;z-index:2}
.hero-visual{position:relative;z-index:1;min-height:250px;display:flex;align-items:center;justify-content:center}
.hero-visual svg{width:100%;max-width:570px;height:auto;filter:drop-shadow(0 18px 18px rgba(0,0,0,.55))}
.hero-kicker{display:inline-block;color:#fff;background:var(--accent);padding:6px 11px;font-size:.68rem;font-weight:900;letter-spacing:.17em;text-transform:uppercase;margin-bottom:15px;border-radius:2px}
.hero-title{color:#fff;font-family:'Barlow Condensed',sans-serif;font-size:clamp(2.8rem,5.2vw,4.6rem);line-height:.91;font-weight:900;letter-spacing:-.025em;text-transform:uppercase;margin:0}
.hero-title span{color:var(--accent)}
.hero-copy{color:#b9bdc2;font-size:.94rem;line-height:1.7;margin-top:17px;max-width:570px}
.hero-tag{display:inline-flex;align-items:center;gap:8px;margin-top:20px;border:1px solid rgba(255,107,34,.45);border-radius:3px;background:rgba(255,107,34,.1);color:#ffb27e;padding:9px 13px;font-size:.7rem;font-weight:800;letter-spacing:.1em}
.hero-statline{display:flex;gap:18px;flex-wrap:wrap;margin-top:20px;color:#92989e;font-size:.68rem;font-weight:800;letter-spacing:.1em;text-transform:uppercase}
.hero-statline b{color:#f4f4f2}
.eyebrow{color:var(--accent2);font-size:.72rem;font-weight:800;letter-spacing:.2em;text-transform:uppercase;margin-bottom:13px}
.hero-title{color:#fff;font-family:'Barlow Condensed',sans-serif;font-size:clamp(2.8rem,6vw,5rem);line-height:.94;font-weight:900;letter-spacing:-.025em;text-transform:uppercase;margin:0}
.hero-copy{color:#b9bdc2;font-size:.98rem;line-height:1.7;margin-top:17px;max-width:650px}
.hero-tag{display:inline-flex;align-items:center;gap:8px;margin-top:21px;border:1px solid rgba(255,107,34,.45);border-radius:3px;background:rgba(255,107,34,.1);color:#ffb27e;padding:9px 13px;font-size:.75rem;font-weight:800;letter-spacing:.1em}
.section-title{color:#f7f7f5;font-family:'Barlow Condensed',sans-serif;font-size:1.55rem;font-weight:800;letter-spacing:.045em;text-transform:uppercase;margin:5px 0 3px}
.section-subtitle{color:var(--muted);font-size:.85rem;margin-bottom:17px;line-height:1.5}
div[data-testid="stVerticalBlockBorderWrapper"]{border-color:var(--stroke)!important;border-radius:8px!important;background:linear-gradient(145deg,rgba(23,25,27,.98),rgba(17,19,21,.96))}
div[data-testid="stNumberInput"] label,div[data-testid="stSelectbox"] label{color:#d4d5d6!important;font-size:.81rem!important;font-weight:700!important}
div[data-testid="stNumberInput"] input,div[data-testid="stSelectbox"] div[data-baseweb="select"]>div{background:#101214!important;color:#f5f5f2!important;border-color:rgba(255,255,255,.17)!important;border-radius:5px!important}
div[data-testid="stNumberInput"] button{color:#ff9a3c!important}
.metric-card{border:1px solid var(--stroke);border-left:3px solid var(--accent);border-radius:5px;background:rgba(23,25,27,.9);padding:17px 19px;min-height:92px}
.metric-label{color:#a3a7ad;font-size:.69rem;font-weight:800;letter-spacing:.13em;text-transform:uppercase}
.metric-value{color:#fff;font-family:'Barlow Condensed',sans-serif;font-size:1.55rem;font-weight:800;letter-spacing:.025em;margin-top:7px}
.vehicle-card{border:1px solid var(--stroke);border-radius:8px;padding:17px;background:linear-gradient(145deg,rgba(23,25,27,.97),rgba(29,32,35,.94))}
.result-card{border:1px solid rgba(255,107,34,.42);border-left:4px solid var(--accent);border-radius:6px;padding:23px;margin-top:17px;background:linear-gradient(110deg,rgba(255,107,34,.13),rgba(30,30,30,.5));box-shadow:0 13px 34px rgba(0,0,0,.2)}
.result-label{color:#ffad78;text-transform:uppercase;letter-spacing:.15em;font-size:.7rem;font-weight:900}
.result-value{color:#fff;font-family:'Barlow Condensed',sans-serif;font-size:clamp(2.3rem,4.5vw,3.2rem);font-weight:900;margin-top:8px;letter-spacing:.005em}
.result-note{color:#c1c3c5;font-size:.82rem;line-height:1.55;margin-top:7px}
.small-note{color:#a3a7ad;font-size:.77rem;line-height:1.5}
.footer{color:#777d83;font-size:.75rem;text-align:center;padding-top:30px;letter-spacing:.04em}
div[data-testid="stImage"] img{border-radius:6px;border:1px solid rgba(255,255,255,.14)}
a{color:#ff9a3c!important}
@media(max-width:850px){.hero{grid-template-columns:1fr;padding:30px 25px;gap:8px}.hero-visual{min-height:170px}.hero-visual svg{max-width:440px}} 
@media(max-width:760px){.block-container{padding:1rem 1rem 2rem}.hero{padding:27px 22px;border-radius:6px}.hero-title{font-size:3rem}.hero-visual{min-height:145px}.hero-statline{gap:10px}}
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
    <div class="hero-content">
        <div class="hero-kicker">CodeAlpha Internship · Task 2</div>
        <h1 class="hero-title">CAR PRICE<br><span>PREDICTION.</span></h1>
        <div class="hero-copy">
            Discover an estimated resale value for your car. Choose the vehicle details
            and watch the machine-learning estimate update automatically.
        </div>
        <div class="hero-tag">⚡ &nbsp; POWERED BY LINEAR REGRESSION</div>
        <div class="hero-statline"><span><b>01</b> Machine learning</span><span><b>02</b> Live estimate</span><span><b>03</b> Streamlit app</span></div>
    </div>
    <div class="hero-visual" aria-label="Sports car with rising analytics chart">
      <svg viewBox="0 0 620 300" role="img" aria-label="Orange sports car and upward price chart">
        <defs>
          <linearGradient id="heroCar" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ffb16f"/><stop offset=".48" stop-color="#ff762c"/><stop offset="1" stop-color="#b9360d"/></linearGradient>
          <linearGradient id="heroGlass" x1="0" x2="1"><stop offset="0" stop-color="#171c21"/><stop offset="1" stop-color="#59636b"/></linearGradient>
          <linearGradient id="chartGlow" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ff762c" stop-opacity=".34"/><stop offset="1" stop-color="#ff762c" stop-opacity="0"/></linearGradient>
        </defs>
        <g opacity=".34" stroke="#77818a" stroke-width="1"><path d="M45 55H575M45 105H575M45 155H575M45 205H575"/></g>
        <path d="M70 195 L160 165 L240 178 L330 112 L405 126 L520 48 L520 215 L70 215Z" fill="url(#chartGlow)"/>
        <path d="M70 195 L160 165 L240 178 L330 112 L405 126 L520 48" fill="none" stroke="#ff8a45" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="8 8"/>
        <g fill="#ff9a56"><circle cx="160" cy="165" r="5"/><circle cx="330" cy="112" r="5"/><circle cx="520" cy="48" r="7"/></g>
        <path d="M90 218 L126 181 Q143 166 183 160 L250 149 L300 111 Q315 100 341 101 L414 108 Q437 111 452 132 L488 171 L532 184 Q550 190 552 209 L550 232 L77 232 L78 219Z" fill="url(#heroCar)" stroke="#ffc08f" stroke-width="3"/>
        <path d="M267 145 L310 112 Q320 107 339 108 L365 110 L365 151Z" fill="url(#heroGlass)" stroke="#ffbf91" stroke-width="3"/>
        <path d="M377 111 L411 114 Q428 117 440 136 L451 151 L377 151Z" fill="url(#heroGlass)" stroke="#ffbf91" stroke-width="3"/>
        <path d="M371 110L371 176" stroke="#ffc08f" stroke-width="3" opacity=".8"/>
        <path d="M96 193L128 193" stroke="#fff0df" stroke-width="7" stroke-linecap="round"/>
        <path d="M506 190L537 199L537 211L504 211Z" fill="#ffd1bd"/>
        <path d="M78 222H552" stroke="#ffb27e" stroke-width="2" opacity=".65"/>
        <circle cx="183" cy="231" r="34" fill="#090b0d" stroke="#9ca3a8" stroke-width="7"/><circle cx="183" cy="231" r="13" fill="#d1d5d8"/>
        <circle cx="445" cy="231" r="34" fill="#090b0d" stroke="#9ca3a8" stroke-width="7"/><circle cx="445" cy="231" r="13" fill="#d1d5d8"/>
      </svg>
    </div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# INPUTS AND VEHICLE SHOWCASE
# =========================================================
left, right = st.columns([1.12, 0.88], gap="large")

with left:
    st.markdown('<div class="section-title">Build your car profile</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">Update any field below — the resale estimate refreshes automatically.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        if True:  # Inputs update the estimate automatically; no submit button needed.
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
            f'<div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:12px;"><div style="font-size:1.22rem;font-weight:800;color:#f8fafc;">{vehicle_name.title()}</div><span style="font-size:.72rem;color:#ffbd94;background:rgba(255,107,34,.13);border:1px solid rgba(255,107,34,.3);padding:6px 10px;border-radius:99px;">{brand_name}</span></div>',
            unsafe_allow_html=True
        )
        st.markdown(
            """
            <div style="height:245px;display:flex;align-items:center;justify-content:center;overflow:hidden;border-radius:16px;background:radial-gradient(ellipse at 50% 75%,rgba(255,107,34,.2),transparent 58%),linear-gradient(145deg,#17191b,#25282b);border:1px solid rgba(255,255,255,.12);">
              <svg viewBox="0 0 620 280" role="img" aria-label="Stylized car illustration" style="width:100%;max-width:560px;height:auto;">
                <defs>
                  <linearGradient id="carbody" x1="0" x2="1" y1="0" y2="1"><stop offset="0" stop-color="#ffb16f"/><stop offset="1" stop-color="#f05a1a"/></linearGradient>
                  <linearGradient id="glass" x1="0" x2="1"><stop offset="0" stop-color="#202326"/><stop offset="1" stop-color="#454b50"/></linearGradient>
                </defs>
                <ellipse cx="310" cy="226" rx="220" ry="19" fill="#020617" opacity=".55"/>
                <path d="M108 188 L129 151 Q139 137 167 132 L226 122 L276 77 Q288 66 311 66 L401 69 Q423 71 438 91 L480 143 L516 155 Q535 161 540 180 L540 204 L91 204 L91 190 Q93 182 108 188Z" fill="url(#carbody)" stroke="#ffd0ad" stroke-width="3"/>
                <path d="M241 119 L286 80 Q294 75 310 75 L342 76 L342 121Z" fill="url(#glass)" stroke="#ffb27e" stroke-width="3"/>
                <path d="M355 76 L397 78 Q413 80 425 96 L445 122 L355 122Z" fill="url(#glass)" stroke="#ffb27e" stroke-width="3"/>
                <path d="M350 77 L350 148" stroke="#ffd0ad" stroke-width="3" opacity=".7"/>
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

    if True:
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
            <div class="result-note">Your estimate updates automatically whenever you change a vehicle detail.</div>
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
    "Build: cars-only-v5-auto"
)

with st.expander("Verify the exact car names available in the dataset"):
    st.caption("These are the exact Car_Name values retained from car_data.csv. No other names are added.")
    st.write(", ".join(sorted(df["Car_Name"].unique(), key=str.casefold)))

st.write("")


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
