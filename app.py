import streamlit as st
import pandas as pd
import requests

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


@st.cache_resource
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

    # The source dataset also contains motorcycles. Keep model names
    # that have at least one dealer-listed car record, then retain all
    # valid records for those car models.
    dealer_names = set(
        data.loc[data["Selling_type"].str.lower() == "dealer", "Car_Name"].unique()
    )
    data = data[data["Car_Name"].isin(dealer_names)].copy()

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
# VEHICLE PHOTO LOOKUP
# =========================================================
VEHICLE_SEARCH_NAMES = {
    "ritz": "Maruti Suzuki Ritz",
    "sx4": "Maruti Suzuki SX4",
    "ciaz": "Maruti Suzuki Ciaz",
    "wagon r": "Maruti Suzuki Wagon R",
    "swift": "Maruti Suzuki Swift",
    "vitara brezza": "Maruti Suzuki Vitara Brezza",
    "s cross": "Maruti Suzuki S-Cross",
    "alto 800": "Maruti Suzuki Alto 800",
    "alto k10": "Maruti Suzuki Alto K10",
    "ignis": "Maruti Suzuki Ignis",
    "ertiga": "Maruti Suzuki Ertiga",
    "dzire": "Maruti Suzuki Dzire",
    "fortuner": "Toyota Fortuner",
    "innova": "Toyota Innova",
    "corolla altis": "Toyota Corolla Altis",
    "etios cross": "Toyota Etios Cross",
    "etios g": "Toyota Etios",
    "etios liva": "Toyota Etios Liva",
    "corolla": "Toyota Corolla",
    "camry": "Toyota Camry",
    "land cruiser": "Toyota Land Cruiser",
    "i20": "Hyundai i20",
    "grand i10": "Hyundai Grand i10",
    "i10": "Hyundai i10",
    "eon": "Hyundai Eon",
    "xcent": "Hyundai Xcent",
    "elantra": "Hyundai Elantra",
    "creta": "Hyundai Creta",
    "verna": "Hyundai Verna",
    "city": "Honda City",
    "brio": "Honda Brio",
    "amaze": "Honda Amaze",
    "jazz": "Honda Jazz"
}


@st.cache_data(ttl=86400, show_spinner=False)
def find_vehicle_photo(model_name):
    # Try the full model first, then a manufacturer-level reference.
    search_name = VEHICLE_SEARCH_NAMES.get(model_name.lower(), model_name.title())

    manufacturer_map = {
        "ritz": "Maruti Suzuki", "sx4": "Maruti Suzuki", "ciaz": "Maruti Suzuki",
        "wagon r": "Maruti Suzuki", "swift": "Maruti Suzuki", "vitara brezza": "Maruti Suzuki",
        "s cross": "Maruti Suzuki", "alto 800": "Maruti Suzuki", "alto k10": "Maruti Suzuki",
        "ignis": "Maruti Suzuki", "ertiga": "Maruti Suzuki", "dzire": "Maruti Suzuki",
        "fortuner": "Toyota", "innova": "Toyota", "corolla altis": "Toyota",
        "etios cross": "Toyota", "etios g": "Toyota", "etios liva": "Toyota",
        "corolla": "Toyota", "camry": "Toyota", "land cruiser": "Toyota",
        "i20": "Hyundai", "grand i10": "Hyundai", "i10": "Hyundai",
        "eon": "Hyundai", "xcent": "Hyundai", "elantra": "Hyundai",
        "creta": "Hyundai", "verna": "Hyundai",
        "city": "Honda", "brio": "Honda", "amaze": "Honda", "jazz": "Honda",
        "swift dzire": "Maruti Suzuki", "baleno": "Maruti Suzuki",
        "kwid": "Renault", "duster": "Renault", "polo": "Volkswagen",
        "vento": "Volkswagen", "ameo": "Volkswagen", "rapid": "Skoda",
        "superb": "Skoda", "figo": "Ford", "ecosport": "Ford",
        "endeavour": "Ford", "indica": "Tata", "indigo": "Tata",
        "bolt": "Tata", "zest": "Tata", "nano": "Tata",
        "manza": "Tata", "safari": "Tata", "hexa": "Tata",
        "scorpio": "Mahindra", "xuv500": "Mahindra", "bolero": "Mahindra",
        "thar": "Mahindra", "quanto": "Mahindra", "kuv100": "Mahindra",
        "tuv300": "Mahindra", "xylo": "Mahindra", "verito": "Mahindra",
        "micra": "Nissan", "sunny": "Nissan", "terrano": "Nissan",
        "punto": "Fiat", "linea": "Fiat", "audi": "Audi", "bmw": "BMW",
        "mercedes": "Mercedes-Benz", "jaguar": "Jaguar", "land rover": "Land Rover"
    }
    manufacturer = manufacturer_map.get(model_name.lower())

    queries = [
        (search_name, "model"),
        (f"{search_name} car", "model"),
    ]
    if manufacturer:
        queries.append((f"{manufacturer} car", "manufacturer"))

    headers = {"User-Agent": "AutoValueCarPricePredictor/1.0 (vehicle image preview)"}
    for query, match_level in queries:
        try:
            search_response = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": query,
                    "srnamespace": 6,
                    "srlimit": 15,
                    "format": "json"
                },
                headers=headers,
                timeout=8
            )
            search_response.raise_for_status()
            results = search_response.json().get("query", {}).get("search", [])
            if not results:
                continue

            titles = [item.get("title") for item in results if item.get("title")]
            image_response = requests.get(
                "https://commons.wikimedia.org/w/api.php",
                params={
                    "action": "query",
                    "titles": "|".join(titles[:15]),
                    "prop": "imageinfo",
                    "iiprop": "url|extmetadata",
                    "iiurlwidth": 1100,
                    "format": "json"
                },
                headers=headers,
                timeout=8
            )
            image_response.raise_for_status()
            pages = image_response.json().get("query", {}).get("pages", {})

            model_tokens = {
                token for token in model_name.lower().replace("-", " ").split()
                if len(token) > 1 and token not in {"car", "toyota", "hyundai", "maruti", "suzuki"}
            }
            candidates = []
            for page in pages.values():
                info = (page.get("imageinfo") or [{}])[0]
                image_url = info.get("thumburl") or info.get("url")
                title = page.get("title", "").lower().replace("_", " ").replace("-", " ")
                if not image_url:
                    continue

                title_tokens = set(title.split())
                overlap = len(model_tokens & title_tokens) / max(len(model_tokens), 1)
                # Exact-model searches require a meaningful title match.
                if match_level == "model" and overlap < 0.30:
                    continue

                metadata = info.get("extmetadata", {})
                candidates.append({
                    "image": image_url,
                    "title": page.get("title", "Vehicle photo"),
                    "url": "https://commons.wikimedia.org/wiki/" + requests.utils.quote(page.get("title", "").replace(" ", "_")),
                    "license": metadata.get("LicenseShortName", {}).get("value", ""),
                    "artist": metadata.get("Artist", {}).get("value", ""),
                    "match_level": match_level
                })

            if candidates:
                # Model matches are preferred; manufacturer images are clearly labelled.
                return candidates[0]
        except (requests.RequestException, ValueError, TypeError, KeyError):
            continue

    return None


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
            vehicle_names = sorted(df["Car_Name"].unique(), key=str.casefold)
            vehicle_name = st.selectbox("Car make / model", vehicle_names)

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
                    format_func=lambda value: f"{value} owner" if value == 1 else f"{value} owners"
                )

            submitted = st.form_submit_button("✨  Calculate estimated value")


with right:
    st.markdown('<div class="section-title">Vehicle preview</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-subtitle">A reference image for the selected model.</div>', unsafe_allow_html=True)

    photo = find_vehicle_photo(vehicle_name)
    with st.container(border=True):
        st.markdown(
            f'<div style="font-family:Space Grotesk,sans-serif;font-size:1.2rem;font-weight:700;color:#f8fafc;margin-bottom:12px;">{vehicle_name.title()}</div>',
            unsafe_allow_html=True
        )
        if photo:
            st.image(photo["image"], use_container_width=True)
            if photo.get("match_level") == "manufacturer":
                st.caption("Manufacturer-level reference image — an exact model photo was not available.")
            if photo.get("url"):
                credit = photo.get("license") or "See source page for license"
                st.markdown(f'<div class="small-note">Photo: <a href="{photo["url"]}" target="_blank" rel="noopener noreferrer">{photo["title"]}</a> · {credit}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                '<div style="height:205px;border:1px dashed rgba(148,163,184,.25);border-radius:14px;display:flex;align-items:center;justify-content:center;background:linear-gradient(145deg,#111c30,#17243b);font-size:4rem;">🚘</div>',
                unsafe_allow_html=True
            )
            st.caption("No confidently matched photo is available for this model right now.")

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
        "The vehicle model is now included as a categorical input. Vehicle photos are retrieved "
        "from Wikipedia page thumbnails when a confident model match is found; otherwise, a neutral fallback is shown."
    )


st.markdown("""
<div class="footer">
    AUTO VALUE · Built with Python, Streamlit and Scikit-learn<br>
    Educational machine-learning estimate · Not a certified vehicle appraisal.
</div>
""", unsafe_allow_html=True)
