import streamlit as st
import pandas as pd
import requests
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="AutoValue | Car Price Predictor",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------------------------------------------------
# Custom styling
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');

:root {
    --bg: #090d18;
    --panel: #111827;
    --panel-soft: #151f32;
    --line: rgba(148, 163, 184, 0.16);
    --muted: #94a3b8;
    --text: #f8fafc;
    --blue: #60a5fa;
    --violet: #a78bfa;
}
.stApp {
    background:
        radial-gradient(ellipse at 12% 0%, rgba(37,99,235,.17), transparent 34%),
        radial-gradient(ellipse at 92% 8%, rgba(124,58,237,.14), transparent 30%),
        var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}
.block-container {
    max-width: 1180px;
    padding-top: 2.2rem;
    padding-bottom: 3rem;
}
h1, h2, h3, p, label, span, div {
    font-family: 'DM Sans', sans-serif;
}
.hero {
    padding: 30px 34px;
    border: 1px solid var(--line);
    border-radius: 24px;
    background: linear-gradient(120deg, rgba(20,34,59,.96), rgba(20,22,43,.92));
    box-shadow: 0 18px 60px rgba(0,0,0,.22);
    position: relative;
    overflow: hidden;
    margin-bottom: 24px;
}
.hero:after {
    content: " ";
    position: absolute;
    width: 250px;
    height: 250px;
    right: -70px;
    top: -125px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(96,165,250,.25), transparent 70%);
}
.eyebrow {
    color: #93c5fd;
    font-size: .76rem;
    font-weight: 700;
    letter-spacing: .16em;
    text-transform: uppercase;
    margin-bottom: 10px;
}
.hero-title {
    color: #fff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2rem, 4vw, 3.1rem);
    line-height: 1.08;
    font-weight: 700;
    margin: 0;
}
.hero-copy {
    color: #bac7dc;
    font-size: 1rem;
    margin-top: 12px;
    max-width: 620px;
}
.hero-pill {
    display: inline-block;
    margin-top: 18px;
    border: 1px solid rgba(96,165,250,.32);
    background: rgba(59,130,246,.12);
    color: #bfdbfe;
    padding: 7px 12px;
    border-radius: 999px;
    font-size: .78rem;
    font-weight: 600;
}
.section-heading {
    color: #f8fafc;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    margin: 8px 0 4px;
}
.section-copy {
    color: var(--muted);
    font-size: .88rem;
    margin-bottom: 18px;
}
.panel {
    border: 1px solid var(--line);
    border-radius: 20px;
    background: linear-gradient(145deg, rgba(17,24,39,.96), rgba(15,23,42,.92));
    padding: 22px 24px 12px;
    box-shadow: 0 12px 36px rgba(0,0,0,.16);
}
div[data-testid="stNumberInput"] label,
div[data-testid="stSelectbox"] label {
    color: #cbd5e1 !important;
    font-size: .84rem !important;
    font-weight: 600 !important;
}
div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #0d1525 !important;
    color: #f8fafc !important;
    border-color: rgba(148,163,184,.24) !important;
    border-radius: 10px !important;
}
div[data-testid="stNumberInput"] button {
    color: #bfdbfe !important;
}
div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
    width: 100%;
    min-height: 3.1rem;
    border: 0;
    border-radius: 12px;
    color: white;
    font-weight: 700;
    font-size: .98rem;
    background: linear-gradient(100deg, #2563eb, #7c3aed);
    box-shadow: 0 8px 24px rgba(79,70,229,.28);
    transition: transform .18s ease, box-shadow .18s ease;
}
div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
    color: white;
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(79,70,229,.38);
    border: 0;
}
.result-card {
    border: 1px solid rgba(96,165,250,.32);
    border-radius: 20px;
    padding: 24px 26px;
    margin-top: 18px;
    background: linear-gradient(115deg, rgba(30,64,175,.25), rgba(91,33,182,.22));
    box-shadow: 0 12px 34px rgba(30,64,175,.12);
}
.result-label {
    color: #bfdbfe;
    text-transform: uppercase;
    letter-spacing: .12em;
    font-size: .75rem;
    font-weight: 700;
}
.result-value {
    color: #fff;
    font-family: 'Space Grotesk', sans-serif;
    font-size: clamp(2rem, 4vw, 2.8rem);
    font-weight: 700;
    margin-top: 7px;
}
.result-note {
    color: #cbd5e1;
    font-size: .85rem;
    margin-top: 5px;
}
.info-card {
    border: 1px solid var(--line);
    border-radius: 16px;
    background: rgba(17,24,39,.78);
    padding: 17px 18px;
    min-height: 105px;
}
.info-label {
    color: #94a3b8;
    font-size: .75rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: .08em;
}
.info-value {
    color: #f8fafc;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    margin-top: 8px;
}
.footer {
    color: #64748b;
    font-size: .78rem;
    text-align: center;
    padding-top: 26px;
}
hr {
    border-color: var(--line) !important;
}
@media (max-width: 700px) {
    .block-container { padding: 1rem 1rem 2rem; }
    .hero { padding: 24px 20px; border-radius: 18px; }
    .panel { padding: 18px 16px 8px; }
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Train model using the project dataset
# ---------------------------------------------------------
@st.cache_resource
def train_model():
    df = pd.read_csv("car_data.csv")
    df = df.drop_duplicates().copy()

    # The project uses 2018 as its reference year
    df["Car_Age"] = 2018 - df["Year"]

    X = df.drop(["Selling_Price", "Car_Name"], axis=1)
    y = df["Selling_Price"]

    X = pd.get_dummies(
        X,
        columns=["Fuel_Type", "Selling_type", "Transmission"],
        dtype=int
    )

    model = LinearRegression()
    model.fit(X, y)

    return model, X.columns.tolist(), df


try:
    model, feature_columns, df = train_model()
except FileNotFoundError:
    st.error("The dataset file car_data.csv was not found. Please add it to the GitHub repository.")
    st.stop()
except Exception as error:
    st.error(f"Unable to load the car dataset: {error}")
    st.stop()


# ---------------------------------------------------------
# Find a representative vehicle photo from Wikimedia Commons
# ---------------------------------------------------------
@st.cache_data(ttl=86400, show_spinner=False)
def find_vehicle_image(vehicle_name):
    try:
        response = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f'filetype:bitmap "{vehicle_name}" vehicle',
                "gsrnamespace": 6,
                "gsrlimit": 8,
                "prop": "imageinfo",
                "iiprop": "url",
                "iiurlwidth": 1000,
                "format": "json"
            },
            headers={"User-Agent": "AutoValueCarPricePredictor/1.0"},
            timeout=8
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
        for page in pages.values():
            image_info = page.get("imageinfo", [])
            if image_info:
                return image_info[0].get("thumburl") or image_info[0].get("url")
    except (requests.RequestException, ValueError, TypeError):
        return None
    return None


# ---------------------------------------------------------
# Hero section
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
    <div class="eyebrow">Machine learning · Regression</div>
    <h1 class="hero-title">Find your car's<br>estimated value.</h1>
    <div class="hero-copy">
        Enter a few details about your car and get an estimated resale price
        powered by a Linear Regression model.
    </div>
    <div class="hero-pill">🚘 &nbsp; Car Price Prediction</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Small project overview cards
# ---------------------------------------------------------
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f'<div class="info-card"><div class="info-label">Cars in dataset</div><div class="info-value">{len(df):,}</div></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="info-card"><div class="info-label">Prediction model</div><div class="info-value">Linear Regression</div></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="info-card"><div class="info-label">Target</div><div class="info-value">Selling price · ₹ Lakhs</div></div>', unsafe_allow_html=True)

st.write("")
left, right = st.columns([1.25, 0.85], gap="large")

# ---------------------------------------------------------
# Input form
# ---------------------------------------------------------
with left:
    st.markdown('<div class="section-heading">Configure your car</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-copy">Provide the vehicle details to calculate an estimated resale value.</div>', unsafe_allow_html=True)

    with st.container(border=True):
        with st.form("car_prediction_form"):
            vehicle_name = st.selectbox(
                "Vehicle name / model",
                sorted(df["Car_Name"].dropna().astype(str).str.strip().unique())
            )

            col_a, col_b = st.columns(2)

            with col_a:
                year = st.number_input(
                    "Manufacturing year",
                    min_value=int(df["Year"].min()),
                    max_value=int(df["Year"].max()),
                    value=int(df["Year"].median()),
                    step=1
                )
                present_price = st.number_input(
                    "Current ex-showroom price (₹ lakhs)",
                    min_value=0.1,
                    value=5.0,
                    step=0.1
                )
                driven_kms = st.number_input(
                    "Kilometres driven",
                    min_value=0,
                    value=20000,
                    step=1000
                )

            with col_b:
                fuel_type = st.selectbox(
                    "Fuel type",
                    sorted(df["Fuel_Type"].dropna().unique())
                )
                selling_type = st.selectbox(
                    "Seller type",
                    sorted(df["Selling_type"].dropna().unique())
                )
                transmission = st.selectbox(
                    "Transmission",
                    sorted(df["Transmission"].dropna().unique())
                )
                owner = st.selectbox(
                    "Previous owners",
                    sorted(df["Owner"].dropna().unique())
                )

            submitted = st.form_submit_button("✨  Estimate car price")

# ---------------------------------------------------------
# Prediction result
# ---------------------------------------------------------
with right:
    st.markdown('<div class="section-heading">Selected vehicle</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-copy" style="font-size:1.05rem;color:#f8fafc;font-weight:700;">{vehicle_name.title()}</div>',
        unsafe_allow_html=True
    )

    vehicle_image = find_vehicle_image(vehicle_name)
    if vehicle_image:
        st.image(vehicle_image, caption=f"Representative image: {vehicle_name.title()}", use_container_width=True)
    else:
        st.info("A matching vehicle photo could not be found right now. The model name is still selected.")

    st.markdown('<div class="section-heading">Your valuation</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-copy">Your estimated resale price will appear here.</div>', unsafe_allow_html=True)

    if submitted:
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

        input_data = pd.get_dummies(
            input_data,
            columns=["Fuel_Type", "Selling_type", "Transmission"],
            dtype=int
        )
        input_data = input_data.reindex(columns=feature_columns, fill_value=0)

        prediction = float(model.predict(input_data)[0])

        st.markdown(f"""
        <div class="result-card">
            <div class="result-label">Estimated selling price</div>
            <div class="result-value">₹ {prediction:,.2f} Lakhs</div>
            <div class="result-note">Model-generated estimate based on the details entered.</div>
        </div>
        """, unsafe_allow_html=True)

        if prediction < 0:
            st.warning("The model returned a negative estimate. Please treat this result cautiously; the model is a simplified estimate.")
        else:
            st.caption("This is an estimate, not a guaranteed market offer.")
    else:
        st.markdown("""
        <div class="result-card">
            <div class="result-label">Estimated selling price</div>
            <div class="result-value">₹ —</div>
            <div class="result-note">Complete the form and select “Estimate car price” to see your result.</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.markdown("""
    <div class="info-card">
        <div class="info-label">How it works</div>
        <div style="color:#e2e8f0;font-weight:600;margin-top:9px;">Your details → Model → Price estimate</div>
        <div style="color:#94a3b8;font-size:.82rem;margin-top:7px;line-height:1.5;">
            The model learns patterns from the project dataset and uses the entered details to estimate a selling price.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.markdown("""
<div class="footer">
    Built as a machine learning project · Estimates may differ from actual market prices.
</div>
""", unsafe_allow_html=True)
