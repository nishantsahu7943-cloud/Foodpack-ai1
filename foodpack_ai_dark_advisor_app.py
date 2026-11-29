
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor

# ------------------------------------------------------------
# FOODPACK AI | Professional Green & White Streamlit Website
# ------------------------------------------------------------
st.set_page_config(
    page_title="FoodPack AI | Smart Packaging Advisor",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_FILE = Path(__file__).parent / "data" / "materials.csv"

@st.cache_data
def load_materials():
    return pd.read_csv(DATA_FILE)

materials = load_materials()

# Custom visual theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #F5F8F5; color: #18352A; }
[data-testid="stSidebar"] { background: #EAF3EC; border-right: 1px solid #D8E7DB; }
[data-testid="stSidebar"] * { color: #18352A; }
.hero {
  background: linear-gradient(120deg, #145C3B 0%, #238653 65%, #55A66F 100%);
  padding: 34px 36px; border-radius: 22px; color: white;
  margin-bottom: 22px;
}
.hero h1 { color: white; font-size: 2.45rem; margin: 0 0 8px 0; }
.hero p { color: #E5F4E9; font-size: 1.05rem; margin: 0; }
.eyebrow { color: #C8E8D1; font-size: .78rem; font-weight: 800; letter-spacing: 2px; }
.section-label { color: #28734A; font-weight: 800; letter-spacing: 1.4px; font-size: .76rem; }
.info-card {
  background: white; border: 1px solid #DFEAE1; border-radius: 16px;
  padding: 19px; min-height: 126px; box-shadow: 0 3px 14px rgba(20,80,48,.035);
}
.info-card h3 { color: #1A5D3C; margin: 0 0 7px 0; font-size: 1.02rem; }
.info-card p { color: #66786D; margin: 0; font-size: .91rem; }
.result-hero {
  background: #E7F4EA; border: 1px solid #C8E3CF;
  border-radius: 18px; padding: 22px;
}
div.stButton > button[kind="primary"] {
  background: #197447; color: white; border: 0; border-radius: 10px;
  font-weight: 700; min-height: 46px;
}
div.stButton > button[kind="primary"]:hover { background: #125B36; color: white; }
div[data-testid="stMetric"] {
  background: white; border: 1px solid #DFEAE1; padding: 15px;
  border-radius: 14px;
}
h1, h2, h3 { color: #183F2C; }
footer { visibility: hidden; }
.small-note { color: #718078; font-size: .82rem; }
</style>
""", unsafe_allow_html=True)

# Demo model: trained on synthetic labels derived from a transparent scoring rule.
# It demonstrates an ML workflow; it is not a validated food performance model.
@st.cache_resource
def train_demo_model():
    rng = np.random.default_rng(27)
    X, y = [], []
    for _, m in materials.iterrows():
        for _ in range(100):
            moisture_req, oxygen_req, light_req = rng.integers(1, 4, size=3)
            days = int(rng.integers(1, 366))
            eco_priority = int(rng.integers(0, 11))
            budget_priority = int(rng.integers(0, 11))
            barrier = (
                m.moisture_barrier * moisture_req
                + m.oxygen_barrier * oxygen_req
                + m.light_barrier * light_req
            ) / (moisture_req + oxygen_req + light_req)
            eco_w = 1 + eco_priority / 10
            cost_w = 1 + budget_priority / 10
            score = (
                0.55 * barrier * 10
                + 0.20 * m.affordability * 10 * cost_w / 2
                + 0.15 * m.sustainability * 10 * eco_w / 2
                + 0.10 * m.durability * 10
            ) / (0.55 + 0.20 * cost_w / 2 + 0.15 * eco_w / 2 + 0.10)
            if days > 90:
                score += min(5, (days - 90) / 55)
            X.append([
                m.moisture_barrier, m.oxygen_barrier, m.light_barrier,
                m.thermal_suitability, m.affordability, m.sustainability,
                m.durability, moisture_req, oxygen_req, light_req,
                days, eco_priority, budget_priority
            ])
            y.append(float(np.clip(score, 0, 100)))
    model = RandomForestRegressor(
        n_estimators=140, max_depth=10, random_state=27,
        min_samples_leaf=2
    )
    model.fit(np.asarray(X), np.asarray(y))
    return model

model = train_demo_model()

def get_requirements(food, moisture, oxygen, light):
    # Illustrative starting profiles; expert review is required.
    profiles = {
        "Grains & pulses": (2, 2, 1),
        "Fresh fruits": (3, 2, 2),
        "Fresh vegetables": (3, 2, 2),
        "Milk & dairy": (3, 3, 2),
        "Cooking oil": (1, 3, 2),
        "Dry snacks": (2, 3, 3),
        "Processed food": (2, 2, 2),
    }
    level = {"Low": 1, "Medium": 2, "High": 3}
    p = profiles[food]
    return (
        max(p[0], level[moisture]),
        max(p[1], level[oxygen]),
        max(p[2], level[light])
    )

def score_material(row, reqs, days, eco_priority, cost_priority):
    mr, oxy, light = reqs
    features = [[
        row.moisture_barrier, row.oxygen_barrier, row.light_barrier,
        row.thermal_suitability, row.affordability, row.sustainability,
        row.durability, mr, oxy, light, days, eco_priority, cost_priority
    ]]
    return float(model.predict(features)[0])

def passes_rules(row, reqs, temp, budget):
    mr, oxy, light = reqs
    min_affordability = {"Low": 7, "Medium": 5, "High": 1}[budget]
    if row.affordability < min_affordability:
        return False
    if mr == 3 and row.moisture_barrier < 7:
        return False
    if oxy == 3 and row.oxygen_barrier < 7:
        return False
    if light == 3 and row.light_barrier < 7:
        return False
    if temp == "Hot-fill / retort" and row.thermal_suitability < 9:
        return False
    if temp == "Frozen" and row.thermal_suitability < 7:
        return False
    return True

def show_header(kicker, title, subtitle):
    st.markdown(
        f'<div class="section-label">{kicker}</div>'
        f'<h1 style="margin-top:4px">{title}</h1>'
        f'<p style="color:#718078;margin-top:-8px">{subtitle}</p>',
        unsafe_allow_html=True
    )


# Sidebar navigation
with st.sidebar:
    st.markdown("## 📦 FoodPack AI")
    st.caption("SMART PACKAGING INTELLIGENCE")
    page = st.radio(
        "MAIN MENU",
        ["Overview", "Packaging Advisor", "Material Explorer", "About"],
        label_visibility="visible"
    )
    st.divider()
    st.markdown("**Project status**")
    st.success("Prototype ready")
    st.caption("Academic decision-support demonstration")


# Light background with dark, highly visible text on Packaging Advisor.
if page == "Packaging Advisor":
    st.markdown("""
    <style>
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMain"] .block-container {
        background: #F5F8F5 !important;
        color: #14251B !important;
    }

    /* Dark text throughout the advisor page */
    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3,
    [data-testid="stMain"] h4,
    [data-testid="stMain"] p,
    [data-testid="stMain"] li,
    [data-testid="stMain"] label,
    [data-testid="stMain"] span,
    [data-testid="stMain"] strong,
    [data-testid="stMain"] .stMarkdown,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] p,
    [data-testid="stMain"] [data-testid="stWidgetLabel"] label {
        color: #14251B !important;
    }
    [data-testid="stMain"] .section-label {
        color: #176B3A !important;
        font-weight: 800 !important;
    }

    /* White form panel */
    [data-testid="stMain"] [data-testid="stForm"] {
        background: #FFFFFF !important;
        border: 1px solid #C9D8CC !important;
        border-radius: 16px !important;
        padding: 22px !important;
    }

    /* Dropdowns */
    [data-testid="stMain"] [data-baseweb="select"] > div {
        background: #FFFFFF !important;
        border: 1px solid #8BA994 !important;
    }
    [data-testid="stMain"] [data-baseweb="select"] input,
    [data-testid="stMain"] [data-baseweb="select"] div,
    [data-testid="stMain"] [data-baseweb="select"] span {
        color: #14251B !important;
        -webkit-text-fill-color: #14251B !important;
    }
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"],
    [role="option"] {
        background: #FFFFFF !important;
        color: #14251B !important;
    }
    [role="option"] * {
        color: #14251B !important;
    }

    /* Slider text and handles */
    [data-testid="stMain"] [data-testid="stSlider"] *,
    [data-testid="stMain"] [data-testid="stSelectSlider"] * {
        color: #14251B !important;
    }
    [data-testid="stMain"] [role="slider"] {
        background: #19834A !important;
        border-color: #19834A !important;
    }

    /* Metric cards */
    [data-testid="stMain"] [data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #C9D8CC !important;
        border-radius: 14px !important;
        padding: 15px !important;
    }
    [data-testid="stMain"] [data-testid="stMetricLabel"],
    [data-testid="stMain"] [data-testid="stMetricValue"],
    [data-testid="stMain"] [data-testid="stMetricDelta"] {
        color: #14251B !important;
    }

    /* Recommendation result */
    [data-testid="stMain"] .result-hero {
        background: #E4F2E7 !important;
        border: 1px solid #A9CEB2 !important;
        border-radius: 18px !important;
        color: #14251B !important;
    }
    [data-testid="stMain"] .result-hero h2 {
        color: #145C32 !important;
    }
    [data-testid="stMain"] .result-hero p {
        color: #263D2D !important;
    }

    /* Green primary buttons */
    [data-testid="stMain"] button[kind="primary"],
    [data-testid="stMain"] div.stButton > button[kind="primary"] {
        background: #197447 !important;
        color: #FFFFFF !important;
        border: 1px solid #197447 !important;
        border-radius: 11px !important;
        font-weight: 800 !important;
    }
    [data-testid="stMain"] button[kind="primary"]:hover {
        background: #125B36 !important;
        color: #FFFFFF !important;
    }

    /* Tables, alerts and note text */
    [data-testid="stMain"] [data-testid="stDataFrame"],
    [data-testid="stMain"] [data-testid="stTable"] {
        background: #FFFFFF !important;
        border: 1px solid #C9D8CC !important;
        border-radius: 12px !important;
    }
    [data-testid="stMain"] [data-testid="stAlert"] {
        background: #EAF3EC !important;
        border: 1px solid #B8D2BE !important;
        color: #14251B !important;
    }
    [data-testid="stMain"] [data-testid="stAlert"] * {
        color: #14251B !important;
    }
    [data-testid="stMain"] .small-note {
        color: #405B49 !important;
    }
    [data-testid="stMain"] hr {
        border-color: #C9D8CC !important;
    }
    </style>
    """, unsafe_allow_html=True)

if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">SMART • SUSTAINABLE • DATA-DRIVEN</div>
      <h1>Make every package<br> a smarter choice.</h1>
      <p>Intelligent food packaging recommendations based on product needs,
      storage conditions, affordability and sustainability.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Your packaging decision workspace")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="info-card"><h3>🌾 Food-aware</h3><p>Start with the food commodity and its moisture, oxygen and light sensitivity.</p></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="info-card"><h3>🧠 Intelligent ranking</h3><p>Filter unsuitable options and rank remaining materials using a demo ML model.</p></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="info-card"><h3>🌱 Sustainability-led</h3><p>Compare relative affordability, durability and sustainability indicators.</p></div>', unsafe_allow_html=True)

    st.write("")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Material options", "10")
    m2.metric("Decision stages", "2")
    m3.metric("Scoring model", "Random Forest")
    m4.metric("Interface", "Responsive")

    st.markdown("### How it works")
    st.write("1. **Describe your food:** choose commodity and product sensitivities.")
    st.write("2. **Set storage needs:** select duration, temperature, budget and priorities.")
    st.write("3. **Get a ranked shortlist:** view material scores, comparisons and explanations.")
    st.info("Start with **Packaging Advisor** in the left menu to generate a recommendation.")

elif page == "Packaging Advisor":
    show_header("RECOMMENDATION WORKSPACE", "Packaging Advisor",
                "Tell us about your product and storage needs to explore suitable material options.")

    with st.form("advisor_form"):
        left, right = st.columns(2)
        with left:
            st.markdown("#### 01 · Food profile")
            food = st.selectbox("Food commodity", [
                "Grains & pulses", "Fresh fruits", "Fresh vegetables",
                "Milk & dairy", "Cooking oil", "Dry snacks", "Processed food"
            ])
            moisture = st.select_slider("Moisture sensitivity",
                                        options=["Low", "Medium", "High"], value="Medium")
            oxygen = st.select_slider("Oxygen sensitivity",
                                      options=["Low", "Medium", "High"], value="Medium")
            light = st.select_slider("Light sensitivity",
                                     options=["Low", "Medium", "High"], value="Medium")
        with right:
            st.markdown("#### 02 · Storage and preferences")
            days = st.slider("Required storage duration (days)", 1, 365, 30)
            temp = st.selectbox("Storage temperature",
                                ["Ambient", "Refrigerated", "Frozen", "Hot-fill / retort"])
            budget = st.selectbox("Budget range", ["Low", "Medium", "High"])
            eco = st.slider("Sustainability priority", 0, 10, 7)
            cost = st.slider("Low-cost priority", 0, 10, 6)

        submitted = st.form_submit_button(
            "✨ Generate recommendation", type="primary", use_container_width=True
        )

    if submitted:
        reqs = get_requirements(food, moisture, oxygen, light)
        eligible = materials[materials.apply(
            lambda r: passes_rules(r, reqs, temp, budget), axis=1
        )].copy()

        if eligible.empty:
            st.warning("No material passed the current prototype filters. Review your constraints or seek expert advice; do not weaken food-safety requirements just to obtain a result.")
        else:
            eligible["AI demo score"] = eligible.apply(
                lambda r: score_material(r, reqs, days, eco, cost), axis=1
            )
            eligible = eligible.sort_values("AI demo score", ascending=False).reset_index(drop=True)
            eligible.insert(0, "Rank", np.arange(1, len(eligible) + 1))
            best = eligible.iloc[0]

            st.divider()
            st.markdown("### Your recommendation")
            st.markdown(
                f'<div class="result-hero"><div class="section-label">TOP-RANKED OPTION</div>'
                f'<h2 style="margin:5px 0;color:#145C3B">{best["material"]}</h2>'
                f'<p style="color:#526A5B;margin:0">{best["notes"]}</p></div>',
                unsafe_allow_html=True
            )
            a, b, c = st.columns(3)
            a.metric("AI demo score", f'{best["AI demo score"]:.1f} / 100')
            b.metric("Eligible options", str(len(eligible)))
            c.metric("Storage duration", f"{days} days")

            st.markdown("### Ranked material shortlist")
            display = eligible[[
                "Rank", "material", "AI demo score", "affordability",
                "sustainability", "durability"
            ]].rename(columns={
                "material": "Material",
                "AI demo score": "Demo score / 100",
                "affordability": "Affordability / 10",
                "sustainability": "Sustainability / 10",
                "durability": "Durability / 10"
            })
            st.dataframe(display, use_container_width=True, hide_index=True)

            st.markdown("### Recommendation explanation")
            st.write(f"- **Food:** {food}")
            st.write(f"- **Storage:** {days} days at {temp.lower()} conditions")
            st.write(f"- **Priorities:** sustainability {eco}/10; low-cost priority {cost}/10")
            st.write("- The rule engine first filters materials against the selected barrier, temperature and budget requirements.")
            st.write("- The Random Forest then ranks the remaining options using illustrative training labels generated from a transparent scoring formula.")

            csv_data = eligible.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download recommendation report (CSV)",
                data=csv_data,
                file_name="foodpack_ai_recommendations.csv",
                mime="text/csv"
            )
            st.warning("Academic prototype only: scores are not certified performance predictions, actual supplier prices, shelf-life guarantees or food-contact approvals. Verify the exact packaging grade, migration compliance, barrier specifications and use conditions with qualified experts.")

elif page == "Material Explorer":
    show_header("MATERIAL LIBRARY", "Material Explorer",
                "Explore the illustrative property ratings used by this prototype.")
    st.dataframe(
        materials.rename(columns={
            "material": "Material",
            "moisture_barrier": "Moisture barrier / 10",
            "oxygen_barrier": "Oxygen barrier / 10",
            "light_barrier": "Light barrier / 10",
            "thermal_suitability": "Thermal suitability / 10",
            "affordability": "Affordability / 10",
            "sustainability": "Sustainability / 10",
            "durability": "Durability / 10",
            "notes": "Notes"
        }),
        use_container_width=True, hide_index=True
    )
    st.markdown("### Property comparison")
    metric = st.selectbox("Choose a property to compare", [
        "moisture_barrier", "oxygen_barrier", "light_barrier",
        "thermal_suitability", "affordability", "sustainability", "durability"
    ])
    chart_df = materials[["material", metric]].set_index("material")
    st.bar_chart(chart_df)
    st.caption("Ratings are illustrative placeholders on a 1–10 scale, not measured test results.")

else:
    show_header("PROJECT INFORMATION", "About FoodPack AI",
                "An academic decision-support prototype for responsible food packaging selection.")
    st.markdown("### Project objective")
    st.write("To help farmers, food processors and small businesses shortlist packaging material options by considering food properties, storage requirements, affordability and sustainability.")
    st.markdown("### Technology stack")
    st.write("- Python and Streamlit for the web application")
    st.write("- Pandas and NumPy for data handling")
    st.write("- Scikit-learn Random Forest for a demonstration ML ranking workflow")
    st.markdown("### Important research limitation")
    st.write("The current Random Forest is trained on synthetic examples derived from a heuristic score. It demonstrates an ML workflow, but it is not trained or validated on measured packaging performance or expert-labelled suitability outcomes.")
    st.write("For a research-grade system, replace the illustrative CSV values with sourced supplier specifications and expert-reviewed test data. Record measurement units, test methods, material grade, thickness, cost, food-contact declarations and end-of-life conditions.")
    st.markdown("### Food safety and compliance")
    st.warning("This website does not certify food-contact safety, migration limits, shelf life or regulatory compliance. Check applicable FSSAI/BIS requirements and consult a qualified food-packaging professional before real-world use.")

st.divider()
st.markdown(
    '<p class="small-note">FoodPack AI · Academic prototype · Green packaging intelligence</p>',
    unsafe_allow_html=True
)
