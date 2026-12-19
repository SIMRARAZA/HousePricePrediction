import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from project import load_data, train_models, predict_price, DATA_PATH
import os
import joblib

st.set_page_config(page_title="House Price Estimator", page_icon="🏠", layout="wide")
st.title("🏠 House Price Estimator")


def fmt_pkr(x):
    if x >= 1e7:
        return f"{x / 1e7:.2f} Crore"
    if x >= 1e5:
        return f"{x / 1e5:.2f} Lakh"
    return f"{x:,.0f}"


BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model.joblib")
DATA_GZ = os.path.join(BASE, "data_clean.csv.gz")


@st.cache_resource(show_spinner="App load ho rahi hai...")
def load_saved():
    return pd.read_csv(DATA_GZ), joblib.load(MODEL_PATH)


@st.cache_data
def get_data():
    return load_data()


@st.cache_resource(show_spinner="Models train ho rahe hain (sirf pehli dafa)...")
def get_models(_data):
    return train_models(_data)


if os.path.exists(MODEL_PATH) and os.path.exists(DATA_GZ):
    data, out = load_saved()            # online: saved model
elif os.path.exists(DATA_PATH):
    data = get_data()                   # laptop: CSV se train
    out = get_models(data)
else:
    st.error("Na model.joblib mili na CSV. Pehle: python get_data.py phir python save_model.py")
    st.stop()

tab1, tab2, tab3 = st.tabs(["💰 Price Prediction", "📊 Location Analysis", "🤖 Model Results"])

# ---------------- Prediction ----------------
with tab1:
    st.subheader("Property ki details")
    c1, c2 = st.columns(2)
    with c1:
        cities = sorted(data["city"].unique())
        city = st.selectbox("City", cities, index=cities.index("Lahore") if "Lahore" in cities else 0)
        # city select karne par sirf usi city ki locations aayengi (Lahore -> DHA, Gulberg, Bahria Town...)
        locs = (data[data["city"] == city]["location"].value_counts().index.tolist())
        location = st.selectbox("Location / Area", locs)
        ptypes = sorted(data[data["city"] == city]["property_type"].unique())
        property_type = st.selectbox("Property type", ptypes)
    with c2:
        unit = st.radio("Area unit", ["Marla", "Kanal", "Sq ft"], horizontal=True)
        size = st.number_input(f"Area ({unit})", min_value=0.5, value=5.0 if unit == "Marla" else 1.0, step=0.5)
        bedroom = st.number_input("Bedrooms", 0, 15, 3)
        bathroom = st.number_input("Bathrooms", 0, 15, 3)

    space = size * {"Marla": 272.25, "Kanal": 5445.0, "Sq ft": 1.0}[unit]

    if st.button("Price predict karo", type="primary"):
        price = predict_price(out["best_model"], data, city, location, property_type, space, bedroom, bathroom)
        st.success(f"Estimated price: **PKR {fmt_pkr(price)}**  ({price:,.0f})")
        st.caption(f"Model: {out['best_model_name']}")

        # same property dosri locations me kitni hogi (location ka asar)
        st.markdown("#### Isi property ki price dosri locations me")
        rows = []
        for loc in locs[:15]:
            rows.append({"Location": loc,
                         "Price": predict_price(out["best_model"], data, city, loc, property_type, space, bedroom, bathroom)})
        comp = pd.DataFrame(rows).sort_values("Price", ascending=False)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(comp["Location"], comp["Price"] / 1e7)
        ax.invert_yaxis()
        ax.set_xlabel("Price (Crore PKR)")
        ax.set_title(f"{space:.0f} sq ft {property_type} - {city}")
        st.pyplot(fig)

# ---------------- Location analysis ----------------
with tab2:
    st.subheader("Location ke hisaab se average price")
    city_a = st.selectbox("City", sorted(data["city"].unique()), key="city_a")
    sub = data[data["city"] == city_a].copy()
    sub["price_per_sqft"] = sub["price"] / sub["space"]
    g = (sub.groupby("location")
         .agg(listings=("price", "count"),
              avg_price=("price", "mean"),
              avg_price_per_sqft=("price_per_sqft", "mean"))
         .sort_values("avg_price_per_sqft", ascending=False).round(0))
    st.dataframe(g, use_container_width=True)
    st.bar_chart(g["avg_price_per_sqft"].head(15))
    st.caption("Price per sq ft: location ka asal farq yahan nazar aata hai.")

# ---------------- Model results ----------------
with tab3:
    st.subheader("Model comparison")
    st.dataframe(out["results"].style.format({"MAE": "{:,.0f}", "RMSE": "{:,.0f}", "R2 Score": "{:.3f}"}),
                 use_container_width=True)
    st.write("**Best model:**", out["best_model_name"])
    st.write(f"Random Forest Train R2: {out['train_r2']:.3f} | Test R2: {out['test_r2']:.3f} "
             f"| Gap: {out['train_r2'] - out['test_r2']:.3f}")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(out["y_test"] / 1e7, out["best_pred"] / 1e7, alpha=0.4)
    m = float(out["y_test"].max() / 1e7)
    ax.plot([0, m], [0, m], "r--")
    ax.set_xlabel("Actual (Crore PKR)")
    ax.set_ylabel("Predicted (Crore PKR)")
    ax.set_title("Actual vs Predicted - " + out["best_model_name"])
    st.pyplot(fig)
    st.caption(f"Dataset: {len(data):,} listings")
