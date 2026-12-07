import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import RidgeCV
from sklearn.dummy import DummyRegressor

warnings.filterwarnings("ignore")

DATA_PATH = Path(__file__).parent / "data" / "Nairobi propertyprices.csv"
MIN_LISTINGS = 5
SQM_PER_ACRE = 4046.86
COLORS = {"Apartment": "#bc6c25", "Townhouse": "#fb8500"}
CAT = ["propertyType", "Location_grp"]
NUM = ["bedrooms", "bathrooms", "house_sqm"]

st.set_page_config(page_title="Nairobi Property Prices", layout="wide")


def millions(x, pos=None):
    return f"{x / 1e6:,.0f}M"

def split_size(text):
    if pd.isna(text):
        return np.nan, None
    s = str(text).lower().replace(",", "")
    m = re.search(r"\d+(?:\.\d+)?", s)
    if not m:
        return np.nan, None
    unit = "acres" if "acre" in s else ("ha" if re.search(r"\bha\b|hectare", s) else "sqm")
    return float(m.group()), unit

def to_sqm(text):
    v, u = split_size(text)
    if np.isnan(v):
        return np.nan
    return v * SQM_PER_ACRE if u == "acres" else v * 10_000 if u == "ha" else v

@st.cache_data
def load_homes():
    raw = pd.read_csv(DATA_PATH)
    raw.columns = raw.columns.str.strip()
    df = raw.copy()
    df["Price"] = pd.to_numeric(
        df["Price"].astype(str).str.replace(r"[^\d.]", "", regex=True), errors="coerce"
    )
    df = df.dropna(subset=["Price"]).copy()
    df["propertyType"] = df["propertyType"].str.strip().replace({"Townhuse": "Townhouse"})
    df["Location"] = df["Location"].str.strip()
    df = df.rename(columns={"Bedroom": "bedrooms", "bathroom": "bathrooms"})
    df["house_sqm"] = df["House size"].apply(to_sqm)
    df.loc[df["house_sqm"] > 2000, "house_sqm"] = np.nan  # mis-filed land sizes
    homes = df[df["propertyType"].isin(["Apartment", "Townhouse"])].copy()
    homes["price_per_sqm"] = homes["Price"] / homes["house_sqm"]
    homes["price_per_bedroom"] = homes["Price"] / homes["bedrooms"].replace(0, np.nan)
    return homes

def make_pipeline():
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", SimpleImputer(strategy="median", add_indicator=True), NUM),
    ])
    est = GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=0.05,
                                    subsample=0.8, random_state=0)
    return TransformedTargetRegressor(regressor=Pipeline([("prep", pre), ("model", est)]),
                                      func=np.log, inverse_func=np.exp)

@st.cache_resource
def train_model(homes):
    m = homes.copy()
    counts = m["Location"].value_counts()
    common = counts[counts >= MIN_LISTINGS].index.tolist()
    m["Location_grp"] = np.where(m["Location"].isin(common), m["Location"], "Other")
    X, y = m[CAT + NUM], m["Price"]
    oof = cross_val_predict(make_pipeline(), X, y, cv=KFold(5, shuffle=True, random_state=0))
    resid = np.log(y.values) - np.log(oof)
    q10, q90 = np.percentile(resid, [10, 90])
    med_err = float(np.median(np.abs(oof - y.values) / y.values) * 100)
    model = make_pipeline().fit(X, y)
    return model, common, q10, q90, med_err

def predict_price(model, common, q10, q90, location, ptype, beds, baths, sqm):
    row = pd.DataFrame([{
        "propertyType": ptype,
        "Location_grp": location if location in common else "Other",
        "bedrooms": beds, "bathrooms": baths,
        "house_sqm": np.nan if not sqm else sqm,
    }])
    p = float(model.predict(row)[0])
    return p, p * np.exp(q10), p * np.exp(q90)

def location_table(homes, w_afford, w_bed, w_depth, min_listings=MIN_LISTINGS, min_sizes=3):
    g = (homes.groupby(["propertyType", "Location"])
         .agg(listings=("Price", "size"),
              median_price=("Price", "median"),
              median_per_sqm=("price_per_sqm", "median"),
              sizes_known=("house_sqm", "count"),
              median_per_bedroom=("price_per_bedroom", "median"))
         .reset_index())
    g = g[(g["listings"] >= min_listings) & (g["sizes_known"] >= min_sizes)].copy()
    if g.empty:
        return g
    grp = g.groupby("propertyType")
    g["afford_rank"] = 1 - grp["median_per_sqm"].rank(pct=True) + 1 / grp["Location"].transform("size")
    g["bedroom_rank"] = 1 - grp["median_per_bedroom"].rank(pct=True) + 1 / grp["Location"].transform("size")
    g["depth_rank"] = grp["listings"].rank(pct=True)
    total = w_afford + w_bed + w_depth
    score = (w_afford * g["afford_rank"] + w_bed * g["bedroom_rank"] + w_depth * g["depth_rank"]) / total
    g["value_score"] = score.clip(upper=1) * 100
    return g.sort_values(["propertyType", "value_score"], ascending=[True, False])

if not DATA_PATH.exists():
    st.error(f"Data file not found: `{DATA_PATH}`. Put the CSV in a `data/` folder next to app.py.")
    st.stop()

homes = load_homes()
model, common_locs, q10, q90, med_err = train_model(homes)

st.title("Nairobi Property Prices")
st.caption(f"{len(homes)} apartment and townhouse listings. Land and commercial listings are excluded.")

tab_explore, tab_estimate, tab_best = st.tabs(["Explore the market", "Price estimator", "Best place to buy"])

with tab_explore:
    ptypes = st.multiselect("Property type", ["Apartment", "Townhouse"], default=["Apartment", "Townhouse"])
    view = homes[homes["propertyType"].isin(ptypes)]
    if view.empty:
        st.info("Pick at least one property type.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Listings", len(view))
        c2.metric("Median price", f"KSh {view['Price'].median() / 1e6:,.1f}M")
        c3.metric("Locations", view["Location"].nunique())

        top_locs = view["Location"].value_counts()
        top_locs = top_locs[top_locs >= MIN_LISTINGS].index.tolist()
        left, right = st.columns(2)
        
        with left:
            st.subheader("Typical price by location")
            med = (view[view["Location"].isin(top_locs)]
                   .groupby(["Location", "propertyType"])["Price"].median().unstack())
            if med.empty:
                st.info("Not enough listings per location to chart.")
            else:
                med = med.loc[med.max(axis=1).sort_values().index]  # priciest on top
                y = np.arange(len(med))
                h = 0.8 / len(med.columns)
                fig, ax = plt.subplots(figsize=(7, 4.5))
                for i, t in enumerate(med.columns):
                    pos = y - 0.4 + h * (i + 0.5)
                    ax.barh(pos, med[t].fillna(0), height=h, color=COLORS[t], label=t)
                    for p, v in zip(pos, med[t]):
                        if pd.notna(v):
                            ax.text(v, p, f" {v / 1e6:,.0f}M", va="center", fontsize=8)
                ax.set_yticks(y)
                ax.set_yticklabels(med.index)
                ax.xaxis.set_major_formatter(mtick.FuncFormatter(millions))
                ax.set_xlabel("Median price (KSh)")
                ax.spines[["top", "right"]].set_visible(False)
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
        with right:
            st.subheader("Price by number of bedrooms")
            beds_df = view.dropna(subset=["bedrooms"]).copy()
            beds_df["bedrooms"] = beds_df["bedrooms"].astype(int)
            g = beds_df.groupby(["bedrooms", "propertyType"])["Price"].agg(["median", "size"]).reset_index()
            g = g[g["size"] >= 3]  # skip groups too small to trust
            med_b = g.pivot(index="bedrooms", columns="propertyType", values="median")
            if med_b.empty:
                st.info("Not enough listings to chart.")
            else:
                x = np.arange(len(med_b))
                w = 0.8 / len(med_b.columns)
                fig, ax = plt.subplots(figsize=(7, 4.5))
                for i, t in enumerate(med_b.columns):
                    pos = x - 0.4 + w * (i + 0.5)
                    ax.bar(pos, med_b[t].fillna(0), width=w, color=COLORS[t], label=t)
                    for p, v in zip(pos, med_b[t]):
                        if pd.notna(v):
                            ax.text(p, v, f"{v / 1e6:,.0f}M", ha="center", va="bottom", fontsize=8)
                ax.set_xticks(x)
                ax.set_xticklabels(med_b.index)
                ax.set_xlabel("Bedrooms")
                ax.set_ylabel("Median price (KSh)")
                ax.yaxis.set_major_formatter(mtick.FuncFormatter(millions))
                ax.spines[["top", "right"]].set_visible(False)
                ax.legend()
                plt.tight_layout()
                st.pyplot(fig)
with tab_estimate:
    st.subheader("Estimate a price")
    c1, c2 = st.columns(2)
    ptype = c1.selectbox("Property type", ["Apartment", "Townhouse"])
    loc = c1.selectbox("Location", sorted(common_locs) + ["Other"])
    beds = c2.number_input("Bedrooms", 1, 10, 3)
    baths = c2.number_input("Bathrooms", 1, 10, int(beds))
    sqm = c2.number_input("House size in m² (0 = unknown)", 0, 2000, 0)
    if st.button("Estimate price", type="primary"):
        est, low, high = predict_price(model, common_locs, q10, q90, loc, ptype, beds, baths, sqm)
        st.metric("Estimated price", f"KSh {est / 1e6:,.1f}M")
        st.write(f"Likely range: **KSh {low / 1e6:,.1f}M to {high / 1e6:,.1f}M**")

with tab_best:
    st.subheader("Where is the best value?")
    with st.expander("Adjust how the value score is weighted"):
        w1 = st.slider("Affordability (lower price per m²)", 0, 100, 40)
        w2 = st.slider("Value per bedroom", 0, 100, 30)
        w3 = st.slider("Market depth (number of listings)", 0, 100, 30)
    if w1 + w2 + w3 == 0:
        st.warning("Set at least one weight above zero.")
        st.stop()
    loc_tbl = location_table(homes, w1, w2, w3)

    c1, c2 = st.columns(2)
    bt = c1.selectbox("Property type ", ["Apartment", "Townhouse"])
    default_budget = 20 if bt == "Apartment" else 100
    budget = c2.number_input("Budget (KSh millions)", 1, 1000, default_budget)

    t = loc_tbl[(loc_tbl["propertyType"] == bt) & (loc_tbl["median_price"] <= budget * 1e6)]
    t = t.sort_values("value_score", ascending=False).head(5)
    if t.empty:
        st.info(f"No {bt.lower()} location with enough data has a median price within KSh {budget}M.")
    else:
        for i, (_, r) in enumerate(t.iterrows(), 1):
            st.markdown(f"**{i}. {r['Location']}**: KSh {r['median_price'] / 1e6:,.1f}M, "
                        f"KSh {r['median_per_sqm']:,.0f} per m², {int(r['listings'])} listings")

    st.subheader(f"Value score by location ({bt}s)")
    st.caption("n = number of listings while the number before explains the value score of the properties.")
    sub = loc_tbl[loc_tbl["propertyType"] == bt].sort_values("value_score")
    if sub.empty:
        st.info("Not enough data for this property type.")
    else:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(sub["Location"], sub["value_score"], color=COLORS[bt])
        for i, (s, n) in enumerate(zip(sub["value_score"], sub["listings"])):
            ax.text(s, i, f"  {s:.0f} (n={n})", va="center", fontsize=9)
        ax.set_xlim(0, 115); ax.set_xlabel("Value score (0 to 100)")
        plt.tight_layout()
        st.pyplot(fig)