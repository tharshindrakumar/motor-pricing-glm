"""Small motor quote app on the frequency x severity GLM. Run: streamlit run app/quote_app.py

Needs reports/quote_model.json (written by notebooks/03_next_steps.ipynb). Educational: trained on French
third-party liability data (freMTPL2); amounts are euros per policy-year.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import pricing as P  # noqa: E402

st.set_page_config(page_title="Motor quote (GLM)", page_icon=None)


@st.cache_resource
def model():
    return P.load_model(ROOT / "reports" / "quote_model.json")


m = model()
lv = m["levels"]
st.title("Motor third-party quote")
st.caption("Poisson frequency GLM with GBM-suggested interactions × Gamma severity GLM + large-loss loading. Illustrative only.")

c1, c2 = st.columns(2)
age = c1.slider("Driver age", 18, 90, 40)
vage = c1.slider("Vehicle age (years)", 0, 30, 5)
bm = c1.slider("Bonus-malus", 50, 150, 100, help="50 = maximum no-claims bonus, 100 = starting level, above 100 = malus")
dens = c1.number_input("Population density (per km²)", 1, 30000, 1000)
power = c2.selectbox("Vehicle power", list(range(4, 16)), index=3)
brand = c2.selectbox("Vehicle brand", sorted(lv["VehBrand"]))
gas = c2.selectbox("Fuel", sorted(lv["VehGas"]))
region = c2.selectbox("Region", sorted(lv["Region"]))

row = pd.DataFrame([{"DrivAge": age, "VehAge": vage, "BonusMalus": bm, "Density": dens, "VehPower": power,
                     "VehBrand": brand, "VehGas": gas, "Region": region, "Exposure": 1.0}])
row = P.add_features(row)
q = P.quote(m, row).iloc[0]

# a "typical" policy (reference levels, median-ish inputs) to express the quote as a relativity
ref = P.add_features(pd.DataFrame([{"DrivAge": 40, "VehAge": 3, "BonusMalus": 50, "Density": 1000, "VehPower": 6,
                                    "VehBrand": lv["VehBrand"][0], "VehGas": lv["VehGas"][0], "Region": lv["Region"][0],
                                    "Exposure": 1.0}]))
base = P.quote(m, ref).iloc[0]["pure_premium"]

st.metric("Expected annual cost (pure premium)", f"€{q.pure_premium:,.0f}", f"{q.pure_premium / base - 1:+.0%} vs a 40-year-old, bonus-malus 50 reference driver")
a, b, c = st.columns(3)
a.metric("Claims per year", f"{q.frequency:.3f}")
b.metric("Average claim (capped)", f"€{q.severity_capped:,.0f}")
c.metric("Large-loss load per claim", f"€{q.tail_per_claim:,.0f}")
st.caption(f"Pure premium = frequency × (capped severity + large-loss load). Claims above €{m['meta']['cap_eur']:,.0f} are "
           "priced through the flat per-claim load, whose 95% interval is "
           f"€{m['meta']['excess_ci_95'][0]:,.0f} to €{m['meta']['excess_ci_95'][1]:,.0f}. "
           "No expenses, profit, tax or reinsurance.")
