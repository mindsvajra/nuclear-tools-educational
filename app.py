import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

st.set_page_config(page_title="Nuclear Tools (Educational)", layout="wide")
st.title("Advanced Uranium Enrichment & Fuel Cycle Simulator")
st.markdown("**Educational/Theoretical Only** | **Non-Proliferation Warning:** Enrichment modeling is sensitive. HEU (>20%) prohibited.")

NATURAL_U235 = 0.00711

def value_function(x):
    x = np.clip(x, 1e-10, 0.99999999)
    return (2 * x - 1) * np.log(x / (1 - x))

def calculate_swu(product_kg, x_p, x_f=NATURAL_U235, x_t=0.0025):
    feed = product_kg * (x_p - x_t) / (x_f - x_t)
    swu = product_kg * (value_function(x_p) - ((x_p - x_t)/(x_p - x_f)) * value_function(x_t) - ((x_f - x_t)/(x_p - x_f)) * value_function(x_f))
    return feed, swu

def optimize_tails(x_p, product_kg, feed_price=150, swu_price=100):
    def cost(x_t):
        if x_t >= x_p or x_t > NATURAL_U235: return np.inf
        feed, swu = calculate_swu(product_kg, x_p, NATURAL_U235, x_t)[0], calculate_swu(product_kg, x_p, NATURAL_U235, x_t)[1]
        return feed * feed_price + swu * swu_price
    res = minimize_scalar(cost, bounds=(0.001, 0.004), method='bounded')
    return res.x

def squared_off_cascade(x_p, x_f=NATURAL_U235, x_t=0.0025, alpha=1.4, num_sections=3, variable_alpha=False):
    if x_p > 0.20:
        st.error("Enrichment >20% prohibited for non-proliferation reasons.")
        return None
    
    # Simple squared-off: divide into num_sections with approximate constant flow per section
    # Approximate stage assays logarithmically
    assays = np.logspace(np.log10(x_t + 1e-6), np.log10(x_p), 100)
    stages = np.arange(1, len(assays) + 1)
    
    # Simulate variable alpha (higher in low-assay sections)
    if variable_alpha:
        alphas = alpha + 0.2 * (1 - assays / x_p)
    else:
        alphas = np.full_like(assays, alpha)
    
    # Rough SWU estimate
    _, total_swu_rel = calculate_swu(1.0, x_p, x_f, x_t)
    
    return {
        'stages': stages,
        'assays': assays,
        'num_stages_approx': len(stages) // num_sections * num_sections,
        'total_swu_rel': total_swu_rel,
        'alpha_mean': np.mean(alphas)
    }

# Tabs
tab1, tab2 = st.tabs(["Enrichment Cascade Simulator", "Fuel Cycle Optimizer"])

with tab1:
    st.header("Enrichment Cascade Simulator")
    col1, col2 = st.columns(2)
    with col1:
        product_kg = st.number_input("Annual Product (kg enriched U)", 1000, 1000000, 10000)
        x_p = st.slider("Target Enrichment (%)", 1.0, 20.0, 4.5) / 100
        x_t = st.slider("Tails Assay (%)", 0.1, 0.4, 0.25) / 100
        alpha = st.slider("Average Separation Factor (α)", 1.1, 1.8, 1.4, 0.05)
    with col2:
        cascade_type = st.selectbox("Cascade Model", ["Ideal", "Squared-Off"])
        num_sections = st.slider("Squared-Off Sections", 1, 5, 3) if cascade_type == "Squared-Off" else 1
        variable_alpha = st.checkbox("Variable α (higher in stripping)")

    if st.button("Calculate Enrichment"):
        if cascade_type == "Ideal":
            cascade = squared_off_cascade(x_p, alpha=alpha)  # Reuse for ideal approx
        else:
            cascade = squared_off_cascade(x_p, alpha=alpha, num_sections=num_sections, variable_alpha=variable_alpha)
        
        if cascade:
            feed, swu = calculate_swu(product_kg, x_p, x_t=x_t)
            opt_tails = optimize_tails(x_p, product_kg)
            
            st.write(f"**Results for {x_p*100:.1f}% LEU:**")
            st.write(f"Natural U Feed: {feed:.0f} kg")
            st.write(f"Total SWU: {swu:.0f}")
            st.write(f"Optimal Tails: {opt_tails*100:.2f}%")
            st.write(f"Approx. Stages (Squared-Off): {cascade['num_stages_approx']}")
            
            fig, ax = plt.subplots()
            ax.plot(cascade['stages'], cascade['assays'] * 100)
            ax.set_xlabel("Stage")
            ax.set_ylabel("U-235 Assay (%)")
            ax.set_title("Cascade Enrichment Profile")
            st.pyplot(fig)

with tab2:
    st.header("Nuclear Fuel Cycle Optimizer")
    col1, col2 = st.columns(2)
    with col1:
        reactor_type = st.selectbox("Reactor Type", ["PWR (typical)", "BWR"])
        capacity_gwe = st.number_input("Fleet Capacity (GWe)", 1, 1000, 100)
        enrichment = st.slider("Fuel Enrichment (%)", 3.0, 6.0, 4.5)
        burnup = st.slider("Burnup (GWd/t)", 40, 70, 55)
    with col2:
        tails = st.slider("Enrichment Tails (%)", 0.20, 0.30, 0.25) / 100
        scenario = st.selectbox("Scenario", ["Once-Through", "Simple Reprocessing (25% recycle factor)"])

    if st.button("Calculate Fuel Cycle"):
        nat_u_per_gwe_year = 170  # t natural U / GWe-year (mid-range 160-180)
        spent_fuel_per_gwe_year = 27  # t / GWe-year
        swu_per_kg_leu = 7.5 if enrichment == 4.5 else 8.5  # Approx
        
        annual_nat_u = nat_u_per_gwe_year * capacity_gwe
        annual_spent = spent_fuel_per_gwe_year * capacity_gwe
        annual_leu = annual_nat_u / (nat_u_per_gwe_year / (nat_u_per_gwe_year * 0.045)) * (enrichment / 100)  # Rough
        annual_swu = annual_leu * swu_per_kg_leu * 1000
        
        if scenario == "Simple Reprocessing (25% recycle factor)":
            annual_nat_u *= 0.75  # Rough reduction
        
        st.write(f"**Annual Requirements for {capacity_gwe} GWe Fleet:**")
        st.write(f"Natural Uranium Mining: {annual_nat_u:.0f} tonnes")
        st.write(f"Enrichment SWU: {annual_swu:.0f}")
        st.write(f"Spent Fuel Volume: {annual_spent:.0f} tonnes")
        st.write(f"Scenario Adjustment: {scenario}")

st.markdown("Run locally: `pip install streamlit numpy matplotlib scipy` then `streamlit run nuclear_tools_app.py`")