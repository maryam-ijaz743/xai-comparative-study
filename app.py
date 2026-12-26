from pathlib import Path
import streamlit as st

st.set_page_config(page_title="XAI Credit Risk Study", layout="wide")
st.title("Explainable AI Comparative Study — Credit Risk")

col1, col2 = st.columns(2)
col1.metric("Random Forest ROC-AUC", "0.9316", "Acc: 0.9332")
col2.metric("XGBoost ROC-AUC", "0.9364", "+0.0048 vs RF")

st.subheader("Global Explanation (SHAP)")
shap_path = Path("results/shap_summary.png")
if shap_path.exists():
    st.image(str(shap_path), use_container_width=True)
else:
    st.info("results/shap_summary.png abhi nahi mili.")

st.subheader("Local Explanation (LIME — Row 0)")
lime_path = Path("results/lime_row0.html")
if lime_path.exists():
    st.components.v1.html(lime_path.read_text(encoding="utf-8"), height=650, scrolling=True)
else:
    st.info("results/lime_row0.html abhi nahi mili.")
