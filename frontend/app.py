import streamlit as st
from pathlib import Path
from api_client import search_products, get_recommendations
from components import render_recommendations_grid

st.set_page_config(page_title="SmartRec", page_icon="🛒", layout="centered")

css_path = Path(__file__).parent / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

st.title("🛒 SmartRec")
st.caption("Content-based product recommendations powered by TF-IDF + cosine similarity")

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None
    st.session_state.selected_product = None

query = st.text_input("Search for a product", placeholder="e.g. samsung washing machine")

selected_product = None
if query and len(query.strip()) >= 2:
    with st.spinner("Searching..."):
        results = search_products(query, limit=10)
    if results:
        selected_product = st.selectbox("Select a product", results)
    else:
        st.info("No matching products found. Try a different keyword.")

col1, col2 = st.columns([3, 2])
top_n = col1.slider("Number of recommendations", min_value=1, max_value=20, value=5)
same_category_only = col2.checkbox("Same category only", value=False)

if st.button("Get Recommendations", type="primary", disabled=not selected_product, use_container_width=True):
    with st.spinner("Finding similar products..."):
        st.session_state.recommendations = get_recommendations(
            selected_product, top_n=top_n, same_category_only=same_category_only
        )
        st.session_state.selected_product = selected_product

if st.session_state.recommendations is not None:
    st.divider()
    st.subheader(f"Recommendations for: {st.session_state.selected_product}")
    render_recommendations_grid(st.session_state.recommendations)