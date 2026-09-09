import requests
import streamlit as st

BASE_URL = "http://localhost:8000"


def search_products(query: str, limit: int = 10) -> list[str]:
    if not query or len(query.strip()) < 2:
        return []
    try:
        resp = requests.get(f"{BASE_URL}/search", params={"q": query, "limit": limit}, timeout=5)
        resp.raise_for_status()
        return resp.json().get("results", [])
    except requests.RequestException as e:
        st.error(f"Search failed: {e}")
        return []


def get_recommendations(product_name: str, top_n: int = 5, same_category_only: bool = False) -> list[dict]:
    payload = {
        "product_name": product_name,
        "top_n": top_n,
        "same_category_only": same_category_only,
    }
    try:
        resp = requests.post(f"{BASE_URL}/recommend", json=payload, timeout=10)
        if resp.status_code == 404:
            st.warning(resp.json().get("detail", "Product not found."))
            return []
        resp.raise_for_status()
        return resp.json().get("recommendations", [])
    except requests.RequestException as e:
        st.error(f"Recommendation request failed: {e}")
        return []