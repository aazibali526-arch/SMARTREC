import streamlit as st


def render_recommendation_card(item: dict, rank: int):
    with st.container(border=True):
        header_col, badge_col = st.columns([5, 1])
        header_col.markdown(f"**{rank}. {item['name']}**")
        badge_col.markdown(
            f"<span class='smartrec-badge'>{item['similarity_score']:.0%} match</span>",
            unsafe_allow_html=True,
        )

        st.caption(f"{item['main_category']} → {item['sub_category']}")

        col1, col2 = st.columns(2)

        with col1:
            if item.get("rating") is not None:
                st.markdown(f"⭐ {item['rating']} / 5")
            else:
                st.caption("No rating available")

        with col2:
            discount = item.get("discount_price")
            actual = item.get("actual_price")
            if discount is not None:
                price_html = f"<div class='smartrec-price-row'><b>₹{discount}</b>"
                if actual is not None and actual != discount:
                    price_html += f"<span class='smartrec-strike'>₹{actual}</span>"
                price_html += "</div>"
                st.markdown(price_html, unsafe_allow_html=True)
            else:
                st.caption("Price unavailable")


def render_recommendations_grid(recommendations: list[dict]):
    if not recommendations:
        st.info("No recommendations found. Try a different product or disable 'same category only'.")
        return
    for i, item in enumerate(recommendations, start=1):
        render_recommendation_card(item, rank=i)