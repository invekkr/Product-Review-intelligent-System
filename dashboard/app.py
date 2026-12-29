"""Streamlit analytics dashboard for the Product Review Intelligent System.

Connects to the FastAPI backend so all charts and KPIs reflect live PostgreSQL
records across all six Amazon Reviews 2023 categories.
"""

import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Product Review Intelligent System",
    page_icon="📊",
    layout="wide",
)


def api_get(path: str, params: dict | None = None, timeout: int = 20):
    try:
        resp = requests.get(f"{API_BASE_URL}{path}", params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except Exception as exc:
        return None, str(exc)


def api_post(path: str, payload: dict, timeout: int = 20):
    try:
        resp = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
        resp.raise_for_status()
        return resp.json(), None
    except Exception as exc:
        return None, str(exc)


st.title("Product Review Intelligent System")
st.caption(
    "Multi-category review analytics powered by Amazon Reviews 2023 (McAuley Lab), "
    "PostgreSQL, NLTK VADER, category-aware NLP, FastAPI, and Google Gemini."
)

# Check API connectivity
health, health_err = api_get("/health")
if health_err:
    st.error(
        f"Cannot reach FastAPI backend at `{API_BASE_URL}`. "
        f"Start the API first (`uvicorn main:app --reload`). Details: {health_err}"
    )
    st.stop()

# Sidebar navigation & category filter
categories_data, _ = api_get("/categories")
category_names = ["All"] + [c["category"] for c in (categories_data or [])]

st.sidebar.header("Filters & Navigation")
selected_category = st.sidebar.selectbox("Product Category", category_names, index=0)
page = st.sidebar.radio(
    "Section",
    [
        "Overview",
        "Product Deep Dive",
        "Product Comparison",
        "Review Explorer",
        "Analyze New Review",
    ],
)

st.sidebar.divider()
st.sidebar.metric("Total Products", f"{health['total_products']:,}")
st.sidebar.metric("Total Reviews", f"{health['total_reviews']:,}")
gemini_badge = "Configured" if health.get("gemini_configured") else "Not configured"
st.sidebar.caption(f"Gemini API: **{gemini_badge}**")


# ---------------------------------------------------------------------------
# 1. OVERVIEW
# ---------------------------------------------------------------------------
if page == "Overview":
    data, err = api_get("/overview", params={"category": selected_category})
    if err or not data:
        st.error(f"Failed to load overview analytics: {err}")
        st.stop()

    st.subheader(f"Overview — {selected_category}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Products", f"{data['total_products']:,}")
    c2.metric("Reviews", f"{data['total_reviews']:,}")
    c3.metric("Avg Rating", f"{data['average_rating']:.2f} / 5")
    c4.metric("Positive Sentiment", f"{data['positive_pct']:.1f}%")
    c5.metric("Complaints", f"{data['complaint_count']:,}", f"{data['complaint_pct']:.1f}% of total", delta_color="off")

    col_left, col_right = st.columns(2)

    with col_left:
        sent_df = pd.DataFrame(
            {
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Count": [data["positive_count"], data["neutral_count"], data["negative_count"]],
            }
        )
        fig_sent = px.pie(
            sent_df,
            names="Sentiment",
            values="Count",
            hole=0.45,
            title="Sentiment Distribution (VADER on Review Text)",
            color="Sentiment",
            color_discrete_map={"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"},
        )
        st.plotly_chart(fig_sent, use_container_width=True)

    with col_right:
        cat_df = pd.DataFrame(data.get("categories", []))
        if not cat_df.empty:
            fig_cat = px.bar(
                cat_df,
                x="review_count",
                y="category",
                orientation="h",
                color="avg_rating",
                color_continuous_scale="Tealgrn",
                title="Reviews & Avg Rating Across All 6 Categories",
                labels={"review_count": "Reviews", "category": "Category", "avg_rating": "Avg Rating"},
            )
            fig_cat.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig_cat, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        aspects_df = pd.DataFrame(data.get("aspects", [])[:10])
        if not aspects_df.empty:
            fig_asp = go.Figure()
            fig_asp.add_bar(name="Positive", x=aspects_df["aspect"], y=aspects_df["positive"], marker_color="#2ecc71")
            fig_asp.add_bar(name="Neutral", x=aspects_df["aspect"], y=aspects_df["neutral"], marker_color="#f1c40f")
            fig_asp.add_bar(name="Negative", x=aspects_df["aspect"], y=aspects_df["negative"], marker_color="#e74c3c")
            fig_asp.update_layout(
                barmode="stack",
                title="Aspect-Based Sentiment Breakdown",
                xaxis_title="Aspect",
                yaxis_title="Mentions",
            )
            st.plotly_chart(fig_asp, use_container_width=True)
        else:
            st.info("No aspects detected for this filter yet.")

    with col_b:
        comp_df = pd.DataFrame(data.get("complaint_categories", [])[:10])
        if not comp_df.empty:
            fig_comp = px.bar(
                comp_df.sort_values("count"),
                x="count",
                y="category",
                orientation="h",
                title="Top Complaint Categories",
                color_discrete_sequence=["#e74c3c"],
                labels={"count": "Complaints", "category": "Category"},
            )
            st.plotly_chart(fig_comp, use_container_width=True)
        else:
            st.info("No complaints detected for this filter.")

    topics_df = pd.DataFrame(data.get("topics", [])[:12])
    if not topics_df.empty:
        fig_topics = px.bar(
            topics_df,
            x="topic",
            y="count",
            title="Recurring Discussion Topics",
            color="count",
            color_continuous_scale="Blues",
            labels={"topic": "Topic", "count": "Review Mentions"},
        )
        st.plotly_chart(fig_topics, use_container_width=True)


# ---------------------------------------------------------------------------
# 2. PRODUCT DEEP DIVE
# ---------------------------------------------------------------------------
elif page == "Product Deep Dive":
    products, err = api_get("/products", params={"category": selected_category, "min_reviews": 1, "limit": 200})
    if err or not products:
        st.warning("No products found for this category.")
        st.stop()

    product_labels = {
        f"[{p['product_category']}] {p['product_name'][:75]} ({p['review_count']} reviews)": p["id"]
        for p in products
    }
    choice = st.selectbox("Select a Product", list(product_labels.keys()))
    product_id = product_labels[choice]

    analytics, err = api_get(f"/products/{product_id}/analytics")
    if err or not analytics:
        st.error(f"Could not load product analytics: {err}")
        st.stop()

    st.subheader(analytics["product_name"])
    meta_line = f"Category: **{analytics['product_category']}** | Brand: **{analytics['brand']}**"
    if analytics.get("price") is not None:
        meta_line += f" | Price: **${analytics['price']:.2f}**"
    st.markdown(meta_line)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Reviews", analytics["total_reviews"])
    m2.metric("Avg Rating", f"{analytics['average_rating']:.2f} / 5")
    m3.metric("Positive", f"{analytics['positive_pct']:.1f}%")
    m4.metric("Negative", f"{analytics['negative_pct']:.1f}%")
    m5.metric("Complaints", f"{analytics['complaint_count']}")

    c1, c2 = st.columns(2)
    with c1:
        rdist = pd.DataFrame(
            [{"Rating": f"{k} Star", "Count": v} for k, v in analytics["rating_distribution"].items()]
        )
        st.plotly_chart(
            px.bar(rdist, x="Rating", y="Count", title="Star Rating Distribution", color_discrete_sequence=["#3498db"]),
            use_container_width=True,
        )
    with c2:
        sdf = pd.DataFrame(
            {
                "Sentiment": ["Positive", "Neutral", "Negative"],
                "Count": [analytics["positive_count"], analytics["neutral_count"], analytics["negative_count"]],
            }
        )
        st.plotly_chart(
            px.pie(
                sdf,
                names="Sentiment",
                values="Count",
                hole=0.4,
                title="Sentiment Split",
                color="Sentiment",
                color_discrete_map={"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"},
            ),
            use_container_width=True,
        )

    c3, c4 = st.columns(2)
    with c3:
        adf = pd.DataFrame(analytics.get("aspects", []))
        if not adf.empty:
            fig_a = go.Figure()
            fig_a.add_bar(name="Positive", x=adf["aspect"], y=adf["positive"], marker_color="#2ecc71")
            fig_a.add_bar(name="Neutral", x=adf["aspect"], y=adf["neutral"], marker_color="#f1c40f")
            fig_a.add_bar(name="Negative", x=adf["aspect"], y=adf["negative"], marker_color="#e74c3c")
            fig_a.update_layout(barmode="stack", title=f"Aspect Sentiment ({analytics['product_category']})")
            st.plotly_chart(fig_a, use_container_width=True)
        else:
            st.info("No category aspects detected in this product's reviews.")
    with c4:
        cdf = pd.DataFrame(analytics.get("complaint_categories", []))
        if not cdf.empty:
            st.plotly_chart(
                px.bar(cdf, x="count", y="category", orientation="h", title="Complaint Breakdown", color_discrete_sequence=["#e74c3c"]),
                use_container_width=True,
            )
        else:
            st.success("No recurring complaints detected for this product.")

    # Recurring topics
    tdf = pd.DataFrame(analytics.get("topics", []))
    if not tdf.empty:
        st.plotly_chart(
            px.bar(tdf, x="topic", y="count", title="Recurring Topics", color_discrete_sequence=["#2980b9"]),
            use_container_width=True,
        )

    # Gemini AI Summary & Recommendations
    st.divider()
    st.subheader("Gemini AI Summary & Improvement Recommendations")
    col_btn1, col_btn2 = st.columns(2)
    with col_btn1:
        refresh_sum = st.button("Generate / Refresh AI Summary", key=f"sum_{product_id}")
    with col_btn2:
        refresh_rec = st.button("Generate / Refresh Recommendations", key=f"rec_{product_id}")

    sum_resp, _ = api_get(f"/products/{product_id}/summary", params={"refresh": refresh_sum})
    if sum_resp and sum_resp.get("available"):
        st.caption(f"Model: `{sum_resp['model']}` | Cached: `{sum_resp['cached']}`")
        st.json(sum_resp["data"])
    elif sum_resp and sum_resp.get("error"):
        st.warning(sum_resp["error"])

    if refresh_rec:
        rec_resp, _ = api_get(f"/products/{product_id}/recommendations", params={"refresh": True})
        if rec_resp and rec_resp.get("available"):
            st.caption(f"Recommendations Model: `{rec_resp['model']}`")
            st.json(rec_resp["data"])
        elif rec_resp and rec_resp.get("error"):
            st.warning(rec_resp["error"])


# ---------------------------------------------------------------------------
# 3. PRODUCT COMPARISON
# ---------------------------------------------------------------------------
elif page == "Product Comparison":
    st.subheader("Compare Multiple Products")
    products, err = api_get("/products", params={"category": selected_category, "min_reviews": 5, "limit": 200})
    if err or not products or len(products) < 2:
        st.info("Need at least two products with 5+ reviews to compare.")
        st.stop()

    options = {
        f"[{p['product_category']}] {p['product_name'][:65]} ({p['review_count']} rev, {p['avg_rating']}★)": p["id"]
        for p in products
    }
    labels = list(options.keys())
    selected_labels = st.multiselect("Select 2 to 4 products to compare", labels, default=labels[:2], max_selections=4)

    if len(selected_labels) < 2:
        st.warning("Select at least 2 products.")
        st.stop()

    ids_param = ",".join(str(options[lbl]) for lbl in selected_labels)
    include_ai = st.checkbox("Include Gemini AI comparison (uses API quota if configured)", value=False)
    comp_data, err = api_get("/compare", params={"product_ids": ids_param, "include_ai": include_ai})
    if err or not comp_data:
        st.error(f"Comparison failed: {err}")
        st.stop()

    comp_rows = []
    for p in comp_data["products"]:
        short_name = p["product_name"][:40] + ("..." if len(p["product_name"]) > 40 else "")
        comp_rows.append(
            {
                "Product": short_name,
                "Category": p["product_category"],
                "Reviews": p["total_reviews"],
                "Avg Rating": p["average_rating"],
                "Positive %": p["positive_pct"],
                "Negative %": p["negative_pct"],
                "Complaint %": p["complaint_pct"],
                "Complaints": p["complaint_count"],
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            px.bar(comp_df, x="Product", y=["Positive %", "Negative %", "Complaint %"], barmode="group", title="Sentiment & Complaint Comparison"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            px.bar(comp_df, x="Product", y="Avg Rating", color="Category", title="Average Star Rating Comparison", range_y=[0, 5]),
            use_container_width=True,
        )

    if include_ai and comp_data.get("ai_comparison"):
        ai = comp_data["ai_comparison"]
        if ai.get("available"):
            st.json(ai["data"])
        else:
            st.warning(ai.get("error", "Gemini comparison unavailable."))


# ---------------------------------------------------------------------------
# 4. REVIEW EXPLORER
# ---------------------------------------------------------------------------
elif page == "Review Explorer":
    st.subheader("Search & Filter Customer Reviews")
    fc1, fc2, fc3 = st.columns([2, 1, 1])
    search_text = fc1.text_input("Keyword search")
    sentiment_filter = fc2.selectbox("Sentiment", ["All", "Positive", "Neutral", "Negative"])
    complaint_only = fc3.checkbox("Complaints only")

    res, err = api_get(
        "/reviews",
        params={
            "category": selected_category,
            "sentiment": sentiment_filter,
            "complaint_only": complaint_only,
            "search": search_text or None,
            "page": 1,
            "page_size": 30,
        },
    )
    if err or not res:
        st.error(f"Could not fetch reviews: {err}")
        st.stop()

    st.caption(f"Showing {len(res['items'])} of **{res['total']:,}** matching reviews.")
    for item in res["items"]:
        badge = "🔴 Complaint" if item["complaint_flag"] else "🟢 No complaint"
        header = f"{item['rating']}★ | {item['sentiment']} ({item['sentiment_score']}) | {badge} | [{item['product_category']}] {item['review_title'] or '(No title)'}"
        with st.expander(header):
            st.markdown(f"**Product:** {item['product_name']}")
            st.write(item["review_text"])
            if item.get("complaint_category"):
                st.warning(f"Complaint Category: **{item['complaint_category']}**")
            if item.get("extracted_aspects"):
                st.write("Aspects:", ", ".join(f"{a['aspect']} ({a['sentiment']})" for a in item["extracted_aspects"]))
            if item.get("extracted_topics"):
                st.write("Topics:", ", ".join(item["extracted_topics"]))


# ---------------------------------------------------------------------------
# 5. ANALYZE NEW REVIEW
# ---------------------------------------------------------------------------
elif page == "Analyze New Review":
    st.subheader("Submit & Analyze a New Customer Review")
    st.write("Reviews submitted here are validated by FastAPI, stored in PostgreSQL, and analyzed immediately.")

    with st.form("new_review_form"):
        new_cat = st.selectbox(
            "Product Category",
            [
                "Electronics",
                "Clothing, Shoes and Jewelry",
                "Home and Kitchen",
                "Beauty and Personal Care",
                "Books",
                "Sports and Outdoors",
            ],
        )
        new_product_name = st.text_input("Product Name", value="Sample Wireless Headphones")
        new_brand = st.text_input("Brand", value="DemoBrand")
        new_title = st.text_input("Review Title", value="Great camera, weak battery")
        new_text = st.text_area(
            "Review Text",
            value="The camera quality is excellent, but the battery drains very quickly.",
            height=120,
        )
        new_rating = st.slider("Star Rating", min_value=1, max_value=5, value=3)
        submitted = st.form_submit_button("Submit & Analyze")

    if submitted:
        payload = {
            "product_name": new_product_name,
            "product_category": new_cat,
            "brand": new_brand,
            "review_title": new_title,
            "review_text": new_text,
            "rating": new_rating,
        }
        result, err = api_post("/reviews", payload)
        if err:
            st.error(f"Submission failed: {err}")
        else:
            st.success(f"Stored review #{result['review_id']} (created={result['created']})")
            st.json(result)
