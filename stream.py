# =====================================================
# IMPORTS
# =====================================================
import plotly.express as px
import streamlit as st
import pandas as pd
import pickle
import re
from rapidfuzz import process
import plotly.express as px
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="KK Apps",
    page_icon="🛍️",
    layout="wide"
)

# =====================================================
# LOAD FILES
# =====================================================

@st.cache_resource
def load_files():

    phone_df = pickle.load(
        open("phone_df.pkl", "rb")
    )

    recommender = pickle.load(
        open("knn.pkl", "rb")
    )

    tfidf_matrix = pickle.load(
        open("tfidf_matrix.pkl", "rb")
    )

    phone_df = phone_df.reset_index(drop=True)

    return phone_df, recommender, tfidf_matrix


phone_df, recommender, tfidf_matrix = load_files()

# =====================================================
# SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

if "search_results" not in st.session_state:
    st.session_state.search_results = None

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

if "recommendations" not in st.session_state:
    st.session_state.recommendations = None

# =====================================================
# GLOBAL HOME BUTTON
# =====================================================

def go_home():

    st.session_state.page = "home"
    st.session_state.search_results = None
    st.session_state.recommendations = None
    st.rerun()


if st.session_state.page != "home":

    col1, col2 = st.columns([1, 6])

    with col1:

        if st.button(
            "🏠 Home",
            key="global_home_btn",
            use_container_width=True
        ):
            go_home()


# =====================================================
# SEARCH FUNCTION
# =====================================================

def search_phones(query):

    query = query.lower().strip()

    results = phone_df.copy()

    # price filter
    price_match = re.search(
        r"under\s*(\d+)",
        query
    )

    if price_match:

        max_price = int(
            price_match.group(1)
        )

        results = results[
            results["indian_price"]
            <= max_price
        ]

    # rating filter
    rating_match = re.search(
        r"rating\s*(above)?\s*(\d+\.?\d*)",
        query
    )

    if rating_match:

        min_rating = float(
            rating_match.group(2)
        )

        results = results[
            results["rating"]
            >= min_rating
        ]

    # brand filter
    brands = (
        phone_df["brand"]
        .dropna()
        .unique()
    )

    brand_found = False

    for brand in brands:

        if str(brand).lower() in query:

            results = results[
                results["brand"]
                .str.lower()
                .str.contains(
                    str(brand).lower(),
                    na=False
                )
            ]

            brand_found = True
            break

    # fuzzy model search
    if not brand_found and query:

        model_choices = (
            phone_df["model"]
            .astype(str)
            .tolist()
        )

        match = process.extractOne(
            query,
            model_choices
        )

        if match and match[1] > 60:

            results = phone_df[
                phone_df["model"]
                == match[0]
            ]

    return results

# =====================================================
# RECOMMENDATION FUNCTION
# =====================================================

def recommend_phone(phone_name):

    try:

        matches = phone_df[
            phone_df["model"]
            .astype(str)
            .str.lower()
            == str(phone_name).lower()
        ]

        if matches.empty:
            return pd.DataFrame()

        idx = matches.index[0]

        distances, indices = (
            recommender.kneighbors(
                tfidf_matrix[idx:idx+1],
                n_neighbors=min(
                    10,
                    len(phone_df)
                )
            )
        )

        return phone_df.iloc[
            indices[0][1:]
        ]

    except Exception as e:

        st.error(
            f"Recommendation Error: {e}"
        )

        return pd.DataFrame()

# =====================================================
# HOME PAGE
# =====================================================
if st.session_state.page == "home":

    st.title("🛍️ KK Apps")
    st.caption("AI Powered Recommendation Platform")

    st.markdown("## Explore Categories")

    col1, col2 = st.columns(2)

    with col1:
        if st.button("📱 Mobiles", use_container_width=True):
            st.session_state.page = "mobile"
            st.rerun()

    with col2:
        if st.button("💻 Electronics", use_container_width=True):
            st.session_state.category = "Electronics"
            st.session_state.page = "coming_soon"
            st.rerun()

    col3, col4 = st.columns(2)

    with col3:
        if st.button("👕 Fashion", use_container_width=True):
            st.session_state.category = "Fashion"
            st.session_state.page = "coming_soon"
            st.rerun()

    with col4:
        if st.button("🛋️ Furniture", use_container_width=True):
            st.session_state.category = "Furniture"
            st.session_state.page = "coming_soon"
            st.rerun()

# =====================================================
# COMING SOON PAGE
# =====================================================
elif st.session_state.page == "coming_soon":

    category = st.session_state.get("category", "Category")

    st.title(f"🚀 Welcome to {category}")

    st.markdown("---")

    st.markdown(
        f"""
        ## 🔨 {category} Recommendations

        This module is currently under development.

        ✅ AI Recommendation Engine Planned  
        ✅ Smart Filtering Planned  
        ✅ Personalized Suggestions Planned  
        ✅ Advanced Visualizations Planned  

        ### 🚧 Coming Soon...
        """
    )

    st.info("Our team is working hard to bring this feature to you.")

    if st.button("🏠 Back to Home"):
        st.session_state.page = "home"
        st.rerun()

# =====================================================
# MOBILE PAGE
# =====================================================

elif st.session_state.page == "mobile":

    st.title(
        "📱 Mobile Recommendation System"
    )

   

    tab1, tab2 = st.tabs(
        [
            "📱 Recommendation System",
            "📊 Visualization"
        ]
    )

    with tab1:

        search_query = st.text_input(
            "Search by Brand, Model, Price or Rating",
            placeholder="Samsung under 30000"
        )

        if st.button(
            "🔍 Search",
            key="search_btn"
        ):

            if search_query.strip():

                st.session_state.search_results = (
                    search_phones(
                        search_query
                    )
                )

                st.session_state.recommendations = None

            else:

                st.warning(
                    "Please enter a search query."
                )

        if (
            st.session_state.search_results
            is not None
        ):

            results = (
                st.session_state.search_results
            )

            if results.empty:

                st.error(
                    "No mobiles found."
                )

            else:

                st.dataframe(
                    results[
                        [
                            "brand",
                            "model",
                            "indian_price",
                            "rating"
                        ]
                    ],
                    use_container_width=True
                )

                selected_phone = (
                    st.selectbox(
                        "Select a Mobile",
                        results["model"]
                        .astype(str)
                        .unique(),
                        key="mobile_select"
                    )
                )

                if st.button(
                    "✨ Get Recommendations",
                    key="recommend_btn"
                ):

                    st.session_state.recommendations = (
                        recommend_phone(
                            selected_phone
                        )
                    )

        if (
            st.session_state.recommendations
            is not None
            and not st.session_state.recommendations.empty
        ):

            st.subheader(
                "You Might Also Like"
            )

            cards = (
                st.session_state.recommendations
                .head(9)
                .reset_index(drop=True)
            )

            for i in range(
                0,
                len(cards),
                3
            ):

                cols = st.columns(3)

                for j in range(3):

                    if i + j < len(cards):

                        row = cards.iloc[
                            i + j
                        ]

                        with cols[j]:

                            with st.container(
                                border=True
                            ):

                                st.markdown(
                                    f"""
### 📱 {row['brand']}

**Model:** {row['model']}

**Price:** ₹{row['indian_price']:,.0f}

**Rating:** ⭐ {row['rating']:.1f}
""")
                                
    with tab2:



        st.header("📊 Mobile Market Analytics Dashboard")

        df = pd.read_csv(
            "D:/recommendation_system/indian_market_Cleaned.csv"
        )

        # ===============================
        # KPI CARDS
        # ===============================

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Mobiles",
            len(df)
        )

        col2.metric(
            "Brands",
            df["brand"].nunique()
        )

        col3.metric(
            "Average Rating",
            round(df["rating"].mean(), 2)
        )

        col4.metric(
            "Average Price",
            f"₹{int(df['indian_price'].mean())}"
        )

        st.divider()

        visual_option = st.selectbox(
            "Choose Visualization",
            [
                "Top 10 Brands",
                "Sentiment Distribution",
                "Price Distribution",
                "Average Rating by Brand",
                "Battery Rating Analysis",
                "Camera Rating Analysis",
                "Performance Rating Analysis",
                "Display Rating Analysis",
                "Design Rating Analysis",
                "Verified Purchase",
                "Price vs Rating",
                "Top Rated Models"
            ]
        )

        if st.button(
            "🚀 LET'S VISUALIZE",
            key="visual_btn"
        ):

            # =======================================
            # TOP BRANDS
            # =======================================

            if visual_option == "Top 10 Brands":

                brand_df = (
                    df["brand"]
                    .value_counts()
                    .head(10)
                    .reset_index()
                )

                brand_df.columns = [
                    "Brand",
                    "Count"
                ]

                fig = px.bar(
                    brand_df,
                    x="Brand",
                    y="Count",
                    color="Brand",
                    text_auto=True,
                    title="Top 10 Mobile Brands"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Sentiment Distribution":

                fig = px.pie(
                    df,
                    names="sentiment",
                    hole=0.5,
                    title="Customer Sentiment Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Price Distribution":

                fig = px.histogram(
                    df,
                    x="indian_price",
                    nbins=30,
                    color_discrete_sequence=["orange"],
                    title="Mobile Price Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Average Rating by Brand":

                temp = (
                    df.groupby("brand")["rating"]
                    .mean()
                    .sort_values(ascending=False)
                    .head(10)
                    .reset_index()
                )

                fig = px.bar(
                    temp,
                    x="brand",
                    y="rating",
                    color="rating",
                    text_auto=True,
                    title="Average Rating by Brand"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Battery Rating Analysis":

                fig = px.box(
                    df,
                    y="battery_life_rating",
                    title="Battery Rating Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Camera Rating Analysis":

                fig = px.box(
                    df,
                    y="camera_rating",
                    title="Camera Rating Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Performance Rating Analysis":

                fig = px.box(
                    df,
                    y="performance_rating",
                    title="Performance Rating Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Display Rating Analysis":

                fig = px.box(
                    df,
                    y="display_rating",
                    title="Display Rating Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Design Rating Analysis":

                fig = px.box(
                    df,
                    y="design_rating",
                    title="Design Rating Distribution"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Verified Purchase":

                fig = px.pie(
                    df,
                    names="verified_purchase",
                    hole=0.5,
                    title="Verified Purchase Analysis"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Price vs Rating":

                fig = px.scatter(
                    df,
                    x="indian_price",
                    y="rating",
                    color="brand",
                    hover_data=["model"],
                    title="Price vs Rating"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # =======================================

            elif visual_option == "Top Rated Models":

                temp = (
                    df.sort_values(
                        "rating",
                        ascending=False
                    )
                    [["brand","model","rating"]]
                    .head(15)
                )

                st.dataframe(
                    temp,
                    use_container_width=True
                )