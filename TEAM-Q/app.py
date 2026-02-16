import streamlit as st
from model import HybridRecommender

st.set_page_config(page_title="Hybrid Course Recommender", layout="centered")

st.title("🔥 Personalized Course Recommendation System")
st.write("Hybrid Model: Collaborative + Content-Based Filtering")

@st.cache_resource
def load_model():
    return HybridRecommender("course.csv")

model = load_model()

user_list = sorted(model.df['user_id'].unique())

selected_user = st.selectbox("Select User ID", user_list)

alpha = st.slider(
    "Collaborative Weight (Alpha)",
    0.0, 1.0, 0.6, 0.1
)

if st.button("🎯 Get Top 3 Recommendations"):
    recs = model.recommend(selected_user, top_n=3, alpha=alpha)

    if not recs.empty:
        st.success("Top 3 Personalized Recommendations")
        st.dataframe(recs, use_container_width=True)
    else:
        st.warning("No recommendations found.")

st.markdown("---")

if st.button("📊 Evaluate Model"):
    precision, recall = model.evaluate(k=3)

    st.subheader("Model Performance")
    st.write(f"Precision@3: {precision:.4f}")
    st.write(f"Recall@3: {recall:.4f}")
