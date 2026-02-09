import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler

# ---------- FILE PATH SETUP (CLOUD SAFE) ----------
BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "kmeans_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "Mall_Customers.csv")
CLUSTERED_PATH = os.path.join(BASE_DIR, "Clustered_mall_customers.csv")

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Mall Customer Clustering", page_icon="🛍️", layout="wide")

# ---------- LOAD MODEL ----------
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

# ---------- LOAD DATA ----------
@st.cache_data
def load_data():
    if os.path.exists(DATA_PATH):
        return pd.read_csv(DATA_PATH)
    return None

@st.cache_data
def load_clustered_data():
    if os.path.exists(CLUSTERED_PATH):
        return pd.read_csv(CLUSTERED_PATH)
    return None

model = load_model()
df = load_data()
clustered_df = load_clustered_data()

# ---------- HEADER ----------
st.title("🛍️ Mall Customer Clustering Prediction")
st.markdown("Predict customer segments and discover which group your customer belongs to!")

# ---------- ERROR HANDLING ----------
if model is None or df is None or clustered_df is None:
    st.error("Required files are missing. Please check model and CSV files in the repo.")
    st.stop()

# ---------- INPUT + STATS LAYOUT ----------
col1, col2 = st.columns(2)

with col1:
    st.subheader("Customer Inputs")

    age = st.slider("Age", int(df["Age"].min()), int(df["Age"].max()), 30)
    income = st.slider("Annual Income (k$)", int(df["Annual Income (k$)"].min()), int(df["Annual Income (k$)"].max()), 50)
    spending = st.slider("Spending Score", 1, 100, 50)

with col2:
    st.subheader("Dataset Overview")
    st.metric("Total Customers", len(df))
    st.metric("Avg Income", f"${df['Annual Income (k$)'].mean():.1f}k")
    st.metric("Avg Spending", f"{df['Spending Score (1-100)'].mean():.1f}")

# ---------- PREDICTION ----------
if st.button("Predict Cluster 🚀"):
    scaler = StandardScaler()
    scaler.fit(df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']])

    input_scaled = scaler.transform([[age, income, spending]])
    cluster = model.predict(input_scaled)[0]

    st.success(f"Customer belongs to Cluster {cluster}")

    # ---------- 3D CLUSTER PLOT ----------
    fig3d = px.scatter_3d(
        clustered_df,
        x='Age',
        y='Annual Income (k$)',
        z='Spending Score (1-100)',
        color=clustered_df['Cluster'].astype(str),
        title="Customer Segments"
    )

    fig3d.add_scatter3d(
        x=[age], y=[income], z=[spending],
        mode='markers',
        marker=dict(size=10, color='red'),
        name='Your Input'
    )

    st.plotly_chart(fig3d, use_container_width=True)

    # ---------- PIE CHART ----------
    counts = clustered_df['Cluster'].value_counts().sort_index()
    fig_pie = go.Figure(data=[go.Pie(labels=counts.index, values=counts.values)])
    st.plotly_chart(fig_pie, use_container_width=True)

    # ---------- BUSINESS TIP ----------
    tips = {
        0: "Premium customer – focus on loyalty rewards.",
        1: "Growth segment – target with promotions.",
        2: "Budget buyers – discounts work best.",
        3: "Relationship segment – personalized offers.",
        4: "High income low spenders – upsell premium products."
    }

    st.info(tips.get(cluster, "General marketing strategy"))

# ---------- FOOTER ----------
st.markdown("---")
st.caption("Mall Customer Clustering | K-Means Model Deployment")
