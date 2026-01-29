import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from datetime import datetime
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from sklearn.svm import SVC, SVR
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor

from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    mean_squared_error, mean_absolute_error, r2_score
)

# ---------------- CSS ----------------
st.set_page_config("Universal ML Platform", layout="wide")

def load_css(file_name):
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

# ---------------- LOGGER ----------------
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

# ---------------- SESSION ----------------
if "df_clean" not in st.session_state:
    st.session_state.df_clean = None

# ---------------- FOLDERS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)

st.title("Universal Supervised ML Platform")

# ---------------- STEP 1 ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.header("Step 1 : Data Ingestion")
option = st.radio("Choose Data Source", ["Built-in Dataset", "Upload CSV"])

df = None
raw_path = None

if option == "Built-in Dataset":
    dataset = st.selectbox("Select Dataset", ["iris", "titanic", "diamonds"])
    if st.button("Load Dataset"):
        df = sns.load_dataset(dataset)
        raw_path = os.path.join(RAW_DIR, f"{dataset}.csv")
        df.to_csv(raw_path, index=False)
        st.success(f"{dataset} loaded and saved")

if option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        with open(raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        df = pd.read_csv(raw_path)
        st.success("File uploaded")
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- STEP 2 ----------------
if df is not None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Step 2 : EDA")
    st.dataframe(df.head())
    st.write("Shape:", df.shape)
    st.write("Missing Values:", df.isnull().sum())

    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- STEP 3 ----------------
if df is not None:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Step 3 : Data Cleaning")
    strategy = st.selectbox("Missing Value Strategy", ["Mean", "Median", "Drop Rows"])

    df_clean = df.copy()
    if strategy == "Drop Rows":
        df_clean = df_clean.dropna()
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "Mean":
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())

    st.session_state.df_clean = df_clean
    st.success("Cleaning completed")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- STEP 4 ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
if st.button("Save Cleaned Dataset"):
    if st.session_state.df_clean is not None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(CLEAN_DIR, f"cleaned_{timestamp}.csv")
        st.session_state.df_clean.to_csv(path, index=False)
        st.success(f"Saved at {path}")
    else:
        st.error("No cleaned data")
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- STEP 5 ----------------
st.markdown('<div class="card">', unsafe_allow_html=True)
st.header("Step 5 : Load Cleaned Dataset")
clean_files = os.listdir(CLEAN_DIR)

if clean_files:
    selected = st.selectbox("Select Cleaned Dataset", clean_files)
    df_model = pd.read_csv(os.path.join(CLEAN_DIR, selected))
    st.dataframe(df_model.head())
else:
    st.warning("No cleaned datasets")
st.markdown('</div>', unsafe_allow_html=True)

# ---------------- STEP 6 ----------------
if clean_files:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.header("Step 6 : Train Model")

    target = st.selectbox("Select Target Column", df_model.columns)
    y = df_model[target]

    if y.dtype == "object":
        y = LabelEncoder().fit_transform(y)

    X = df_model.drop(columns=[target])
    X = X.select_dtypes(include=np.number)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    task_type = st.selectbox("Task Type", ["Classification", "Regression"])

    if task_type == "Classification":
        model_name = st.selectbox("Model", [
            "Logistic Regression", "Naive Bayes", "Decision Tree",
            "KNN", "SVC", "Random Forest", "Gradient Boosting"
        ])

        if model_name == "Logistic Regression":
            C_lr = st.slider("C", 0.01, 10.0, 1.0)
            model = LogisticRegression(C=C_lr, max_iter=1000)

        elif model_name == "Naive Bayes":
            model = GaussianNB()

        elif model_name == "Decision Tree":
            depth = st.slider("Max Depth", 1, 20, 5)
            model = DecisionTreeClassifier(max_depth=depth)

        elif model_name == "KNN":
            k = st.slider("K", 1, 20, 5)
            model = KNeighborsClassifier(n_neighbors=k)

        elif model_name == "SVC":
            C_svc = st.slider("C", 0.01, 10.0, 1.0)
            kernel = st.selectbox("Kernel", ["linear", "rbf", "poly", "sigmoid"])
            model = SVC(C=C_svc, kernel=kernel)

        elif model_name == "Random Forest":
            trees = st.slider("Trees", 50, 300, 100, step=50)
            model = RandomForestClassifier(n_estimators=trees)

        elif model_name == "Gradient Boosting":
            lr = st.slider("Learning Rate", 0.01, 1.0, 0.1)
            model = GradientBoostingClassifier(learning_rate=lr)

    else:
        model_name = st.selectbox("Model", [
            "Linear Regression", "Ridge", "Lasso", "ElasticNet",
            "Decision Tree", "KNN", "SVR", "Random Forest", "Gradient Boosting"
        ])

        if model_name == "Linear Regression":
            model = LinearRegression()

        elif model_name == "Ridge":
            alpha = st.slider("Alpha", 0.01, 10.0, 1.0)
            model = Ridge(alpha=alpha)

        elif model_name == "Lasso":
            alpha = st.slider("Alpha", 0.01, 10.0, 1.0)
            model = Lasso(alpha=alpha)

        elif model_name == "ElasticNet":
            alpha = st.slider("Alpha", 0.01, 10.0, 1.0)
            l1 = st.slider("L1 Ratio", 0.0, 1.0, 0.5)
            model = ElasticNet(alpha=alpha, l1_ratio=l1)

        elif model_name == "Decision Tree":
            depth = st.slider("Max Depth", 1, 20, 5)
            model = DecisionTreeRegressor(max_depth=depth)

        elif model_name == "KNN":
            k = st.slider("K", 1, 20, 5)
            model = KNeighborsRegressor(n_neighbors=k)

        elif model_name == "SVR":
            C_svr = st.slider("C", 0.01, 10.0, 1.0)
            model = SVR(C=C_svr)

        elif model_name == "Random Forest":
            trees = st.slider("Trees", 50, 300, 100, step=50)
            model = RandomForestRegressor(n_estimators=trees)

        elif model_name == "Gradient Boosting":
            lr = st.slider("Learning Rate", 0.01, 1.0, 0.1)
            model = GradientBoostingRegressor(learning_rate=lr)

    if st.button("Train Model"):
        model.fit(x_train, y_train)
        y_pred = model.predict(x_test)

        if task_type == "Classification":
            acc = accuracy_score(y_test, y_pred)
            st.markdown(f'<div class="prediction-box">Accuracy : {acc:.2f}</div>', unsafe_allow_html=True)
            st.text(classification_report(y_test, y_pred))

        else:
            r2 = r2_score(y_test, y_pred)
            st.markdown(f'<div class="prediction-box">R² Score : {r2:.2f}</div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
