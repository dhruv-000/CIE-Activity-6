"""A small, beginner-friendly Auto MPG machine-learning demo."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


st.set_page_config(page_title="Auto MPG Model Lab", page_icon="🚗", layout="wide")

FEATURES = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model_year",
    "origin",
]
DATA_PATH = Path(__file__).parent / "data" / "auto-mpg.csv"


@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data = data.dropna(subset=["mpg"]).copy()
    data["mpg_group"] = (data["mpg"] >= data["mpg"].median()).map(
        {True: "Higher MPG", False: "Lower MPG"}
    )
    return data


def make_model(choice, neighbors, c_value):
    if choice == "Logistic Regression":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    if choice == "KNN":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), KNeighborsClassifier(n_neighbors=neighbors))
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVC(C=c_value, kernel="rbf"))


st.title("🚗 Auto MPG Model Lab")
st.write(
    "Explore four common machine-learning models with the Auto MPG dataset. "
    "Linear Regression predicts a fuel-economy number; the other models classify "
    "a car as **Higher MPG** or **Lower MPG**."
)

data = load_data()
with st.expander("About the dataset"):
    st.write(
        "Auto MPG contains fuel economy and vehicle measurements for cars from "
        "the 1970s and early 1980s. Six missing horsepower values are filled with "
        "the median by the model pipeline. The classification label splits MPG "
        "at the dataset median."
    )
    st.dataframe(data.head(10), use_container_width=True)
    st.caption(f"{len(data)} cars · {data['mpg'].median():.1f} MPG median")

with st.sidebar:
    st.header("Experiment settings")
    model_name = st.selectbox(
        "Choose a model",
        ["Linear Regression", "Logistic Regression", "KNN", "SVM"],
    )
    test_size = st.slider("Test data (%)", 10, 40, 20, 5) / 100
    random_state = st.number_input("Random seed", min_value=0, max_value=9999, value=42)
    neighbors = st.slider("K (for KNN)", 1, 15, 5)
    c_value = st.slider("C (for SVM)", 0.1, 5.0, 1.0, 0.1)

    st.caption("The seed makes the train/test split repeatable. K and C apply to their respective models.")

X = data[FEATURES]
is_regression = model_name == "Linear Regression"
y = data["mpg"] if is_regression else data["mpg_group"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=int(random_state),
    stratify=None if is_regression else y,
)

if is_regression:
    model = make_pipeline(SimpleImputer(strategy="median"), LinearRegression())
else:
    model = make_model(model_name, neighbors, c_value)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

left, right = st.columns(2)
with left:
    st.subheader("What the model learned")
    st.write(f"**Model:** {model_name}")
    st.write(f"**Training rows:** {len(X_train)} · **Test rows:** {len(X_test)}")
    st.write(f"**Input features:** {', '.join(FEATURES)}")

with right:
    st.subheader("Test results")
    if is_regression:
        st.metric("Mean absolute error", f"{mean_absolute_error(y_test, predictions):.2f} MPG")
        st.metric("R² score", f"{r2_score(y_test, predictions):.3f}")
    else:
        st.metric("Accuracy", f"{accuracy_score(y_test, predictions):.1%}")
        st.caption("Accuracy is the share of test cars classified correctly.")

st.subheader("Visual check")
fig, ax = plt.subplots(figsize=(7, 4))
if is_regression:
    ax.scatter(y_test, predictions, alpha=0.75, color="#247ba0")
    low = min(float(y_test.min()), float(predictions.min()))
    high = max(float(y_test.max()), float(predictions.max()))
    ax.plot([low, high], [low, high], "--", color="#e76f51", label="Perfect prediction")
    ax.set_xlabel("Actual MPG")
    ax.set_ylabel("Predicted MPG")
    ax.legend()
    ax.set_title("Actual vs predicted fuel economy")
else:
    labels = ["Lower MPG", "Higher MPG"]
    matrix = confusion_matrix(y_test, predictions, labels=labels)
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(2), labels=labels)
    ax.set_yticks(range(2), labels=labels)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    ax.set_title("Confusion matrix")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, matrix[row, col], ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
st.pyplot(fig)
plt.close(fig)

with st.expander("See test predictions"):
    results = X_test.copy()
    results["actual"] = y_test
    results["predicted"] = predictions
    st.dataframe(results.reset_index(drop=True), use_container_width=True)

st.caption("Educational demo: results depend on the random split and should not be used for real vehicle decisions.")
