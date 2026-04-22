import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- PATH SETUP ----------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "src", "models", "model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")
FI_PATH = os.path.join(BASE_DIR, "src", "models", "feature_importance.csv")

# ---------- LOAD MODEL SAFELY ----------
@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        st.error(f"❌ Model load failed: {e}")
        st.stop()

model = load_model()

# ---------- LOAD DATA SAFELY ----------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

df = load_data()

# ---------- PAGE CONFIG ----------
st.set_page_config(page_title="Titanic Survival Predictor", layout="wide")

st.title("🚢 Titanic Survival Prediction App")
st.markdown("### Enter passenger details")

# ---------- SIDEBAR ----------
st.sidebar.header("⚙️ Passenger Details")
st.sidebar.markdown("---")
st.sidebar.info("Fill details and click Predict")

# ---------- FORM INPUT ----------
with st.sidebar.form("input_form"):
    Pclass = st.selectbox("Passenger Class", [1, 2, 3])
    Sex = st.selectbox("Sex", ["male", "female"])
    Age = st.slider("Age", 0, 80, 25)
    SibSp = st.slider("Siblings/Spouses", 0, 5, 0)
    Parch = st.slider("Parents/Children", 0, 5, 0)
    Fare = st.number_input("Fare", value=50.0)
    Embarked = st.selectbox("Embarked", ["S", "C", "Q"])

    submit = st.form_submit_button("Predict 🚀")

# ---------- FEATURE ENGINEERING ----------
FamilySize = SibSp + Parch
IsAlone = 1 if FamilySize == 0 else 0

data = {
    "Pclass": Pclass,
    "Age": Age,
    "SibSp": SibSp,
    "Parch": Parch,
    "Fare": Fare,
    "FamilySize": FamilySize,
    "IsAlone": IsAlone,
    "Sex_male": 1 if Sex == "male" else 0,
    "Embarked_Q": 1 if Embarked == "Q" else 0,
    "Embarked_S": 1 if Embarked == "S" else 0
}

input_df = pd.DataFrame([data])

# ---------- MAIN LAYOUT ----------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Input Summary")
    st.dataframe(input_df)

with col2:
    st.subheader("🎯 Prediction")

    if submit:
        with st.spinner("Predicting..."):
            prediction = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0][1]

        if prediction == 1:
            st.success(f"✅ Survived")
            st.caption(f"Confidence: {prob*100:.2f}%")
        else:
            st.error(f"❌ Did Not Survive")
            st.caption(f"Confidence: {(1-prob)*100:.2f}%")

        st.progress(int(prob * 100))

        # ---------- DOWNLOAD ----------
        result_df = input_df.copy()
        result_df["Prediction"] = prediction
        result_df["Probability"] = prob

        csv = result_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "📥 Download Result CSV",
            data=csv,
            file_name="titanic_prediction.csv",
            mime="text/csv"
        )

# ---------- RESET ----------
if st.button("🔄 Reset App"):
    st.rerun()

# ---------- EDA SECTION ----------
st.markdown("---")
st.header("📊 Exploratory Data Analysis")

chart_option = st.selectbox(
    "Select Chart",
    ["Survival Count", "Age Distribution", "Fare Distribution", "Survival by Gender"]
)

if chart_option == "Survival Count":
    fig, ax = plt.subplots()
    sns.countplot(x="Survived", data=df, ax=ax)
    st.pyplot(fig)

elif chart_option == "Age Distribution":
    fig, ax = plt.subplots()
    sns.histplot(df["Age"].dropna(), kde=True, ax=ax)
    st.pyplot(fig)

elif chart_option == "Fare Distribution":
    fig, ax = plt.subplots()
    sns.histplot(df["Fare"], kde=True, ax=ax)
    st.pyplot(fig)

elif chart_option == "Survival by Gender":
    fig, ax = plt.subplots()
    sns.countplot(x="Sex", hue="Survived", data=df, ax=ax)
    st.pyplot(fig)

# ---------- FEATURE IMPORTANCE ----------
st.markdown("---")
st.header("🧠 Feature Importance")

if os.path.exists(FI_PATH):
    fi = pd.read_csv(FI_PATH, index_col=0)
    fi.columns = ["Importance"]
    fi = fi.sort_values(by="Importance", ascending=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    fi.head(10).plot(kind="barh", ax=ax)
    ax.invert_yaxis()

    st.pyplot(fig)
else:
    st.warning("⚠️ Run pipeline.py first to generate feature importance.")