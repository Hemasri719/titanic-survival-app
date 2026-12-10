import joblib
import pandas as pd
import streamlit as st

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("🚢 Would this passenger have survived?")
st.write("An educational decision tree model trained on the Titanic passenger list.")

st.sidebar.header("About this model")
st.sidebar.write("Model: Decision Tree (max_depth=4)")
st.sidebar.write("Data: 714 Titanic passengers (seaborn dataset)")
st.sidebar.write("Test accuracy: about 80%")

pclass = st.selectbox("Ticket class", [1, 2, 3])
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age", 1, 80, 30)
fare = st.slider("Fare paid (USD)", 0, 500, 30)

if st.button("Predict"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Please train and save it first.")
        st.stop()
    try:
        row = pd.DataFrame([[pclass, 1 if sex == "female" else 0, age, fare]], columns=FEATURES)
        chance = model.predict_proba(row)[0][1]
    except Exception:
        st.error("Something went wrong with the input. Please check the values and try again.")
        st.stop()
    st.metric("Estimated chance of survival", f"{chance:.0%}")
    st.progress(float(chance))
    st.caption("A learning exercise. It describes a historical dataset and is not advice.")