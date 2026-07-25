import streamlit as st
import pandas as pd
import joblib

model = joblib.load('titanic_model.pkl')
model_columns = joblib.load('model_columns.pkl')

st.title("Titanic Survival Predictor")
st.write("Enter passenger details to predict survival probability.")

pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.slider("Age", 0, 80, 25)
fare = st.slider("Fare", 0, 500, 32)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])
family_size = st.slider("Family Size (incl. self)", 1, 11, 1)
title = st.selectbox("Title", ["Mr", "Mrs", "Miss", "Master", "Rare"])
deck = st.selectbox("Deck", ["Unknown","A","B","C","D","E","F","G"])

if st.button("Predict"):
    input_dict = {c: 0 for c in model_columns}
    input_dict['Pclass'] = pclass
    input_dict['Age'] = age
    input_dict['Fare'] = fare
    input_dict['FamilySize'] = family_size
    input_dict['IsAlone'] = 1 if family_size == 1 else 0
    input_dict[f'Sex_{sex}'] = 1
    input_dict[f'Embarked_{embarked}'] = 1
    input_dict[f'Deck_{deck}'] = 1
    input_dict[f'Title_{title}'] = 1

    input_df = pd.DataFrame([input_dict])[model_columns]
    prediction = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.success(f"Predicted: Survived ({proba:.1%} probability)")
    else:
        st.error(f"Predicted: Did not survive ({proba:.1%} probability)")