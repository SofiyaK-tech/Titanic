import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# -------------------------------
# Load and preprocess dataset
# -------------------------------
df = pd.read_csv("titanic (1).csv")
df['age'].fillna(df['age'].median(), inplace=True)
df['sex'] = df['sex'].map({'male': 0, 'female': 1})

X = df[['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare']]
y = df['survived']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

log_model = LogisticRegression()
log_model.fit(X_train, y_train)

rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)

# -------------------------------
# Streamlit App UI
# -------------------------------

# Custom CSS for background, buttons, and cards
st.markdown("""
<style>
body {
    background: linear-gradient(to right, #89f7fe, #32a6ff);
    font-family: 'Segoe UI', sans-serif;
}
h1, h4 {
    color: #003366;
}
.stButton>button {
    background: linear-gradient(90deg, #1e3c72, #2a5298);
    color: white;
    font-size: 18px;
    border-radius: 12px;
    padding: 0.5em 1em;
    transition: 0.3s;
}
.stButton>button:hover {
    background: linear-gradient(90deg, #2a5298, #1e3c72);
    transform: scale(1.05);
}
.stSlider>div>div>div>div>div>div,
.stSelectbox>div>div>div>div>div>div,
.stRadio>div>label>div {
    color: #003366;
}
.card {
    padding: 15px;
    border-radius: 15px;
    color: white;
    font-weight: bold;
}
.logistic {background: linear-gradient(90deg, #38ef7d, #11998e);}
.randomforest {background: linear-gradient(90deg, #ff9966, #ff5e62);}
</style>
""", unsafe_allow_html=True)

st.title("🚢 Titanic Survival Prediction App")
st.markdown("<h4>Enter passenger details below to predict survival:</h4>", unsafe_allow_html=True)

# Input columns
col1, col2 = st.columns(2)
with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.radio("Sex", ["Male", "Female"])
with col2:
    age = st.slider("Age", 0, 80, 25)
    fare = st.slider("Fare", 0, 500, 50)

# Default values for removed fields
sibsp = 0
parch = 0

# Predict button
if st.button("Predict"):
    sex_val = 0 if sex == "Male" else 1
    user_data = pd.DataFrame([[pclass, sex_val, age, sibsp, parch, fare]],
                             columns=['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare'])
    user_data_scaled = scaler.transform(user_data)

    # Predictions and probabilities
    log_pred = log_model.predict(user_data_scaled)[0]
    rf_pred = rf_model.predict(user_data_scaled)[0]

    log_prob = log_model.predict_proba(user_data_scaled)[0][1] * 100
    rf_prob = rf_model.predict_proba(user_data_scaled)[0][1] * 100

    # Display results with colored cards
    st.markdown("<h4>Prediction Results:</h4>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class='card logistic'>
        Logistic Regression: {'✅ Survived' if log_pred==1 else '❌ Did Not Survive'}<br>
        Probability: {log_prob:.1f}%
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class='card randomforest' style='margin-top:10px;'>
        Random Forest: {'✅ Survived' if rf_pred==1 else '❌ Did Not Survive'}<br>
        Probability: {rf_prob:.1f}%
    </div>
    """, unsafe_allow_html=True)
