import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Student Placement Prediction", layout="wide", page_icon="🎓")

# Sidebar
st.sidebar.title("🎓 Placement Predictor")
st.sidebar.info("This system predicts placement chances based on student performance")
st.sidebar.write("**Features:**")
st.sidebar.write("- CGPA")
st.sidebar.write("- 10th & 12th Marks")
st.sidebar.write("- Skills & Projects")
st.sidebar.write("- Internship")

st.title("🎓 Student Placement Prediction System")
st.write("Predict student placement chance using Machine Learning")
st.divider()

# Dataset
data = pd.DataFrame({
    'cgpa': [9.1, 8.5, 7.2, 6.0, 5.5, 8.8, 7.9, 6.5, 9.5, 5.0, 7.5, 8.2, 6.8, 9.0, 5.8, 7.0, 8.0, 6.2, 9.3, 5.2],
    'tenth': [92, 88, 75, 65, 55, 90, 82, 70, 95, 50, 78, 85, 72, 91, 60, 74, 84, 66, 94, 52],
    'twelfth': [90, 86, 72, 60, 52, 89, 80, 68, 96, 48, 76, 83, 70, 92, 58, 73, 82, 64, 93, 50],
    'skills': [9, 8, 6, 4, 3, 9, 7, 5, 10, 2, 7, 8, 5, 9, 3, 6, 8, 4, 9, 2],
    'projects': [4, 3, 2, 1, 0, 5, 3, 1, 6, 0, 2, 4, 2, 5, 1, 2, 3, 1, 4, 0],
    'internship': [1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
    'placed': [1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 0]
})

X = data.drop('placed', axis=1)
y = data['placed']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier()
model.fit(X_train, y_train)
accuracy = model.score(X_test, y_test)

# Top metrics
col1, col2, col3 = st.columns(3)
col1.metric("Model Accuracy", f"{accuracy*100:.0f}%")
col2.metric("Algorithm", "Random Forest")
col3.metric("Total Students Data", len(data))

st.divider()
st.subheader("Enter Student Details")

col1, col2 = st.columns(2)
with col1:
    cgpa = st.slider("CGPA", 0.0, 10.0, 8.5)
    tenth = st.slider("10th Marks %", 0, 100, 88)
    twelfth = st.slider("12th Marks %", 0, 100, 86)
with col2:
    skills = st.slider("Skills Rating (1-10)", 1, 10, 9)
    projects = st.number_input("Total Projects", 0, 20, 4)
    internship_text = st.selectbox("Internship kiya hai?", ["Yes", "No"])
    internship = 1 if internship_text == "Yes" else 0

if st.button("🚀 Check Placement Eligibility", use_container_width=True):
    input_data = [[cgpa, tenth, twelfth, skills, projects, internship]]
    prediction = model.predict(input_data)[0]
    chance = model.predict_proba(input_data)[0][1] * 100

    st.divider()
    st.subheader(f"Placement Chance: {chance:.0f}%")
    st.progress(int(chance))

    if prediction == 1:
        st.success("✅ High Chance! ML Model ke hisaab se student placed ho jayega.")
        st.balloons()
    else:
        st.error("❌ Low Chance. ML Model ke hisaab se student ko aur improve karna padega.")

    # Chart
    st.subheader("Student Profile Chart")
    chart_data = pd.DataFrame({
        'Score': [cgpa*10, tenth, twelfth, skills*10, projects*20]
    }, index=['CGPA', '10th', '12th', 'Skills', 'Projects'])
    st.bar_chart(chart_data)