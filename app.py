
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Aircraft Engine AI",
    page_icon="✈️"
)

st.title("✈️ Aircraft Engine Health Monitor")
st.subheader("AI-Based Predictive Maintenance")

# Load trained AI models
baseline = joblib.load("baseline_model.pkl")
random_forest = joblib.load("random_forest_model.pkl")

# Define dataset columns
features = [f"sensor_{i}" for i in range(1, 22)]

columns = (
    ["engine_id", "cycle", "setting_1",
     "setting_2", "setting_3"] + features
)

# Load NASA test dataset
data = pd.read_csv(
    "data/test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

st.divider()

# Select aircraft engine
engine = st.selectbox(
    "Select Aircraft Engine",
    sorted(data["engine_id"].unique())
)

engine_data = data[data["engine_id"] == engine]

# Select operating cycle
cycle = st.slider(
    "Operating Cycle",
    min_value=int(engine_data["cycle"].min()),
    max_value=int(engine_data["cycle"].max()),
    value=int(engine_data["cycle"].max())
)

reading = engine_data[engine_data["cycle"] == cycle]

# Display sensor readings
st.subheader("Engine Sensor Readings")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Temperature",
    f"{reading['sensor_2'].iloc[0]:.2f} °R"
)

col2.metric(
    "Pressure",
    f"{reading['sensor_7'].iloc[0]:.2f} psia"
)

col3.metric(
    "Fan Speed",
    f"{reading['sensor_8'].iloc[0]:.2f} rpm"
)

st.caption("Source: NASA C-MAPSS FD001 simulation dataset")

st.divider()

# AI prediction
if st.button("Analyze Engine"):

    input_data = reading[features]

    prediction1 = baseline.predict(input_data)[0]
    prediction2 = random_forest.predict(input_data)[0]

    st.subheader("AI Prediction Results")

    st.write("Logistic Regression")

    if prediction1 == 0:
        st.success("Normal - No imminent failure predicted")
    else:
        st.warning("Maintenance Warning")

    st.write("Random Forest")

    if prediction2 == 0:
        st.success("Normal - No imminent failure predicted")
    else:
        st.warning("Maintenance Warning")

st.caption(
    "Educational prototype only. Not for real aircraft "
    "maintenance decisions."
)

# Model performance comparison
st.divider()

st.subheader("AI Model Performance")

# Load actual test results
results = pd.read_csv("model_results.csv")

# Display performance table
st.dataframe(
    results.round(4),
    hide_index=True
)

# Display comparison chart
st.subheader("Model Comparison Chart")

chart_data = results.set_index("Model").T

st.bar_chart(chart_data, stack=False)

st.info(
    "Logistic Regression achieved slightly better "
    "performance than Random Forest on the test dataset."
)

st.caption(
    "Evaluation based on 100 independent simulated engines."
)

# Confusion matrices
from sklearn.metrics import confusion_matrix

st.divider()
st.subheader("Confusion Matrices")

# Load actual remaining useful life
rul = pd.read_csv(
    "data/RUL_FD001.txt",
    sep=r"\s+",
    header=None,
    names=["RUL"]
)

# Select final recorded cycle of each engine
test_last = (
    data.sort_values(["engine_id", "cycle"])
    .groupby("engine_id")
    .tail(1)
    .reset_index(drop=True)
)

y_true = (rul["RUL"] <= 30).astype(int)

models = {
    "Logistic Regression": baseline,
    "Random Forest": random_forest
}

for name, model in models.items():

    predictions = model.predict(test_last[features])

    cm = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    )

    cm_table = pd.DataFrame(
        cm,
        index=["Actual Normal", "Actual Warning"],
        columns=["Predicted Normal", "Predicted Warning"]
    )

    st.write(name)
    st.table(cm_table)

st.caption(
    "False negatives represent missed maintenance warnings."
)
