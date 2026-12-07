
# Aircraft Engine Health Monitor

## Project Title
AI-Based Aircraft Engine Fault Detection and
Predictive Maintenance Using Machine Learning

## Study Programme
Aircraft Systems Engineering

## Course
Artificial Intelligence

## Project Description
This project develops a machine learning system
for detecting aircraft engine degradation and
predicting maintenance warning conditions using
the NASA C-MAPSS FD001 simulation dataset.

## AI Models
- Logistic Regression (Baseline)
- Random Forest (Proposed)

## Dataset
NASA C-MAPSS FD001
- 100 training engines
- 20,631 training records
- 100 independent test engines
- 21 sensor measurements

## Final Test Results

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Accuracy | 92% | 91% |
| Precision | 94.74% | 94.44% |
| Recall | 72% | 68% |
| F1-score | 0.8182 | 0.7907 |

## Dashboard Features
- Aircraft engine selection
- Operating cycle selection
- Engine sensor readings
- AI maintenance warning predictions
- Model performance comparison
- Confusion matrices

## Installation

Install the required libraries:

    python -m pip install -r requirements.txt

## Train the AI Models

    python train_model.py

## Run the Dashboard

    python -m streamlit run app.py

## Conclusion
Logistic Regression performed slightly better
than Random Forest on the independent test dataset.

## Limitations
- The dataset contains simulated engine data.
- The 30-cycle maintenance warning threshold
  is an experimental assumption.
- Both models can miss maintenance warnings.
- The system is for educational purposes only.
- It is not certified for real aircraft maintenance.

## Authors
MD MAZEDUL ISLAM SHAWON (U-OSI-5)
HASSAIN MOHAMMAD EFAT (U-OSI-5)