
import pandas as pd

# Define dataset column names
columns = (
    ["engine_id", "cycle", "setting_1",
     "setting_2", "setting_3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

# Load training dataset
data = pd.read_csv(
    "data/train_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Display dataset information
print("Dataset loaded successfully!")
print("Total records:", len(data))
print("Number of engines:", data["engine_id"].nunique())
print("Missing values:", data.isnull().sum().sum())

print(data.head())

# Calculate remaining useful life (RUL)
data["RUL"] = (
    data.groupby("engine_id")["cycle"].transform("max")
    - data["cycle"]
)

# Create engine condition labels
# 0 = No imminent failure
# 1 = Maintenance warning
data["condition"] = (data["RUL"] <= 30).astype(int)

# Display prepared data
print("\nData preparation completed!")

print(data[["engine_id", "cycle", "RUL", "condition"]].head())

print("\nNormal records:", (data["condition"] == 0).sum())
print("Warning records:", (data["condition"] == 1).sum())

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import accuracy_score, f1_score
import joblib

# Select sensor measurements
features = [f"sensor_{i}" for i in range(1, 22)]

X = data[features]
y = data["condition"]

# Separate training and validation engines
split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, val_idx = next(
    split.split(X, y, groups=data["engine_id"])
)

X_train = X.iloc[train_idx]
X_val = X.iloc[val_idx]

y_train = y.iloc[train_idx]
y_val = y.iloc[val_idx]

# Create the baseline AI model
baseline_model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

# Train the model
baseline_model.fit(X_train, y_train)

# Make predictions
predictions = baseline_model.predict(X_val)

# Evaluate performance
accuracy = accuracy_score(y_val, predictions)
f1 = f1_score(y_val, predictions)

print("\nLogistic Regression Results")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"F1-score: {f1:.4f}")

# Save the trained model
joblib.dump(baseline_model, "baseline_model.pkl")

print("Baseline model saved successfully!")

from sklearn.ensemble import RandomForestClassifier

# Create the Random Forest model
random_forest = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# Train the model
random_forest.fit(X_train, y_train)

# Make predictions
rf_predictions = random_forest.predict(X_val)

# Evaluate performance
rf_accuracy = accuracy_score(y_val, rf_predictions)
rf_f1 = f1_score(y_val, rf_predictions)

print("\nRandom Forest Results")
print(f"Accuracy: {rf_accuracy * 100:.2f}%")
print(f"F1-score: {rf_f1:.4f}")

# Save the trained model
joblib.dump(random_forest, "random_forest_model.pkl")

print("Random Forest model saved successfully!")

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import confusion_matrix

# Load the independent test dataset
test_data = pd.read_csv(
    "data/test_FD001.txt",
    sep=r"\s+",
    header=None,
    names=columns
)

# Load actual remaining useful life values
rul = pd.read_csv(
    "data/RUL_FD001.txt",
    sep=r"\s+",
    header=None,
    names=["RUL"]
)

# Select the last recorded cycle of each engine
test_last = (
    test_data.sort_values(["engine_id", "cycle"])
    .groupby("engine_id")
    .tail(1)
    .reset_index(drop=True)
)

# Create actual condition labels
y_test = (rul["RUL"] <= 30).astype(int)

X_test = test_last[features]

# Evaluate both models
models = {
    "Logistic Regression": baseline_model,
    "Random Forest": random_forest
}

results = []

for name, model in models.items():

    pred = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1-score": f1_score(y_test, pred, zero_division=0)
    })

    print(f"\n{name} - Confusion Matrix")
    print(confusion_matrix(y_test, pred, labels=[0, 1]))

# Save final results
results_df = pd.DataFrame(results)

print("\nFINAL TEST RESULTS")
print(results_df.to_string(index=False))

results_df.to_csv("model_results.csv", index=False)

print("\nResults saved successfully!")
