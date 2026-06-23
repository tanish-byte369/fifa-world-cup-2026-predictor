import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Reproducible results
import numpy as np
np.random.seed(42)

# Load data
df = pd.read_csv("features_with_ratings.csv")

# Features and target
X = df.drop(columns=["result"])
y = df["result"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy:.4f}")

# Save model
joblib.dump(model, "worldcup_predictor.pkl")

print("Model saved as worldcup_predictor.pkl")