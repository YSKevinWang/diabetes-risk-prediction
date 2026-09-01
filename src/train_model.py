import pandas as pd
import joblib




from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "diabetes.csv"
MODEL_PATH = BASE_DIR / "models" / "logistic_regression_model.pkl"

df = pd.read_csv(DATA_PATH)
#df = pd.read_csv("data/diabetes.csv")

x = df.drop("diabetes", axis = 1)
y = df["diabetes"]

numeric_features = [ "age", "hypertension", "heart_disease", "bmi", "HbA1c_level", "blood_glucose_level"]

categorical_features = ["gender", "smoking_history"]

preprocessor = ColumnTransformer([("numeric", StandardScaler(),numeric_features), ("categorical", OneHotEncoder(handle_unknown = "ignore"), categorical_features)])

model = Pipeline([("preprocessor", preprocessor), ("classifier", LogisticRegression(max_iter=1000))])

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 123, stratify = y)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)

print(f"\nModel saved to {MODEL_PATH}")