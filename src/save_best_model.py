import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import GradientBoostingClassifier

df = pd.read_csv("data/diabetes.csv")

X = df.drop("diabetes", axis=1)
y = df["diabetes"]

numeric_features = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

categorical_features = [
    "gender",
    "smoking_history"
]

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(), numeric_features),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=123,
    stratify=y
)

best_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", GradientBoostingClassifier(random_state=42))
])

best_model.fit(X_train, y_train)

best_model_package = {
    "model": best_model,
    "threshold": 0.30,
    "model_name": "Gradient Boosting",
    "notes": "Selected threshold 0.30 to improve recall and reduce false negatives."
}

joblib.dump(best_model_package, "models/best_gradient_boosting_model.pkl")

print("Best model saved to models/best_gradient_boosting_model.pkl")
print("Selected threshold: 0.30") 
