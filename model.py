from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

import joblib
import os
import pandas as pd


def train_models(df):
    X = df.drop('Survived', axis=1)
    y = df['Survived']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier()
    }

    results = {}
    trained_models = {}

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        trained_models[name] = model

        print(f"\n{name}")
        print("Accuracy:", acc)
        print(classification_report(y_test, y_pred))

        # ✅ Cross Validation
        cv_scores = cross_val_score(model, X, y, cv=5)
        print("CV Accuracy:", cv_scores.mean())

    return results, trained_models, X_train, X_test, y_train, y_test


# 🔥 Hyperparameter Tuning
def tune_random_forest(X_train, y_train):
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [None, 5, 10]
    }

    grid = GridSearchCV(RandomForestClassifier(), param_grid, cv=3)
    grid.fit(X_train, y_train)

    print("\n🔥 Best Params:", grid.best_params_)
    return grid.best_estimator_


def select_best_model(results, trained_models):
    best_name = max(results, key=results.get)
    best_model = trained_models[best_name]

    print(f"\n🏆 Best Model: {best_name}")
    return best_model, best_name


# ✅ Feature Importance Save
def save_feature_importance(model, X):
    if hasattr(model, "feature_importances_"):
        importance = pd.Series(model.feature_importances_, index=X.columns)
        os.makedirs("models", exist_ok=True)
        importance.to_csv("models/feature_importance.csv")
        print("Feature importance saved!")


def save_model(model):
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.pkl")
    print("Model saved!")