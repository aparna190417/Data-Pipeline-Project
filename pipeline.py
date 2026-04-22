import os
from preprocess import preprocess_pipeline
from model import (
    train_models,
    select_best_model,
    save_model,
    tune_random_forest,
    save_feature_importance
)

def run_pipeline():
    print("🚀 Starting Data Pipeline...\n")

    # Path setup
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_PATH = os.path.join(BASE_DIR, "data", "dataset.csv")

    # Step 1: Preprocess
    df = preprocess_pipeline(DATA_PATH)
    print("✅ Data preprocessing completed")

    # Step 2: Train models
    results, trained_models, X_train, X_test, y_train, y_test = train_models(df)

    # Step 3: Select best
    best_model, best_name = select_best_model(results, trained_models)

    # Step 4: Hyperparameter tuning (only for Random Forest)
    tuned_model = tune_random_forest(X_train, y_train)

    # Step 5: Save model
    save_model(tuned_model)

    # Step 6: Feature importance
    X = df.drop('Survived', axis=1)
    save_feature_importance(tuned_model, X)

    print("\n🎯 Pipeline completed successfully!")

if __name__ == "__main__":
    run_pipeline()