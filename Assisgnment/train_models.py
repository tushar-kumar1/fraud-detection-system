
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import pickle
from preprocess_data import preprocess_data # Import the preprocessing function

if __name__ == '__main__':
    # Load the dataset
    df = pd.read_csv("/home/ubuntu/upload/fraud_data.csv.csv")

    # Preprocess the data to get X, y, and the preprocessor
    X, y, preprocessor, numerical_features, categorical_features = preprocess_data(df)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Fit the preprocessor on the training data and transform both train and test sets
    preprocessor.fit(X_train)
    X_train_processed = preprocessor.transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Get feature names after one-hot encoding for the processed dataframes
    ohe_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
    all_feature_names = list(numerical_features) + list(ohe_feature_names)

    X_train_processed_df = pd.DataFrame(X_train_processed, columns=all_feature_names)
    X_test_processed_df = pd.DataFrame(X_test_processed, columns=all_feature_names)

    # --- Logistic Regression (Baseline Model) ---
    print("\n--- Training Logistic Regression Model ---")
    lr_model = LogisticRegression(random_state=42, solver='liblinear', class_weight='balanced') # Added class_weight for imbalanced data
    lr_model.fit(X_train_processed_df, y_train)
    lr_predictions = lr_model.predict(X_test_processed_df)
    lr_proba = lr_model.predict_proba(X_test_processed_df)[:, 1]

    print("Logistic Regression Classification Report:")
    print(classification_report(y_test, lr_predictions))
    print(f"Logistic Regression ROC AUC Score: {roc_auc_score(y_test, lr_proba):.4f}")

    # --- Random Forest Classifier (Main Model) ---
    print("\n--- Training Random Forest Classifier Model ---")
    rf_model = RandomForestClassifier(random_state=42, class_weight='balanced') # Added class_weight for imbalanced data
    rf_model.fit(X_train_processed_df, y_train)
    rf_predictions = rf_model.predict(X_test_processed_df)
    rf_proba = rf_model.predict_proba(X_test_processed_df)[:, 1]

    print("Random Forest Classification Report:")
    print(classification_report(y_test, rf_predictions))
    print(f"Random Forest ROC AUC Score: {roc_auc_score(y_test, rf_proba):.4f}")

    # --- Compare and Save the Better Model ---
    print("\n--- Model Comparison ---")
    if roc_auc_score(y_test, rf_proba) > roc_auc_score(y_test, lr_proba):
        print("Random Forest Classifier performed better based on ROC AUC Score.")
        best_model = rf_model
        model_name = "random_forest"
    else:
        print("Logistic Regression performed better based on ROC AUC Score.")
        best_model = lr_model
        model_name = "logistic_regression"

    # Save the best model
    with open(f'{model_name}_fraud_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    print(f"Best model ({model_name}) saved as {model_name}_fraud_model.pkl")

    # Save the preprocessor (already saved in preprocess_data.py, but ensuring it's here too if run independently)
    with open("preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)
    print("Preprocessor saved as preprocessor.pkl")


