
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
import pickle

def preprocess_data(df):
    # Handle missing values (if any, for simplicity, we'll drop rows with NaNs for now)
    df = df.dropna()

    # Define target and features
    X = df.drop('IsFraud', axis=1)
    y = df['IsFraud']

    # Identify categorical and numerical features
    categorical_features = X.select_dtypes(include=['object', 'category']).columns
    numerical_features = X.select_dtypes(include=np.number).columns

    # Create preprocessing pipelines for numerical and categorical features
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    # Create a column transformer to apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Create a pipeline that first preprocesses and then scales
    # We will fit this pipeline later on the training data
    # For now, just return the preprocessor and feature names
    return X, y, preprocessor, numerical_features, categorical_features

if __name__ == '__main__':
    # Load the dataset
    df = pd.read_csv('/home/ubuntu/upload/fraud_data.csv.csv')

    X, y, preprocessor, numerical_features, categorical_features = preprocess_data(df)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Fit the preprocessor on the training data and transform both train and test sets
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Get feature names after one-hot encoding
    # This part is a bit tricky with ColumnTransformer, so we'll get them manually
    ohe_feature_names = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical_features)
    all_feature_names = list(numerical_features) + list(ohe_feature_names)

    X_train_processed_df = pd.DataFrame(X_train_processed, columns=all_feature_names)
    X_test_processed_df = pd.DataFrame(X_test_processed, columns=all_feature_names)

    # Save the preprocessor (scaler and encoder) for later use in the web app
    with open('preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)

    print("Data preprocessing complete. Preprocessor saved as preprocessor.pkl")
    print(f"X_train shape: {X_train_processed_df.shape}")
    print(f"X_test shape: {X_test_processed_df.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"y_test shape: {y_test.shape}")

    # You would typically save X_train_processed_df, X_test_processed_df, y_train, y_test for model training
    # For this assignment, we'll pass them directly to the model training script.



