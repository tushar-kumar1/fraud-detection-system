from flask import Blueprint, request, jsonify
import pickle
import pandas as pd
import numpy as np
import os

fraud_bp = Blueprint('fraud', __name__)

# Load the trained model and preprocessor
model_path = os.path.join(os.path.dirname(__file__), '..', 'random_forest_fraud_model.pkl')
preprocessor_path = os.path.join(os.path.dirname(__file__), '..', 'preprocessor.pkl')

with open(model_path, 'rb') as f:
    model = pickle.load(f)

with open(preprocessor_path, 'rb') as f:
    preprocessor = pickle.load(f)

@fraud_bp.route('/predict', methods=['POST'])
def predict_fraud():
    try:
        # Get data from request
        data = request.get_json()
        
        # Extract features from the request
        # Based on the dataset columns: TransactionID, Amount, Time, Location, MerchantCategory, CardHolderAge
        features = {
            'TransactionID': data.get('transaction_id', 0),
            'Amount': float(data.get('amount', 0)),
            'Time': int(data.get('time', 0)),
            'Location': data.get('location', ''),
            'MerchantCategory': data.get('merchant_category', ''),
            'CardHolderAge': int(data.get('cardholder_age', 0))
        }
        
        # Create a DataFrame with the input features
        input_df = pd.DataFrame([features])
        
        # Preprocess the input using the saved preprocessor
        input_processed = preprocessor.transform(input_df)
        
        # Make prediction
        prediction = model.predict(input_processed)[0]
        prediction_proba = model.predict_proba(input_processed)[0]
        
        # Get the probability of fraud (class 1)
        fraud_probability = prediction_proba[1]
        
        # Determine the classification
        classification = "Fraud" if prediction == 1 else "Not Fraud"
        
        return jsonify({
            'fraud_probability': float(fraud_probability),
            'classification': classification,
            'prediction': int(prediction)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@fraud_bp.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'message': 'Fraud detection API is running'})

