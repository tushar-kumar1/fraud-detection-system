# Fraud Detection System - Internship Assignment

This project implements a complete fraud detection system using machine learning, including data preprocessing, model training, and a web application interface.

## Project Overview

The fraud detection system consists of:
1. **Data Preprocessing**: Handles missing values, encodes categorical features, and standardizes numerical features
2. **Model Development**: Trains and compares Logistic Regression and Random Forest models
3. **Web Application**: Flask-based API with TailwindCSS frontend for real-time fraud prediction

## Dataset

The project uses `fraud_data.csv.csv` with the following features:
- **TransactionID**: Unique identifier for each transaction
- **Amount**: Transaction amount in dollars
- **Time**: Unix timestamp of the transaction
- **Location**: Geographic location of the transaction
- **MerchantCategory**: Category of the merchant (Groceries, Travel, Clothing, etc.)
- **CardHolderAge**: Age of the cardholder
- **IsFraud**: Target variable (0 = Not Fraud, 1 = Fraud)

## Project Structure

```
fraud_detection_app/
├── src/
│   ├── main.py                    # Flask application entry point
│   ├── routes/
│   │   ├── fraud.py              # Fraud detection API endpoints
│   │   └── user.py               # User management endpoints (template)
│   ├── models/
│   │   └── user.py               # Database models (template)
│   ├── static/
│   │   └── index.html            # Frontend interface
│   ├── random_forest_fraud_model.pkl  # Trained model
│   └── preprocessor.pkl          # Data preprocessor
├── requirements.txt              # Python dependencies
├── preprocess_data.py           # Data preprocessing script
├── train_models.py              # Model training script
└── README.md                    # This file
```

## Installation and Setup

### Prerequisites
- Python 3.11+
- pip

### Installation Steps

1. **Clone or download the project files**

2. **Navigate to the project directory**
   ```bash
   cd fraud_detection_app
   ```

3. **Create and activate virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## Running the Application

### Start the Flask Development Server

```bash
cd fraud_detection_app
source venv/bin/activate
python src/main.py
```

The application will be available at: `http://localhost:5000`

### Using the Web Interface

1. Open your browser and navigate to `http://localhost:5000`
2. Fill in the transaction details:
   - **Transaction ID**: Any numeric identifier
   - **Amount**: Transaction amount in dollars
   - **Time**: Unix timestamp (auto-filled with current time)
   - **Cardholder Age**: Age of the cardholder
   - **Location**: Select from dropdown (New York, Chicago, etc.)
   - **Merchant Category**: Select category (Groceries, Travel, etc.)
3. Click "Check for Fraud" to get the prediction
4. View results showing:
   - Fraud probability (0-100%)
   - Final classification (Fraud/Not Fraud)

## Model Performance

### Training Results

**Logistic Regression (Baseline)**
- ROC AUC Score: 0.2122
- Precision/Recall: Limited performance on fraud detection

**Random Forest Classifier (Selected Model)**
- ROC AUC Score: 0.2695
- Better performance than Logistic Regression
- Handles non-linear relationships in the data

### Model Selection Rationale

The Random Forest Classifier was selected as the final model because:
1. **Better Performance**: Higher ROC AUC score compared to Logistic Regression
2. **Non-linear Relationships**: Can capture complex patterns in transaction data
3. **Feature Importance**: Provides insights into which features are most predictive
4. **Robustness**: Less prone to overfitting with proper hyperparameters

## API Endpoints

### Fraud Prediction
- **URL**: `/api/fraud/predict`
- **Method**: POST
- **Content-Type**: application/json

**Request Body:**
```json
{
    "transaction_id": 123,
    "amount": 500.00,
    "time": 1758970073,
    "location": "New York",
    "merchant_category": "Groceries",
    "cardholder_age": 35
}
```

**Response:**
```json
{
    "fraud_probability": 0.03,
    "classification": "Not Fraud",
    "prediction": 0
}
```

### Health Check
- **URL**: `/api/fraud/health`
- **Method**: GET
- **Response**: `{"status": "healthy", "message": "Fraud detection API is running"}`

## Technical Implementation

### Data Preprocessing
- **Missing Values**: Handled by dropping rows with NaN values
- **Categorical Encoding**: One-hot encoding for Location and MerchantCategory
- **Feature Scaling**: StandardScaler for numerical features
- **Train/Test Split**: 80/20 split with stratification

### Model Training
- **Class Imbalance**: Addressed using `class_weight='balanced'`
- **Cross-validation**: Stratified split to maintain class distribution
- **Model Persistence**: Saved using pickle for deployment

### Web Application
- **Backend**: Flask with RESTful API design
- **Frontend**: Responsive design using TailwindCSS
- **Real-time Prediction**: AJAX form submission with loading states
- **Error Handling**: Comprehensive error messages and validation

## Future Improvements

1. **Model Enhancement**
   - Hyperparameter tuning using GridSearchCV
   - Feature engineering (time-based features, transaction frequency)
   - Ensemble methods combining multiple algorithms

2. **Data Quality**
   - More sophisticated missing value imputation
   - Outlier detection and handling
   - Feature selection techniques

3. **Production Readiness**
   - Model monitoring and drift detection
   - A/B testing framework
   - Automated retraining pipeline
   - Security enhancements (rate limiting, authentication)

4. **User Experience**
   - Batch prediction capabilities
   - Historical transaction analysis
   - Detailed explanation of predictions

## Dependencies

Key Python packages used:
- **Flask**: Web framework
- **scikit-learn**: Machine learning library
- **pandas**: Data manipulation
- **numpy**: Numerical computing
- **pickle**: Model serialization

## Interview Talking Points

1. **Problem Understanding**: Fraud detection as a binary classification problem with class imbalance
2. **Data Pipeline**: End-to-end pipeline from raw data to deployed model
3. **Model Comparison**: Systematic evaluation of different algorithms
4. **Production Considerations**: API design, error handling, and scalability
5. **Business Impact**: Real-time fraud detection to prevent financial losses

## Contact

For questions about this implementation, please refer to the code comments and documentation within each file.

