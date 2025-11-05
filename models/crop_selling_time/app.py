from flask import Flask, request, render_template
import joblib
import pandas as pd
import numpy as np
import json
from scipy.spatial.distance import cdist

app = Flask(__name__)

# Load models
rf_model = joblib.load('random_forest_model.pkl')
xgb_model = joblib.load('xgboost_model.pkl')
lgb_model = joblib.load('lightgbm_model.pkl')

# Model dictionary
models = {
    'random_forest': rf_model,
    'xgboost': xgb_model,
    'lightgbm': lgb_model
}

# Define feature columns first
feature_cols = ['year', 'state', 'crop', 'season', 'production_quintals', 
                'harvest_month', 'avg_price_rs_per_quintal', 
                'arrival_quintals_at_harvest', 'msp_rs_per_quintal', 
                'fest_demand_weight', 'seasonal_rainfall_mm', 
                'max_storage_days', 'recommended_storage']

# Features for similarity (mandatory)
mandatory_cols = ['crop', 'state', 'harvest_month', 'msp_rs_per_quintal']

# Numeric columns for normalization in imputation
num_cols_for_impute = ['harvest_month', 'msp_rs_per_quintal', 'year', 'production_quintals', 
                       'avg_price_rs_per_quintal', 'arrival_quintals_at_harvest', 
                       'fest_demand_weight', 'seasonal_rainfall_mm', 'max_storage_days']

# Categorical columns
cat_cols = ['state', 'crop', 'season', 'recommended_storage']

# Categorical columns for one-hot in imputation
cat_cols_for_impute = ['crop', 'state']

# Load mapping.json
with open('mapping.json', 'r') as f:
    mappings = json.load(f)

# Reverse mappings for encoding (string to int)
reverse_mappings = {}
for col, mapping in mappings.items():
    reverse_mappings[col] = {v.lower(): k for k, v in mapping.items()}  # Lowercase for case-insensitivity

# Load the modeling dataset for imputation and price data
df_modeling = pd.read_csv('selling_recommendation_ML.csv')
if 'Unnamed: 0' in df_modeling.columns:
    df_modeling = df_modeling.drop(columns=['Unnamed: 0'])

# Ensure df_modeling has all feature_cols
for col in feature_cols:
    if col not in df_modeling.columns:
        df_modeling[col] = np.nan  # Add missing columns if needed

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error = None
    
    if request.method == 'POST':
        try:
            # Get form data
            selected_model = request.form.get('model')
            if not selected_model or selected_model not in models:
                error = 'Please select a valid model (random_forest, xgboost, lightgbm).'
                return render_template('index.html', prediction=prediction, error=error, mappings=mappings)
            
            # Collect mandatory inputs
            input_data = {}
            for col in mandatory_cols:
                value = request.form.get(col)
                if not value:
                    error = f'Missing mandatory value for {col}.'
                    return render_template('index.html', prediction=prediction, error=error, mappings=mappings)
                
                if col in reverse_mappings:
                    value_lower = value.lower()
                    if value_lower in reverse_mappings[col]:
                        input_data[col] = reverse_mappings[col][value_lower]
                    else:
                        error = f'Invalid value for {col}: {value}.'
                        return render_template('index.html', prediction=prediction, error=error, mappings=mappings)
                else:
                    try:
                        input_data[col] = float(value)
                    except ValueError:
                        error = f'Invalid numeric value for {col}: {value}.'
                        return render_template('index.html', prediction=prediction, error=error, mappings=mappings)
            
            # Get year (optional, default to 2025)
            year = request.form.get('year')
            if year:
                try:
                    input_data['year'] = float(year)
                except ValueError:
                    error = f'Invalid numeric value for year: {year}.'
                    return render_template('index.html', prediction=prediction, error=error, mappings=mappings)
            else:
                input_data['year'] = 2025
            
            # Collect optional inputs
            for col in [c for c in feature_cols if c not in mandatory_cols and c != 'year']:
                value = request.form.get(col)
                if value:
                    if col in reverse_mappings:
                        value_lower = value.lower()
                        if value_lower in reverse_mappings[col]:
                            input_data[col] = reverse_mappings[col][value_lower]
                        else:
                            error = f'Invalid value for {col}: {value}.'
                            return render_template('index.html', prediction=prediction, error=error, mappings=mappings)
                    else:
                        try:
                            input_data[col] = float(value)
                        except ValueError:
                            error = f'Invalid numeric value for {col}: {value}.'
                            return render_template('index.html', prediction=prediction, error=error, mappings=mappings)
            
            # Impute missing features using k-NN
            df_encoded = pd.get_dummies(df_modeling, columns=cat_cols_for_impute, drop_first=True)
            input_encoded = pd.DataFrame([input_data])
            input_encoded = pd.get_dummies(input_encoded, columns=cat_cols_for_impute, drop_first=True)
            
            # Align columns with df_encoded
            for col in df_encoded.columns:
                if col not in input_encoded.columns:
                    input_encoded[col] = 0
            
            def normalize(df, cols):
                for col in cols:
                    if col in df.columns:
                        min_v = df[col].min()
                        max_v = df[col].max()
                        if max_v > min_v:
                            df[col] = (df[col] - min_v) / (max_v - min_v)
                        else:
                            df[col] = 0
            
            normalize(df_encoded, num_cols_for_impute)
            normalize(input_encoded, num_cols_for_impute)
            
            feature_cols_impute = [col for col in df_encoded.columns if col in num_cols_for_impute or col in df_encoded.columns]
            
            k = 5
            X_all = df_encoded[feature_cols_impute].values.astype(float)
            X_input = input_encoded[feature_cols_impute].values.astype(float)
            dists = cdist(X_input, X_all, metric='euclidean')[0]
            nearest_idx = np.argsort(dists)[:k]
            
            missing_cols = [col for col in feature_cols if col not in input_data]
            for col in missing_cols:
                if col in df_modeling.columns:
                    imputed_value = df_modeling.iloc[nearest_idx][col].mean()
                    if col in cat_cols:
                        imputed_value = round(imputed_value)  # Round categorical to nearest int
                    input_data[col] = imputed_value
            
            # Create input_df with all features
            input_df = pd.DataFrame([input_data], columns=feature_cols)
            
            # Predict
            model = models[selected_model]
            pred = int(np.round(model.predict(input_df)[0]))
            
            # Generate full output
            recommended_action = "sell now" if pred == 0 else f"wait {pred} months"
            
            # Storage recommendation (decode imputed value)
            storage_encoded = int(round(input_data.get('recommended_storage', 0)))
            storage_recommendation = mappings['recommended_storage'].get(str(storage_encoded), "Not specified")
            
            # Short explanation with percentage estimate
            current_price = input_data.get('avg_price_rs_per_quintal', df_modeling['avg_price_rs_per_quintal'].mean())
            future_price = df_modeling[df_modeling['months_to_wait'] == pred]['best_sell_price_rs_per_quintal'].mean() if pred in df_modeling['months_to_wait'].values else df_modeling['best_sell_price_rs_per_quintal'].mean()
            price_increase = ((future_price - current_price) / current_price * 100) if current_price > 0 else 0
            price_increase = max(0, min(price_increase, 50))  # Cap at 50% for realism
            
            explanation_parts = []
            if input_data.get('fest_demand_weight', 0) > 1:
                explanation_parts.append("festival demand")
            if input_data.get('arrival_quintals_at_harvest', df_modeling['arrival_quintals_at_harvest'].mean()) < df_modeling['arrival_quintals_at_harvest'].mean():
                explanation_parts.append("low arrivals")
            if input_data.get('msp_rs_per_quintal', 0) > input_data.get('avg_price_rs_per_quintal', 0):
                explanation_parts.append("MSP support")
            if price_increase > 5:
                explanation_parts.append("price trend")
            
            explanation = f"expected price ↑ by {price_increase:.0f}% due to {' + '.join(explanation_parts) if explanation_parts else 'market conditions'}" if explanation_parts else "based on market conditions"
            
            # Render result.html with full output
            return render_template('result.html', recommended_action=recommended_action, storage_recommendation=storage_recommendation, explanation=explanation)
            
        except Exception as e:
            error = f'Error: {str(e)}'
    
    return render_template('index.html', prediction=prediction, error=error, mappings=mappings)

if __name__ == '__main__':
    app.run(debug=True)