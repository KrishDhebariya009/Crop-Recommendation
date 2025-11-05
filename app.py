from flask import Flask, render_template, request, flash, redirect, url_for
import joblib
import pandas as pd
import numpy as np
import json
from scipy.spatial.distance import cdist
import os

app = Flask(__name__)
app.secret_key = 'your_secret_key'


CROP_MODELS_DIR = os.path.join("models")
CROP_MAPPING_FILE = os.path.join("mappings", "crop_mappings.json")
CROP_DATA_CSV = os.path.join("data", "cropRecommendation_finelML.csv")

SELL_MODELS_DIR = os.path.join("models")
SELL_MAPPING_FILE = os.path.join("mappings", "selling_mappings.json")
SELL_DATA_CSV = os.path.join("data", "selling_recommendation_ML.csv")

model_files = {
    'XGBoost': os.path.join(CROP_MODELS_DIR, 'crop_model_XGBoost.pkl'),
    'LightGBM': os.path.join(CROP_MODELS_DIR, 'crop_model_LightGBM.pkl'),
    'RandomForest': os.path.join(CROP_MODELS_DIR, 'crop_model_RandomForest.pkl')
}


with open(CROP_MAPPING_FILE, 'r') as f:
    crop_mappings = json.load(f)

region_map = {int(k): v for k, v in crop_mappings['region_map'].items()}
soil_type_map = {int(k): v for k, v in crop_mappings['soil_type_map'].items()}
source_map = {int(k): v for k, v in crop_mappings['source_map'].items()}
season_map = {int(k): v for k, v in crop_mappings['season_map'].items()}
crop_map = {int(k): v for k, v in crop_mappings['crop_map'].items()}


CROP_IMAGES = {
    "bajra (pearl millet)": "bajra_pearl_millet.jpg",
    "chickpea (gram)": "chickpea_gram.jpg",
    "cotton": "cotton.jpg",
    "cucumber": "cucumber.jpg",
    "groundnut": "groundnut.jpg",
    "jute": "jute.jpg",
    "maize": "maize.jpg",
    "moong": "moong.jpg",
    "mustard": "mustard.jpg",
    "onion": "onion.jpg",
    "pigeonpea (arhar)": "pigeonpea_arhar.jpg",
    "potato": "potato.jpg",
    "rice (paddy)": "rice_paddy.jpg",
    "sorghum (jowar)": "sorghum_jowar.jpg",
    "soybean": "soybean.jpg",
    "sugarcane": "sugarcane.jpg",
    "tomato": "tomato.jpg",
    "urad": "urad.jpg",
    "watermelon": "watermelon.jpg",
}

df_crop = pd.read_csv(CROP_DATA_CSV)

def impute_missing_crop(user_inputs, df):
    all_features = ['region', 'soil_type', 'ph_mean', 'organic_carbon_pct', 'available_n_kg_per_ha',
                    'available_p_kg_per_ha', 'available_k_kg_per_ha', 'ec_ds_per_m', 'soil_moisture_pct',
                    'source', 'irrigated_area_kha', 'rainfall_mm', 'tmin_c', 'tmax_c', 'tmean_c',
                    'season', 'sowing_start', 'sowing_end', 'harvest_start', 'harvest_end']

    mandatory = ['region', 'season', 'soil_type', 'ph_mean', 'rainfall_mm']

    for key in mandatory:
        if user_inputs.get(key) is None:
            flash(f"Mandatory field {key} missing")
            return None

    filter_conditions = []
    for key, value in user_inputs.items():
        if value is not None:
            if key in ['ph_mean', 'rainfall_mm', 'organic_carbon_pct', 'available_n_kg_per_ha',
                       'available_p_kg_per_ha', 'available_k_kg_per_ha', 'ec_ds_per_m',
                       'soil_moisture_pct', 'irrigated_area_kha', 'tmin_c', 'tmax_c',
                       'tmean_c', 'sowing_start', 'sowing_end', 'harvest_start', 'harvest_end']:
                tolerance = 0.5 if key == 'ph_mean' else 50 if key == 'rainfall_mm' else 0.1
                filter_conditions.append((df[key] >= float(value) - tolerance) &
                                         (df[key] <= float(value) + tolerance))
            else:
                filter_conditions.append(df[key] == int(value))

    filtered_df = df
    if filter_conditions:
        filtered_df = df[np.logical_and.reduce(filter_conditions)]

    if filtered_df.empty:
        filter_conditions = [cond for cond, key in zip(filter_conditions, user_inputs.keys())
                           if key in ['region', 'season', 'soil_type', 'source']]
        filtered_df = df[np.logical_and.reduce(filter_conditions)] if filter_conditions else df

    features = []
    for feature in all_features:
        if feature in user_inputs and user_inputs[feature] is not None:
            features.append(float(user_inputs[feature]))
        else:
            mode_val = filtered_df[feature].mode()[0] if not filtered_df[feature].mode().empty else df[feature].mode()[0]
            features.append(float(mode_val))

    return np.array(features).reshape(1, -1)


rf_model = joblib.load(os.path.join(SELL_MODELS_DIR, 'random_forest_model.pkl'))
xgb_model = joblib.load(os.path.join(SELL_MODELS_DIR, 'xgboost_model.pkl'))
lgb_model = joblib.load(os.path.join(SELL_MODELS_DIR, 'lightgbm_model.pkl'))

selling_models = {
    'random_forest': rf_model,
    'xgboost': xgb_model,
    'lightgbm': lgb_model
}

feature_cols = ['year', 'state', 'crop', 'season', 'production_quintals',
                'harvest_month', 'avg_price_rs_per_quintal',
                'arrival_quintals_at_harvest', 'msp_rs_per_quintal',
                'fest_demand_weight', 'seasonal_rainfall_mm',
                'max_storage_days', 'recommended_storage']

mandatory_cols = ['crop', 'state', 'harvest_month', 'msp_rs_per_quintal']

num_cols_for_impute = ['harvest_month', 'msp_rs_per_quintal', 'year', 'production_quintals',
                       'avg_price_rs_per_quintal', 'arrival_quintals_at_harvest',
                       'fest_demand_weight', 'seasonal_rainfall_mm', 'max_storage_days']

cat_cols = ['state', 'crop', 'season', 'recommended_storage']
cat_cols_for_impute = ['crop', 'state']

with open(SELL_MAPPING_FILE, 'r') as f:
    sell_mappings = json.load(f)

reverse_mappings = {}
for col, mapping in sell_mappings.items():
    reverse_mappings[col] = {v.lower(): int(k) for k, v in mapping.items()}

df_modeling = pd.read_csv(SELL_DATA_CSV)
if 'Unnamed: 0' in df_modeling.columns:
    df_modeling = df_modeling.drop(columns=['Unnamed: 0'])

for col in feature_cols:
    if col not in df_modeling.columns:
        df_modeling[col] = np.nan


@app.route('/')
def home():
    return render_template('home.html')

@app.route('/crop', methods=['GET', 'POST'])
def crop_index():
    if request.method == 'POST':
        model_choice = request.form.get('model_choice')

        if model_choice not in model_files:
            flash("Invalid model choice")
            return render_template('crop/index.html', region_map=region_map, season_map=season_map,
                                   soil_type_map=soil_type_map, source_map=source_map, model_options=model_files.keys())

        model = joblib.load(model_files[model_choice])

        user_inputs = {
            'region': request.form.get('region', type=int),
            'season': request.form.get('season', type=int),
            'soil_type': request.form.get('soil_type', type=int),
            'ph_mean': request.form.get('ph_mean', type=float),
            'rainfall_mm': request.form.get('rainfall_mm', type=float),
            'organic_carbon_pct': request.form.get('organic_carbon_pct', type=float),
            'available_n_kg_per_ha': request.form.get('available_n_kg_per_ha', type=float),
            'available_p_kg_per_ha': request.form.get('available_p_kg_per_ha', type=float),
            'available_k_kg_per_ha': request.form.get('available_k_kg_per_ha', type=float),
            'ec_ds_per_m': request.form.get('ec_ds_per_m', type=float),
            'soil_moisture_pct': request.form.get('soil_moisture_pct', type=float),
            'source': request.form.get('source', type=int),
            'irrigated_area_kha': request.form.get('irrigated_area_kha', type=float),
            'tmin_c': request.form.get('tmin_c', type=float),
            'tmax_c': request.form.get('tmax_c', type=float),
            'tmean_c': request.form.get('tmean_c', type=float),
            'sowing_start': request.form.get('sowing_start', type=float),
            'sowing_end': request.form.get('sowing_end', type=float),
            'harvest_start': request.form.get('harvest_start', type=float),
            'harvest_end': request.form.get('harvest_end', type=float)
        }

        features = impute_missing_crop(user_inputs, df_crop)
        if features is None:
            return render_template('crop/index.html', region_map=region_map, season_map=season_map,
                                   soil_type_map=soil_type_map, source_map=source_map, model_options=model_files.keys())

        pred = model.predict(features)[0]
        probs = model.predict_proba(features)[0]
        top_indices = np.argsort(probs)[::-1][:3]
        top_crops = [(crop_map[i], round(probs[i] * 100, 2)) for i in top_indices]

        top_crop_name = crop_map[pred]
        top_crop_img = CROP_IMAGES.get(top_crop_name.lower(), "default.jpg")
        top_crops_with_img = [(name, prob, CROP_IMAGES.get(name.lower(), "default.jpg")) for name, prob in top_crops]

        return render_template('crop/result.html',
                               top_crop=top_crop_name,
                               top_crop_img=top_crop_img,
                               top_crops=top_crops_with_img,
                               model_used=model_choice)

    return render_template('crop/index.html', region_map=region_map, season_map=season_map,
                           soil_type_map=soil_type_map, source_map=source_map, model_options=model_files.keys())

@app.route('/sell', methods=['GET', 'POST'])
def sell_index():
    prediction = None
    error = None

    if request.method == 'POST':
        try:
            selected_model = request.form.get('model')
            if not selected_model or selected_model not in selling_models:
                error = 'Please select a valid model (random_forest, xgboost, lightgbm).'
                return render_template('sell/index.html', prediction=prediction, error=error, mappings=sell_mappings)

            input_data = {}
            for col in mandatory_cols:
                value = request.form.get(col)
                if not value:
                    error = f'Missing mandatory value for {col}.'
                    return render_template('sell/index.html', prediction=prediction, error=error, mappings=sell_mappings)

                if col in reverse_mappings:
                    value_lower = value.lower()
                    if value_lower in reverse_mappings[col]:
                        input_data[col] = reverse_mappings[col][value_lower]
                    else:
                        error = f'Invalid value for {col}: {value}.'
                        return render_template('sell/index.html', prediction=prediction, error=error, mappings=sell_mappings)
                else:
                    try:
                        input_data[col] = float(value)
                    except ValueError:
                        error = f'Invalid numeric value for {col}: {value}.'
                        return render_template('sell/index.html', prediction=prediction, error=error, mappings=sell_mappings)

            year = request.form.get('year')
            if year:
                try:
                    input_data['year'] = float(year)
                except ValueError:
                    error = f'Invalid numeric value for year: {year}.'
                    return render_template('sell/index.html', prediction=prediction, error=error, mappings=sell_mappings)
            else:
                input_data['year'] = 2025

            for col in [c for c in feature_cols if c not in mandatory_cols and c != 'year']:
                value = request.form.get(col)
                if value:
                    if col in reverse_mappings:
                        value_lower = value.lower()
                        if value_lower in reverse_mappings[col]:
                            input_data[col] = reverse_mappings[col][value_lower]
                        else:
                            error = f'Invalid value for {col}: {value}.'
                            return render_template('sell/index.html', prediction=prediction, error=error, mappings=sell_mappings)
                    else:
                        try:
                            input_data[col] = float(value)
                        except ValueError:
                            error = f'Invalid numeric value for {col}: {value}.'
                            return render_template('sell/index.html', prediction=prediction, error=error, mappings=sell_mappings)

            df_encoded = pd.get_dummies(df_modeling, columns=cat_cols_for_impute, drop_first=True)
            input_encoded = pd.DataFrame([input_data])
            input_encoded = pd.get_dummies(input_encoded, columns=cat_cols_for_impute, drop_first=True)
            for col in df_encoded.columns:
                if col not in input_encoded.columns:
                    input_encoded[col] = 0

            def normalize(df_, cols):
                for col in cols:
                    if col in df_.columns:
                        min_v = df_[col].min()
                        max_v = df_[col].max()
                        if max_v > min_v:
                            df_[col] = (df_[col] - min_v) / (max_v - min_v)
                        else:
                            df_[col] = 0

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
                        imputed_value = round(imputed_value)
                    input_data[col] = imputed_value

            input_df = pd.DataFrame([input_data], columns=feature_cols)

            model = selling_models[selected_model]
            pred = int(np.round(model.predict(input_df)[0]))

            recommended_action = "sell now" if pred == 0 else f"wait {pred} months"

            storage_encoded = int(round(input_data.get('recommended_storage', 0)))
            storage_recommendation = sell_mappings['recommended_storage'].get(str(storage_encoded), "Not specified")

            current_price = input_data.get('avg_price_rs_per_quintal', df_modeling['avg_price_rs_per_quintal'].mean())
            future_price = df_modeling[df_modeling['months_to_wait'] == pred]['best_sell_price_rs_per_quintal'].mean() if pred in df_modeling['months_to_wait'].values else df_modeling['best_sell_price_rs_per_quintal'].mean()
            price_increase = ((future_price - current_price) / current_price * 100) if current_price > 0 else 0
            price_increase = max(0, min(price_increase, 50))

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

            return render_template('sell/result.html', recommended_action=recommended_action, storage_recommendation=storage_recommendation, explanation=explanation)


        except Exception as e:
            error = f'Error: {str(e)}'

    return render_template('sell/index.html', prediction=prediction, error=error, mappings=sell_mappings)

#MAKE SURE ONLY ONE OF THIS IS ENABLE
#1. to run without docker
if __name__ == '__main__':
    app.run(debug=True)

#2. to run with docker 
# if __name__ == "__main__":
#     app.run(host="0.0.0.0", port=5000, debug=True)
