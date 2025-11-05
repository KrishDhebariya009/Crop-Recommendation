from flask import Flask, render_template, request, flash
import joblib
import pandas as pd
import numpy as np
import json

app = Flask(__name__)
app.secret_key = 'your_secret_key'  

model_files = {
    'XGBoost': 'crop_model_XGBoost.pkl',
    'LightGBM': 'crop_model_LightGBM.pkl',
    'RandomForest': 'crop_model_RandomForest.pkl'
}

with open('mappings.json', 'r') as f:
    mappings = json.load(f)
region_map = {int(k): v for k, v in mappings['region_map'].items()}
soil_type_map = {int(k): v for k, v in mappings['soil_type_map'].items()}
source_map = {int(k): v for k, v in mappings['source_map'].items()}
season_map = {int(k): v for k, v in mappings['season_map'].items()}
crop_map = {int(k): v for k, v in mappings['crop_map'].items()}

df = pd.read_csv('cropRecommendation_finelML.csv')

def impute_missing(user_inputs, df):
    all_features = ['region', 'soil_type', 'ph_mean', 'organic_carbon_pct', 'available_n_kg_per_ha', 
                    'available_p_kg_per_ha', 'available_k_kg_per_ha', 'ec_ds_per_m', 'soil_moisture_pct', 
                    'source', 'irrigated_area_kha', 'rainfall_mm', 'tmin_c', 'tmax_c', 'tmean_c', 
                    'season', 'sowing_start', 'sowing_end', 'harvest_start', 'harvest_end']
    
    mandatory = ['region', 'season', 'soil_type', 'ph_mean', 'rainfall_mm']
    
    for key in mandatory:
        if user_inputs.get(key) is None:
            flash(f"Mandatory field {key} missing")
            return None
    
    # Create filter based on provided inputs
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

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        model_choice = request.form.get('model_choice')
        
        if model_choice not in model_files:
            flash("Invalid model choice")
            return render_template('index.html', region_map=region_map, season_map=season_map, 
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
        
        features = impute_missing(user_inputs, df)
        if features is None:
            return render_template('index.html', region_map=region_map, season_map=season_map, 
                                 soil_type_map=soil_type_map, source_map=source_map, model_options=model_files.keys())
        
        pred = model.predict(features)[0]
        probs = model.predict_proba(features)[0]
        top_indices = np.argsort(probs)[::-1][:3]
        top_crops = [(crop_map[i], round(probs[i] * 100, 2)) for i in top_indices]
        
        return render_template('result.html', top_crop=crop_map[pred], top_crops=top_crops, 
                             model_used=model_choice)
    
    return render_template('index.html', region_map=region_map, season_map=season_map, 
                         soil_type_map=soil_type_map, source_map=source_map, model_options=model_files.keys())

if __name__ == '__main__':
    app.run(debug=True)