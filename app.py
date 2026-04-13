import os
import json
import numpy as np
import joblib
import tensorflow as tf
from flask import Flask, render_template, request, jsonify
from geocode import geocode_location, fetch_live_weather

app = Flask(__name__)

# ── Paths ────────────────────────────────────────────────────────────
MODEL_PATH     = 'models/saved/best_model.keras'
SCALER_PATH    = 'models/saved/scaler.pkl'
META_PATH      = 'models/saved/meta.json'
THRESHOLD_PATH = 'models/saved/thresholds.json'

model, scaler, meta, thresholds = None, None, None, None

SEVERITY_INFO = {
    0: {'label': 'Low',       'color': '#22c55e', 'icon': '🟢', 'description': 'Minor impact on traffic'},
    1: {'label': 'Moderate',  'color': '#f59e0b', 'icon': '🟡', 'description': 'Moderate traffic impact'},
    2: {'label': 'High',      'color': '#f97316', 'icon': '🟠', 'description': 'Significant traffic delay'},
    3: {'label': 'Very High', 'color': '#ef4444', 'icon': '🔴', 'description': 'Major road disruption'},
}


# ════════════════════════════════════════════════════════════════════
#  LOAD MODEL & ARTIFACTS
# ════════════════════════════════════════════════════════════════════
def load_artifacts():
    global model, scaler, meta, thresholds

    path = MODEL_PATH
    if not os.path.exists(path):
        path = path.replace('.keras', '.h5')

    if not os.path.exists(path):
        print("[WARN] Model not found. Run train.py first.")
        return

    model  = tf.keras.models.load_model(path)
    scaler = joblib.load(SCALER_PATH)

    with open(META_PATH) as f:
        meta = json.load(f)

    if os.path.exists(THRESHOLD_PATH):
        with open(THRESHOLD_PATH) as f:
            td = json.load(f)
        thresholds = np.array(td['thresholds'])
        print(f"[INFO] Loaded tuned thresholds: {thresholds}")
    else:
        n = meta.get('num_classes', 4)
        thresholds = np.full(n, 1.0 / n)
        print("[WARN] thresholds.json not found — using uniform thresholds.")

    print(f"[INFO] Model loaded from {path}")


load_artifacts()


# ════════════════════════════════════════════════════════════════════
#  HELPER: apply thresholds
# ════════════════════════════════════════════════════════════════════
def apply_thresholds(probs, thresh):
    return int(np.argmax(probs - thresh))


# ════════════════════════════════════════════════════════════════════
#  PAGE ROUTES
# ════════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    metrics = {}
    if os.path.exists('models/saved/metrics.json'):
        with open('models/saved/metrics.json') as f:
            metrics = json.load(f)
    return render_template('index.html', metrics=metrics)


@app.route('/predict')
def predict_page():
    return render_template('predict.html')


@app.route('/route')                  # ← THE ROUTE PAGE
def route_page():
    return render_template('route.html')


@app.route('/heatmap')
def heatmap_page():
    return render_template('heatmap.html')


@app.route('/results')
def results_page():
    return render_template('result.html')


# ════════════════════════════════════════════════════════════════════
#  API: PREDICT
# ════════════════════════════════════════════════════════════════════

@app.route('/api/predict', methods=['POST'])
def api_predict():
    if model is None:
        return jsonify({'error': 'Model not loaded. Run train.py first.'}), 500

    try:
        data = request.get_json()

        features = [
            float(data.get('temperature',    65)),
            float(data.get('wind_chill',     60)),
            float(data.get('humidity',       60)),
            float(data.get('pressure',       29.9)),
            float(data.get('visibility',     10)),
            float(data.get('wind_speed',     8)),
            float(data.get('precipitation',  0)),
            int(data.get('amenity',          0)),
            int(data.get('bump',             0)),
            int(data.get('crossing',         0)),
            int(data.get('give_way',         0)),
            int(data.get('junction',         0)),
            int(data.get('no_exit',          0)),
            int(data.get('railway',          0)),
            int(data.get('roundabout',       0)),
            int(data.get('station',          0)),
            int(data.get('stop',             0)),
            int(data.get('traffic_calming',  0)),
            int(data.get('traffic_signal',   0)),
            int(data.get('turning_loop',     0)),
            float(data.get('latitude',       37.0)),
            float(data.get('longitude',     -95.0)),
            float(data.get('distance',       0.5)),
            int(data.get('hour',             12)),
            int(data.get('day_of_week',      2)),
            int(data.get('month',            6)),
            int(data.get('is_weekend',       0)),
            int(data.get('is_rush_hour',     0)),
        ]

        X = np.array(features).reshape(1, -1)

        # Safety check
        expected = scaler.n_features_in_
        if X.shape[1] != expected:
            return jsonify({'error': f'Feature mismatch: got {X.shape[1]}, expected {expected}'}), 400

        X_scaled = scaler.transform(X)

        # Reshape to 3-D for model
        time_steps = meta['time_steps']
        n_feat     = meta['n_features']
        n_total    = time_steps * n_feat

        if X_scaled.shape[1] < n_total:
            X_scaled = np.pad(X_scaled, ((0, 0), (0, n_total - X_scaled.shape[1])))
        elif X_scaled.shape[1] > n_total:
            X_scaled = X_scaled[:, :n_total]

        X_3d  = X_scaled.reshape(1, time_steps, n_feat)
        probs = model.predict(X_3d, verbose=0)[0]

        # Use tuned thresholds
        pred_class = apply_thresholds(probs, thresholds)
        confidence = round(float(probs[pred_class]) * 100, 1)

        sev    = SEVERITY_INFO.get(pred_class, SEVERITY_INFO[1])
        labels = ['Low', 'Moderate', 'High', 'Very High']
        prob_dict = {
            lbl: round(float(probs[i]) * 100, 1) if i < len(probs) else 0.0
            for i, lbl in enumerate(labels)
        }

        return jsonify({
            'prediction':    pred_class,
            'severity':      sev['label'],
            'color':         sev['color'],
            'icon':          sev['icon'],
            'description':   sev['description'],
            'confidence':    confidence,
            'probabilities': prob_dict,
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400


# ════════════════════════════════════════════════════════════════════
#  API: GEOCODE
# ════════════════════════════════════════════════════════════════════

@app.route('/api/geocode', methods=['POST'])
def api_geocode():
    data     = request.get_json()
    location = data.get('location', '').strip()
    if not location:
        return jsonify({'error': 'Location name is required.'}), 400
    try:
        return jsonify(geocode_location(location))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400


# ════════════════════════════════════════════════════════════════════
#  API: WEATHER
# ════════════════════════════════════════════════════════════════════

@app.route('/api/weather', methods=['POST'])
def api_weather():
    data = request.get_json()
    lat  = data.get('lat')
    lng  = data.get('lng')
    if lat is None or lng is None:
        return jsonify({'error': 'lat and lng are required.'}), 400
    try:
        return jsonify(fetch_live_weather(float(lat), float(lng)))
    except ValueError as e:
        return jsonify({'error': str(e)}), 400


# ════════════════════════════════════════════════════════════════════
#  RUN
# ════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    app.run(debug=True, port=5000)