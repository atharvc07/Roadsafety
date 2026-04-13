# 🚦 AccidentAI — Traffic Accident Risk Prediction System

A deep learning system that predicts road accident risk using a hybrid **CNN + BiLSTM + GRU** model trained on the US Accidents dataset. Features an interactive web interface with live weather integration, route risk analysis, and city-wide risk heatmaps.

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Step 1 — Clone the Repository](#-step-1--clone-the-repository)
- [Step 2 — Download the Dataset](#-step-2--download-the-dataset)
- [Step 3 — Set Up Python Environment](#-step-3--set-up-python-environment)
- [Step 4 — Install Dependencies](#-step-4--install-dependencies)
- [Step 5 — Train the Model](#-step-5--train-the-model)
- [Step 6 — Run the Web App](#-step-6--run-the-web-app)
- [Pushing to GitHub](#-pushing-to-github)
- [Pages & Features Guide](#-pages--features-guide)
- [How the Model Works](#-how-the-model-works)
- [API Endpoints](#-api-endpoints)
- [Troubleshooting](#-troubleshooting)
- [Tech Stack](#-tech-stack)

---

## 🎯 Project Overview

AccidentAI predicts the **severity of traffic accidents** (Low / Moderate / High / Very High) by analysing:

- 🌤️ Real-time weather conditions (fetched automatically)
- 🛣️ Road infrastructure features (junctions, signals, crossings…)
- 📍 Geographic coordinates
- ⏰ Time of day, day of week, rush hour flags

The model is trained using **SMOTE** to fix class imbalance and **threshold tuning** to ensure all four severity classes are actually predicted.

---

## ✨ Features

| Page | Description |
|---|---|
| **Home** | Project overview, model architecture, accuracy metrics |
| **Predict** | Search any US location → live weather auto-fills → get instant risk prediction |
| **Route Risk** | Enter start + end point → real road route fetched → colour-coded risk map |
| **Heatmap** | Search any US city → risk pins plotted across the entire city |
| **Results** | Training history, confusion matrix, feature distribution charts |

---

## 📁 Project Structure

```
AccidentAI/
│
├── data/                          ← Put US_Accidents.csv here (NOT pushed to GitHub)
│
├── models/
│   └── saved/                     ← Auto-created after training
│       ├── best_model.keras       ← Trained model weights
│       ├── scaler.pkl             ← Feature scaler
│       ├── meta.json              ← Model metadata
│       ├── thresholds.json        ← Tuned decision thresholds
│       └── metrics.json           ← Accuracy & F1 scores
│
├── static/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── main.js
│   └── results/                   ← Auto-created training plots
│       ├── training_history.png
│       ├── confusion_matrix.png
│       ├── class_distribution.png
│       └── feature_groups.png
│
├── templates/
│   ├── index.html                 ← Home page
│   ├── predict.html               ← Single-point prediction
│   ├── route.html                 ← Route risk analyser
│   ├── heatmap.html               ← City risk heatmap
│   └── result.html                ← Training results
│
├── app.py                         ← Flask web application
├── preprocess.py                  ← Data cleaning & feature engineering
├── model.py                       ← CNN + BiLSTM + GRU architecture
├── train.py                       ← Training script (SMOTE + threshold tuning)
├── geocode.py                     ← Free geocoding & live weather
├── requirements.txt               ← Python dependencies
├── .gitignore                     ← Excludes dataset, model weights, venv
└── README.md
```

---

## 🔧 Prerequisites

Make sure you have the following installed before starting:

| Tool | Version | Check |
|---|---|---|
| Python | 3.9 – 3.11 | `python --version` |
| pip | Latest | `pip --version` |
| Git | Any | `git --version` |
| Node.js (optional) | 16+ | Only needed if editing JS |

> ⚠️ **Windows users:** TensorFlow does not support GPU on native Windows for TF ≥ 2.11. Training will run on CPU which is slower but works fine. For GPU support use WSL2.

---

## 📥 Step 1 — Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/AccidentAI.git
cd AccidentAI
```

---

## 📊 Step 2 — Download the Dataset

> The dataset is **~2.8 GB** and is excluded from this repository via `.gitignore`. You must download it manually.

### Instructions

1. Go to Kaggle: [https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents](https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents)

2. Create a free Kaggle account if you don't have one

3. Click the **Download** button (you may need to accept the dataset terms)

4. Unzip the downloaded file — you will get a file named something like:
   ```
   US_Accidents_March23.csv
   ```

5. **Rename it to exactly** `US_Accidents.csv`

6. Place it inside the `data/` folder:
   ```
   AccidentAI/
   └── data/
       └── US_Accidents.csv    ← must be exactly this name and location
   ```

### Verify the file

```bash
# Should show around 2800–3000 MB
ls -lh data/US_Accidents.csv
```

---

## 🐍 Step 3 — Set Up Python Environment

It is strongly recommended to use a **virtual environment** to avoid conflicts with other Python projects.

### Windows (PowerShell)

```powershell
python -m venv venv
venv\Scripts\activate
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt, confirming the environment is active.

---

## 📦 Step 4 — Install Dependencies

With your virtual environment active, run:

```bash
pip install -r requirements.txt
```

This installs all required packages. The full list is:

| Package | Purpose |
|---|---|
| `tensorflow` | CNN + BiLSTM + GRU model |
| `scikit-learn` | Preprocessing, metrics, class weights |
| `imbalanced-learn` | SMOTE oversampling for class balance |
| `pandas` | CSV loading and data manipulation |
| `numpy` | Numerical operations |
| `joblib` | Saving and loading the scaler |
| `matplotlib` | Training plots |
| `seaborn` | Confusion matrix heatmap |
| `plotly` | Interactive charts on results page |
| `flask` | Web server |
| `requests` | Live weather and routing API calls |
| `geopy` | Geocoding helper |

> ⏱️ Installation may take 3–5 minutes due to TensorFlow being large (~500 MB).

### Verify installation

```bash
python -c "import tensorflow as tf; print('TF version:', tf.__version__)"
python -c "import flask; print('Flask version:', flask.__version__)"
```

---

## 🧠 Step 5 — Train the Model

> ⏱️ Training takes **20–60 minutes** on CPU. On GPU it takes ~5 minutes.

```bash
python train.py
```

### What happens during training

```
[STEP 1/5]  Load & clean 500,000 rows from the dataset
[STEP 2/5]  Apply SMOTE to balance all 4 severity classes
[STEP 3/5]  Build CNN + BiLSTM + GRU model (~218K parameters)
[STEP 4/5]  Train for up to 60 epochs with early stopping
[STEP 5/5]  Tune per-class decision thresholds (maximises Macro F1)
```

### Output files created

```
models/saved/
├── best_model.keras      ← Best weights during training
├── scaler.pkl            ← StandardScaler fitted on training data
├── meta.json             ← time_steps, n_features, num_classes
├── thresholds.json       ← Tuned per-class probability thresholds
└── metrics.json          ← Final accuracy and F1 score

static/results/
├── training_history.png  ← Accuracy & loss curves
├── confusion_matrix.png  ← Prediction breakdown per class
├── class_distribution.png ← Before/after SMOTE comparison
└── feature_groups.png    ← Feature category counts
```

### Expected results

```
Test Accuracy  : ~65–75%
Macro F1 Score : ~0.55–0.70  (key metric — averages across all 4 classes equally)
```

> 📌 Macro F1 is more meaningful than accuracy here because the dataset is imbalanced. A model that only predicts "Moderate" would get 75% accuracy but 0.25 F1.

---

## 🚀 Step 6 — Run the Web App

```bash
python app.py
```

You should see:

```
[INFO] Model loaded from models/saved/best_model.keras
[INFO] Loaded tuned thresholds: [0.15, 0.45, 0.30, 0.10]
 * Running on http://127.0.0.1:5000
```

Open your browser and go to:

```
http://127.0.0.1:5000
```

### Available pages

| URL | Page |
|---|---|
| `http://127.0.0.1:5000/` | Home |
| `http://127.0.0.1:5000/predict` | Risk Prediction |
| `http://127.0.0.1:5000/route` | Route Risk Analyser |
| `http://127.0.0.1:5000/heatmap` | City Risk Heatmap |
| `http://127.0.0.1:5000/results` | Training Results |

To stop the server press `Ctrl + C`.

---

## 🐙 Pushing to GitHub

### First time setup

#### 1. Create a `.gitignore` file

Create a file named `.gitignore` in the root of your project with this content:

```gitignore
# Dataset — too large for GitHub (2.8 GB)
data/
data/*.csv

# Trained model files — regenerated by train.py
models/saved/*.keras
models/saved/*.h5
models/saved/*.pkl
models/saved/*.json

# Virtual environment
venv/
.venv/
env/

# Python cache
__pycache__/
*.pyc
*.pyo
*.pyd
.Python

# Generated result images
static/results/*.png

# OS files
.DS_Store
Thumbs.db

# IDE files
.vscode/
.idea/
*.swp
```

#### 2. Create a new repository on GitHub

1. Go to [https://github.com/new](https://github.com/new)
2. Repository name: `AccidentAI` (or your preferred name)
3. Set to **Public** or **Private**
4. Do **NOT** tick "Add a README file" (you already have one)
5. Click **Create repository**

#### 3. Initialise and push

Run these commands in your project folder:

```bash
# Initialise git (only needed once)
git init

# Add your GitHub repository as remote
# Replace YOUR_USERNAME and YOUR_REPO_NAME with your actual values
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# Stage all files (gitignore will exclude the dataset automatically)
git add .

# Commit
git commit -m "Initial commit — AccidentAI traffic accident prediction system"

# Push to GitHub
git branch -M main
git push -u origin main
```

### Subsequent pushes (after making changes)

```bash
git add .
git commit -m "Describe what you changed"
git push
```

### Verify dataset is excluded

Before pushing, confirm the dataset is not being tracked:

```bash
git status
```

You should NOT see `data/US_Accidents.csv` in the output. If you do, run:

```bash
git rm --cached data/US_Accidents.csv
git commit -m "Remove accidentally tracked dataset"
```

---

## 📖 Pages & Features Guide

### 🔍 Predict Page (`/predict`)

1. Type any US location in the search box (e.g. `Las Vegas, Nevada`)
2. Click a suggestion — weather fills in automatically from Open-Meteo
3. Tick any relevant road features (junction, traffic signal, etc.)
4. Click **Predict Accident Risk**
5. See the severity result with a probability breakdown bar chart

### 🛣️ Route Risk Page (`/route`)

1. Type your **start point** (e.g. `Times Square, New York`)
2. Type your **end point** (e.g. `JFK Airport, New York`)
3. Click **Analyse Route**
4. The actual road route is fetched from **OSRM** (Open Source Routing Machine — free, no API key)
5. 20 points along the route are each run through the model
6. The route is drawn with colour-coded segments:
   - 🟢 Green = Low risk
   - 🟡 Yellow = Moderate risk
   - 🟠 Orange = High risk
   - 🔴 Red = Very High risk
7. Click any segment for a detailed risk popup

### 🗺️ Heatmap Page (`/heatmap`)

1. Type any US city (e.g. `Chicago, Illinois`)
2. Click a suggestion
3. Risk pins are placed across the city using the real city boundary from OpenStreetMap
4. Each pin colour shows the risk level; size shows model confidence
5. Click any pin for a full probability breakdown
6. Switch between **Risk Pins**, **Heatmap**, or **Both** views

---

## 🧬 How the Model Works

```
Input (28 features)
        │
        ├─── CNN Branch ──────────────────────────────┐
        │    Conv1D(64) → BN → Conv1D(128) → MaxPool  │
        │    GlobalAveragePooling → [128 values]       │
        │                                              │
        ├─── BiLSTM Branch ──────────────────────────►├── Concatenate [224 values]
        │    BiLSTM(64) → BiLSTM(32) → BN             │         │
        │    → [64 values]                             │         ▼
        │                                              │   Dense(256) → Dropout
        └─── GRU Branch ──────────────────────────────┘   Dense(128) → Dropout
             GRU(64) → GRU(32) → BN                       Dense(64)
             → [32 values]                                 Dense(4) → Softmax
                                                                │
                                                    [Low, Moderate, High, Very High]
```

### Training improvements

| Technique | Problem it solves |
|---|---|
| **SMOTE** | Dataset has 80× more "Moderate" than "Low" samples — SMOTE synthesises new minority samples |
| **Class weights** | Applied on top of SMOTE for extra penalty on rare-class errors |
| **Threshold tuning** | Default argmax always picks "Moderate" — tuned thresholds let minority classes actually get predicted |
| **Early stopping** | Stops training when validation accuracy stops improving (prevents overfitting) |
| **ReduceLROnPlateau** | Cuts learning rate when validation loss plateaus |

---

## 🔌 API Endpoints

All endpoints accept and return JSON.

### `POST /api/predict`

Predicts accident severity for a given set of conditions.

**Request body:**
```json
{
  "temperature": 65.0,
  "humidity": 60.0,
  "wind_speed": 8.0,
  "visibility": 10.0,
  "precipitation": 0.0,
  "pressure": 29.9,
  "wind_chill": 60.0,
  "latitude": 36.17,
  "longitude": -115.14,
  "distance": 0.5,
  "hour": 8,
  "day_of_week": 1,
  "month": 4,
  "is_weekend": 0,
  "is_rush_hour": 1,
  "junction": 1,
  "traffic_signal": 1,
  "crossing": 0
}
```

**Response:**
```json
{
  "prediction": 1,
  "severity": "Moderate",
  "color": "#f59e0b",
  "icon": "🟡",
  "confidence": 72.4,
  "probabilities": {
    "Low": 18.2,
    "Moderate": 72.4,
    "High": 7.1,
    "Very High": 2.3
  }
}
```

### `POST /api/geocode`

Converts a location name to coordinates.

**Request:** `{ "location": "Las Vegas, Nevada" }`

**Response:** Returns lat/lng + bounding box for the city.

### `POST /api/weather`

Fetches live weather for given coordinates.

**Request:** `{ "lat": 36.17, "lng": -115.14 }`

**Response:** Returns temperature, humidity, wind speed, etc.

---

## 🔧 Troubleshooting

### `FileNotFoundError: data/US_Accidents.csv`

The dataset is not in the right place. Follow [Step 2](#-step-2--download-the-dataset) to download and place it correctly.

### `Model not loaded. Run train.py first.`

You need to train the model before running the app. Run `python train.py` and wait for it to complete.

### Map is blank / not loading

This is usually a browser cache issue or a slow internet connection (map tiles come from OpenStreetMap).

Try:
1. Hard refresh: `Ctrl + Shift + R`
2. Open browser DevTools (`F12`) → Console tab — look for errors
3. Check your internet connection

### SMOTE error: `Expected n_neighbors <= n_samples`

One of your severity classes has fewer than 6 samples. This means even 500K rows didn't find enough examples of that class. Increase `SAMPLE_SIZE` in `train.py`:

```python
SAMPLE_SIZE = 800000   # increase from 500000
```

### TensorFlow GPU warning on Windows

```
WARNING: TensorFlow GPU support is not available on native Windows for TF >= 2.11
```

This is expected. Training runs on CPU. It works fine, just slower. Use WSL2 if you need GPU acceleration.

### Port 5000 already in use

```bash
# Windows — find and kill the process using port 5000
netstat -ano | findstr :5000
taskkill /PID <PID_NUMBER> /F

# Mac/Linux
lsof -ti:5000 | xargs kill -9
```

Or change the port in `app.py`:
```python
app.run(debug=True, port=5001)   # use any free port
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Deep Learning** | TensorFlow / Keras |
| **Model architecture** | CNN + Bidirectional LSTM + GRU (hybrid) |
| **Class balancing** | SMOTE (imbalanced-learn) |
| **Web framework** | Flask |
| **Maps** | Leaflet.js + OpenStreetMap tiles |
| **Routing** | OSRM (Open Source Routing Machine) — free |
| **Geocoding** | OpenStreetMap Nominatim — free |
| **Live weather** | Open-Meteo API — free |
| **Charts** | Chart.js |
| **Frontend** | HTML5 + CSS3 + Vanilla JavaScript |
| **Dataset** | US Accidents (Sobhan Moosavi) — Kaggle |

> 💡 **All external APIs are free and require no API keys.**

---

## 📄 Dataset Citation

> Moosavi, Sobhan, Mohammad Hossein Samavatian, Srinivasan Parthasarathy, Radu Teodorescu, and Rajiv Ramnath. "Accident Risk Prediction based on Heterogeneous Sparse Data: New Dataset and Insights." In proceedings of the 27th ACM SIGSPATIAL International Conference on Advances in Geographic Information Systems, ACM, 2019.

---

## 👨‍💻 Author

Built as a Final Year Project demonstrating hybrid deep learning for traffic safety prediction.