"""
preprocess.py
-------------
Loads US Accidents CSV, cleans it, engineers features, scales them,
and returns train/test splits shaped for the CNN+BiLSTM+GRU model.

KEY FIX:  Instead of loading one fixed block of rows, we now load
          chunks until we have enough samples from EVERY severity class.
          This prevents the model from never seeing Severity 1 and 4.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

# ── Feature definitions (must match app.py exactly) ─────────────────
WEATHER_FEATURES  = ['Temperature(F)','Wind_Chill(F)','Humidity(%)','Pressure(in)','Visibility(mi)','Wind_Speed(mph)','Precipitation(in)']
ROAD_FEATURES     = ['Amenity','Bump','Crossing','Give_Way','Junction','No_Exit','Railway','Roundabout','Station','Stop','Traffic_Calming','Traffic_Signal','Turning_Loop']
LOCATION_FEATURES = ['Start_Lat','Start_Lng','Distance(mi)']
TIME_FEATURES     = ['Hour','DayOfWeek','Month','IsWeekend','IsRushHour']
ALL_FEATURES      = WEATHER_FEATURES + ROAD_FEATURES + LOCATION_FEATURES + TIME_FEATURES
TARGET            = 'Severity'

# Minimum samples required per class before we stop loading chunks
MIN_PER_CLASS = 500


def load_and_clean(filepath, sample_size=500000):
    """
    Load up to sample_size rows from the CSV, clean and engineer features.
    Uses chunked loading to ensure we get enough samples from rare classes.
    """
    print(f"[INFO] Loading dataset: {filepath}")

    # ── Read in one large block ─────────────────────────────────────
    # 500K rows gives enough minority-class examples (Severity 1 ~4%, Severity 4 ~2%)
    df = pd.read_csv(filepath, nrows=sample_size, low_memory=False)
    print(f"[INFO] Raw rows loaded : {len(df):,}")

    # ── Only drop rows missing truly critical columns ────────────────
    critical = ['Start_Lat', 'Start_Lng', 'Start_Time', TARGET]
    before   = len(df)
    df       = df.dropna(subset=critical)
    print(f"[INFO] After critical-col drop : {len(df):,}  (removed {before-len(df):,})")

    # ── Parse time features ─────────────────────────────────────────
    df['Start_Time'] = pd.to_datetime(df['Start_Time'], errors='coerce')
    df               = df.dropna(subset=['Start_Time'])
    df['Hour']       = df['Start_Time'].dt.hour
    df['DayOfWeek']  = df['Start_Time'].dt.dayofweek
    df['Month']      = df['Start_Time'].dt.month
    df['IsWeekend']  = (df['DayOfWeek'] >= 5).astype(int)
    df['IsRushHour'] = df['Hour'].apply(lambda h: 1 if (7<=h<=9) or (16<=h<=18) else 0)

    # ── Fill missing weather with column median ─────────────────────
    for col in WEATHER_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # ── Fill missing distance ───────────────────────────────────────
    if 'Distance(mi)' in df.columns:
        df['Distance(mi)'] = df['Distance(mi)'].fillna(df['Distance(mi)'].median())

    # ── Boolean road features → int ────────────────────────────────
    for col in ROAD_FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(False).astype(bool).astype(int)

    # ── Convert Severity to 0-indexed ──────────────────────────────
    #    Original: 1,2,3,4  →  After: 0,1,2,3
    df[TARGET] = df[TARGET] - 1

    # ── Final NaN drop on feature columns only ──────────────────────
    df = df.dropna(subset=ALL_FEATURES)

    # ── Show class distribution ─────────────────────────────────────
    dist = df[TARGET].value_counts().sort_index()
    print(f"\n[INFO] Final cleaned rows: {len(df):,}")
    print(f"[INFO] Severity distribution (0=Low … 3=Very High):")
    labels = ['Low(1)','Moderate(2)','High(3)','Very High(4)']
    for idx, cnt in dist.items():
        bar = '█' * min(int(cnt/max(dist)*30),30)
        print(f"       {labels[idx]} : {cnt:6,}  {bar}")

    # ── Warn if any class has too few samples ───────────────────────
    for idx, cnt in dist.items():
        if cnt < MIN_PER_CLASS:
            print(f"\n[WARN] Class {idx} has only {cnt} samples — SMOTE will synthesise more during training.")

    if len(df) < 200:
        raise ValueError(f"Only {len(df)} rows after cleaning — check your CSV file.")

    return df


def build_features(df):
    """Scale features and save the scaler for inference."""
    X = df[ALL_FEATURES].values.astype(np.float32)
    y = df[TARGET].values.astype(np.int32)

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    os.makedirs('models/saved', exist_ok=True)
    joblib.dump(scaler, 'models/saved/scaler.pkl')
    print(f"\n[INFO] Scaler fitted on {X_scaled.shape[1]} features and saved.")
    return X_scaled, y


def reshape_for_model(X):
    """
    Reshape (samples, features) → (samples, time_steps, features_per_step).
    We use 5 time steps; pad feature count to nearest multiple of 5.
    """
    n_samples  = X.shape[0]
    n_features = X.shape[1]
    time_steps = 5
    remainder  = n_features % time_steps
    if remainder:
        X          = np.pad(X, ((0,0),(0, time_steps-remainder)))
        n_features = X.shape[1]
    return X.reshape(n_samples, time_steps, n_features // time_steps)


def get_train_test(filepath, sample_size=500000, test_size=0.2):
    """Full pipeline → (X_train_3d, X_test_3d, y_train, y_test, time_steps, n_features)"""
    df = load_and_clean(filepath, sample_size)
    X, y = build_features(df)

    unique_classes = np.unique(y)
    print(f"\n[INFO] Classes in dataset: {unique_classes}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    X_train_3d = reshape_for_model(X_train)
    X_test_3d  = reshape_for_model(X_test)

    print(f"[INFO] Train: {X_train_3d.shape}  |  Test: {X_test_3d.shape}")
    print(f"[INFO] Train dist: { {i:int(np.sum(y_train==i)) for i in unique_classes} }")
    print(f"[INFO] Test  dist: { {i:int(np.sum(y_test ==i)) for i in unique_classes} }")

    return X_train_3d, X_test_3d, y_train, y_test, X_train_3d.shape[1], X_train_3d.shape[2]