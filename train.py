"""
train.py
--------
Trains the CNN + BiLSTM + GRU hybrid model with:
  1. SMOTE  — synthesises minority-class samples so all 4 severities are learnable
  2. Class weights — extra penalty for misclassifying rare classes
  3. Threshold tuning — shifts the decision boundary after training so the model
                        actually predicts minority classes instead of always picking
                        the majority class
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (classification_report, confusion_matrix,
                              f1_score, accuracy_score)
from sklearn.utils.class_weight import compute_class_weight
import joblib
import tensorflow as tf

from preprocess import get_train_test, ALL_FEATURES
from model import build_cnn_bilstm_gru, get_callbacks

# ── Config ────────────────────────────────────────────────────────────
DATA_PATH   = 'data/US_Accidents.csv'
SAMPLE_SIZE = 500000          # Load more rows → more minority class examples
EPOCHS      = 60
BATCH_SIZE  = 512             # Larger batch works better after SMOTE
NUM_CLASSES = 4
MODEL_PATH  = 'models/saved/best_model.keras'
RESULTS_DIR = 'static/results'
ALL_LABELS  = ['Severity 1 (Low)', 'Severity 2 (Moderate)',
               'Severity 3 (High)', 'Severity 4 (Very High)']


# ═════════════════════════════════════════════════════════════════════
#  SETUP CHECK
# ═════════════════════════════════════════════════════════════════════
def check_setup():
    print("\n[CHECK] Verifying setup…")
    if not os.path.exists(DATA_PATH):
        print(f"\n{'='*55}")
        print("  ❌  DATASET NOT FOUND")
        print(f"  Expected: {os.path.abspath(DATA_PATH)}")
        print("  → Download from kaggle.com/datasets/sobhanmoosavi/us-accidents")
        print(f"{'='*55}\n")
        return False

    size_mb = os.path.getsize(DATA_PATH) / (1024*1024)
    print(f"  ✅ Dataset : {DATA_PATH}  ({size_mb:.0f} MB)")

    for d in ['models/saved', RESULTS_DIR, 'data']:
        os.makedirs(d, exist_ok=True)
    print("  ✅ Directories ready")

    gpus = tf.config.list_physical_devices('GPU')
    print(f"  {'✅ GPU: '+gpus[0].name if gpus else '⚠️  No GPU — using CPU (slower but fine)'}")

    # Check imbalanced-learn
    try:
        from imblearn.over_sampling import SMOTE
        print("  ✅ imbalanced-learn (SMOTE) available")
    except ImportError:
        print("  ❌ imbalanced-learn not installed!")
        print("     Run:  pip install imbalanced-learn")
        return False

    print("[CHECK] All OK\n")
    return True


# ═════════════════════════════════════════════════════════════════════
#  SMOTE  — oversample minority classes to balance the training set
# ═════════════════════════════════════════════════════════════════════
def apply_smote(X_train_flat, y_train):
    """
    SMOTE works on 2-D arrays, so we flatten (samples, steps, feats)
    → (samples, steps*feats), apply SMOTE, then reshape back.
    """
    from imblearn.over_sampling import SMOTE

    n_samples, time_steps, n_feats = X_train_flat.shape
    X_2d = X_train_flat.reshape(n_samples, time_steps * n_feats)

    dist_before = {i:int(np.sum(y_train==i)) for i in np.unique(y_train)}
    print(f"[SMOTE] Distribution before : {dist_before}")

    # Only oversample classes with fewer samples than the median class
    counts      = np.bincount(y_train)
    target_n    = int(np.median(counts[counts>0]))   # target = median count
    strategy    = {}
    for cls, cnt in enumerate(counts):
        if cnt > 0 and cnt < target_n:
            strategy[cls] = target_n

    if not strategy:
        print("[SMOTE] All classes already balanced — skipping SMOTE.")
        return X_train_flat, y_train

    print(f"[SMOTE] Oversampling strategy (class → target count): {strategy}")

    smote    = SMOTE(sampling_strategy=strategy, random_state=42, k_neighbors=min(5, min(counts[counts>0])-1))
    X_res_2d, y_res = smote.fit_resample(X_2d, y_train)

    # Reshape back to 3-D
    X_res_3d = X_res_2d.reshape(-1, time_steps, n_feats)

    dist_after = {i:int(np.sum(y_res==i)) for i in np.unique(y_res)}
    print(f"[SMOTE] Distribution after  : {dist_after}")
    print(f"[SMOTE] Training samples: {n_samples:,} → {len(X_res_3d):,}")

    return X_res_3d, y_res


# ═════════════════════════════════════════════════════════════════════
#  THRESHOLD TUNING  — find best per-class decision threshold
# ═════════════════════════════════════════════════════════════════════
def tune_thresholds(model, X_val, y_val, unique_classes):
    """
    After training, find the probability threshold for each class that
    maximises the macro-averaged F1 score on the validation set.
    By default Argmax picks the highest probability, which always favours
    the majority class. Lowering thresholds for minority classes makes
    the model actually predict them.
    """
    print("\n[THRESHOLD] Tuning decision thresholds on validation data…")
    probs  = model.predict(X_val, verbose=0)          # shape (N, 4)
    n_cls  = probs.shape[1]
    best_thresholds = np.full(n_cls, 0.5)
    best_f1         = 0.0

    # Grid search over threshold combinations (coarse → fine)
    threshold_range = np.arange(0.05, 0.95, 0.05)
    from itertools import product as iproduct

    # To avoid O(n^4) search, tune each class threshold independently
    for cls in range(n_cls):
        best_t   = 0.5
        best_cls_f1 = 0.0
        for t in threshold_range:
            test_thresholds        = best_thresholds.copy()
            test_thresholds[cls]   = t
            y_pred = _apply_thresholds(probs, test_thresholds)
            f1     = f1_score(y_val, y_pred, average='macro', zero_division=0)
            if f1 > best_cls_f1:
                best_cls_f1 = f1
                best_t      = t
        best_thresholds[cls] = best_t

    # Final prediction with tuned thresholds
    y_pred_tuned = _apply_thresholds(probs, best_thresholds)
    f1_tuned     = f1_score(y_val, y_pred_tuned, average='macro', zero_division=0)
    f1_default   = f1_score(y_val, np.argmax(probs,axis=1), average='macro', zero_division=0)

    print(f"[THRESHOLD] Default argmax  macro-F1 : {f1_default:.4f}")
    print(f"[THRESHOLD] Tuned threshold macro-F1 : {f1_tuned:.4f}")
    for i,t in enumerate(best_thresholds):
        print(f"  Class {i} ({['Low','Mod','High','V.High'][i]}) threshold: {t:.2f}")

    return best_thresholds


def _apply_thresholds(probs, thresholds):
    """Apply per-class thresholds: predict class whose (prob - threshold) is highest."""
    adjusted = probs - thresholds          # shift each class probability
    return np.argmax(adjusted, axis=1)


# ═════════════════════════════════════════════════════════════════════
#  PLOTS
# ═════════════════════════════════════════════════════════════════════
def plot_history(history):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor('#1a1a2e')
    for ax in axes:
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='#aaa')
        ax.xaxis.label.set_color('#aaa'); ax.yaxis.label.set_color('#aaa')
        ax.title.set_color('#fff')
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    axes[0].plot(history.history['accuracy'],     label='Train', color='#6366f1', lw=2)
    axes[0].plot(history.history['val_accuracy'], label='Val',   color='#06b6d4', lw=2)
    axes[0].set_title('Accuracy', fontsize=13, fontweight='bold')
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Accuracy')
    axes[0].legend(facecolor='#1a1a2e', labelcolor='white'); axes[0].grid(True, alpha=0.2)

    axes[1].plot(history.history['loss'],     label='Train', color='#6366f1', lw=2)
    axes[1].plot(history.history['val_loss'], label='Val',   color='#e74c3c', lw=2)
    axes[1].set_title('Loss', fontsize=13, fontweight='bold')
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Loss')
    axes[1].legend(facecolor='#1a1a2e', labelcolor='white'); axes[1].grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/training_history.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print("[INFO] Training history plot saved.")


def plot_confusion(y_true, y_pred, class_names, suffix=''):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor('#1a1a2e'); ax.set_facecolor('#16213e')
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=.5)
    ax.set_title(f'Confusion Matrix{suffix}', fontsize=13, fontweight='bold', color='white', pad=12)
    ax.set_ylabel('Actual', color='#aaa'); ax.set_xlabel('Predicted', color='#aaa')
    ax.tick_params(colors='#aaa')
    plt.tight_layout()
    fname = f'{RESULTS_DIR}/confusion_matrix{suffix.replace(" ","_").lower()}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print(f"[INFO] Confusion matrix saved → {fname}")


def plot_class_distribution(y_train_before, y_train_after):
    labels  = ['Low(1)','Moderate(2)','High(3)','Very High(4)']
    colors  = ['#22c55e','#f59e0b','#f97316','#ef4444']
    n_cls   = 4
    before  = [int(np.sum(y_train_before==i)) for i in range(n_cls)]
    after   = [int(np.sum(y_train_after ==i)) for i in range(n_cls)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor('#1a1a2e')
    for ax, data, title in zip(axes, [before, after], ['Before SMOTE', 'After SMOTE']):
        ax.set_facecolor('#16213e')
        bars = ax.bar(labels, data, color=colors, edgecolor='#1a1a2e', linewidth=1.5, width=0.55)
        for bar, cnt in zip(bars, data):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+max(data)*.01,
                    f'{cnt:,}', ha='center', va='bottom', fontweight='bold', color='white', fontsize=10)
        ax.set_title(title, fontsize=13, fontweight='bold', color='white', pad=12)
        ax.set_ylabel('Sample Count', color='#aaa'); ax.tick_params(colors='#aaa')
        ax.grid(axis='y', alpha=0.2)
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/class_distribution.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()
    print("[INFO] Class distribution plot saved.")


def plot_features():
    groups  = ['Weather\nFeatures','Road\nFeatures','Location\nFeatures','Time\nFeatures']
    counts  = [7, 13, 3, 5]
    colors  = ['#6366f1','#06b6d4','#2ecc71','#f39c12']
    fig, ax = plt.subplots(figsize=(9,5))
    fig.patch.set_facecolor('#1a1a2e'); ax.set_facecolor('#16213e')
    bars = ax.bar(groups, counts, color=colors, edgecolor='#1a1a2e', linewidth=1.5, width=0.5)
    for bar, cnt in zip(bars, counts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+.1, str(cnt),
                ha='center', va='bottom', fontweight='bold', color='white', fontsize=12)
    ax.set_title('Feature Group Distribution', fontsize=13, fontweight='bold', color='white', pad=12)
    ax.set_ylabel('Number of Features', color='#aaa'); ax.tick_params(colors='#aaa')
    ax.set_ylim(0, max(counts)+2); ax.grid(axis='y', alpha=0.2)
    for sp in ax.spines.values(): sp.set_edgecolor('#333')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/feature_groups.png', dpi=150, bbox_inches='tight', facecolor='#1a1a2e')
    plt.close()


# ═════════════════════════════════════════════════════════════════════
#  MAIN
# ═════════════════════════════════════════════════════════════════════
def main():
    print('='*60)
    print('   TRAFFIC ACCIDENT RISK PREDICTION — TRAINING')
    print('='*60)

    if not check_setup():
        return

    # ── 1. Load & preprocess ─────────────────────────────────────────
    print('\n[STEP 1/5] Loading and preprocessing data…')
    X_train, X_test, y_train, y_test, time_steps, n_features = \
        get_train_test(DATA_PATH, SAMPLE_SIZE)

    unique_classes = sorted(np.unique(np.concatenate([y_train, y_test])))
    num_classes    = len(unique_classes)
    class_names    = [ALL_LABELS[i] for i in unique_classes]
    y_train_before = y_train.copy()   # save for distribution plot

    # Save metadata
    meta = {
        'time_steps':     int(time_steps),
        'n_features':     int(n_features),
        'num_classes':    num_classes,
        'unique_classes': [int(c) for c in unique_classes],
        'features':       ALL_FEATURES,
    }
    with open('models/saved/meta.json','w') as f: json.dump(meta, f, indent=2)

    # ── 2. SMOTE ────────────────────────────────────────────────────
    print('\n[STEP 2/5] Applying SMOTE to balance classes…')
    X_train, y_train = apply_smote(X_train, y_train)

    # Plot distribution change
    plot_class_distribution(y_train_before, y_train)

    # ── 3. Build model ───────────────────────────────────────────────
    print(f'\n[STEP 3/5] Building CNN + BiLSTM + GRU (classes: {num_classes})…')
    model = build_cnn_bilstm_gru(time_steps, n_features, num_classes)

    tf_ver    = tuple(int(x) for x in tf.__version__.split('.')[:2])
    save_path = MODEL_PATH if tf_ver>=(2,12) else MODEL_PATH.replace('.keras','.h5')
    callbacks = get_callbacks(save_path)

    # ── Class weights (applied ON TOP of SMOTE for extra safety) ────
    weights = compute_class_weight('balanced', classes=np.array(unique_classes), y=y_train)
    cw      = {int(c):float(w) for c,w in zip(unique_classes, weights)}
    print(f'[INFO] Class weights after SMOTE: {cw}')

    # ── 4. Train ─────────────────────────────────────────────────────
    print(f'\n[STEP 4/5] Training…')
    print(f'  Epochs      : {EPOCHS}')
    print(f'  Batch size  : {BATCH_SIZE}')
    print(f'  Train rows  : {len(X_train):,}')
    print(f'  Test  rows  : {len(X_test):,}\n')

    # Split a small validation set from (post-SMOTE) training data
    from sklearn.model_selection import train_test_split as tts
    X_tr, X_val, y_tr, y_val = tts(X_train, y_train, test_size=0.15, random_state=42, stratify=y_train)

    history = model.fit(
        X_tr, y_tr,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=cw,
        verbose=1,
    )

    # ── 5. Threshold tuning ──────────────────────────────────────────
    print('\n[STEP 5/5] Tuning decision thresholds…')
    thresholds = tune_thresholds(model, X_val, y_val, unique_classes)

    # Save thresholds for app.py inference
    threshold_data = {
        'thresholds': thresholds.tolist(),
        'unique_classes': [int(c) for c in unique_classes],
    }
    with open('models/saved/thresholds.json','w') as f:
        json.dump(threshold_data, f, indent=2)
    print(f'[INFO] Thresholds saved → models/saved/thresholds.json')

    # ── Evaluate ─────────────────────────────────────────────────────
    print('\n[EVAL] Evaluating on held-out test set…')
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    probs_test = model.predict(X_test, verbose=0)

    # Default predictions (argmax)
    y_pred_default   = np.argmax(probs_test, axis=1)
    # Threshold-tuned predictions
    y_pred_tuned     = _apply_thresholds(probs_test, thresholds)

    labels_in_test   = sorted(np.unique(np.concatenate([y_test, y_pred_tuned])))
    report_names     = [ALL_LABELS[i] for i in labels_in_test]

    acc_default = accuracy_score(y_test, y_pred_default)
    acc_tuned   = accuracy_score(y_test, y_pred_tuned)
    f1_default  = f1_score(y_test, y_pred_default, average='macro', zero_division=0)
    f1_tuned    = f1_score(y_test, y_pred_tuned,   average='macro', zero_division=0)

    print(f'\n{"="*50}')
    print(f'  Default predictions:')
    print(f'    Accuracy   : {acc_default*100:.2f}%')
    print(f'    Macro F1   : {f1_default:.4f}')
    print(f'  Tuned predictions:')
    print(f'    Accuracy   : {acc_tuned*100:.2f}%')
    print(f'    Macro F1   : {f1_tuned:.4f}   ← use this metric')
    print(f'{"="*50}')

    print('\nClassification Report (tuned thresholds):')
    print(classification_report(y_test, y_pred_tuned,
                                labels=labels_in_test,
                                target_names=report_names,
                                zero_division=0))

    # Save plots
    plot_history(history)
    plot_confusion(y_test, y_pred_default, report_names, ' (Default)')
    plot_confusion(y_test, y_pred_tuned,   report_names, ' (Tuned)')
    plot_features()

    # Save metrics
    metrics = {
        'accuracy':      round(acc_tuned*100, 2),
        'f1_macro':      round(f1_tuned, 4),
        'loss':          round(float(loss), 4),
        'num_classes':   num_classes,
        'used_smote':    True,
        'used_threshold_tuning': True,
    }
    with open('models/saved/metrics.json','w') as f: json.dump(metrics, f)

    print(f'\n{"="*60}')
    print(f'  ✅ TRAINING COMPLETE')
    print(f'  Model      → {save_path}')
    print(f'  Thresholds → models/saved/thresholds.json')
    print(f'  Run:  python app.py')
    print(f'{"="*60}\n')


if __name__ == '__main__':
    main()