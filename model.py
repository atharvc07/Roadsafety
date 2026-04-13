import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, Bidirectional, LSTM,
    GRU, Dense, Dropout, BatchNormalization, Flatten,
    concatenate, GlobalAveragePooling1D
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)


def build_cnn_bilstm_gru(time_steps, n_features, num_classes=4):
    """
    Hybrid CNN + BiLSTM + GRU model for traffic accident severity prediction.

    Architecture:
        Input → [CNN Branch] ──┐
               [BiLSTM Branch]─┤→ Concat → Dense → Dropout → Output
               [GRU Branch] ───┘
    """
    inputs = Input(shape=(time_steps, n_features), name='input')

    # ════════════════════════════════════════════════════════════════
    # BRANCH 1 — CNN (spatial / local pattern extraction)
    # ════════════════════════════════════════════════════════════════
    cnn = Conv1D(filters=64,  kernel_size=2, activation='relu', padding='same', name='cnn_1')(inputs)
    cnn = BatchNormalization()(cnn)
    cnn = Conv1D(filters=128, kernel_size=2, activation='relu', padding='same', name='cnn_2')(cnn)
    cnn = BatchNormalization()(cnn)
    cnn = MaxPooling1D(pool_size=2, padding='same', name='maxpool')(cnn)
    cnn = Dropout(0.3)(cnn)
    cnn = GlobalAveragePooling1D(name='cnn_gap')(cnn)

    # ════════════════════════════════════════════════════════════════
    # BRANCH 2 — BiLSTM (forward + backward temporal dependencies)
    # ════════════════════════════════════════════════════════════════
    bilstm = Bidirectional(
        LSTM(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2),
        name='bilstm_1'
    )(inputs)
    bilstm = Bidirectional(
        LSTM(32, return_sequences=False, dropout=0.2),
        name='bilstm_2'
    )(bilstm)
    bilstm = BatchNormalization()(bilstm)

    # ════════════════════════════════════════════════════════════════
    # BRANCH 3 — GRU (sequential gated patterns)
    # ════════════════════════════════════════════════════════════════
    gru = GRU(64, return_sequences=True, dropout=0.2, recurrent_dropout=0.2, name='gru_1')(inputs)
    gru = GRU(32, return_sequences=False, dropout=0.2, name='gru_2')(gru)
    gru = BatchNormalization()(gru)

    # ════════════════════════════════════════════════════════════════
    # FUSION — Concatenate all branches
    # ════════════════════════════════════════════════════════════════
    merged = concatenate([cnn, bilstm, gru], name='fusion')

    # ════════════════════════════════════════════════════════════════
    # CLASSIFICATION HEAD
    # ════════════════════════════════════════════════════════════════
    x = Dense(256, activation='relu', name='dense_1')(merged)
    x = Dropout(0.4)(x)
    x = Dense(128, activation='relu', name='dense_2')(x)
    x = Dropout(0.3)(x)
    x = Dense(64, activation='relu', name='dense_3')(x)
    outputs = Dense(num_classes, activation='softmax', name='output')(x)

    model = Model(inputs=inputs, outputs=outputs, name='CNN_BiLSTM_GRU')

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()
    return model


def get_callbacks(model_save_path='models/saved/best_model.keras'):
    """Training callbacks."""
    return [
        EarlyStopping(monitor='val_accuracy', patience=10,
                      restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5,
                          patience=5, min_lr=1e-6, verbose=1),
        ModelCheckpoint(filepath=model_save_path, monitor='val_accuracy',
                        save_best_only=True, verbose=1)
    ]