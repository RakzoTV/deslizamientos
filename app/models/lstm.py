import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pickle
from app.utils.metrics import calcular_metricas

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
MODEL_PATH  = os.path.join(PROCESSED_DIR, "lstm_model.h5")
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler_lstm.pkl")

FEATURES = [
    "lat", "lon", "mes", "elevacion", "pendiente",
    "lluvia_3d", "lluvia_7d", "lluvia_15d", "humedad",
]
TIMESTEPS = 1  # cada muestra es un vector; LSTM lo trata como secuencia de 1 paso


def _build_model(input_dim: int):
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(TIMESTEPS, input_dim)),
        Dropout(0.2),
        LSTM(32),
        Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def entrenar(df, epochs: int = 30, batch_size: int = 32) -> dict:
    print("[LSTM] Iniciando entrenamiento...")

    X = df[FEATURES].values
    y = df["label"].values

    min_clase = min((y == 0).sum(), (y == 1).sum())
    stratify = y if min_clase >= 2 else None
    if stratify is None:
        print("[LSTM] ADVERTENCIA: pocas muestras en una clase, stratify desactivado.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # reshape para LSTM: (samples, timesteps, features)
    X_train = X_train.reshape((X_train.shape[0], TIMESTEPS, X_train.shape[1]))
    X_test  = X_test.reshape((X_test.shape[0],  TIMESTEPS, X_test.shape[1]))

    n_pos = int(np.sum(y_train == 1))
    n_neg = int(np.sum(y_train == 0))
    class_weight = {0: 1.0, 1: n_neg / max(n_pos, 1)}
    print(f"[LSTM] Desbalance — negativos: {n_neg}, positivos: {n_pos}, peso clase 1: {class_weight[1]:.2f}")

    model = _build_model(X_train.shape[2])
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        class_weight=class_weight,
        verbose=1,
    )

    y_prob = model.predict(X_test).flatten()
    y_pred = (y_prob >= 0.5).astype(int)
    metricas = calcular_metricas(y_test, y_pred, y_prob)

    metricas["curvas"] = {
        "loss":     [round(v, 4) for v in history.history["loss"]],
        "val_loss": [round(v, 4) for v in history.history["val_loss"]],
        "accuracy":     [round(v, 4) for v in history.history["accuracy"]],
        "val_accuracy": [round(v, 4) for v in history.history["val_accuracy"]],
    }

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    model.save(MODEL_PATH)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"[LSTM] Modelo guardado en {MODEL_PATH}")

    return metricas


def predecir(features: list) -> float:
    from tensorflow.keras.models import load_model

    model = load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    X = scaler.transform([features])
    X = X.reshape((1, TIMESTEPS, X.shape[1]))
    prob = float(model.predict(X, verbose=0)[0, 0])
    return prob


def modelo_existe() -> bool:
    return os.path.exists(MODEL_PATH)
