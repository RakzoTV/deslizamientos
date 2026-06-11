import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from app.utils.metrics import calcular_metricas

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
MODEL_PATH  = os.path.join(PROCESSED_DIR, "logistic_model.pkl")
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler_logistic.pkl")

FEATURES = [
    "lat", "lon", "mes", "elevacion", "pendiente",
    "lluvia_3d", "lluvia_7d", "lluvia_15d", "humedad",
]


def entrenar(df) -> dict:
    print("[Logistic] Iniciando entrenamiento...")

    X = df[FEATURES].values
    y = df["label"].values

    min_clase = min((y == 0).sum(), (y == 1).sum())
    stratify = y if min_clase >= 2 else None
    if stratify is None:
        print("[Logistic] ADVERTENCIA: pocas muestras en una clase, stratify desactivado.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    modelo = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    modelo.fit(X_train, y_train)
    print("[Logistic] Entrenamiento completado.")

    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]
    metricas = calcular_metricas(y_test, y_pred, y_prob)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(modelo, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"[Logistic] Modelo guardado en {MODEL_PATH}")

    return metricas


def predecir(features: list) -> tuple[float, np.ndarray]:
    with open(MODEL_PATH, "rb") as f:
        modelo = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)

    X = scaler.transform([features])
    prob = float(modelo.predict_proba(X)[0, 1])
    return prob


def cargar_modelo():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def modelo_existe() -> bool:
    return os.path.exists(MODEL_PATH)
