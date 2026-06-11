from flask import Blueprint, jsonify, request
from app.utils.data_loader import load_dataset
from app.models import logistic, lstm

bp_train = Blueprint("train", __name__)


@bp_train.route("/api/train/logistic", methods=["POST"])
def train_logistic():
    print("[Train] Cargando dataset para Regresión Logística...")
    try:
        df = load_dataset()
        print(f"[Train] Dataset cargado: {len(df)} filas")
        metricas = logistic.entrenar(df)
        return jsonify({"ok": True, "modelo": "logistic", "metricas": metricas})
    except Exception as e:
        print(f"[Train][ERROR] {e}")
        return jsonify({"ok": False, "error": str(e)}), 500


@bp_train.route("/api/train/lstm", methods=["POST"])
def train_lstm():
    print("[Train] Cargando dataset para LSTM...")
    try:
        df = load_dataset()
        print(f"[Train] Dataset cargado: {len(df)} filas")

        body = request.get_json(silent=True) or {}
        epochs     = int(body.get("epochs", 30))
        batch_size = int(body.get("batch_size", 32))

        metricas = lstm.entrenar(df, epochs=epochs, batch_size=batch_size)
        return jsonify({"ok": True, "modelo": "lstm", "metricas": metricas})
    except Exception as e:
        print(f"[Train][ERROR] {e}")
        return jsonify({"ok": False, "error": str(e)}), 500


@bp_train.route("/api/metrics/compare", methods=["GET"])
def compare_metrics():
    print("[Metrics] Comparando modelos...")
    try:
        import pickle, os
        import numpy as np
        from sklearn.preprocessing import StandardScaler
        from app.utils.data_loader import load_dataset, PROCESSED_DIR
        from app.utils.metrics import calcular_metricas

        df = load_dataset()
        from sklearn.model_selection import train_test_split

        FEATURES = [
            "lat", "lon", "mes", "elevacion", "pendiente",
            "lluvia_3d", "lluvia_7d", "lluvia_15d", "humedad",
        ]
        X = df[FEATURES].values
        y = df["label"].values
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

        resultado = {}

        # Logistic
        if logistic.modelo_existe():
            with open(os.path.join(PROCESSED_DIR, "scaler_logistic.pkl"), "rb") as f:
                scaler = pickle.load(f)
            modelo_log = logistic.cargar_modelo()
            X_s = scaler.transform(X_test)
            y_pred = modelo_log.predict(X_s)
            y_prob = modelo_log.predict_proba(X_s)[:, 1]
            resultado["logistic"] = calcular_metricas(y_test, y_pred, y_prob)

        # LSTM
        if lstm.modelo_existe():
            from tensorflow.keras.models import load_model
            with open(os.path.join(PROCESSED_DIR, "scaler_lstm.pkl"), "rb") as f:
                scaler = pickle.load(f)
            modelo_lstm = load_model(os.path.join(PROCESSED_DIR, "lstm_model.h5"))
            X_s = scaler.transform(X_test).reshape((X_test.shape[0], 1, X_test.shape[1]))
            y_prob = modelo_lstm.predict(X_s, verbose=0).flatten()
            y_pred = (y_prob >= 0.5).astype(int)
            resultado["lstm"] = calcular_metricas(y_test, y_pred, y_prob)

        return jsonify({"ok": True, "comparacion": resultado})
    except Exception as e:
        print(f"[Metrics][ERROR] {e}")
        return jsonify({"ok": False, "error": str(e)}), 500
