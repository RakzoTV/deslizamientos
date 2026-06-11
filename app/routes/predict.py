from flask import Blueprint, jsonify, request
from app.models import logistic, lstm
from app.utils.metrics import nivel_alerta

bp_predict = Blueprint("predict", __name__)

FEATURES_ORDER = [
    "lat", "lon", "mes", "elevacion", "pendiente",
    "lluvia_3d", "lluvia_7d", "lluvia_15d", "humedad",
]


@bp_predict.route("/api/predict", methods=["GET", "POST"])
def predict():
    data = request.get_json(silent=True) or request.args

    print("[Predict] Recibiendo parámetros...")
    try:
        features = [float(data[k]) for k in FEATURES_ORDER]
    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"ok": False, "error": f"Parámetro faltante o inválido: {e}"}), 400

    idx = FEATURES_ORDER.index
    print(f"[Predict] lluvia_7d={features[idx('lluvia_7d')]:.1f}mm  humedad={features[idx('humedad')]:.3f}")

    resultado = {}

    if logistic.modelo_existe():
        prob_log = logistic.predecir(features)
        resultado["logistic"] = {
            "probabilidad": round(prob_log, 4),
            "alerta": nivel_alerta(prob_log),
        }
        print(f"[Predict][Logistic] prob={prob_log:.4f} alerta={resultado['logistic']['alerta']}")

    if lstm.modelo_existe():
        prob_lstm = lstm.predecir(features)
        resultado["lstm"] = {
            "probabilidad": round(prob_lstm, 4),
            "alerta": nivel_alerta(prob_lstm),
        }
        print(f"[Predict][LSTM] prob={prob_lstm:.4f} alerta={resultado['lstm']['alerta']}")

    if not resultado:
        return jsonify({"ok": False, "error": "No hay modelos entrenados"}), 400

    return jsonify({"ok": True, "predicciones": resultado})
