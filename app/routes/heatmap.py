import numpy as np
from flask import Blueprint, jsonify, request
from app.models import logistic, lstm
from app.utils.metrics import nivel_alerta

bp_heatmap = Blueprint("heatmap", __name__)

# Grilla 5×5 sobre La Paz
LATS = np.linspace(-16.7, -16.3, 5)
LONS = np.linspace(-68.3, -67.9, 5)

# Valores en mm/m³m⁻³ — misma escala que el dataset de entrenamiento
DEFAULTS = {
    "mes":       6,
    "elevacion": 3600.0,
    "pendiente": 15.0,
    "lluvia_3d":  8.0,
    "lluvia_7d":  20.0,
    "lluvia_15d": 45.0,
    "humedad":    0.3,
}


@bp_heatmap.route("/api/heatmap", methods=["GET"])
def heatmap():
    print("[Heatmap] Generando mapa de calor...")

    if not logistic.modelo_existe() and not lstm.modelo_existe():
        return jsonify({"ok": False, "error": "No hay modelos entrenados"}), 400

    # Parámetros opcionales por query string (para simular condiciones extremas)
    try:
        mes       = float(request.args.get("mes",       DEFAULTS["mes"]))
        elevacion = float(request.args.get("elevacion", DEFAULTS["elevacion"]))
        pendiente = float(request.args.get("pendiente", DEFAULTS["pendiente"]))
        lluvia_3d  = float(request.args.get("lluvia_3d",  DEFAULTS["lluvia_3d"]))
        lluvia_7d  = float(request.args.get("lluvia_7d",  DEFAULTS["lluvia_7d"]))
        lluvia_15d = float(request.args.get("lluvia_15d", DEFAULTS["lluvia_15d"]))
        humedad    = float(request.args.get("humedad",    DEFAULTS["humedad"]))
    except ValueError as e:
        return jsonify({"ok": False, "error": f"Parámetro inválido: {e}"}), 400

    print(f"[Heatmap] lluvia_7d={lluvia_7d}mm  humedad={humedad}")

    puntos = []
    for lat in LATS:
        for lon in LONS:
            features = [
                float(lat), float(lon),
                mes, elevacion, pendiente,
                lluvia_3d, lluvia_7d, lluvia_15d, humedad,
            ]

            prob_log  = logistic.predecir(features) if logistic.modelo_existe() else None
            prob_lstm = lstm.predecir(features)     if lstm.modelo_existe()     else None
            prob_principal = prob_lstm if prob_lstm is not None else prob_log

            puntos.append({
                "lat":           round(float(lat), 4),
                "lon":           round(float(lon), 4),
                "prob_logistic": round(prob_log, 4)  if prob_log  is not None else None,
                "prob_lstm":     round(prob_lstm, 4) if prob_lstm is not None else None,
                "alerta":        nivel_alerta(prob_principal),
            })

    print(f"[Heatmap] {len(puntos)} puntos generados.")
    return jsonify({"ok": True, "puntos": puntos})
