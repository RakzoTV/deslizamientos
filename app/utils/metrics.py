import numpy as np
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def calcular_metricas(y_true, y_pred, y_prob=None) -> dict:
    cm = confusion_matrix(y_true, y_pred).tolist()
    metricas = {
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "confusion_matrix": cm,
    }
    if y_prob is not None:
        try:
            metricas["auc_roc"] = round(roc_auc_score(y_true, y_prob), 4)
        except ValueError:
            metricas["auc_roc"] = None
            print("  AUC-ROC   : no calculable (solo una clase en test set)")

    _log_metricas(metricas)
    return metricas


def _log_metricas(m: dict):
    print("=" * 40)
    print(f"  Precision : {m['precision']}")
    print(f"  Recall    : {m['recall']}  ← métrica crítica")
    print(f"  F1        : {m['f1']}")
    if "auc_roc" in m:
        print(f"  AUC-ROC   : {m['auc_roc']}")
    print(f"  Matriz de confusión: {m['confusion_matrix']}")
    print("=" * 40)


def nivel_alerta(probabilidad: float) -> str:
    if probabilidad >= 0.85:
        return "rojo"
    elif probabilidad >= 0.60:
        return "naranja"
    elif probabilidad >= 0.30:
        return "amarillo"
    return "verde"
