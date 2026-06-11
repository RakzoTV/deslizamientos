import os
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from flask import Blueprint, jsonify
from app.utils.data_loader import (
    SRTM_PATH,
    ERA5_PATH,
    DATASET_PATH,
    PROCESSED_DIR,
    LAT_MIN, LAT_MAX, LON_MIN, LON_MAX,
    extract_elevation_slope,
)

bp_preprocess = Blueprint("preprocess", __name__)

# Grilla ERA5 de La Paz (5×5 puntos)
ERA5_LATS = np.linspace(-16.7, -16.3, 5)
ERA5_LONS = np.linspace(-68.3, -67.9, 5)

# Umbrales físicos para La Paz documentados en literatura andina
# Un día es "positivo" si supera CUALQUIERA de estos umbrales
UMBRAL_LLUVIA_3D  = 30.0   # mm en 3 días  (eventos registrados BO ≥ 25mm/3d)
UMBRAL_LLUVIA_7D  = 50.0   # mm en 7 días
UMBRAL_LLUVIA_15D = 90.0   # mm en 15 días
UMBRAL_HUMEDAD    = 0.40   # m³/m³ — suelo saturado


def _es_positivo(l3, l7, l15, hum):
    return (
        l3  >= UMBRAL_LLUVIA_3D  or
        l7  >= UMBRAL_LLUVIA_7D  or
        l15 >= UMBRAL_LLUVIA_15D or
        hum >= UMBRAL_HUMEDAD
    )


@bp_preprocess.route("/api/preprocess", methods=["POST"])
def preprocess():
    print("[Preprocess] Iniciando preprocesamiento basado en ERA5 La Paz...")
    print(f"[Preprocess] Umbrales: lluvia_3d>={UMBRAL_LLUVIA_3D}mm | lluvia_7d>={UMBRAL_LLUVIA_7D}mm | lluvia_15d>={UMBRAL_LLUVIA_15D}mm | humedad>={UMBRAL_HUMEDAD}")

    print("[Preprocess] Abriendo ERA5 y SRTM...")
    era5_ds  = xr.open_dataset(ERA5_PATH)
    srtm_src = rasterio.open(SRTM_PATH)

    registros = []
    total_puntos = len(ERA5_LATS) * len(ERA5_LONS)
    punto_idx = 0

    for lat in ERA5_LATS:
        for lon in ERA5_LONS:
            punto_idx += 1
            print(f"[Preprocess] Procesando punto {punto_idx}/{total_puntos}: ({lat:.2f}, {lon:.2f})")

            punto = era5_ds.sel(latitude=lat, longitude=lon, method="nearest")
            tp_diario = punto["tp"].values * 1000        # m → mm
            hum_diario = punto["swvl1"].values
            fechas = pd.to_datetime(punto["valid_time"].values)

            n = len(fechas)
            elev, slope = extract_elevation_slope(float(lat), float(lon), srtm_src)
            if np.isnan(elev):
                elev, slope = 3600.0, 15.0

            for i in range(14, n):   # saltar primeros 14 días (ventana incompleta)
                l3  = float(np.nansum(tp_diario[i-2:i+1]))
                l7  = float(np.nansum(tp_diario[i-6:i+1]))
                l15 = float(np.nansum(tp_diario[i-14:i+1]))
                hum = float(hum_diario[i])

                label = 1 if _es_positivo(l3, l7, l15, hum) else 0

                registros.append({
                    "lat":       float(lat),
                    "lon":       float(lon),
                    "mes":       int(fechas[i].month),
                    "elevacion": elev,
                    "pendiente": slope,
                    "lluvia_3d":  l3,
                    "lluvia_7d":  l7,
                    "lluvia_15d": l15,
                    "humedad":    hum,
                    "label":      label,
                })

    srtm_src.close()
    era5_ds.close()

    df = pd.DataFrame(registros)
    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())
    print(f"[Preprocess] Total registros: {len(df)}  |  positivos={n_pos}  negativos={n_neg}")
    print(f"[Preprocess] Ratio positivos: {100*n_pos/len(df):.1f}%")

    # Subsamplear negativos para balancear si hay demasiados
    if n_neg > n_pos * 3:
        df_pos = df[df["label"] == 1]
        df_neg = df[df["label"] == 0].sample(n=n_pos * 3, random_state=42)
        df = pd.concat([df_pos, df_neg], ignore_index=True).sample(frac=1, random_state=42)
        print(f"[Preprocess] Subsampleado → {len(df)} filas (3:1 neg:pos)")

    df = df.dropna()
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    print(f"[Preprocess] Dataset guardado: {DATASET_PATH} ({len(df)} filas)")

    return jsonify({
        "ok": True,
        "filas_totales": len(df),
        "positivos": int((df["label"] == 1).sum()),
        "negativos": int((df["label"] == 0).sum()),
        "columnas": list(df.columns),
        "umbrales": {
            "lluvia_3d": UMBRAL_LLUVIA_3D,
            "lluvia_7d": UMBRAL_LLUVIA_7D,
            "lluvia_15d": UMBRAL_LLUVIA_15D,
            "humedad": UMBRAL_HUMEDAD,
        }
    })
