import os
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.transform import rowcol

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

CATALOG_PATH = os.path.join(RAW_DIR, "Global_Landslide_Catalog_Export_rows.csv")
SRTM_PATH    = os.path.join(RAW_DIR, "output_SRTMGL1.tif")
ERA5_PATH    = os.path.join(RAW_DIR, "era5_lapaz.nc")
DATASET_PATH = os.path.join(PROCESSED_DIR, "dataset_final.csv")

# Bounding box de La Paz
LAT_MIN, LAT_MAX = -16.7, -16.3
LON_MIN, LON_MAX = -68.3, -67.9


def load_catalog() -> pd.DataFrame:
    df = pd.read_csv(CATALOG_PATH, parse_dates=["event_date"])
    df = df.dropna(subset=["latitude", "longitude", "event_date"])
    return df


def extract_elevation_slope(lat: float, lon: float, src: rasterio.DatasetReader):
    try:
        row, col = rowcol(src.transform, lon, lat)
        window = src.read(1, window=rasterio.windows.Window(col - 1, row - 1, 3, 3))
        if window.shape != (3, 3):
            return np.nan, np.nan
        elev = float(window[1, 1])
        dy = float(window[2, 1] - window[0, 1])
        dx = float(window[1, 2] - window[1, 0])
        slope = float(np.sqrt(dx**2 + dy**2))
        return elev, slope
    except Exception:
        return np.nan, np.nan


def extract_era5_features(lat: float, lon: float, date: pd.Timestamp, ds: xr.Dataset):
    try:
        punto = ds.sel(latitude=lat, longitude=lon, method="nearest")
        fecha_fin = pd.Timestamp(date)
        fecha_ini_3  = fecha_fin - pd.Timedelta(days=2)
        fecha_ini_7  = fecha_fin - pd.Timedelta(days=6)
        fecha_ini_15 = fecha_fin - pd.Timedelta(days=14)

        tp = punto["tp"].sel(valid_time=slice(fecha_ini_15, fecha_fin)).values * 1000  # m → mm

        lluvia_3d  = float(np.nansum(tp[-3:]))  if len(tp) >= 3  else np.nan
        lluvia_7d  = float(np.nansum(tp[-7:]))  if len(tp) >= 7  else np.nan
        lluvia_15d = float(np.nansum(tp))       if len(tp) >= 15 else np.nan

        humedad = float(
            punto["swvl1"]
            .sel(valid_time=fecha_fin, method="nearest")
            .values
        )
        return lluvia_3d, lluvia_7d, lluvia_15d, humedad
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


def generate_negative_samples(df_pos: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Genera negativos en La Paz en todos los meses del año.
    La separación positivo/negativo viene de la lluvia real del ERA5, no del mes."""
    rng = np.random.default_rng(seed)

    lats = rng.uniform(LAT_MIN, LAT_MAX, n)
    lons = rng.uniform(LON_MIN, LON_MAX, n)

    years  = rng.integers(2000, 2024, size=n)
    months = rng.integers(1, 13, size=n)   # todos los meses
    days   = rng.integers(1, 28, size=n)
    dates  = pd.to_datetime({"year": years, "month": months, "day": days})

    return pd.DataFrame({
        "latitude":          lats,
        "longitude":         lons,
        "event_date":        dates,
        "landslide_trigger": "none",
        "label":             0,
    })


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH)


def calcular_percentiles_lapaz() -> dict:
    """Calcula percentiles de lluvia y humedad del ERA5 sobre La Paz para normalización local."""
    ds = xr.open_dataset(ERA5_PATH)
    punto = ds.sel(latitude=-16.5, longitude=-68.15, method="nearest")

    tp_diario = punto["tp"].values * 1000  # m → mm

    n = len(tp_diario)
    lluvia_3d  = np.array([np.nansum(tp_diario[max(0, i-2):i+1]) for i in range(n)])
    lluvia_7d  = np.array([np.nansum(tp_diario[max(0, i-6):i+1]) for i in range(n)])
    lluvia_15d = np.array([np.nansum(tp_diario[max(0, i-14):i+1]) for i in range(n)])
    humedad    = punto["swvl1"].values

    percentiles = {}
    for nombre, serie in [("lluvia_3d", lluvia_3d), ("lluvia_7d", lluvia_7d),
                          ("lluvia_15d", lluvia_15d), ("humedad", humedad)]:
        percentiles[nombre] = {
            p: float(np.nanpercentile(serie, p))
            for p in [10, 25, 50, 75, 90, 95, 99]
        }

    ds.close()
    return percentiles


def escalar_por_percentiles(valor: float, nombre: str, percentiles: dict) -> float:
    """Convierte un valor absoluto a escala 0-1 según percentiles locales de La Paz."""
    p = percentiles[nombre]
    if valor <= p[10]:   return 0.0
    if valor <= p[25]:   return 0.1
    if valor <= p[50]:   return 0.3
    if valor <= p[75]:   return 0.5
    if valor <= p[90]:   return 0.7
    if valor <= p[95]:   return 0.85
    if valor <= p[99]:   return 0.95
    return 1.0
