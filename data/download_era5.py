import os
import glob
import zipfile
import cdsapi
import xarray as xr
from dotenv import load_dotenv

load_dotenv()

RAW_DIR = os.path.join(os.path.dirname(__file__), "raw")
ERA5_PATH = os.path.join(RAW_DIR, "era5_lapaz.nc")


def get_era5_data() -> xr.Dataset:
    if os.path.exists(ERA5_PATH):
        print("ERA5 ya existe en disco, cargando...")
        return xr.open_dataset(ERA5_PATH)

    print("Descargando ERA5 por años...")
    c = cdsapi.Client(
        url=os.getenv("CDS_URL"),
        key=os.getenv("CDS_KEY"),
    )
    archivos = []

    for year in range(2000, 2024):
        path_year = os.path.join(RAW_DIR, f"era5_{year}.nc")
        path_zip  = os.path.join(RAW_DIR, f"era5_{year}.zip")

        if os.path.exists(path_year):
            print(f"  {year} ya existe, saltando...")
            archivos.append(path_year)
            continue

        print(f"  Descargando {year}...")
        c.retrieve(
            "reanalysis-era5-land",
            {
                "variable": [
                    "total_precipitation",
                    "volumetric_soil_water_layer_1",
                ],
                "year": [str(year)],
                "month": [f"{m:02d}" for m in range(1, 13)],
                "day": [f"{d:02d}" for d in range(1, 32)],
                "time": ["00:00"],
                "area": [-16.3, -68.3, -16.7, -67.9],
                "format": "netcdf",
            },
            path_zip,
        )

        print(f"  Descomprimiendo {year}...")
        with zipfile.ZipFile(path_zip, "r") as z:
            nombres = z.namelist()
            print(f"  Archivos dentro del zip: {nombres}")
            nc_dentro = [n for n in nombres if n.endswith(".nc")]
            if nc_dentro:
                z.extract(nc_dentro[0], RAW_DIR)
                os.rename(os.path.join(RAW_DIR, nc_dentro[0]), path_year)
            else:
                z.extractall(RAW_DIR)
                extraidos = glob.glob(os.path.join(RAW_DIR, "*.nc")) + \
                            glob.glob(os.path.join(RAW_DIR, "*.grib"))
                print(f"  Archivos extraídos: {extraidos}")

        os.remove(path_zip)
        archivos.append(path_year)
        print(f"  {year} listo.")

    print("Concatenando archivos...")
    ds = xr.open_mfdataset(archivos, combine="by_coords", engine="netcdf4")
    ds.to_netcdf(ERA5_PATH)
    print(f"ERA5 completo guardado en {ERA5_PATH}")

    return ds


if __name__ == "__main__":
    ds = get_era5_data()
    print(ds)
