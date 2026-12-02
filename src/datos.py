"""Descarga, limpieza y construcción de variables RFM del dataset Online Retail II (UCI)."""
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
RAW = RAIZ / "data" / "raw"
PROC = RAIZ / "data" / "processed"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
XLSX = RAW / "online_retail_II.xlsx"
CSV = PROC / "transacciones.csv"
LIMPIAS = PROC / "transacciones_limpias.csv.gz"
INFO = PROC / "clientes_info.csv"
SEMILLA = 42
COLUMNAS = ["Recencia", "Frecuencia", "Monto"]


def descargar():
    RAW.mkdir(parents=True, exist_ok=True)
    if XLSX.exists():
        return
    with urlopen(URL) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(RAW)


def cargar_crudo():
    """Une las dos hojas (2009-2010 y 2010-2011) y cachea en CSV para no releer el Excel."""
    PROC.mkdir(parents=True, exist_ok=True)
    if CSV.exists():
        return pd.read_csv(CSV, dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])
    descargar()
    hojas = pd.read_excel(XLSX, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    df = pd.concat(hojas.values(), ignore_index=True)
    df.to_csv(CSV, index=False)
    return df


def limpiar(df):
    """Elimina registros sin cliente, cancelaciones, cantidades/precios no positivos y duplicados."""
    reporte = {"filas_originales": len(df)}
    df = df.dropna(subset=["Customer ID"])
    reporte["sin_cliente_eliminadas"] = reporte["filas_originales"] - len(df)
    n = len(df)
    df = df[~df["Invoice"].str.startswith("C")]
    reporte["cancelaciones_eliminadas"] = n - len(df)
    n = len(df)
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    reporte["cantidad_o_precio_invalido"] = n - len(df)
    n = len(df)
    df = df.drop_duplicates()
    reporte["duplicados_eliminados"] = n - len(df)
    df = df.assign(
        **{"Customer ID": df["Customer ID"].astype(int), "Monto": df["Quantity"] * df["Price"]}
    )
    reporte["filas_finales"] = len(df)
    return df.reset_index(drop=True), reporte


def cargar_limpias():
    """Transacciones ya limpias (versión liviana que se entrega con el proyecto)."""
    if LIMPIAS.exists():
        return pd.read_csv(LIMPIAS, dtype={"Invoice": str, "StockCode": str}, parse_dates=["InvoiceDate"])
    df, _ = limpiar(cargar_crudo())
    return df


def calcular_rfm(df, fecha_ref=None):
    """Recencia (días desde la última compra), Frecuencia (n° de facturas) y Monto (gasto total).

    Si no se indica la fecha de referencia, se usa el día siguiente a la última compra del archivo.
    """
    if fecha_ref is None:
        fecha_ref = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = df.groupby("Customer ID").agg(
        Recencia=("InvoiceDate", lambda s: (fecha_ref - s.max()).days),
        Frecuencia=("Invoice", "nunique"),
        Monto=("Monto", "sum"),
    )
    return rfm


def info_clientes(df):
    """País principal de cada cliente y n° de productos distintos que compró (para análisis extra)."""
    return df.groupby("Customer ID").agg(
        Pais=("Country", lambda s: s.mode().iat[0]),
        Productos=("StockCode", "nunique"),
    )


def transformar_rfm(rfm):
    """log1p para reducir la asimetría antes de escalar (las tres variables tienen cola larga a la derecha)."""
    return np.log1p(rfm[COLUMNAS])


def particion(rfm):
    """Separa 60 % entrenamiento, 20 % validación y 20 % prueba, y escala usando solo entrenamiento.

    - Entrenamiento: para ajustar el escalador y los modelos.
    - Validación: para elegir parámetros (k, eps, configuración).
    - Prueba: se usa una sola vez al final, para reportar el resultado.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    idx_train, idx_resto = train_test_split(rfm.index, test_size=0.4, random_state=SEMILLA)
    idx_val, idx_test = train_test_split(idx_resto, test_size=0.5, random_state=SEMILLA)
    escalador = StandardScaler().fit(transformar_rfm(rfm.loc[idx_train]))
    X_train, X_val, X_test = (escalador.transform(transformar_rfm(rfm.loc[i]))
                              for i in (idx_train, idx_val, idx_test))
    return idx_train, idx_val, idx_test, escalador, X_train, X_val, X_test


def obtener_rfm():
    ruta = PROC / "rfm.csv"
    if ruta.exists():
        return pd.read_csv(ruta, index_col="Customer ID")
    rfm = calcular_rfm(cargar_limpias())
    rfm.to_csv(ruta)
    return rfm


def obtener_info():
    if INFO.exists():
        return pd.read_csv(INFO, index_col="Customer ID")
    info = info_clientes(cargar_limpias())
    info.to_csv(INFO)
    return info


if __name__ == "__main__":
    df, rep = limpiar(cargar_crudo())
    for k, v in rep.items():
        print(f"{k:30s} {v:>10,}")
    df[["Invoice", "StockCode", "InvoiceDate", "Customer ID", "Country", "Monto"]].to_csv(
        LIMPIAS, index=False, compression="gzip")
    rfm = calcular_rfm(df)
    rfm.to_csv(PROC / "rfm.csv")
    info_clientes(df).to_csv(INFO)
    print(f"\nClientes únicos: {len(rfm):,}")
    print(rfm.describe().round(2))
    print(f"\nTransacciones limpias guardadas en {LIMPIAS.relative_to(RAIZ)} "
          f"({LIMPIAS.stat().st_size / 1e6:.1f} MB)")
