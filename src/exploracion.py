"""Análisis exploratorio: tamaño, variables, distribuciones y variables RFM."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from datos import RAIZ, calcular_rfm, cargar_crudo, limpiar, transformar_rfm

FIG = RAIZ / "resultados" / "figuras"
TAB = RAIZ / "resultados" / "tablas"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
COLOR = "#2a6f97"


def guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(FIG / nombre, bbox_inches="tight")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    crudo = cargar_crudo()

    print("Dimensiones originales:", crudo.shape)
    print("\nTipos de datos:\n", crudo.dtypes)
    nulos = crudo.isna().sum().rename("nulos").to_frame()
    nulos["porcentaje"] = (nulos["nulos"] / len(crudo) * 100).round(2)
    print("\nValores nulos:\n", nulos)
    nulos.to_csv(TAB / "nulos.csv")

    df, rep = limpiar(crudo)
    pd.Series(rep).to_csv(TAB / "reporte_limpieza.csv", header=["filas"])
    print(f"\nPeriodo: {df['InvoiceDate'].min():%Y-%m-%d} a {df['InvoiceDate'].max():%Y-%m-%d}")
    print(f"Facturas: {df['Invoice'].nunique():,} | Productos: {df['StockCode'].nunique():,} | "
          f"Clientes: {df['Customer ID'].nunique():,} | Países: {df['Country'].nunique()}")

    mensual = df.set_index("InvoiceDate").resample("ME")["Monto"].sum() / 1e3
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(mensual.index, mensual.values, color=COLOR, marker="o", ms=3)
    ax.set_title("Ventas mensuales (miles de £)")
    ax.set_ylabel("Miles de £")
    guardar(fig, "ventas_mensuales.png")

    paises = df.groupby("Country")["Customer ID"].nunique().sort_values(ascending=False).head(10)
    paises.to_csv(TAB / "top_paises.csv", header=["clientes"])
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.barh(paises.index[::-1], paises.values[::-1], color=COLOR)
    ax.set_title("Top 10 países por número de clientes")
    guardar(fig, "top_paises.png")

    rfm = calcular_rfm(df)
    desc = rfm.describe().T
    desc["asimetria"] = rfm.skew()
    desc.round(2).to_csv(TAB / "descripcion_rfm.csv")
    print("\nEstadísticos RFM:\n", desc.round(2))

    log = transformar_rfm(rfm)
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.5))
    for i, col in enumerate(rfm.columns):
        axes[0, i].hist(rfm[col], bins=50, color=COLOR)
        axes[0, i].set_title(f"{col} (original)")
        axes[1, i].hist(log[col], bins=50, color="#61a5c2")
        axes[1, i].set_title(f"{col} (log1p)")
    guardar(fig, "distribucion_rfm.png")

    corr = log.corr().round(3)
    corr.to_csv(TAB / "correlacion_rfm_log.csv")
    print("\nCorrelación (log RFM):\n", corr)


if __name__ == "__main__":
    main()
