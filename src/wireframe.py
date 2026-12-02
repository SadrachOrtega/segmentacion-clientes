"""Boceto (wireframe) de la interfaz Streamlit prevista."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from datos import RAIZ

BORDE, RELLENO, TEXTO = "#3d405b", "#f4f4f6", "#222222"


def caja(ax, x, y, w, h, texto="", fs=8, relleno=RELLENO, peso="normal", alin="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.008",
                                ec=BORDE, fc=relleno, lw=1))
    if texto:
        tx = x + w / 2 if alin == "center" else x + 0.01
        ax.text(tx, y + h / 2, texto, ha=alin, va="center", fontsize=fs, color=TEXTO, weight=peso)


def main():
    fig, ax = plt.subplots(figsize=(11, 6.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    caja(ax, 0, 0, 1, 1, relleno="white")
    caja(ax, 0, 0.93, 1, 0.07, "Segmentación de Clientes para Marketing  |  Online Retail II", 11,
         "#dfe7ef", "bold")

    caja(ax, 0.01, 0.02, 0.22, 0.89, relleno="#eef1f5")
    ax.text(0.12, 0.88, "Panel lateral", ha="center", fontsize=9, weight="bold")
    controles = [
        "Fuente: dataset UCI / subir CSV",
        "Periodo de análisis (fechas)",
        "Algoritmo: K-Means /\nJerárquico / DBSCAN",
        "Clusters k:  2 ──●──── 10",
        "eps / min_samples (DBSCAN)",
        "Mostrar baseline RFM  [✓]",
        "[ Ejecutar segmentación ]",
        "[ Descargar segmentos CSV ]",
    ]
    for i, c in enumerate(controles):
        caja(ax, 0.02, 0.78 - i * 0.095, 0.2, 0.07, c, 7, "white", alin="left")

    pestanas = ["Datos", "Clusters", "Perfiles", "Campañas", "Comparación"]
    for i, p in enumerate(pestanas):
        caja(ax, 0.25 + i * 0.145, 0.85, 0.135, 0.05, p, 8, "#dfe7ef" if i == 1 else "white",
             "bold" if i == 1 else "normal")

    for i, kpi in enumerate(["Clientes: 5.878", "k elegido: 4", "Silueta: 0,36", "Davies-Bouldin: 0,91"]):
        caja(ax, 0.25 + i * 0.185, 0.74, 0.17, 0.08, kpi, 8)

    caja(ax, 0.25, 0.30, 0.42, 0.41, "Dispersión PCA (PC1 vs PC2)\ncoloreada por cluster", 9)
    caja(ax, 0.69, 0.51, 0.3, 0.2, "Codo (inercia vs k)", 8)
    caja(ax, 0.69, 0.30, 0.3, 0.19, "Silueta vs k", 8)

    caja(ax, 0.25, 0.03, 0.42, 0.24,
         "Tabla de perfil por segmento\nN° clientes | Recencia | Frecuencia | Monto | % ventas", 8)
    caja(ax, 0.69, 0.03, 0.3, 0.24,
         "Tarjeta de campaña sugerida\nSegmento: \"Clientes VIP\"\nAcción: programa de fidelización,\n"
         "acceso anticipado, sin descuento\nCanal: correo personalizado", 7.5, "#fdf3e1")

    fig.savefig(RAIZ / "resultados" / "figuras" / "wireframe_interfaz.png", dpi=150, bbox_inches="tight")
    print("Wireframe guardado en resultados/figuras/wireframe_interfaz.png")


if __name__ == "__main__":
    main()
