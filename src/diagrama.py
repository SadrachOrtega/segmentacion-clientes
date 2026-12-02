"""Diagrama de flujo del sistema final (entrada, procesamiento y salida)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from datos import RAIZ

BORDE, TEXTO = "#3d405b", "#222222"
FONDOS = {"entrada": "#e3ecf6", "proceso": "#edf3e9", "salida": "#fbefe2"}


def zona(ax, x, y, w, h, titulo, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                fc=color, ec="#c8c8c8", lw=1))
    ax.text(x + w / 2, y + h + 0.018, titulo, ha="center", fontsize=12, weight="bold", color=BORDE)


def caja(ax, x, y, w, h, texto, relleno="white", negrita=False, fs=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=relleno, ec=BORDE, lw=1.4))
    ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=fs, color=TEXTO,
            weight="bold" if negrita else "normal", linespacing=1.35)


def flecha(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, color=BORDE, lw=1.4))


def main():
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    zona(ax, 0.01, 0.04, 0.145, 0.86, "ENTRADA", FONDOS["entrada"])
    zona(ax, 0.17, 0.04, 0.635, 0.86, "PROCESAMIENTO", FONDOS["proceso"])
    zona(ax, 0.82, 0.04, 0.17, 0.86, "SALIDA", FONDOS["salida"])

    caja(ax, 0.02, 0.36, 0.125, 0.25, "Online Retail II\n(UCI, CC BY 4.0)\n\n1.067.371 filas\n8 variables\n2009-2011",
         fs=8.6)

    # Fila 1: preparación de datos
    caja(ax, 0.185, 0.70, 0.18, 0.15, "1. Limpieza (datos.py)\nsin cliente, cancelaciones,\nprecio/cant. ≤ 0, duplicados\n→ 779.425 filas")
    caja(ax, 0.40, 0.70, 0.17, 0.15, "2. Variables RFM (datos.py)\nRecencia, Frecuencia,\nMonto por cliente\n→ 5.878 clientes")
    caja(ax, 0.605, 0.70, 0.185, 0.15, "3. Transformación y partición\nlog1p + StandardScaler\n60/20/20 con semilla 42\nescalador ajustado solo\ncon entrenamiento", fs=7.8)

    # Fila 2: modelos
    caja(ax, 0.185, 0.43, 0.135, 0.17, "Baseline\nRFM por cuantiles\n(reglas fijas)\n6 segmentos", "#fdf5dc", True)
    caja(ax, 0.335, 0.43, 0.16, 0.17, "K-Means (modelo final)\nk = 2…10 con codo y\nsilueta en validación\nk = 4, n_init = 10", "#dcefe0", True)
    caja(ax, 0.51, 0.43, 0.135, 0.17, "Jerárquico Ward\nk elegido en\nvalidación\nk = 4", "#eceaf3", True)
    caja(ax, 0.66, 0.43, 0.13, 0.17, "DBSCAN\nk-distancia y\nbarrido en\nvalidación\neps 0,4 · min 6", "#eceaf3", True, fs=7.8)

    # Fila 3: evaluación e interpretación
    caja(ax, 0.185, 0.10, 0.29, 0.21, "4. Evaluación (20 % de prueba, una sola vez)\nSilueta · Davies-Bouldin · Calinski-Harabasz · ARI\nConfiguraciones, variable extra y\nestabilidad entre semillas (validación)")
    caja(ax, 0.50, 0.10, 0.29, 0.21, "5. Interpretación (segmentos.py)\nNombre y campaña por segmento\nCruce con el baseline y análisis por país\nModelo guardado: segmentador.joblib")

    caja(ax, 0.835, 0.68, 0.14, 0.15, "Tablas, figuras\ny logs\n(resultados/)")
    caja(ax, 0.835, 0.43, 0.14, 0.17, "Segmentos por\ncliente (CSV)\nperfiles +\ncampañas")
    caja(ax, 0.835, 0.12, 0.14, 0.21, "Interfaz Streamlit\n(app.py)\nfiltros por periodo\ny país, cliente nuevo", "#dcefe0", True)

    flecha(ax, (0.145, 0.53), (0.185, 0.76))
    flecha(ax, (0.365, 0.775), (0.40, 0.775))
    flecha(ax, (0.57, 0.775), (0.605, 0.775))
    for x in (0.2525, 0.415, 0.5775, 0.725):
        flecha(ax, (0.70, 0.70), (x, 0.60))
    flecha(ax, (0.2525, 0.43), (0.30, 0.31))
    flecha(ax, (0.415, 0.43), (0.36, 0.31))
    flecha(ax, (0.5775, 0.43), (0.40, 0.31))
    flecha(ax, (0.725, 0.43), (0.44, 0.31))
    flecha(ax, (0.475, 0.205), (0.50, 0.205))
    flecha(ax, (0.79, 0.25), (0.835, 0.755))
    flecha(ax, (0.79, 0.22), (0.835, 0.515))
    flecha(ax, (0.79, 0.19), (0.835, 0.225))

    fig.savefig(RAIZ / "resultados" / "figuras" / "diagrama_flujo.png", dpi=150, bbox_inches="tight")
    print("Diagrama guardado en resultados/figuras/diagrama_flujo.png")


if __name__ == "__main__":
    main()
