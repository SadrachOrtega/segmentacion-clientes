"""Modelo final (K-Means k=4): nombre de cada segmento, campaña sugerida y modelo guardado para la interfaz."""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from datos import RAIZ, SEMILLA, obtener_info, obtener_rfm, particion, transformar_rfm
from modelos import puntajes_rfm, segmento_baseline

FIG = RAIZ / "resultados" / "figuras"
TAB = RAIZ / "resultados" / "tablas"
MODELO = RAIZ / "modelos" / "segmentador.joblib"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

# Campaña pensada para cada tipo de cliente
CAMPANAS = {
    "VIP": {
        "objetivo": "Fidelizar y mantenerlos comprando",
        "accion": "Programa de fidelización, acceso anticipado a productos nuevos y atención preferente. "
                  "Evitar descuentos fuertes: ya compran sin ellos.",
        "canal": "Correo personalizado y ejecutivo de cuenta",
    },
    "Recientes poco frecuentes": {
        "objetivo": "Que vuelvan a comprar pronto",
        "accion": "Correo de bienvenida, recomendaciones según su primera compra y cupón "
                  "pequeño para la segunda compra.",
        "canal": "Correo automático",
    },
    "En riesgo": {
        "objetivo": "Recuperarlos antes de perderlos",
        "accion": "Campaña de reactivación del tipo «te echamos de menos», con un descuento "
                  "limitado en el tiempo y encuesta corta de satisfacción.",
        "canal": "Correo y llamada a los de mayor gasto",
    },
    "Perdidos": {
        "objetivo": "Reactivar con bajo costo",
        "accion": "Solo campañas masivas y baratas (temporada, liquidación). "
                  "No conviene invertir mucho en este grupo.",
        "canal": "Correo masivo",
    },
}
ORDEN = list(CAMPANAS)


def nombrar_clusters(centros_rfm):
    """Pone nombre a cada cluster según sus promedios (los números de cluster pueden cambiar, los perfiles no).

    - VIP: el que más gasta.
    - Perdidos: el que lleva más días sin comprar.
    - De los dos que quedan, el que compró hace menos días es 'Recientes poco frecuentes' y el otro 'En riesgo'.
    """
    nombres = {}
    vip = centros_rfm["Monto"].idxmax()
    perdidos = centros_rfm.drop(vip)["Recencia"].idxmax()
    resto = centros_rfm.drop([vip, perdidos]).sort_values("Recencia")
    nombres[vip] = "VIP"
    nombres[perdidos] = "Perdidos"
    nombres[resto.index[0]] = "Recientes poco frecuentes"
    nombres[resto.index[1]] = "En riesgo"
    return nombres


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    MODELO.parent.mkdir(parents=True, exist_ok=True)
    rfm = obtener_rfm()
    idx_train, idx_val, idx_test, escalador, X_train, X_val, X_test = particion(rfm)

    km = KMeans(n_clusters=4, n_init=10, random_state=SEMILLA).fit(X_train)
    # Centros en las unidades originales (días, facturas, libras) para poder leerlos
    centros = pd.DataFrame(np.expm1(escalador.inverse_transform(km.cluster_centers_)),
                           columns=["Recencia", "Frecuencia", "Monto"])
    nombres = nombrar_clusters(centros)
    print("Centros de K-Means en unidades originales:")
    print(centros.assign(Segmento=centros.index.map(nombres)).round(1).to_string())

    joblib.dump({"escalador": escalador, "modelo": km, "nombres": nombres, "campanas": CAMPANAS,
                 "columnas": ["Recencia", "Frecuencia", "Monto"], "semilla": SEMILLA}, MODELO)
    print(f"\nModelo guardado en {MODELO.relative_to(RAIZ)}")

    # Segmento de todos los clientes con el modelo guardado
    etiquetas = km.predict(escalador.transform(transformar_rfm(rfm)))
    clientes = rfm.assign(Segmento=pd.Series(etiquetas, index=rfm.index).map(nombres))
    clientes.to_csv(TAB / "clientes_segmentados.csv")

    perfil = clientes.groupby("Segmento").agg(
        Clientes=("Recencia", "size"), Recencia=("Recencia", "mean"), Frecuencia=("Frecuencia", "mean"),
        Monto=("Monto", "mean"), Ventas=("Monto", "sum"),
    ).reindex(ORDEN)
    perfil["%_clientes"] = perfil["Clientes"] / perfil["Clientes"].sum() * 100
    perfil["%_ventas"] = perfil["Ventas"] / perfil["Ventas"].sum() * 100
    perfil["Campaña"] = [CAMPANAS[s]["objetivo"] for s in perfil.index]
    perfil = perfil.drop(columns="Ventas").round(1)
    perfil.to_csv(TAB / "perfil_segmentos.csv")
    print("\nPerfil de los segmentos:\n", perfil.to_string())

    # ¿Cómo se reparten los segmentos del baseline dentro de los de K-Means?
    seg_base = puntajes_rfm(rfm).apply(segmento_baseline, axis=1)
    cruce = pd.crosstab(seg_base.rename("Baseline"), clientes["Segmento"].rename("K-Means"))[ORDEN]
    cruce.to_csv(TAB / "cruce_baseline_kmeans.csv")
    print("\nCruce baseline (filas) vs K-Means (columnas), n° de clientes:\n", cruce.to_string())

    # ¿Los segmentos se comportan igual dentro y fuera del Reino Unido? (posible sesgo por país)
    info = obtener_info()
    region = info["Pais"].eq("United Kingdom").map({True: "Reino Unido", False: "Otros países"})
    region = region.rename("Región")
    pais = pd.crosstab(clientes["Segmento"], region, normalize="columns").reindex(ORDEN) * 100
    pais["Total"] = clientes["Segmento"].value_counts(normalize=True).reindex(ORDEN) * 100
    gasto = clientes.join(region).groupby("Región")["Monto"].median()
    pais.round(1).to_csv(TAB / "segmentos_por_region.csv")
    print("\n% de clientes de cada región en cada segmento:\n", pais.round(1).to_string())
    print("\nGasto mediano por región (£):\n", gasto.round(1).to_string())
    # Silueta por región: ¿el modelo separa igual de bien a los clientes de afuera?
    X_todo = escalador.transform(transformar_rfm(rfm))
    for nombre in ("Reino Unido", "Otros países"):
        m = (region.reindex(rfm.index) == nombre).values
        print(f"Silueta {nombre}: {silhouette_score(X_todo[m], etiquetas[m], random_state=SEMILLA):.3f} "
              f"({m.sum()} clientes)")

    # Casos que el modelo clasifica de forma discutible
    vip = clientes[clientes["Segmento"] == "VIP"]
    print(f"\nVIP con más de 180 días sin comprar: {(vip['Recencia'] > 180).sum()} de {len(vip)}")

    # Gráfico: % de clientes vs % de ventas por segmento
    x = np.arange(len(ORDEN))
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar(x - 0.2, perfil["%_clientes"], 0.4, label="% de clientes", color="#2a6f97")
    ax.bar(x + 0.2, perfil["%_ventas"], 0.4, label="% de ventas", color="#e07a5f")
    for i, (c, v) in enumerate(zip(perfil["%_clientes"], perfil["%_ventas"])):
        ax.text(i - 0.2, c + 1, f"{c:.0f}%", ha="center", fontsize=8)
        ax.text(i + 0.2, v + 1, f"{v:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x, [c.replace(" poco", "\npoco") for c in ORDEN], fontsize=8)
    ax.set(title="Peso de cada segmento", ylabel="%")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "clientes_vs_ventas.png", bbox_inches="tight")
    plt.close(fig)

    # Mapa de calor del cruce baseline vs K-Means
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.imshow(cruce.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(cruce.shape[1]), [c.replace(" poco", "\npoco") for c in cruce.columns], fontsize=8)
    ax.set_yticks(range(cruce.shape[0]), cruce.index, fontsize=8)
    for i in range(cruce.shape[0]):
        for j in range(cruce.shape[1]):
            v = cruce.values[i, j]
            ax.text(j, i, v, ha="center", va="center", fontsize=8,
                    color="white" if v > cruce.values.max() / 2 else "black")
    ax.set(title="Baseline (filas) frente a K-Means (columnas)")
    fig.tight_layout()
    fig.savefig(FIG / "cruce_baseline_kmeans.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
