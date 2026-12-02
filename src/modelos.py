"""Baseline (segmentación RFM por cuantiles) y K-Means: elección de k con el conjunto de validación."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from datos import RAIZ, SEMILLA, obtener_rfm, particion, transformar_rfm

FIG = RAIZ / "resultados" / "figuras"
TAB = RAIZ / "resultados" / "tablas"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})


def puntajes_rfm(rfm):
    """Puntaje 1-5 por quintiles. En Recencia, menos días = mejor puntaje."""
    r = pd.qcut(rfm["Recencia"], 5, labels=[5, 4, 3, 2, 1]).astype(int)
    f = pd.qcut(rfm["Frecuencia"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    m = pd.qcut(rfm["Monto"], 5, labels=[1, 2, 3, 4, 5]).astype(int)
    return pd.DataFrame({"R": r, "F": f, "M": m}, index=rfm.index)


def segmento_baseline(p):
    """Reglas fijas sobre los puntajes R y FM (promedio de F y M)."""
    r, fm = p["R"], (p["F"] + p["M"]) / 2
    if r >= 4 and fm >= 4:
        return "Campeones"
    if r >= 3 and fm >= 3:
        return "Leales"
    if r >= 4 and fm < 3:
        return "Nuevos / Prometedores"
    if r <= 2 and fm >= 3:
        return "En riesgo"
    if r == 3:
        return "Necesitan atención"
    return "Perdidos / Hibernando"


def metricas(X, etiquetas):
    return {
        "silueta": silhouette_score(X, etiquetas, random_state=SEMILLA),
        "davies_bouldin": davies_bouldin_score(X, etiquetas),
        "calinski_harabasz": calinski_harabasz_score(X, etiquetas),
        "n_grupos": len(np.unique(etiquetas)),
    }


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rfm = obtener_rfm()

    # Partición 60/20/20: se entrena con 60 %, se eligen parámetros con 20 % (validación)
    # y el 20 % restante (prueba) solo se usa para el resultado final
    idx_train, idx_val, idx_test, escalador, X_train, X_val, X_test = particion(rfm)
    print(f"Clientes entrenamiento: {len(idx_train):,} | validación: {len(idx_val):,} | prueba: {len(idx_test):,}")

    # Baseline
    seg = puntajes_rfm(rfm).apply(segmento_baseline, axis=1)
    dist = seg.value_counts().rename("clientes").to_frame()
    dist["porcentaje"] = (dist["clientes"] / len(seg) * 100).round(1)
    perfil_base = rfm.join(seg.rename("Segmento")).groupby("Segmento").mean().round(1)
    dist.join(perfil_base).to_csv(TAB / "baseline_segmentos.csv")
    print("\nBaseline RFM por cuantiles:\n", dist.join(perfil_base))

    codigos_test = pd.factorize(seg.loc[idx_test])[0]
    m_base = metricas(X_test, codigos_test)

    # K-Means: método del codo y silueta (en validación) para k = 2..10
    filas = []
    for k in range(2, 11):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(X_train)
        filas.append({
            "k": k,
            "inercia": km.inertia_,
            "silueta_train": silhouette_score(X_train, km.labels_, random_state=SEMILLA),
            "silueta_val": silhouette_score(X_val, km.predict(X_val), random_state=SEMILLA),
        })
    barrido = pd.DataFrame(filas).set_index("k").round(4)
    barrido.to_csv(TAB / "kmeans_barrido_k.csv")
    print("\nBarrido de k:\n", barrido)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    a1.plot(barrido.index, barrido["inercia"], marker="o", color="#2a6f97")
    a1.set(title="Método del codo", xlabel="k", ylabel="Inercia (SSE)")
    a2.plot(barrido.index, barrido["silueta_train"], marker="o", label="entrenamiento", color="#2a6f97")
    a2.plot(barrido.index, barrido["silueta_val"], marker="s", label="validación", color="#e07a5f")
    a2.set(title="Coeficiente de silueta", xlabel="k", ylabel="Silueta")
    a2.legend()
    fig.tight_layout()
    fig.savefig(FIG / "codo_silueta.png", bbox_inches="tight")
    plt.close(fig)

    # Resultado final en prueba: K-Means con k=4 (elegido en validación) y con 6 grupos como el baseline
    resultados = {"Baseline RFM cuantiles": m_base}
    for k in (4, m_base["n_grupos"]):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(X_train)
        resultados[f"K-Means k={k}"] = metricas(X_test, km.predict(X_test))
    comp = pd.DataFrame(resultados).T.round(3)
    comp.to_csv(TAB / "comparacion_baseline.csv")
    print("\nComparación con el baseline (conjunto de prueba):\n", comp)

    km4 = KMeans(n_clusters=4, n_init=10, random_state=SEMILLA).fit(X_train)
    etiquetas = km4.predict(escalador.transform(transformar_rfm(rfm)))
    perfil = rfm.assign(Cluster=etiquetas).groupby("Cluster").agg(
        Clientes=("Recencia", "size"), Recencia=("Recencia", "mean"),
        Frecuencia=("Frecuencia", "mean"), Monto=("Monto", "mean"),
    ).round(1)
    perfil.to_csv(TAB / "kmeans_k4_perfil.csv")
    print("\nPerfil K-Means k=4:\n", perfil)

    X_todo = escalador.transform(transformar_rfm(rfm))
    pca = PCA(n_components=2, random_state=SEMILLA).fit(X_todo)
    Z = pca.transform(X_todo)
    print(f"\nVarianza explicada PCA (2 comp.): {pca.explained_variance_ratio_.sum():.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colores = ["#2a6f97", "#e07a5f", "#81b29a", "#f2cc8f", "#6d597a", "#3d405b"]
    for c in range(4):
        axes[0].scatter(*Z[etiquetas == c].T, s=4, alpha=0.5, color=colores[c], label=f"Cluster {c}")
    axes[0].set_title("K-Means k=4 (PCA)")
    axes[0].legend(markerscale=3, fontsize=8)
    for i, s in enumerate(seg.unique()):
        mask = (seg == s).values
        axes[1].scatter(*Z[mask].T, s=4, alpha=0.5, color=colores[i], label=s)
    axes[1].set_title("Baseline RFM por cuantiles (PCA)")
    axes[1].legend(markerscale=3, fontsize=7)
    for ax in axes:
        ax.set(xlabel="PC1", ylabel="PC2")
    fig.tight_layout()
    fig.savefig(FIG / "pca_kmeans_vs_baseline.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
