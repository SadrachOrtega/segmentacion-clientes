"""Comparación de K-Means con clustering jerárquico (Ward), DBSCAN y el baseline RFM.

Todas las técnicas se ajustan con los mismos clientes de entrenamiento. Sus parámetros
(k, eps, min_samples) se eligen mirando el conjunto de validación, y el resultado final
se mide una sola vez con el conjunto de prueba, para que la comparación sea justa.
"""
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.neighbors import NearestNeighbors

from datos import RAIZ, SEMILLA, obtener_rfm, particion
from modelos import puntajes_rfm, segmento_baseline

FIG = RAIZ / "resultados" / "figuras"
TAB = RAIZ / "resultados" / "tablas"
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})
COLORES = ["#2a6f97", "#e07a5f", "#81b29a", "#f2cc8f", "#6d597a", "#3d405b"]
K = 4
MIN_SAMPLES = 6  # regla práctica: el doble del número de variables (R, F y M)
EPS = 0.4        # sale del gráfico de k-distancia (donde la curva empieza a subir fuerte)


def metricas(X, etiquetas):
    """Métricas internas. Los puntos marcados como ruido (-1) por DBSCAN no se cuentan."""
    dentro = etiquetas != -1
    X, etiquetas = X[dentro], etiquetas[dentro]
    if len(np.unique(etiquetas)) < 2:
        return {"silueta": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan,
                "n_grupos": len(np.unique(etiquetas)), "ruido_%": round((~dentro).mean() * 100, 1)}
    return {
        "silueta": silhouette_score(X, etiquetas, random_state=SEMILLA),
        "davies_bouldin": davies_bouldin_score(X, etiquetas),
        "calinski_harabasz": calinski_harabasz_score(X, etiquetas),
        "n_grupos": len(np.unique(etiquetas)),
        "ruido_%": round((~dentro).mean() * 100, 1),
    }


def asignar_centro_cercano(X_train, etiquetas_train, X_nuevo):
    """El jerárquico no tiene predict: a cada cliente nuevo le damos el grupo cuyo centro está más cerca."""
    grupos = np.unique(etiquetas_train)
    centros = np.array([X_train[etiquetas_train == g].mean(axis=0) for g in grupos])
    distancias = ((X_nuevo[:, None, :] - centros[None, :, :]) ** 2).sum(axis=2)
    return grupos[distancias.argmin(axis=1)]


def asignar_dbscan(modelo, X_train, X_nuevo):
    """Un cliente nuevo toma el grupo del punto núcleo más cercano si está a menos de eps; si no, es ruido."""
    nucleos = X_train[modelo.core_sample_indices_]
    etiquetas_nucleos = modelo.labels_[modelo.core_sample_indices_]
    dist, idx = NearestNeighbors(n_neighbors=1).fit(nucleos).kneighbors(X_nuevo)
    return np.where(dist[:, 0] <= modelo.eps, etiquetas_nucleos[idx[:, 0]], -1)


def ajustar_ward(X_train, k):
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X_train).labels_


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rfm = obtener_rfm()
    idx_train, idx_val, idx_test, escalador, X_train, X_val, X_test = particion(rfm)
    print(f"Clientes entrenamiento: {len(idx_train):,} | validación: {len(idx_val):,} | prueba: {len(idx_test):,}")

    # ---------- 1) Convergencia de K-Means (k=4) ----------
    # Se parte siempre de los mismos centros iniciales y se deja avanzar 1, 2, 3... iteraciones
    filas = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for it in range(1, 16):
            km = KMeans(n_clusters=K, n_init=1, max_iter=it, random_state=SEMILLA).fit(X_train)
            filas.append({"iteracion": it, "inercia": round(km.inertia_, 2)})
    conv = pd.DataFrame(filas).set_index("iteracion")
    conv.to_csv(TAB / "convergencia_kmeans.csv")
    km_final = KMeans(n_clusters=K, n_init=10, random_state=SEMILLA).fit(X_train)
    print(f"\nConvergencia K-Means: el modelo final se detuvo en {km_final.n_iter_} iteraciones "
          f"(inercia {km_final.inertia_:.1f})")
    print(conv.T.to_string())

    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(conv.index, conv["inercia"], marker="o", color=COLORES[0])
    ax.set(title="Convergencia de K-Means (k = 4)", xlabel="Iteración", ylabel="Inercia (SSE)")
    fig.tight_layout()
    fig.savefig(FIG / "convergencia_kmeans.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 2) Clustering jerárquico (Ward): barrido de k y dendrograma ----------
    filas = []
    for k in range(2, 9):
        lab_train = ajustar_ward(X_train, k)
        lab_val = asignar_centro_cercano(X_train, lab_train, X_val)
        filas.append({"k": k, "silueta_train": silhouette_score(X_train, lab_train, random_state=SEMILLA),
                      "silueta_val": silhouette_score(X_val, lab_val, random_state=SEMILLA)})
    barrido_ward = pd.DataFrame(filas).set_index("k").round(4)
    barrido_ward.to_csv(TAB / "ward_barrido_k.csv")
    print("\nJerárquico (Ward), barrido de k:\n", barrido_ward)

    Z = linkage(X_train, method="ward")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    dendrogram(Z, truncate_mode="lastp", p=30, ax=ax, color_threshold=Z[-K + 1, 2],
               above_threshold_color="#999999", no_labels=True)
    ax.axhline(Z[-K, 2] + (Z[-K + 1, 2] - Z[-K, 2]) / 2, ls="--", color="#e07a5f", lw=1)
    ax.set(title="Dendrograma (Ward) - corte en 4 grupos", ylabel="Distancia de unión")
    fig.tight_layout()
    fig.savefig(FIG / "dendrograma_ward.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 3) DBSCAN: gráfico de k-distancia y barrido de eps / min_samples ----------
    dist = NearestNeighbors(n_neighbors=MIN_SAMPLES).fit(X_train).kneighbors(X_train)[0][:, -1]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(np.sort(dist), color=COLORES[0])
    ax.axhline(EPS, ls="--", color="#e07a5f", lw=1, label=f"eps elegido = {EPS}")
    ax.set(title=f"Gráfico k-distancia (k = {MIN_SAMPLES})", xlabel="Clientes ordenados",
           ylabel=f"Distancia al vecino n° {MIN_SAMPLES}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "k_distancia_dbscan.png", bbox_inches="tight")
    plt.close(fig)

    filas = []
    for ms in (6, 10, 20):
        for eps in (0.2, 0.3, 0.4, 0.5, 0.6):
            db = DBSCAN(eps=eps, min_samples=ms).fit(X_train)
            m = metricas(X_val, asignar_dbscan(db, X_train, X_val))
            filas.append({"min_samples": ms, "eps": eps, "grupos": m["n_grupos"],
                          "ruido_%": m["ruido_%"], "silueta_sin_ruido": m["silueta"]})
    barrido_db = pd.DataFrame(filas).round(3)
    barrido_db.to_csv(TAB / "dbscan_barrido.csv", index=False)
    print("\nDBSCAN, barrido de parámetros (validación):\n", barrido_db.to_string(index=False))

    # ---------- 4) Comparación final en el conjunto de prueba ----------
    seg = puntajes_rfm(rfm).apply(segmento_baseline, axis=1)
    etiquetas_test, tiempos = {}, {}

    etiquetas_test["Baseline RFM cuantiles"] = pd.factorize(seg.loc[idx_test])[0]
    tiempos["Baseline RFM cuantiles"] = 0.0

    t0 = time.time()
    km = KMeans(n_clusters=K, n_init=10, random_state=SEMILLA).fit(X_train)
    etiquetas_test["K-Means k=4"] = km.predict(X_test)
    tiempos["K-Means k=4"] = time.time() - t0

    t0 = time.time()
    lab_ward = ajustar_ward(X_train, K)
    etiquetas_test["Jerárquico Ward k=4"] = asignar_centro_cercano(X_train, lab_ward, X_test)
    tiempos["Jerárquico Ward k=4"] = time.time() - t0

    t0 = time.time()
    db = DBSCAN(eps=EPS, min_samples=MIN_SAMPLES).fit(X_train)
    etiquetas_test[f"DBSCAN eps={EPS}, ms={MIN_SAMPLES}"] = asignar_dbscan(db, X_train, X_test)
    tiempos[f"DBSCAN eps={EPS}, ms={MIN_SAMPLES}"] = time.time() - t0

    ref = etiquetas_test["K-Means k=4"]
    comp = pd.DataFrame({n: metricas(X_test, e) for n, e in etiquetas_test.items()}).T
    comp["ARI_vs_KMeans"] = [adjusted_rand_score(ref, e) for e in etiquetas_test.values()]
    comp["tiempo_s"] = pd.Series(tiempos)
    comp = comp.astype(float).round(3)
    comp.to_csv(TAB / "comparacion_metodos.csv")
    print("\nComparación de técnicas (conjunto de prueba, n =", len(idx_test), "):\n", comp.to_string())

    tamanos = {n: pd.Series(e).value_counts().sort_index().to_dict() for n, e in etiquetas_test.items()}
    print("\nTamaño de los grupos en prueba (-1 = ruido):")
    for n, t in tamanos.items():
        print(f"  {n:28s} {t}")

    # PCA (solo para dibujar) con los tres algoritmos sobre los clientes de prueba
    Zp = PCA(n_components=2, random_state=SEMILLA).fit(X_train).transform(X_test)
    nombres = ["K-Means k=4", "Jerárquico Ward k=4", f"DBSCAN eps={EPS}, ms={MIN_SAMPLES}"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for ax, n in zip(axes, nombres):
        e = etiquetas_test[n]
        for i, g in enumerate(np.unique(e)):
            color = "#bbbbbb" if g == -1 else COLORES[i % len(COLORES)]
            ax.scatter(*Zp[e == g].T, s=4, alpha=0.6, color=color, label="Ruido" if g == -1 else f"Grupo {g}")
        ax.set(title=n, xlabel="PC1")
        ax.legend(markerscale=3, fontsize=7)
    axes[0].set_ylabel("PC2")
    fig.tight_layout()
    fig.savefig(FIG / "pca_comparacion_metodos.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
