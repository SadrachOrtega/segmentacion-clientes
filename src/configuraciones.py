"""Comparación de configuraciones de K-Means y prueba de estabilidad entre semillas.

Responde tres preguntas (todo medido con el conjunto de VALIDACIÓN, porque son decisiones del modelo):
  1) ¿Cambia el resultado según el preprocesamiento (con/sin log, StandardScaler/RobustScaler) y k (4 vs 5)?
  2) ¿Mejora algo si agregamos una cuarta variable (n° de productos distintos que compró el cliente)?
  3) ¿Los grupos de K-Means son estables si cambia la semilla de inicialización?
"""
import itertools

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import RobustScaler, StandardScaler

from datos import COLUMNAS, RAIZ, SEMILLA, obtener_info, obtener_rfm, particion

TAB = RAIZ / "resultados" / "tablas"

# Cada configuración = (variables, transformación, escalador).
# "A" es la configuración principal del proyecto (la de la propuesta).
CONFIGS = {
    "A: RFM + log1p + StandardScaler": (COLUMNAS, np.log1p, StandardScaler),
    "B: RFM sin log + StandardScaler": (COLUMNAS, lambda x: x, StandardScaler),
    "C: RFM + log1p + RobustScaler": (COLUMNAS, np.log1p, RobustScaler),
    "D: RFM + Productos + log1p + StandardScaler": (COLUMNAS + ["Productos"], np.log1p, StandardScaler),
}
REFERENCIA = "A: RFM + log1p + StandardScaler"


def preparar(datos, idx_train, idx_eval, columnas, transformacion, escalador_cls):
    """Transforma y escala. El escalador se ajusta SOLO con entrenamiento (evita fuga de datos)."""
    f = lambda idx: transformacion(datos.loc[idx, columnas])
    esc = escalador_cls().fit(f(idx_train))
    return esc.transform(f(idx_train)), esc.transform(f(idx_eval))


def main():
    datos = obtener_rfm().join(obtener_info()[["Productos"]])
    idx_train, idx_val, _, _, _, X_val_ref, _ = particion(datos)

    # ---------- 1 y 2) Comparación de configuraciones ----------
    etiquetas = {}
    filas = []
    for (nombre, (cols, trans, esc)), k in itertools.product(CONFIGS.items(), (4, 5)):
        X_tr, X_va = preparar(datos, idx_train, idx_val, cols, trans, esc)
        lab = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(X_tr).predict(X_va)
        etiquetas[(nombre, k)] = lab
        filas.append({
            "configuracion": nombre, "k": k,
            "silueta": silhouette_score(X_va, lab, random_state=SEMILLA),
            "davies_bouldin": davies_bouldin_score(X_va, lab),
            "calinski_harabasz": calinski_harabasz_score(X_va, lab),
            # silueta de las mismas etiquetas pero medida en el espacio de referencia (comparable entre filas)
            "silueta_espacio_ref": silhouette_score(X_val_ref, lab, random_state=SEMILLA),
        })
    comp = pd.DataFrame(filas)
    base = etiquetas[(REFERENCIA, 4)]
    comp["ARI_vs_A_k4"] = [adjusted_rand_score(base, etiquetas[(r.configuracion, r.k)])
                           for r in comp.itertuples()]
    comp = comp.set_index(["configuracion", "k"]).round(3)
    comp.to_csv(TAB / "comparacion_configuraciones.csv")
    print("Comparación de configuraciones (conjunto de validación, n =", len(idx_val), "):")
    print(comp.to_string())

    # Tamaño de los grupos: sirve para ver si una configuración deja grupos casi vacíos
    print("\nTamaño de los grupos con k=4 (validación):")
    for nombre in CONFIGS:
        print(f"  {nombre:45s} {sorted(np.bincount(etiquetas[(nombre, 4)]).tolist())}")

    # ---------- 3) Estabilidad entre semillas (configuración A, k=4) ----------
    X_tr, X_va = preparar(datos, idx_train, idx_val, *CONFIGS[REFERENCIA])
    semillas = [SEMILLA] + list(range(10))
    labs, siluetas = [], []
    for s in semillas:
        lab = KMeans(n_clusters=4, n_init=10, random_state=s).fit(X_tr).predict(X_va)
        labs.append(lab)
        siluetas.append(silhouette_score(X_va, lab, random_state=SEMILLA))
    # ARI es invariante al orden de las etiquetas, por eso sirve aunque el N° de cluster cambie
    ari = [adjusted_rand_score(labs[0], e) for e in labs[1:]]
    est = pd.DataFrame({"semilla": semillas, "silueta_val": np.round(siluetas, 4),
                        "ARI_vs_semilla_42": [1.0] + list(np.round(ari, 4))})
    est.to_csv(TAB / "estabilidad_semillas.csv", index=False)
    print("\nEstabilidad entre semillas (A, k=4):")
    print(est.to_string(index=False))
    print(f"\nSilueta: media {np.mean(siluetas):.4f} | desv. est. {np.std(siluetas):.4f}")
    print(f"ARI vs semilla {SEMILLA}: mín {np.min(ari):.4f} | media {np.mean(ari):.4f}")


if __name__ == "__main__":
    main()
