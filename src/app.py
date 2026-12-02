"""Interfaz en Streamlit para la segmentación de clientes.

Uso:  cd src && streamlit run app.py
Necesita el modelo guardado (modelos/segmentador.joblib), que se crea con run_all.py o segmentos.py.
"""
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score

from comparacion import ajustar_ward, asignar_centro_cercano, asignar_dbscan
from datos import LIMPIAS, RAIZ, SEMILLA, calcular_rfm, cargar_limpias, obtener_rfm, particion, transformar_rfm
from modelos import puntajes_rfm, segmento_baseline
from segmentos import MODELO, ORDEN, nombrar_clusters

FIG = RAIZ / "resultados" / "figuras"
TAB = RAIZ / "resultados" / "tablas"
COLUMNAS = ["Recencia", "Frecuencia", "Monto"]
COLORES = ["#2a6f97", "#e07a5f", "#81b29a", "#f2cc8f", "#6d597a", "#3d405b", "#c9ada7", "#4a7c59"]
COLOR_SEGMENTO = {"VIP": "#2a6f97", "Recientes poco frecuentes": "#81b29a",
                  "En riesgo": "#f2cc8f", "Perdidos": "#e07a5f", "Ruido": "#bbbbbb"}

st.set_page_config(page_title="Segmentación de Clientes", page_icon="🛒", layout="wide")


@st.cache_resource
def cargar_modelo():
    return joblib.load(MODELO)


@st.cache_data
def cargar_rfm_proyecto():
    return obtener_rfm()


@st.cache_data
def cargar_transacciones():
    return cargar_limpias()


@st.cache_data
def rfm_filtrado(desde, hasta, pais):
    """Recalcula R, F y M solo con las compras del periodo y país elegidos."""
    df = cargar_transacciones()
    fechas = df["InvoiceDate"].dt.date
    df = df[(fechas >= desde) & (fechas <= hasta)]
    if pais == "Reino Unido":
        df = df[df["Country"] == "United Kingdom"]
    elif pais == "Todos menos Reino Unido":
        df = df[df["Country"] != "United Kingdom"]
    elif pais != "Todos los países":
        df = df[df["Country"] == pais]
    # La recencia se cuenta desde el día siguiente al fin del periodo elegido
    return calcular_rfm(df, pd.Timestamp(hasta) + pd.Timedelta(days=1))


@st.cache_data
def segmentar(rfm, es_proyecto, algoritmo, k, eps, min_samples):
    """Devuelve el grupo de cada cliente y los índices que se usan para medir (prueba o todos)."""
    paquete = cargar_modelo()
    escalador, modelo = paquete["escalador"], paquete["modelo"]

    if es_proyecto:
        # Igual que en los scripts: se entrena con el 60 % y se mide con el 20 % de prueba
        idx_train, _, idx_eval, _, X_train, _, _ = particion(rfm)
    else:
        # Con un CSV propio o con filtros se usa el escalador ya entrenado y se mide con todos los clientes
        idx_train = idx_eval = rfm.index
        X_train = escalador.transform(transformar_rfm(rfm))
    X_todo = escalador.transform(transformar_rfm(rfm))

    if algoritmo == "K-Means" and k == 4:
        etiquetas = modelo.predict(X_todo)  # modelo guardado, sin reentrenar
    elif algoritmo == "K-Means":
        etiquetas = KMeans(n_clusters=k, n_init=10, random_state=SEMILLA).fit(X_train).predict(X_todo)
    elif algoritmo == "Jerárquico (Ward)":
        etiquetas = asignar_centro_cercano(X_train, ajustar_ward(X_train, k), X_todo)
    else:
        db = DBSCAN(eps=eps, min_samples=min_samples).fit(X_train)
        etiquetas = asignar_dbscan(db, X_train, X_todo)

    etiquetas = pd.Series(etiquetas, index=rfm.index)
    nombres = {-1: "Ruido"}
    grupos = sorted(g for g in etiquetas.unique() if g != -1)
    if len(grupos) == 4:
        centros = rfm.groupby(etiquetas).mean().drop(index=-1, errors="ignore")
        nombres.update(nombrar_clusters(centros))
    else:
        nombres.update({g: f"Grupo {g}" for g in grupos})
    return etiquetas.map(nombres), X_todo, list(idx_eval)


def indicadores(X, segmentos):
    sin_ruido = (segmentos != "Ruido").values
    X, s = X[sin_ruido], segmentos[sin_ruido]
    if s.nunique() < 2:
        return np.nan, np.nan
    return silhouette_score(X, s, random_state=SEMILLA), davies_bouldin_score(X, s)


def perfil_segmentos(rfm, segmentos):
    perfil = rfm.groupby(segmentos).agg(
        Clientes=("Recencia", "size"), Recencia=("Recencia", "mean"),
        Frecuencia=("Frecuencia", "mean"), Monto=("Monto", "mean"), Ventas=("Monto", "sum"))
    perfil["% clientes"] = perfil["Clientes"] / perfil["Clientes"].sum() * 100
    perfil["% ventas"] = perfil["Ventas"] / perfil["Ventas"].sum() * 100
    orden = [s for s in ORDEN if s in perfil.index] + sorted(s for s in perfil.index if s not in ORDEN)
    return perfil.drop(columns="Ventas").reindex(orden)


def miles(x):
    """Número con punto de miles, como se escribe en Chile (10642 -> 10.642)."""
    return f"{x:,.0f}".replace(",", ".")


def color_de(segmento, i):
    return COLOR_SEGMENTO.get(segmento, COLORES[i % len(COLORES)])


# ------------------------------------------------------------------ panel lateral
INICIO, FIN = pd.Timestamp("2009-12-01").date(), pd.Timestamp("2011-12-09").date()
PAISES = ["Todos los países", "Reino Unido", "Todos menos Reino Unido"]
if LIMPIAS.exists():
    PAISES += sorted(c for c in cargar_transacciones()["Country"].unique() if c != "United Kingdom")

if not MODELO.exists():
    st.error("No se encontró el modelo guardado. Ejecuta primero `python run_all.py` dentro de `src/`.")
    st.stop()
paquete = cargar_modelo()

st.sidebar.title("Panel de control")
with st.sidebar.form("opciones"):
    fuente = st.radio("Fuente de datos", ["Dataset del proyecto (Online Retail II)", "Subir CSV propio"])
    archivo = st.file_uploader("CSV con columnas: Customer ID, Recencia, Frecuencia, Monto", type="csv")
    hay_transacciones = LIMPIAS.exists()
    periodo = st.date_input("Periodo de análisis (dataset del proyecto)", (INICIO, FIN),
                            min_value=INICIO, max_value=FIN, format="DD/MM/YYYY",
                            disabled=not hay_transacciones)
    pais = st.selectbox("País (dataset del proyecto)", PAISES, disabled=not hay_transacciones)
    algoritmo = st.selectbox("Algoritmo", ["K-Means", "Jerárquico (Ward)", "DBSCAN"])
    k = st.slider("Número de clusters k (K-Means / Ward)", 2, 8, 4)
    eps = st.slider("eps (DBSCAN)", 0.1, 1.0, 0.4, 0.05)
    min_samples = st.slider("min_samples (DBSCAN)", 3, 30, 6)
    ver_baseline = st.checkbox("Mostrar baseline RFM", value=True)
    st.form_submit_button("Ejecutar segmentación", type="primary", width="stretch")

es_proyecto = fuente.startswith("Dataset")
desde, hasta = (periodo if len(periodo) == 2 else (INICIO, FIN))
hay_filtro = es_proyecto and ((desde, hasta) != (INICIO, FIN) or pais != "Todos los países")
if hay_filtro:
    # Con filtros los clientes cambian, así que no se usa la partición: se mide con todos los filtrados
    rfm = rfm_filtrado(desde, hasta, pais)
    if len(rfm) < 20:
        st.warning(f"Con esos filtros quedan solo {len(rfm)} clientes; amplía el periodo o el país.")
        st.stop()
    es_proyecto = False
elif es_proyecto:
    rfm = cargar_rfm_proyecto()
else:
    if archivo is None:
        st.info("Sube un CSV en el panel lateral (hay uno de ejemplo en `data/ejemplo_clientes.csv`) "
                "y presiona «Ejecutar segmentación».")
        st.stop()
    rfm = pd.read_csv(archivo)
    faltan = [c for c in ["Customer ID"] + COLUMNAS if c not in rfm.columns]
    if faltan:
        st.error(f"Al archivo le faltan las columnas: {', '.join(faltan)}")
        st.stop()
    rfm = rfm.set_index("Customer ID")[COLUMNAS]

segmentos, X_todo, idx_eval = segmentar(rfm, es_proyecto, algoritmo, k, eps, min_samples)
posiciones = rfm.index.get_indexer(idx_eval)
silueta, db_indice = indicadores(X_todo[posiciones], segmentos.iloc[posiciones])
resultado = rfm.assign(Segmento=segmentos)

st.sidebar.download_button("Descargar segmentos (CSV)", resultado.to_csv().encode("utf-8"),
                           "clientes_segmentados.csv", "text/csv", width="stretch")
st.sidebar.caption(f"Modelo guardado: K-Means k=4, semilla {paquete['semilla']}.")

# ------------------------------------------------------------------ contenido
st.title("Segmentación de Clientes para Marketing")
st.caption("Online Retail II (UCI)  ·  Variables RFM: Recencia, Frecuencia y Monto  ·  "
           "Resultados con fines académicos: apoyan, pero no reemplazan, la decisión del equipo de marketing.")
if hay_filtro:
    st.info(f"Filtro activo: {desde:%d/%m/%Y} a {hasta:%d/%m/%Y} · {pais} · {miles(len(rfm))} clientes. "
            "La recencia se cuenta desde el fin del periodo.")

tab_datos, tab_clusters, tab_perfiles, tab_campanas, tab_comp = st.tabs(
    ["Datos", "Clusters", "Perfiles", "Campañas", "Comparación"])

with tab_datos:
    c1, c2, c3 = st.columns(3)
    c1.metric("Clientes", miles(len(rfm)))
    c2.metric("Mediana de recencia", f"{rfm['Recencia'].median():.0f} días")
    c3.metric("Mediana de gasto", f"£{miles(rfm['Monto'].median())}")
    st.subheader("Tabla RFM por cliente")
    st.dataframe(rfm, width="stretch", height=280)
    st.subheader("Resumen")
    st.dataframe(rfm.describe().T.round(1), width="stretch")
    if es_proyecto and (FIG / "distribucion_rfm.png").exists():
        st.image(str(FIG / "distribucion_rfm.png"),
                 caption="Distribución de R, F y M antes (arriba) y después (abajo) de aplicar log1p.")

with tab_clusters:
    n_grupos = segmentos[segmentos != "Ruido"].nunique()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clientes", miles(len(rfm)))
    c2.metric("Grupos", n_grupos)
    c3.metric("Silueta ↑", "-" if np.isnan(silueta) else f"{silueta:.3f}",
              help="Va de -1 a 1. Mientras más alta, cada cliente está más cerca de su grupo que de los demás.")
    c4.metric("Davies-Bouldin ↓", "-" if np.isnan(db_indice) else f"{db_indice:.3f}",
              help="Mientras más baja, los grupos están más separados entre sí.")
    st.caption("Métricas medidas con el 20 % de clientes de prueba." if es_proyecto
               else "Métricas medidas con todos los clientes filtrados o del archivo.")
    if (segmentos == "Ruido").any():
        st.warning(f"DBSCAN dejó {(segmentos == 'Ruido').mean() * 100:.1f} % de los clientes como ruido "
                   "(no pertenecen a ningún grupo).")

    izq, der = st.columns([3, 2])
    with izq:
        Z = PCA(n_components=2, random_state=SEMILLA).fit_transform(X_todo)
        fig, ax = plt.subplots(figsize=(7, 4.6))
        for i, s in enumerate(perfil_segmentos(rfm, segmentos).index):
            m = (segmentos == s).values
            ax.scatter(*Z[m].T, s=5, alpha=0.6, color=color_de(s, i), label=s)
        ax.set(title=f"{algoritmo} visto en 2D (PCA)", xlabel="PC1", ylabel="PC2")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(markerscale=3, fontsize=8)
        st.pyplot(fig)
        plt.close(fig)
    with der:
        apoyo = {"K-Means": ("codo_silueta.png", "Codo y silueta para elegir k."),
                 "Jerárquico (Ward)": ("dendrograma_ward.png", "Dendrograma con el corte en 4 grupos."),
                 "DBSCAN": ("k_distancia_dbscan.png", "Gráfico k-distancia para elegir eps.")}[algoritmo]
        if (FIG / apoyo[0]).exists():
            st.image(str(FIG / apoyo[0]), caption=apoyo[1])
        if algoritmo == "K-Means" and (FIG / "convergencia_kmeans.png").exists():
            st.image(str(FIG / "convergencia_kmeans.png"), caption="La inercia baja y se estabiliza.")

with tab_perfiles:
    perfil = perfil_segmentos(rfm, segmentos)
    st.subheader("Perfil promedio de cada segmento")
    decimal = lambda v: f"{v:.1f}".replace(".", ",")
    st.dataframe(perfil.style.format({"Clientes": miles, "Recencia": decimal, "Frecuencia": decimal,
                                      "Monto": lambda v: f"£{miles(v)}", "% clientes": lambda v: f"{decimal(v)} %",
                                      "% ventas": lambda v: f"{decimal(v)} %"}),
                 width="stretch")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    x = np.arange(len(perfil))
    ax.bar(x - 0.2, perfil["% clientes"], 0.4, label="% de clientes", color="#2a6f97")
    ax.bar(x + 0.2, perfil["% ventas"], 0.4, label="% de ventas", color="#e07a5f")
    ax.set_xticks(x, [s.replace(" poco", "\npoco") for s in perfil.index], fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

with tab_campanas:
    campanas = paquete["campanas"]
    nombrados = [s for s in ORDEN if s in set(segmentos)]
    if len(nombrados) < 4:
        st.info("Las campañas están definidas para los 4 segmentos del modelo final. "
                "Elige K-Means o Ward con k = 4 para verlas.")
    else:
        perfil = perfil_segmentos(rfm, segmentos)
        cols = st.columns(2)
        for i, s in enumerate(ORDEN):
            p, c = perfil.loc[s], campanas[s]
            with cols[i % 2].container(border=True):
                st.markdown(f"#### {s}")
                compras = f"{p['Frecuencia']:.1f}".replace(".", ",")
                st.caption(f"{miles(p['Clientes'])} clientes · compró hace {p['Recencia']:.0f} días · "
                           f"{compras} compras · £{miles(p['Monto'])} en promedio")
                st.markdown(f"**Objetivo:** {c['objetivo']}  \n**Acción:** {c['accion']}  \n"
                            f"**Canal:** {c['canal']}")

    st.divider()
    st.subheader("Probar con un cliente nuevo")
    st.caption("Usa el modelo guardado (K-Means k=4) para decir a qué segmento pertenece.")
    c1, c2, c3 = st.columns(3)
    r = c1.number_input("Días desde su última compra", 1, 1000, 20)
    f = c2.number_input("Número de compras (facturas)", 1, 500, 15)
    mo = c3.number_input("Gasto total (£)", 1.0, 1_000_000.0, 5000.0, step=100.0)
    nuevo = pd.DataFrame([[r, f, mo]], columns=COLUMNAS)
    grupo = paquete["modelo"].predict(paquete["escalador"].transform(transformar_rfm(nuevo)))[0]
    seg = paquete["nombres"][grupo]
    st.success(f"Segmento: **{seg}** — {campanas[seg]['objetivo']}. {campanas[seg]['accion']}")

with tab_comp:
    st.subheader("Comparación de técnicas (20 % de prueba)")
    ruta = TAB / "comparacion_metodos.csv"
    if ruta.exists():
        comp = pd.read_csv(ruta, index_col=0)
        st.dataframe(comp.rename(columns={"silueta": "Silueta ↑", "davies_bouldin": "Davies-Bouldin ↓",
                                          "calinski_harabasz": "Calinski-Harabasz ↑", "n_grupos": "Grupos",
                                          "ruido_%": "Ruido %", "ARI_vs_KMeans": "Parecido a K-Means (ARI)",
                                          "tiempo_s": "Tiempo (s)"}), width="stretch")
    if (FIG / "pca_comparacion_metodos.png").exists():
        st.image(str(FIG / "pca_comparacion_metodos.png"),
                 caption="Los mismos clientes de prueba agrupados por cada técnica.")
    try:
        base = puntajes_rfm(rfm).apply(segmento_baseline, axis=1)
    except ValueError:
        # Con pocos clientes (o muchos valores repetidos) no alcanzan a formarse los 5 quintiles
        base = None
        if ver_baseline:
            st.info("Con estos datos no se pueden formar los quintiles del baseline.")
    if ver_baseline and base is not None:
        st.subheader("Baseline: segmentación RFM por cuantiles")
        izq, der = st.columns(2)
        with izq:
            dist = base.value_counts().rename("Clientes").to_frame()
            dist["%"] = (dist["Clientes"] / len(base) * 100).round(1)
            st.dataframe(dist, width="stretch")
        with der:
            st.caption("¿Dónde quedan los clientes de cada segmento del baseline con el algoritmo elegido?")
            st.dataframe(pd.crosstab(base.rename("Baseline"), segmentos.rename(algoritmo)),
                         width="stretch")
