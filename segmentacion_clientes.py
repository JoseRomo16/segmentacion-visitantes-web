"""Segmentación de visitantes de un comercio electrónico (datos de Google Analytics).

Desafío técnico de Data Scientist para Artefact.

Uso desde la terminal (con data_customers.csv en la carpeta ``data/``):

    python segmentacion_clientes.py

El flujo completo es una secuencia de etapas, cada una con su función principal:

    cargar -> limpiar -> transformar -> entrenar -> perfilar -> graficar -> exportar

y ``main()`` las ejecuta en ese orden. El cuaderno ``segmentacion_clientes.ipynb`` usa las
mismas funciones, así que script y cuaderno producen exactamente los mismos resultados.

Reproducibilidad: semilla fija (``SEED``) y número fijo de reinicios de K-Means (``N_INIT``).
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_samples, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# =============================================================================
# 0. Configuración
# =============================================================================
SEED = 42            # semilla de todo el flujo
N_INIT = 50          # reinicios de K-Means (valor único en todo el proyecto)
K_FINAL = 4          # número de segmentos elegido (ver justificación en el informe)

RAIZ = Path(__file__).resolve().parent
DATA_CANDIDATAS = [RAIZ / "data" / "data_customers.csv", RAIZ / "data_customers.csv"]
FIG = RAIZ / "figuras"
OUT = RAIZ / "resultados"

ORDEN = ["Exploradores intensivos", "Recurrentes ágiles", "Recurrentes con rebote",
         "Visitantes de fin de semana"]
FEATURES = ["log_sesiones", "log_paginas", "hits_por_pagina", "rebote_pct", "finde_pct"]
NOMBRES_FEAT = {"log_sesiones": "Frecuencia\n(sesiones)", "log_paginas": "Profundidad\n(páginas)",
                "hits_por_pagina": "Interacciones\npor página", "rebote_pct": "Rebote",
                "finde_pct": "Fin de semana"}
NUM = ["sessionId", "totals.hits", "totals.pageviews", "bounce_prop", "weekend_prop", "hour"]
PSEUDO_NULOS = ["(not set)", "(Other)"]    # "(none)" NO es nulo: es el tráfico Directo de GA

# Reglas de audiencia (umbrales redondeados, aplicables en Google Analytics)
UMBRAL_FINDE = 50      # % de sesiones en fin de semana
UMBRAL_REBOTE = 25     # % de sesiones con rebote
UMBRAL_SESIONES = 2    # sesiones mínimas para ser "recurrente"
UMBRAL_PAGINAS = 12    # páginas por sesión

# Esfuerzo e impacto (1 = bajo, 5 = alto): criterio del analista, no un resultado del modelo
PRIORIZACION = {"Exploradores intensivos": (3, 5), "Recurrentes ágiles": (3, 3),
                "Recurrentes con rebote": (2, 4), "Visitantes de fin de semana": (2, 2)}

PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
COLOR_SEG = dict(zip(ORDEN, PALETA[:4]))
TEXTO, TEXTO_2, GRILLA = "#191919", "#666666", "#e6e6e6"


def _estilo():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
        "axes.edgecolor": GRILLA, "axes.labelcolor": TEXTO_2, "axes.titlecolor": TEXTO,
        "axes.titlesize": 9.5, "axes.titleweight": "bold", "xtick.color": TEXTO_2,
        "ytick.color": TEXTO_2, "axes.grid": True, "grid.color": GRILLA,
        "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "axes.axisbelow": True,
    })
    pd.set_option("display.width", 170, "display.max_columns", 30)


_estilo()


def _n(x, d=1):
    """Número con coma decimal (formato del informe)."""
    return f"{x:.{d}f}".replace(".", ",")


def _miles(x):
    """Entero con punto de miles (formato del informe)."""
    return f"{x:,.0f}".replace(",", ".")


# =============================================================================
# 1. CARGAR: lectura, granularidad y auditoría de calidad
# =============================================================================
def cargar_datos(ruta=None):
    """Lee el CSV. ``fullVisitorId`` se lee como texto: es un identificador."""
    if ruta is None:
        ruta = next((p for p in DATA_CANDIDATAS if p.exists()), None)
        if ruta is None:
            raise FileNotFoundError(
                "No se encontró data_customers.csv. Colócalo en la carpeta 'data/'.")
    return pd.read_csv(ruta, dtype={"fullVisitorId": str})


def auditar_granularidad(df):
    """Resume si el conjunto está a nivel de sesión o de visitante."""
    no_entero = {c: round(100 * (df[c] % 1 != 0).mean(), 1)
                 for c in ["hour", "totals.hits", "totals.pageviews"]}
    return {"filas": len(df), "visitantes_unicos": int(df["fullVisitorId"].nunique()),
            "filas_por_visitante": round(len(df) / df["fullVisitorId"].nunique(), 3),
            "sesiones_min": int(df["sessionId"].min()),
            "sesiones_max": int(df["sessionId"].max()), "pct_no_entero": no_entero}


def agregar_por_cliente(df):
    """Agrega a nivel de visitante si hay varias filas por ``fullVisitorId``.

    Regla: sesiones = suma; métricas por sesión y proporciones = promedio ponderado por
    sesiones; categóricas = valor más frecuente. Si ya hay una fila por visitante (el caso de
    este desafío) devuelve una copia sin cambios.
    """
    if not df["fullVisitorId"].duplicated().any():
        return df.copy()
    w = df["sessionId"]
    num = ["weekend_prop", "hour", "totals.hits", "totals.pageviews", "bounce_prop",
           "device.isMobile"]
    pond = df[num].mul(w, axis=0).groupby(df["fullVisitorId"]).sum()
    pond = pond.div(w.groupby(df["fullVisitorId"]).sum(), axis=0)
    cat = df.drop(columns=num + ["sessionId"]).groupby("fullVisitorId").agg(
        lambda s: s.mode().iat[0])
    ses = w.groupby(df["fullVisitorId"]).sum().rename("sessionId")
    return pd.concat([cat, ses, pond], axis=1).reset_index()


def cramers_v(x, y):
    """V de Cramér entre dos variables categóricas (0 = independencia, 1 = asociación total)."""
    tabla = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(tabla, correction=False)[0]
    return float(np.sqrt(chi2 / (tabla.to_numpy().sum() * (min(tabla.shape) - 1))))


def resumen_numerico(df, cols=NUM):
    """Asimetría, curtosis y atípicos por la regla de Tukey (Q3 + 1,5·RIC)."""
    filas = []
    for c in cols:
        s = df[c]
        q1, q3 = s.quantile([0.25, 0.75])
        filas.append({"variable": c, "media": s.mean(), "mediana": s.median(),
                      "p99": s.quantile(0.99), "max": s.max(), "asimetria": stats.skew(s),
                      "curtosis": stats.kurtosis(s),
                      "pct_atipicos_tukey": 100 * (s > q3 + 1.5 * (q3 - q1)).mean()})
    return pd.DataFrame(filas).set_index("variable")


def auditar_calidad(df):
    """Hallazgos de calidad: nulos, duplicados, redundancia, inconsistencias y topes."""
    return {
        "nulos_filas": int(df.isna().any(axis=1).sum()),
        "duplicados_filas": int(df.duplicated().sum()),
        "duplicados_id": int(df["fullVisitorId"].duplicated().sum()),
        "pseudo_nulos_filas": int(df.isin(PSEUDO_NULOS).any(axis=1).sum()),
        "none_en_direct": int(((df["trafficSource.medium"] == "(none)")
                               & (df["channelGrouping"] == "Direct")).sum()),
        "none_total": int((df["trafficSource.medium"] == "(none)").sum()),
        "organic_con_cpc": int(((df["channelGrouping"] == "Organic Search")
                                & (df["trafficSource.medium"] == "cpc")).sum()),
        "direct_con_referral": int(((df["channelGrouping"] == "Direct")
                                    & (df["trafficSource.medium"] == "referral")).sum()),
        "ismobile_fraccionario": int((~df["device.isMobile"].isin([0, 1])).sum()),
        "pageviews_mayor_hits": int((df["totals.pageviews"] > df["totals.hits"]).sum()),
        "hits_en_tope_500": int((df["totals.hits"] >= 500).sum()),
        "una_sesion_con_rebote": int(((df["sessionId"] == 1) & (df["bounce_prop"] > 0)).sum()),
        "una_sesion_total": int((df["sessionId"] == 1).sum()),
        "referral_mac": int(((df["channelGrouping"] == "Referral")
                             & (df["device.operatingSystem"] == "Macintosh")).sum()),
        "largo_id": {str(k): int(v) for k, v in
                     df["fullVisitorId"].str.len().value_counts().sort_index().items()},
        "v_cramer_canal_medio": round(cramers_v(df["channelGrouping"],
                                                df["trafficSource.medium"]), 3),
        "v_cramer_ismobile_categoria": round(cramers_v(df["device.isMobile"].round(),
                                                       df["device.deviceCategory"]), 3),
    }


def cargar(ruta=None):
    """Etapa 1: carga el CSV y audita granularidad y calidad. Devuelve el estado ``E``."""
    E = SimpleNamespace(R={})
    E.df_raw = cargar_datos(ruta)
    E.R["granularidad"] = auditar_granularidad(E.df_raw)
    E.R["consistencia"] = auditar_calidad(E.df_raw)
    E.R["resumen_numerico"] = resumen_numerico(E.df_raw).round(3).reset_index().to_dict("records")
    return E


# =============================================================================
# 2. LIMPIAR: agregación por visitante y variables derivadas
# =============================================================================
def top_n(s, n, otro="Otros"):
    """Conserva las n categorías más frecuentes y agrupa el resto (cola larga)."""
    return s.where(s.isin(s.value_counts().index[:n]), otro)


def jornada(hora):
    """Franja horaria a partir de la hora típica de visita."""
    return pd.cut(np.floor(hora), bins=[-1, 5, 11, 17, 23],
                  labels=["Madrugada (0-5)", "Mañana (6-11)", "Tarde (12-17)", "Noche (18-23)"])


def limpiar_datos(df_raw):
    """Agrega a nivel de visitante y crea las variables descriptivas.

    - ``rebote_pct`` y ``finde_pct`` expresan en porcentaje (0-100) las proporciones originales.
    - ``es_movil`` se calcula desde ``deviceCategory`` (``isMobile`` trae 4 valores fraccionarios).
    - Canal, dispositivo, sistema y franja horaria describen los segmentos; no los forman.
    """
    df = agregar_por_cliente(df_raw)
    df["canal"] = df["channelGrouping"].replace(
        {"Affiliates": "Otros", "(Other)": "Otros", "Social": "Otros"})
    df["dispositivo"] = df["device.deviceCategory"]
    df["es_movil"] = (df["device.deviceCategory"] != "desktop").astype(int)
    df["navegador"] = top_n(df["device.browser"], 3)
    df["sistema"] = top_n(df["device.operatingSystem"], 6)
    df["jornada"] = jornada(df["hour"])
    df["una_sesion"] = (df["sessionId"] == 1).astype(int)
    df["rebote_pct"] = 100 * df["bounce_prop"]
    df["finde_pct"] = 100 * df["weekend_prop"]
    return df


def limpiar(E):
    """Etapa 2: variables derivadas y resumen exploratorio (EDA)."""
    E.df = limpiar_datos(E.df_raw)
    df = E.df
    pct = lambda col, val: round(100 * (df[col] == val).mean(), 1)
    ref = df["channelGrouping"] == "Referral"
    E.R["eda"] = {
        "pct_desktop": pct("device.deviceCategory", "desktop"),
        "pct_chrome": pct("device.browser", "Chrome"),
        "pct_mac": pct("device.operatingSystem", "Macintosh"),
        "pct_referral": pct("channelGrouping", "Referral"),
        "pct_organic": pct("channelGrouping", "Organic Search"),
        "pct_direct": pct("channelGrouping", "Direct"),
        "pct_paid": pct("channelGrouping", "Paid Search"),
        "pct_una_sesion": round(100 * (df["sessionId"] == 1).mean(), 1),
        "mediana_sesiones": float(df["sessionId"].median()),
        "pct_nunca_finde": round(100 * (df["weekend_prop"] == 0).mean(), 1),
        "pct_hora_15_21": round(100 * np.floor(df["hour"]).between(15, 21).mean(), 1),
        "pct_sin_rebote": round(100 * (df["bounce_prop"] == 0).mean(), 1),
        "referral_pct_android_ios": round(100 * df.loc[ref, "device.operatingSystem"]
                                          .isin(["Android", "iOS"]).mean(), 1),
        "pct_movil_tablet": round(100 * df["es_movil"].mean(), 1),
        "rebote_prom_pct": round(df["rebote_pct"].mean(), 1),
        "finde_prom_pct": round(df["finde_pct"].mean(), 1),
        "paginas_mediana": float(df["totals.pageviews"].median()),
        "total_pct_android_ios": round(100 * df["device.operatingSystem"]
                                       .isin(["Android", "iOS"]).mean(), 1),
        "referral_pct_mac": round(100 * (df.loc[ref, "device.operatingSystem"]
                                         == "Macintosh").mean(), 1),
    }
    corr = df[NUM].corr(method="spearman")
    E.corr = corr
    E.R["spearman"] = {
        "sesiones_pageviews": round(corr.loc["sessionId", "totals.pageviews"], 2),
        "sesiones_rebote": round(corr.loc["sessionId", "bounce_prop"], 2),
        "hits_pageviews": round(corr.loc["totals.hits", "totals.pageviews"], 2)}
    # Patrón central: frecuencia frente a profundidad
    tramos = pd.cut(df["sessionId"], [0, 1, 2, 5, 10, np.inf],
                    labels=["1", "2", "3 a 5", "6 a 10", "11 o más"])
    E.tramos = (df.groupby(tramos, observed=True)
                .agg(visitantes=("sessionId", "size"), paginas_mediana=("totals.pageviews", "median"),
                     rebote_prom=("rebote_pct", "mean")))
    E.tramos["pct_visitantes"] = 100 * E.tramos["visitantes"] / len(df)
    E.R["tramos_sesiones"] = E.tramos.round(2).reset_index().rename(
        columns={"sessionId": "tramo"}).to_dict("records")
    return E


# =============================================================================
# 3. TRANSFORMAR: variables de comportamiento y escalado
# =============================================================================
def calcular_limites(df, q=0.995):
    """Límites de recorte (percentil 99,5) de las variables de conteo."""
    return {c: float(df[c].quantile(q)) for c in ["sessionId", "totals.hits", "totals.pageviews"]}


def construir_features(df, limites):
    """Cinco variables de comportamiento: frecuencia, profundidad, interacción, rebote, fin de semana."""
    w = {c: df[c].clip(upper=lim) for c, lim in limites.items()}
    feat = pd.DataFrame(index=df.index)
    feat["log_sesiones"] = np.log1p(w["sessionId"])
    feat["log_paginas"] = np.log1p(w["totals.pageviews"])
    feat["hits_por_pagina"] = (w["totals.hits"] / w["totals.pageviews"]).clip(upper=3)
    feat["rebote_pct"] = df["rebote_pct"]
    feat["finde_pct"] = df["finde_pct"]
    return feat[FEATURES]


def transformar(E):
    """Etapa 3: construye variables, mide multicolinealidad (VIF) y estandariza."""
    E.limites = calcular_limites(E.df)
    E.feat = construir_features(E.df, E.limites)
    E.scaler = StandardScaler().fit(E.feat)
    E.Z = E.scaler.transform(E.feat)
    E.vif = pd.Series(np.diag(np.linalg.inv(E.feat.corr().to_numpy())), index=FEATURES, name="VIF")
    E.R["vif"] = E.vif.round(2).to_dict()
    E.R["limites_winsor"] = E.limites
    n_ext = {c: int((E.df[c] > lim).sum()) for c, lim in E.limites.items()}
    E.R["extremos_recortados"] = {**n_ext, "filas_con_alguno": int(
        (E.df[list(E.limites)] > pd.Series(E.limites)).any(axis=1).sum())}
    return E


# =============================================================================
# 4. ENTRENAR: selección de k, estabilidad, comparación de métodos y robustez
# =============================================================================
def evaluar_kmeans(Z, ks):
    """Inercia, silueta, Calinski-Harabasz, Davies-Bouldin y tamaño mínimo para cada k."""
    filas = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z)
        filas.append({"k": k, "inercia": km.inertia_,
                      "silueta": silhouette_score(Z, km.labels_),
                      "calinski_harabasz": calinski_harabasz_score(Z, km.labels_),
                      "davies_bouldin": davies_bouldin_score(Z, km.labels_),
                      "tamano_min_pct": 100 * np.bincount(km.labels_).min() / len(Z)})
    m = pd.DataFrame(filas).set_index("k")
    m["caida_inercia_pct"] = -100 * m["inercia"].pct_change()
    return m


def estabilidad_remuestreo(Z, k, n_rep=20, frac=0.8):
    """ARI entre la solución completa y soluciones en submuestras del 80 %."""
    rng = np.random.default_rng(SEED)
    ref = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z).labels_
    aris = []
    for b in range(n_rep):
        idx = rng.choice(len(Z), int(frac * len(Z)), replace=False)
        lab = KMeans(n_clusters=k, n_init=N_INIT, random_state=b).fit(Z[idx]).labels_
        aris.append(adjusted_rand_score(ref[idx], lab))
    return float(np.mean(aris)), float(np.min(aris))


def estabilidad_semillas(Z, k, semillas=range(10)):
    """Misma solución con distintas semillas (``N_INIT`` fijo): ARI entre todos los pares."""
    modelos = [KMeans(n_clusters=k, n_init=N_INIT, random_state=s).fit(Z) for s in semillas]
    aris = [adjusted_rand_score(a.labels_, b.labels_)
            for i, a in enumerate(modelos) for b in modelos[i + 1:]]
    inercias = [m.inertia_ for m in modelos]
    return {"semillas": len(modelos), "n_init": N_INIT, "ARI_pares_min": float(np.min(aris)),
            "ARI_pares_promedio": float(np.mean(aris)),
            "inercia_min": float(np.min(inercias)), "inercia_max": float(np.max(inercias)),
            "variacion_inercia_pct": float(100 * (np.max(inercias) / np.min(inercias) - 1))}


def entrenar_kmeans(Z, k=K_FINAL):
    """K-Means con semilla y número de reinicios fijos."""
    return KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z)


def nombrar_segmentos(kmeans, scaler, columnas=FEATURES):
    """Asigna nombres de negocio con reglas sobre los centroides (reproducible)."""
    cent = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), columns=columnas)
    nombres = {cent["finde_pct"].idxmax(): "Visitantes de fin de semana"}
    resto = cent.drop(index=list(nombres))
    nombres[resto["rebote_pct"].idxmax()] = "Recurrentes con rebote"
    resto = cent.drop(index=list(nombres))
    nombres[resto["log_sesiones"].idxmin()] = "Exploradores intensivos"
    resto = cent.drop(index=list(nombres))
    nombres[resto.index[0]] = "Recurrentes ágiles"
    return nombres


def perfil_basico(df, etiquetas):
    """Tamaño y medianas clave por grupo, para comparar soluciones con distinto k."""
    return (df.assign(g=etiquetas).groupby("g")
            .agg(visitantes=("sessionId", "size"), sesiones_med=("sessionId", "median"),
                 paginas_med=("totals.pageviews", "median"), rebote_prom=("rebote_pct", "mean"),
                 finde_prom=("finde_pct", "mean"), pct_una_sesion=("una_sesion", "mean"))
            .round(2))


def comparar_k(E):
    """Qué cambia entre k = 3, 4 y 5 (qué se une o se separa y qué pierde el negocio)."""
    df, Z = E.df, E.Z
    E.lab3 = KMeans(n_clusters=3, n_init=N_INIT, random_state=SEED).fit(Z).labels_
    E.lab5 = KMeans(n_clusters=5, n_init=N_INIT, random_state=SEED).fit(Z).labels_
    E.cruce_k3 = pd.crosstab(df["segmento"], E.lab3, rownames=["k=4"], colnames=["k=3"])
    E.cruce_k5 = pd.crosstab(df["segmento"], E.lab5, rownames=["k=4"], colnames=["k=5"])
    p3, p5 = perfil_basico(df, E.lab3), perfil_basico(df, E.lab5)
    g_rec = int(E.cruce_k3.loc["Recurrentes ágiles"].idxmax())
    g_exp = int(E.cruce_k3.loc["Exploradores intensivos"].idxmax())
    g_fin = int(E.cruce_k3.loc["Visitantes de fin de semana"].idxmax())
    g_nuevo = int(E.cruce_k5.gt(0).sum().idxmax())
    E.R["k3_recurrentes_unidos"] = {
        "agiles_en_grupo": int(E.cruce_k3.loc["Recurrentes ágiles", g_rec]),
        "rebote_en_mismo_grupo": int(E.cruce_k3.loc["Recurrentes con rebote", g_rec]),
        "fin_de_semana_en_grupo": int(E.cruce_k3.loc["Visitantes de fin de semana", g_rec]),
        "agiles_en_grupo_exploradores": int(E.cruce_k3.loc["Recurrentes ágiles", g_exp]),
        "agiles_en_grupo_fin_de_semana": int(E.cruce_k3.loc["Recurrentes ágiles", g_fin]),
        "tamano_grupo": int((E.lab3 == g_rec).sum()),
        "rebote_prom_grupo": float(p3.loc[g_rec, "rebote_prom"]),
        "tamano_grupo_exploradores": int((E.lab3 == g_exp).sum()),
        "tamanos_k3": [int(v) for v in np.sort(np.bincount(E.lab3))[::-1]],
    }
    E.R["k5_grupo_nuevo"] = {
        "tamano": int(p5.loc[g_nuevo, "visitantes"]),
        "sesiones_med": float(p5.loc[g_nuevo, "sesiones_med"]),
        "paginas_med": float(p5.loc[g_nuevo, "paginas_med"]),
        "origen": {s: int(E.cruce_k5.loc[s, g_nuevo]) for s in ORDEN},
        "exploradores_conservados": int(E.cruce_k5.loc["Exploradores intensivos"].max()),
    }
    return E


def validar_separacion_rebote(E):
    """¿Es real la separación entre Recurrentes ágiles y con rebote?

    Las diferencias en las variables del clustering son circulares, así que se valida con:
    (1) heterogeneidad del grupo único de k = 3, (2) visitantes que k = 3 reubica y
    (3) diferencias en variables que NO se usaron para agrupar (dispositivo, canal).
    """
    df = E.df
    g3 = df.assign(k3=E.lab3)
    g_rec = g3.loc[df["segmento"] == "Recurrentes ágiles", "k3"].mode().iloc[0]
    g_rec = g3[g3["k3"] == g_rec]
    medio = g_rec["rebote_pct"].mean()
    heterog = {"tamano": int(len(g_rec)), "rebote_medio": float(medio),
               "pct_cerca_de_la_media": float(((g_rec["rebote_pct"] - medio).abs() <= 5).mean() * 100),
               "pct_rebote_bajo": float((g_rec["rebote_pct"] <= 10).mean() * 100),
               "pct_rebote_alto": float((g_rec["rebote_pct"] >= 30).mean() * 100)}
    g_exp = int(E.cruce_k3.loc["Exploradores intensivos"].idxmax())
    absorb_df = df[(df["segmento"] == "Recurrentes ágiles") & (E.lab3 == g_exp)]
    expl = df[df["segmento"] == "Exploradores intensivos"]
    absorb = {"n": int(len(absorb_df)),
              "pct_de_agiles": float(100 * len(absorb_df) / (df["segmento"] == "Recurrentes ágiles").sum()),
              "sesiones_med": float(absorb_df["sessionId"].median()),
              "pct_3mas_sesiones": float((absorb_df["sessionId"] >= 3).mean() * 100),
              "sesiones_med_exploradores": float(expl["sessionId"].median())}
    dos = df[df["segmento"].isin(["Recurrentes ágiles", "Recurrentes con rebote"])].copy()
    dos["segmento"] = dos["segmento"].astype(str)
    ext = {}
    for nombre, col in {"Canal": "canal", "Dispositivo": "dispositivo",
                        "Sistema operativo": "sistema", "Navegador": "navegador"}.items():
        p = stats.chi2_contingency(pd.crosstab(dos[col], dos["segmento"]))[1]
        ext[nombre] = {"p_valor": float(p), "V_cramer": cramers_v(dos[col], dos["segmento"])}
    mov = dos.groupby("segmento")["es_movil"].mean() * 100
    ext["pct_movil"] = {"agiles": float(mov["Recurrentes ágiles"]),
                        "rebote": float(mov["Recurrentes con rebote"])}
    can = pd.crosstab(dos["canal"], dos["segmento"], normalize="columns") * 100
    ext["canal_pct"] = {c: {"agiles": float(can.loc[c, "Recurrentes ágiles"]),
                            "rebote": float(can.loc[c, "Recurrentes con rebote"])} for c in can.index}
    y = (dos["segmento"] == "Recurrentes con rebote").astype(int)
    arbol = DecisionTreeClassifier(max_depth=2, random_state=SEED).fit(E.feat.loc[dos.index], y)
    ext["arbol_exactitud"] = float(arbol.score(E.feat.loc[dos.index], y))
    ext["umbral_rebote"] = float(arbol.tree_.threshold[0])
    Zm = StandardScaler().fit_transform(E.feat[(df["sessionId"] >= 2).to_numpy()])
    sil = {k: float(silhouette_score(Zm, KMeans(n_clusters=k, n_init=N_INIT,
                                                random_state=SEED).fit(Zm).labels_))
           for k in (3, 4, 5)}
    sil_seg = pd.Series(silhouette_samples(E.Z, E.labels), index=df.index) \
        .groupby(df["segmento"], observed=True).mean()
    E.R["validacion_rebote"] = {"heterogeneidad_k3": heterog, "agiles_absorbidos_k3": absorb,
                                "externa": ext, "silueta_solo_multisesion": sil,
                                "silueta_por_segmento": sil_seg.round(3).to_dict()}
    return E


def sensibilidad(E):
    """Efecto de añadir la hora (seno/coseno) o canal y dispositivo (One-Hot) al clustering."""
    df, feat, Z = E.df, E.feat, E.Z
    ang = 2 * np.pi * df["hour"] / 24
    Z_hora = StandardScaler().fit_transform(feat.assign(hora_sin=np.sin(ang), hora_cos=np.cos(ang)))
    dummies = pd.get_dummies(df[["canal"]], dtype=float).assign(es_movil=df["es_movil"])
    Z_cat = StandardScaler().fit_transform(pd.concat([feat, dummies], axis=1))
    filas = []
    for k in [3, 4, 5]:
        base = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z).labels_
        l_hora = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z_hora).labels_
        l_cat = KMeans(n_clusters=k, n_init=N_INIT, random_state=SEED).fit(Z_cat).labels_
        filas.append({"k": k, "silueta_comportamiento": silhouette_score(Z, base),
                      "silueta_con_hora": silhouette_score(Z_hora, l_hora),
                      "silueta_con_categoricas": silhouette_score(Z_cat, l_cat),
                      "v_cramer_canal_con_categoricas": cramers_v(l_cat, df["canal"]),
                      "v_cramer_canal_solo_comportamiento": cramers_v(base, df["canal"])})
    E.sens = pd.DataFrame(filas).set_index("k")
    E.R["sensibilidad"] = E.sens.round(3).reset_index().to_dict("records")
    return E


def comparar_algoritmos(E):
    """K-Means frente a mezcla gaussiana (GMM) y jerárquico de Ward, con k = 4."""
    Z, labels = E.Z, E.labels
    bic = {k: GaussianMixture(n_components=k, covariance_type="full", random_state=SEED,
                              n_init=3).fit(Z).bic(Z) for k in range(2, 9)}
    lab_gmm = GaussianMixture(n_components=K_FINAL, covariance_type="full", random_state=SEED,
                              n_init=3).fit(Z).predict(Z)
    muestra = np.random.default_rng(SEED).choice(len(Z), 5000, replace=False)
    lab_ward = AgglomerativeClustering(n_clusters=K_FINAL, linkage="ward").fit(Z[muestra]).labels_
    E.comp = pd.DataFrame({
        "metodo": ["K-Means", "Mezcla gaussiana (GMM)", "Jerárquico Ward (muestra 5.000)"],
        "silueta": [silhouette_score(Z, labels), silhouette_score(Z, lab_gmm),
                    silhouette_score(Z[muestra], lab_ward)],
        "davies_bouldin": [davies_bouldin_score(Z, labels), davies_bouldin_score(Z, lab_gmm),
                           davies_bouldin_score(Z[muestra], lab_ward)],
        "tamano_min_pct": [100 * np.bincount(labels).min() / len(Z),
                           100 * np.bincount(lab_gmm).min() / len(Z),
                           100 * np.bincount(lab_ward).min() / len(muestra)],
        "ARI_vs_KMeans": [1.0, adjusted_rand_score(labels, lab_gmm),
                          adjusted_rand_score(labels[muestra], lab_ward)]})
    E.R["bic_gmm"] = {int(k): round(v, 1) for k, v in bic.items()}
    # DBSCAN: prueba con tres radios (eps); min_samples = 10 sobre las variables estandarizadas
    dbs = []
    for eps in (0.3, 0.5, 0.8):
        lab = DBSCAN(eps=eps, min_samples=10).fit_predict(Z)
        grupos = [int((lab == c).sum()) for c in set(lab) if c != -1]
        dbs.append({"eps": eps, "grupos": len(grupos), "ruido_pct": round(100 * float((lab == -1).mean()), 1),
                    "grupo_mayor_pct": round(100 * max(grupos) / len(Z), 1) if grupos else 0.0})
    E.R["dbscan"] = dbs
    E.R["comparacion_metodos"] = E.comp.round(4).to_dict("records")
    return E


def robustez_sin_referral(E):
    """Repite el clustering sin el canal Referral y sin Referral con Mac (posible tráfico interno)."""
    df = E.df
    casos = {"sin_referral": df["channelGrouping"] != "Referral",
             "sin_referral_mac": ~((df["channelGrouping"] == "Referral")
                                   & (df["device.operatingSystem"] == "Macintosh"))}
    salida = {}
    for nombre, mascara in casos.items():
        d = df[mascara].copy()
        lim = calcular_limites(d)
        f = construir_features(d, lim)
        sc = StandardScaler().fit(f)
        Z2 = sc.transform(f)
        km = entrenar_kmeans(Z2)
        d["seg2"] = pd.Series(km.labels_, index=d.index).map(nombrar_segmentos(km, sc))
        acuerdo = float((d["segmento"].astype(str) == d["seg2"]).mean() * 100)
        salida[nombre] = {
            "visitantes": int(len(d)), "pct_del_total": float(100 * len(d) / len(df)),
            "silueta": float(silhouette_score(Z2, km.labels_)),
            "ARI_vs_original": float(adjusted_rand_score(d["segmento"].astype(str), d["seg2"])),
            "acuerdo_pct": acuerdo,
            "pct_segmentos": (d["seg2"].value_counts(normalize=True) * 100).round(1).to_dict(),
            "rebote_prom_seg": d.groupby("seg2")["rebote_pct"].mean().round(1).to_dict()}
    E.R["robustez"] = {**salida, "referral_visitantes": int((df["channelGrouping"] == "Referral").sum()),
                       "referral_mac_visitantes": int(E.R["consistencia"]["referral_mac"])}
    return E


def entrenar(E):
    """Etapa 4: selección de k, modelo final, estabilidad, algoritmos y robustez."""
    E.metricas = evaluar_kmeans(E.Z, range(2, 9))
    E.R["metricas_k"] = E.metricas.round(4).reset_index().to_dict("records")
    E.estab = pd.DataFrame({k: estabilidad_remuestreo(E.Z, k) for k in range(2, 7)},
                           index=["ARI_promedio", "ARI_minimo"]).T
    E.R["estabilidad"] = E.estab.round(3).reset_index().rename(columns={"index": "k"}).to_dict("records")
    E.R["estabilidad_semillas"] = estabilidad_semillas(E.Z, K_FINAL)
    E.kmeans = entrenar_kmeans(E.Z, K_FINAL)
    E.labels = E.kmeans.labels_
    E.nombres = nombrar_segmentos(E.kmeans, E.scaler)
    E.df["segmento"] = pd.Categorical(pd.Series(E.labels, index=E.df.index).map(E.nombres),
                                      categories=ORDEN)
    comparar_k(E)
    validar_separacion_rebote(E)
    sensibilidad(E)
    comparar_algoritmos(E)
    robustez_sin_referral(E)
    return E


# =============================================================================
# 5. PERFILAR: segmentos, pruebas, reglas de audiencia y escenario
# =============================================================================
def aplicar_reglas(df):
    """Reglas simples y secuenciales para configurar audiencias en GA o en una herramienta de campañas."""
    reglas = pd.Series("Exploradores intensivos", index=df.index)
    es_finde = df["finde_pct"] >= UMBRAL_FINDE
    recurrente = df["sessionId"] >= UMBRAL_SESIONES
    rebota = df["rebote_pct"] >= UMBRAL_REBOTE
    reglas[recurrente & ~rebota & (df["totals.pageviews"] <= UMBRAL_PAGINAS)] = "Recurrentes ágiles"
    reglas[recurrente & rebota] = "Recurrentes con rebote"
    reglas[es_finde] = "Visitantes de fin de semana"
    return reglas


TEXTO_REGLAS = {
    "Visitantes de fin de semana": f"{UMBRAL_FINDE}% o más de sus sesiones en sábado o domingo",
    "Recurrentes con rebote": (f"{UMBRAL_SESIONES} o más sesiones y rebote de {UMBRAL_REBOTE}% o más "
                               "(que no cumpla la regla de fin de semana)"),
    "Recurrentes ágiles": (f"{UMBRAL_SESIONES} o más sesiones, rebote menor a {UMBRAL_REBOTE}% y "
                           f"{UMBRAL_PAGINAS} páginas por sesión o menos (sin cumplir fin de semana)"),
    "Exploradores intensivos": ("El resto: una sola sesión, o 2 o más sesiones con rebote menor a "
                                f"{UMBRAL_REBOTE}% y más de {UMBRAL_PAGINAS} páginas por sesión"),
}


def reglas_audiencia(df):
    """Porcentaje de cada segmento que captura su regla (captura) y pureza de la regla (precisión)."""
    pred = aplicar_reglas(df)
    seg = df["segmento"].astype(str)
    filas = []
    for s in ORDEN:
        m = pred == s
        tp = int((m & (seg == s)).sum())
        filas.append({"segmento": s, "regla": TEXTO_REGLAS[s], "visitantes_regla": int(m.sum()),
                      "captura_pct": 100 * tp / int((seg == s).sum()),
                      "precision_pct": 100 * tp / int(m.sum())})
    return pd.DataFrame(filas).set_index("segmento"), float((pred == seg).mean() * 100)


def tamano_muestra_ab(p1, p2, alfa=0.05, poder=0.80):
    """Observaciones por grupo para detectar un cambio de proporción p1 → p2 (prueba bilateral)."""
    za, zb = stats.norm.ppf(1 - alfa / 2), stats.norm.ppf(poder)
    return int(np.ceil((za + zb) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2))


def escenario_oportunidad(df):
    """Escenario ilustrativo sin datos de compra, con supuestos explícitos.

    - La muestra se calcula en sesiones (supone sesiones independientes); en la prueba real el
      reparto se hace por visitante, para que nadie vea las dos versiones de la página.
    - Rebote: si baja X puntos para cada visitante del segmento, ``sesiones × X %`` sesiones
      dejan de rebotar. Una sesión sin rebote tiene al menos 2 páginas (1 más que un rebote).
    - Exploradores: si X % de los visitantes de una sola sesión vuelve una vez, suma una sesión.
    """
    total = int(df["sessionId"].sum())
    reb = df[df["segmento"] == "Recurrentes con rebote"]
    exp = df[df["segmento"] == "Exploradores intensivos"]
    ses_reb = int(reb["sessionId"].sum())
    una = int((exp["sessionId"] == 1).sum())
    filas = []
    for pts in (5, 10, 15):
        extra = ses_reb * pts / 100
        filas.append({"escenario": f"Rebote de Recurrentes con rebote: -{pts} puntos",
                      "base": f"{_miles(ses_reb)} sesiones; rebote {_n(reb['rebote_pct'].mean())}%",
                      "resultado": extra, "pct_sesiones_sitio": 100 * extra / total,
                      "unidad": "sesiones con 2 o más páginas"})
    for pct in (5, 10, 15):
        extra = una * pct / 100
        filas.append({"escenario": f"Exploradores de una sola sesión que vuelven: {pct}%",
                      "base": f"{_miles(una)} visitantes de una sola sesión",
                      "resultado": extra, "pct_sesiones_sitio": 100 * extra / total,
                      "unidad": "sesiones adicionales"})
    p0 = float(reb["rebote_pct"].mean()) / 100
    return {"tabla": filas, "sesiones_sitio": total, "sesiones_rebote": ses_reb,
            "una_sesion_exploradores": una, "rebote_base_pct": 100 * p0,
            "muestra_ab_por_variante": tamano_muestra_ab(p0, p0 - 0.05)}


def perfilar(E):
    """Etapa 5: perfil de segmentos, validación estadística, reglas de audiencia y escenario."""
    df, R = E.df, E.R
    perfil = (df.groupby("segmento", observed=True)
              .agg(visitantes=("fullVisitorId", "size"), sesiones_mediana=("sessionId", "median"),
                   sesiones_totales=("sessionId", "sum"),
                   paginas_mediana=("totals.pageviews", "median"), hits_mediana=("totals.hits", "median"),
                   rebote_prom=("rebote_pct", "mean"), finde_prom=("finde_pct", "mean"),
                   pct_una_sesion=("una_sesion", "mean"), pct_movil_tablet=("es_movil", "mean"),
                   hora_mediana=("hour", "median")))
    perfil["pct_visitantes"] = 100 * perfil["visitantes"] / len(df)
    for c in ["pct_una_sesion", "pct_movil_tablet"]:
        perfil[c] *= 100
    E.perfil = perfil
    R["perfil"] = perfil.round(2).reset_index().to_dict("records")

    E.canal_seg = pd.crosstab(df["segmento"], df["canal"], normalize="index").mul(100)[
        ["Referral", "Organic Search", "Direct", "Paid Search", "Display", "Otros"]]
    E.jornada_seg = pd.crosstab(df["segmento"], df["jornada"], normalize="index").mul(100)
    E.disp_seg = pd.crosstab(df["segmento"], df["dispositivo"], normalize="index").mul(100)
    h1521 = df.assign(h=np.floor(df["hour"]).between(15, 21)).groupby(
        "segmento", observed=True)["h"].mean().mul(100)
    R["canal_seg"] = E.canal_seg.round(1).to_dict("index")
    R["jornada_seg"] = E.jornada_seg.round(1).to_dict("index")
    R["disp_seg"] = E.disp_seg.round(1).to_dict("index")
    R["hora_15_21_seg"] = h1521.round(1).to_dict()
    R["canal_total"] = (df["canal"].value_counts(normalize=True) * 100).round(1).to_dict()
    R["jornada_total"] = (df["jornada"].value_counts(normalize=True) * 100).round(1).to_dict()

    pruebas = []
    for c, nombre in [("sessionId", "Sesiones"), ("totals.pageviews", "Páginas por sesión"),
                      ("totals.hits", "Hits por sesión"), ("rebote_pct", "Rebote"),
                      ("finde_pct", "Fin de semana"), ("hour", "Hora típica")]:
        h, p = stats.kruskal(*[g[c].to_numpy() for _, g in df.groupby("segmento", observed=True)])
        pruebas.append({"variable": nombre, "prueba": "Kruskal-Wallis", "estadistico": h,
                        "p_valor": p, "efecto": h / (len(df) - 1), "medida_efecto": "ε²",
                        "en_clustering": c != "hour"})
    for c, nombre in [("canal", "Canal"), ("dispositivo", "Dispositivo"), ("jornada", "Franja horaria")]:
        chi2, p, gl, _ = stats.chi2_contingency(pd.crosstab(df["segmento"], df[c]))
        pruebas.append({"variable": nombre, "prueba": f"Chi-cuadrado (gl = {gl})", "estadistico": chi2,
                        "p_valor": p, "efecto": cramers_v(df["segmento"], df[c]),
                        "medida_efecto": "V de Cramér", "en_clustering": False})
    E.pruebas = pd.DataFrame(pruebas)
    R["pruebas"] = E.pruebas.assign(p_valor=E.pruebas["p_valor"].map(lambda v: f"{v:.2e}")) \
        .round(4).to_dict("records")

    zc = E.feat.assign(segmento=df["segmento"]).groupby("segmento", observed=True).mean()
    E.zc = ((zc - E.feat.mean()) / E.feat.std()).rename(columns=NOMBRES_FEAT)
    R["z_centroides"] = E.zc.round(2).to_dict("index")
    E.pca = PCA(n_components=2, random_state=SEED).fit(E.Z)
    E.P = E.pca.transform(E.Z)
    R["pca_varianza"] = [round(float(v), 3) for v in E.pca.explained_variance_ratio_]

    E.reglas, acuerdo = reglas_audiencia(df)
    R["reglas"] = E.reglas.round(1).reset_index().to_dict("records")
    R["reglas_acuerdo_global"] = round(acuerdo, 1)
    R["escenario"] = escenario_oportunidad(df)
    R["calidad"] = tabla_calidad(E)
    return E


def tabla_calidad(E):
    """Tabla de calidad de datos: problema, filas afectadas y decisión tomada."""
    c, n = E.R["consistencia"], len(E.df)
    ex = E.R["extremos_recortados"]
    return [
        {"problema": "Valores nulos explícitos", "filas": c["nulos_filas"],
         "decision": "Ninguna: no hay nulos que imputar."},
        {"problema": "Filas o identificadores duplicados", "filas": c["duplicados_filas"] + c["duplicados_id"],
         "decision": "Ninguna: hay una fila por visitante."},
        {"problema": "Etiquetas «(not set)» y «(Other)»", "filas": c["pseudo_nulos_filas"],
         "decision": "Se conservan (ambas están en un mismo visitante); «(Other)» se agrupa en «Otros»."},
        {"problema": "Medio «(none)» en trafficSource.medium", "filas": c["none_total"],
         "decision": "No es un nulo: es el tráfico Directo de Google Analytics. Se conserva."},
        {"problema": "Variables redundantes (canal y medio; isMobile y categoría de dispositivo)",
         "filas": n, "decision": (f"V de Cramér de {_n(c['v_cramer_canal_medio'], 2)} y "
                                  f"{_n(c['v_cramer_ismobile_categoria'], 2)}: se usa una de cada par.")},
        {"problema": "Canal y medio contradictorios (Organic con cpc; Direct con referral)",
         "filas": c["organic_con_cpc"] + c["direct_con_referral"],
         "decision": "Se conserva channelGrouping (clasificación de GA)."},
        {"problema": "isMobile con valores fraccionarios", "filas": c["ismobile_fraccionario"],
         "decision": "El móvil se calcula desde deviceCategory (no es escritorio)."},
        {"problema": "Valores extremos (sesiones, páginas o hits sobre el percentil 99,5)",
         "filas": ex["filas_con_alguno"], "decision": "Se recortan al percentil 99,5 y se aplica logaritmo."},
        {"problema": "Hits en el tope de 500 por sesión de Google Analytics", "filas": c["hits_en_tope_500"],
         "decision": "Dato truncado: se trata como extremo (recorte al p99,5)."},
        {"problema": "Visitantes de una sola sesión, ninguno con rebote (sesgo estructural)",
         "filas": c["una_sesion_total"],
         "decision": "No se corrige; se advierte al leer Exploradores y Fin de semana."},
        {"problema": "Zona horaria de «hour» no documentada", "filas": n,
         "decision": "La hora solo describe los segmentos; no entra al clustering."},
        {"problema": "Posible tráfico interno (Referral con Mac)", "filas": c["referral_mac"],
         "decision": "Se repite el clustering sin ese subconjunto: los segmentos se mantienen."},
    ]


# =============================================================================
# 6. GRAFICAR: cada gráfico lleva como título su conclusión
# =============================================================================
def _titulo(fig, texto, ancho=80):
    """Título-conclusión alineado a la izquierda; reserva su altura y ajusta el resto del gráfico.

    Debe ser la última llamada de formato antes de guardar la figura.
    """
    import textwrap
    texto = textwrap.fill(texto, ancho)
    lineas = texto.count("\n") + 1
    t = fig.suptitle(texto, x=0.0, y=0.995, ha="left", va="top", fontsize=10.5,
                     fontweight="bold", color=TEXTO)
    reservado_pt = lineas * 10.5 * 1.4 + 10
    t.set_in_layout(False)   # el espacio del título se reserva a mano con rect...
    fig.tight_layout(rect=(0, 0, 1, 1 - reservado_pt / (fig.get_figheight() * 72)))
    t.set_in_layout(True)    # ...y luego vuelve al layout para que no se recorte al guardar


def guardar_fig(fig, nombre):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{nombre}.png", bbox_inches="tight", facecolor="white")
    return fig


def graf_frecuencia_profundidad(E):
    t = E.tramos
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.0))
    axes[0].bar(t.index.astype(str), t["pct_visitantes"], color=PALETA[0], width=0.65)
    for i, v in enumerate(t["pct_visitantes"]):
        axes[0].text(i, v + 0.8, f"{_n(v)}%", ha="center", fontsize=8, color=TEXTO_2)
    axes[0].set_title("% de visitantes por número de sesiones")
    axes[0].set_ylim(0, t["pct_visitantes"].max() * 1.18)
    axes[1].bar(t.index.astype(str), t["paginas_mediana"], color=PALETA[1], width=0.65)
    for i, v in enumerate(t["paginas_mediana"]):
        axes[1].text(i, v + 0.4, _n(v, 0), ha="center", fontsize=8, color=TEXTO_2)
    axes[1].set_title("Páginas por sesión (mediana)")
    for ax in axes:
        ax.set_xlabel("Sesiones del visitante")
        ax.grid(axis="x", visible=False)
    p1, p5 = t["paginas_mediana"].iloc[0], t["paginas_mediana"].iloc[-1]
    _titulo(fig, f"Quien vuelve más veces mira menos páginas por visita: de {_n(p1, 0)} páginas "
                 f"con una sesión a {_n(p5, 0)} con 11 o más")
    return guardar_fig(fig, "01_frecuencia_profundidad")


def graf_perfil(E):
    fig, ax = plt.subplots(figsize=(8, 3.2))
    anot = E.zc.map(lambda v: f"{v:+.1f}".replace(".", ","))
    sns.heatmap(E.zc, annot=anot, fmt="", cmap="RdBu_r", center=0, vmin=-2.5, vmax=2.5,
                linewidths=2, linecolor="white", ax=ax, cbar_kws={"label": "Desviaciones estándar"})
    ax.grid(False)
    ax.set_ylabel("")
    ax.set_yticklabels([f"{s}" for s in E.zc.index], rotation=0)
    plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
    ax.set_title("Promedio del segmento frente al promedio del sitio (0 = promedio)", fontsize=8.5,
                 fontweight="normal", color=TEXTO_2)
    _titulo(fig, "Cada segmento se distingue por una combinación distinta de frecuencia, "
                 "profundidad, rebote y fin de semana")
    return guardar_fig(fig, "02_perfil_segmentos")


def graf_priorizacion(E):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvline(3, color=GRILLA, lw=1.2)
    ax.axhline(3, color=GRILLA, lw=1.2)
    for s in ORDEN:
        esf, imp = PRIORIZACION[s]
        n = int(E.perfil.loc[s, "visitantes"])
        area = n / 6
        ax.scatter(esf, imp, s=area, color=COLOR_SEG[s], alpha=0.85, edgecolor="white", linewidth=1.5)
        ax.annotate(f"{s}\n{_miles(n)} visitantes ({_n(E.perfil.loc[s, 'pct_visitantes'])}%)", (esf, imp),
                    textcoords="offset points", xytext=(np.sqrt(area / np.pi) + 8, 0), ha="left",
                    va="center", fontsize=8, color=TEXTO)
    ax.set_xlim(0.8, 5.2)
    ax.set_ylim(0.7, 5.6)
    ax.set_xticks([1, 2, 3, 4, 5], ["1\nbajo", "2", "3", "4", "5\nalto"])
    ax.set_yticks([1, 2, 3, 4, 5], ["1 bajo", "2", "3", "4", "5 alto"])
    ax.set_xlabel("Esfuerzo de implementación")
    ax.set_ylabel("Impacto esperado")
    ax.text(0.9, 5.5, "Hacer primero", fontsize=8, color=TEXTO_2, weight="bold", va="top")
    ax.text(5.1, 5.5, "Planificar", fontsize=8, color=TEXTO_2, weight="bold", ha="right", va="top")
    ax.text(0.9, 0.95, "Aprovechar si sobra capacidad", fontsize=8, color=TEXTO_2, weight="bold")
    ax.text(5.1, 0.95, "Posponer", fontsize=8, color=TEXTO_2, weight="bold", ha="right")
    ax.grid(False)
    _titulo(fig, "Los Recurrentes con rebote son la primera acción: alto impacto con poco esfuerzo; "
                 "los Exploradores, el segundo frente por tamaño")
    return guardar_fig(fig, "03_matriz_priorizacion")


def graf_distribuciones(E):
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.6))
    etiquetas = {"sessionId": "log(1 + sesiones)", "totals.hits": "log(1 + hits por sesión)",
                 "totals.pageviews": "log(1 + páginas por sesión)", "bounce_prop": "Proporción de rebote",
                 "weekend_prop": "Proporción en fin de semana", "hour": "Hora típica de visita"}
    for ax, c in zip(axes.ravel(), NUM):
        s = np.log1p(E.df[c]) if c in ["sessionId", "totals.hits", "totals.pageviews"] else E.df[c]
        ax.hist(s, bins=24 if c == "hour" else 30, color=PALETA[0], edgecolor="white", linewidth=0.5)
        ax.set_title(etiquetas[c])
        ax.set_ylabel("Visitantes")
    _titulo(fig, "Las variables de conteo tienen colas largas y rebote y fin de semana están "
                 "inflados en cero: se usa logaritmo y recorte")
    return guardar_fig(fig, "A1_distribuciones")


def graf_correlaciones(E):
    fig, ax = plt.subplots(figsize=(6.2, 5))
    nombres = ["Sesiones", "Hits/sesión", "Páginas/sesión", "Rebote", "Fin de semana", "Hora"]
    sns.heatmap(E.corr.set_axis(nombres).set_axis(nombres, axis=1), annot=True, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1, linewidths=1, linecolor="white",
                cbar_kws={"shrink": 0.8}, ax=ax)
    ax.grid(False)
    _titulo(fig, "Quien tiene más sesiones ve menos páginas y rebota más; hits y páginas son casi la misma variable", 70)
    return guardar_fig(fig, "A2_correlaciones")


def graf_seleccion_k(E):
    m = E.metricas
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6))
    for ax, (col, titulo) in zip(axes.ravel(), [("inercia", "Inercia (codo)"),
                                                ("silueta", "Silueta (más alto, mejor)"),
                                                ("calinski_harabasz", "Calinski-Harabasz (más alto, mejor)"),
                                                ("davies_bouldin", "Davies-Bouldin (más bajo, mejor)")]):
        ax.plot(m.index, m[col], marker="o", color=PALETA[0], linewidth=2, markersize=6)
        ax.axvline(K_FINAL, ls="--", color=TEXTO_2, linewidth=1)
        ax.set_title(titulo)
        ax.set_xlabel("k")
    _titulo(fig, "Las métricas favorecen levemente k = 3 y no muestran un codo nítido; "
                 "elegimos k = 4 por utilidad de negocio (línea punteada)")
    return guardar_fig(fig, "A3_seleccion_k")


def graf_pca(E):
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 6.6), sharex=True, sharey=True)
    for ax, seg in zip(axes.ravel(), ORDEN):
        m = (E.df["segmento"] == seg).to_numpy()
        ax.scatter(E.P[~m, 0], E.P[~m, 1], s=3, color="#d9d9d9", linewidths=0)
        ax.scatter(E.P[m, 0], E.P[m, 1], s=3, color=COLOR_SEG[seg], alpha=0.6, linewidths=0)
        ax.set_title(f"{seg} ({_n(100 * m.mean(), 0)}%)", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel(f"CP1 ({_n(100 * E.pca.explained_variance_ratio_[0], 0)}%)")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"CP2 ({_n(100 * E.pca.explained_variance_ratio_[1], 0)}%)")
    _titulo(fig, "Exploradores y Visitantes de fin de semana ocupan zonas propias; los dos grupos "
                 "recurrentes se tocan en el centro")
    return guardar_fig(fig, "A4_pca_segmentos")


def graf_canal(E):
    cs = E.canal_seg
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    izq = np.zeros(len(cs))
    for i, canal in enumerate(cs.columns):
        vals = cs[canal].to_numpy()
        ax.barh(cs.index.astype(str), vals, left=izq, color=PALETA[i], height=0.6,
                edgecolor="white", linewidth=1.5, label=canal)
        for y, (x0, v) in enumerate(zip(izq, vals)):
            if v >= 6:
                ax.text(x0 + v / 2, y, f"{_n(v, 0)}%", ha="center", va="center", fontsize=8,
                        color="white" if i in (0, 1, 5) else TEXTO)
        izq += vals
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de visitantes del segmento")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=6, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=8)
    ag, rb = cs.loc["Recurrentes ágiles", "Referral"], cs.loc["Recurrentes con rebote", "Direct"]
    _titulo(fig, f"Los Recurrentes ágiles llegan más por Referral ({_n(ag, 0)}%); los Recurrentes con "
                 f"rebote, más por Direct ({_n(rb, 0)}%) y búsqueda pagada", 85)
    return guardar_fig(fig, "A5_canal_segmentos")


def graf_jornada(E):
    js = E.jornada_seg
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    x = np.arange(len(js.columns))
    for i, seg in enumerate(ORDEN):
        ax.bar(x + (i - 1.5) * 0.2, js.loc[seg], width=0.18, color=COLOR_SEG[seg], label=seg)
    ax.set_xticks(x, js.columns)
    ax.set_ylabel("% de visitantes del segmento")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, fontsize=8, loc="upper left")
    tn = (js["Tarde (12-17)"] + js["Noche (18-23)"])
    _titulo(fig, f"La tarde y la noche concentran la hora típica de entre {_n(tn.min(), 0)}% y {_n(tn.max(), 0)}% de los "
                 "visitantes de cada segmento (según su hora típica)", 85)
    return guardar_fig(fig, "A6_jornada_segmentos")


def graf_robustez(E):
    rb = E.R["robustez"]
    casos = [("Sin Referral", rb["sin_referral"]), ("Sin Referral con Mac", rb["sin_referral_mac"])]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    ax.barh([f"{n} ({_miles(c['visitantes'])} visitantes)" for n, c in casos],
            [c["acuerdo_pct"] for _, c in casos], color=PALETA[2], height=0.5)
    for y, (_, c) in enumerate(casos):
        ax.text(c["acuerdo_pct"] + 0.4, y, f"{_n(c['acuerdo_pct'])}% (ARI {_n(c['ARI_vs_original'], 2)})",
                va="center", fontsize=8.5)
    ax.set_xlim(80, 103)
    ax.set_xlabel("% de visitantes que conservan su segmento al repetir el clustering")
    ax.grid(axis="y", visible=False)
    _titulo(fig, "Los cuatro segmentos se mantienen sin el tráfico Referral sospechoso: "
                 "cerca de 97% de los visitantes conserva su segmento", 85)
    return guardar_fig(fig, "A7_robustez_referral")


def graficar(E):
    """Etapa 6: genera y guarda todas las figuras. Devuelve un diccionario nombre → figura."""
    return {f.__name__: f(E) for f in (graf_frecuencia_profundidad, graf_perfil, graf_priorizacion,
                                       graf_distribuciones, graf_correlaciones, graf_seleccion_k,
                                       graf_pca, graf_canal, graf_jornada, graf_robustez)}


# =============================================================================
# 7. MODELO: guardar escalador y centroides, y asignar visitantes nuevos
# =============================================================================
COLUMNAS_ENTRADA = ["sessionId", "totals.hits", "totals.pageviews", "bounce_prop", "weekend_prop"]


def guardar_modelo(E, ruta=None):
    """Guarda límites de recorte, escalador y centroides en un JSON (sin pickle)."""
    ruta = Path(ruta) if ruta else OUT / "modelo_segmentacion.json"
    ruta.parent.mkdir(exist_ok=True)
    modelo = {
        "descripcion": "Modelo K-Means de segmentación de visitantes (k = %d)." % K_FINAL,
        "semilla": SEED, "n_init": N_INIT, "features": FEATURES,
        "columnas_entrada": COLUMNAS_ENTRADA,
        "limites_recorte": E.limites,
        "escalador": {"media": E.scaler.mean_.tolist(), "desviacion": E.scaler.scale_.tolist()},
        "centroides_estandarizados": E.kmeans.cluster_centers_.tolist(),
        "segmento_por_centroide": {str(k): v for k, v in E.nombres.items()},
    }
    ruta.write_text(json.dumps(modelo, ensure_ascii=False, indent=2), encoding="utf-8")
    return ruta


def cargar_modelo(ruta=None):
    ruta = Path(ruta) if ruta else OUT / "modelo_segmentacion.json"
    return json.loads(ruta.read_text(encoding="utf-8"))


def asignar_segmento(visitantes, modelo):
    """Asigna uno o varios visitantes nuevos a su segmento (centroide más cercano).

    ``visitantes``: diccionario (un visitante) o DataFrame con las columnas de
    ``COLUMNAS_ENTRADA`` en las unidades del archivo original (``bounce_prop`` y ``weekend_prop``
    entre 0 y 1). Devuelve el nombre del segmento (o una Serie si son varios).
    """
    uno = isinstance(visitantes, dict)
    d = pd.DataFrame([visitantes]) if uno else visitantes.copy()
    d["rebote_pct"] = 100 * d["bounce_prop"]
    d["finde_pct"] = 100 * d["weekend_prop"]
    X = construir_features(d, modelo["limites_recorte"])
    Z = (X.to_numpy() - np.array(modelo["escalador"]["media"])) / np.array(modelo["escalador"]["desviacion"])
    C = np.array(modelo["centroides_estandarizados"])
    cercano = ((Z[:, None, :] - C[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    nombres = pd.Series(cercano, index=d.index).map(lambda i: modelo["segmento_por_centroide"][str(i)])
    return nombres.iloc[0] if uno else nombres


# =============================================================================
# 8. EXPORTAR y MAIN
# =============================================================================
def limpiar_json(obj):
    """Convierte NaN en null y tipos de numpy en tipos nativos para obtener un JSON válido."""
    if isinstance(obj, dict):
        return {str(k): limpiar_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [limpiar_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if np.isnan(obj) else float(obj)
    return obj


def exportar(E):
    """Etapa 7: guarda CSV, resultados (JSON) y el modelo para visitantes nuevos."""
    OUT.mkdir(exist_ok=True)
    E.df[["fullVisitorId", "segmento"]].to_csv(OUT / "segmentos_por_visitante.csv", index=False)
    E.perfil.round(2).to_csv(OUT / "perfil_segmentos.csv")
    E.metricas.round(4).to_csv(OUT / "metricas_k.csv")
    ruta_modelo = guardar_modelo(E)
    # Comprobación: el modelo guardado reproduce exactamente la segmentación
    modelo = cargar_modelo(ruta_modelo)
    reasignado = asignar_segmento(E.df[COLUMNAS_ENTRADA], modelo)
    E.R["modelo_reproduce_pct"] = float((reasignado == E.df["segmento"].astype(str)).mean() * 100)
    (OUT / "resultados.json").write_text(
        json.dumps(limpiar_json(E.R), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return E


def main():
    """Ejecuta el flujo completo y guarda figuras y resultados."""
    E = cargar()
    E = limpiar(E)
    E = transformar(E)
    E = entrenar(E)
    E = perfilar(E)
    for fig in graficar(E).values():
        plt.close(fig)
    E = exportar(E)
    ejemplo = {"sessionId": 6, "totals.hits": 20, "totals.pageviews": 18,
               "bounce_prop": 0.4, "weekend_prop": 0.0}
    print("Visitantes:", len(E.df))
    print(E.df["segmento"].value_counts().to_string())
    print("Ejemplo de visitante nuevo →", asignar_segmento(ejemplo, cargar_modelo()))
    print("Resultados guardados en:", OUT)
    return E


if __name__ == "__main__":
    main()
