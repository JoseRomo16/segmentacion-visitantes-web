# Desafío de Segmentación de Clientes — Artefact

Segmentación de 9.996 visitantes de una tienda online (datos de Google Analytics) en cuatro grupos de comportamiento, con perfil, reglas de audiencia y recomendaciones de marketing para cada uno.

## Qué hace

1. Carga y valida `data_customers.csv` (un visitante por fila).
2. Limpia, explora y construye cinco variables de comportamiento: frecuencia, profundidad, interacciones por página, rebote y fin de semana.
3. Entrena K-Means (k = 4), comprueba su estabilidad y lo compara con k = 3 y k = 5 y con otros algoritmos.
4. Describe cada segmento y define reglas simples para crear las audiencias en Google Analytics.
5. Guarda el modelo y permite asignar un visitante nuevo a un segmento.

## Estructura

```
.
├── README.md
├── requirements.txt
├── segmentacion_clientes.py        # código completo (funciones + main)
├── segmentacion_clientes.ipynb     # cuaderno ejecutado, con explicación paso a paso
├── data/
│   └── data_customers.csv          # ← colocar aquí el archivo de datos
├── figuras/                        # gráficos del informe (01-03 cuerpo, A1-A7 anexo)
└── resultados/
    ├── segmentos_por_visitante.csv # fullVisitorId + segmento
    ├── perfil_segmentos.csv        # perfil de cada segmento
    ├── metricas_k.csv              # métricas por número de segmentos
    ├── modelo_segmentacion.json    # escalador, centroides y límites
    └── resultados.json             # todas las cifras citadas en el informe
```

## Instalación y ejecución

Probado con Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Colocar data_customers.csv dentro de data/
# 2) Ejecutar todo el análisis (≈1 minuto)
python segmentacion_clientes.py

# o abrir el cuaderno
jupyter notebook segmentacion_clientes.ipynb
```

Las semillas están fijas (`SEED = 42`, `N_INIT = 50`), así que los resultados se repiten.

## Asignar un visitante nuevo

Con el modelo guardado en `resultados/modelo_segmentacion.json`, la función `asignar_segmento` recibe `sessionId`, `totals.hits`, `totals.pageviews`, `bounce_prop` y `weekend_prop`. El final de `segmentacion_clientes.py` y la sección 5 del cuaderno traen un ejemplo de uso.

## Resultados principales

- **Exploradores intensivos:** 4.666 visitantes (46,7 %). Pocas visitas, muchas páginas.
- **Recurrentes ágiles:** 2.584 (25,9 %). Vuelven y navegan con poca profundidad.
- **Recurrentes con rebote:** 1.565 (15,7 %). Vuelven, pero muchas visitas terminan en una sola página. Es la primera acción recomendada.
- **Visitantes de fin de semana:** 1.181 (11,8 %). Casi toda su actividad cae en sábado o domingo.
- Los segmentos son estables: entre semillas, ARI ≥ 0,99; sin el tráfico Referral sospechoso, cerca del 97 % de los visitantes conserva su segmento.

Los porcentajes suman 100,1 % por redondeo.
