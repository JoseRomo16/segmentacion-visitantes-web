<div align="center">

# Segmentación de visitantes de un e-commerce

**Cuatro perfiles de comportamiento, reglas de audiencia listas para Google Analytics y un plan de acción priorizado, a partir de 9.996 visitantes.**

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebook-F37626?logo=jupyter&logoColor=white)

[Informe completo (PDF)](informe/informe_segmentacion_clientes.pdf) ·
[Cuaderno de análisis](segmentacion_clientes.ipynb) ·
[Código](segmentacion_clientes.py)

</div>

---

## Resumen

Desafío técnico de Data Scientist para Artefact: a partir de los datos de navegación de una tienda online (Google Analytics), agrupar a los visitantes en segmentos **distintos, estables y accionables**, y traducirlos en recomendaciones de marketing.

El resultado es un modelo **K-Means con k = 4** sobre cinco variables de comportamiento. Cada segmento tiene un perfil, una regla simple para crear su audiencia y una prioridad de acción. El modelo se guarda en un JSON (sin `pickle`) y permite asignar visitantes nuevos.

| | |
|---|---|
| **Datos** | 9.996 visitantes, 36.050 sesiones |
| **Método** | K-Means (k = 4) sobre frecuencia, profundidad, interacciones por página, rebote y fin de semana |
| **Estabilidad** | ARI ≥ 0,99 entre 10 semillas; ≈ 97 % de los visitantes conserva su segmento sin el tráfico Referral sospechoso |
| **Entregables** | Informe (PDF y Word), cuaderno, script y modelo; el script también genera la asignación de segmento por visitante |

## Cómo funciona

El código es un flujo de siete etapas. Cada una es una función de `segmentacion_clientes.py`, recibe el estado `E` y lo devuelve enriquecido. El script y el cuaderno llaman a las mismas funciones, así que producen exactamente los mismos resultados.

```mermaid
flowchart TB
    CSV[("data/data_customers.csv<br/>9.996 visitantes")]

    subgraph PIPE["segmentacion_clientes.py: flujo de 7 etapas"]
        E1["1. cargar<br/>audita granularidad y calidad"]
        E2["2. limpiar<br/>variables derivadas y exploración"]
        E3["3. transformar<br/>5 variables, recorte p99,5, estandarizado"]
        E4["4. entrenar<br/>K-Means k=4, estabilidad y robustez"]
        E5["5. perfilar<br/>perfiles, pruebas, reglas, escenario"]
        E6["6. graficar<br/>10 figuras"]
        E7["7. exportar<br/>tablas, JSON y modelo"]
        E1 --> E2 --> E3 --> E4 --> E5 --> E6 --> E7
    end

    NB["segmentacion_clientes.ipynb<br/>las mismas funciones, paso a paso"]
    FIG["figuras/"]
    RES["resultados/<br/>segmentos_por_visitante.csv<br/>perfil_segmentos.csv<br/>metricas_k.csv<br/>resultados.json"]
    MOD[("resultados/modelo_segmentacion.json<br/>escalador, centroides y límites")]
    NEW["Visitante nuevo"]
    ASIG["asignar_segmento()"]
    SEG["Segmento del centroide más cercano"]

    CSV --> E1
    NB -.-> PIPE
    E6 --> FIG
    E7 --> RES
    E7 --> MOD
    NEW --> ASIG
    MOD --> ASIG
    ASIG --> SEG
```

| Etapa | Qué hace | Qué produce |
|---|---|---|
| **1. cargar** | Lee el CSV y comprueba que hay una fila por visitante | Auditoría de granularidad y calidad |
| **2. limpiar** | Crea las variables derivadas y resume la exploración | Correlaciones y tramos de sesiones |
| **3. transformar** | Construye las cinco variables, recorta extremos y estandariza | Matriz lista para agrupar |
| **4. entrenar** | Elige k, entrena K-Means y lo somete a validaciones | Segmento de cada visitante |
| **5. perfilar** | Describe los segmentos y los contrasta estadísticamente | Perfiles, reglas de audiencia y escenario |
| **6. graficar** | Dibuja y guarda los gráficos | `figuras/` |
| **7. exportar** | Guarda tablas, cifras y el modelo, y comprueba que el modelo reproduce la segmentación | `resultados/` |

Para un visitante nuevo no hace falta repetir el análisis: `asignar_segmento()` aplica el escalador guardado y lo asigna al centroide más cercano.

## Los cuatro segmentos

![Perfil de los segmentos](figuras/02_perfil_segmentos.png)

| Segmento | Visitantes | Cómo se comporta | Regla de audiencia |
|---|---:|---|---|
| **Exploradores intensivos** | 4.666 (46,7 %) | Vienen pocas veces y recorren muchas páginas (mediana de 20) | El resto: una sola sesión, o 2 o más con rebote < 25 % y > 12 páginas por sesión |
| **Recurrentes ágiles** | 2.584 (25,9 %) | Vuelven (mediana de 5 sesiones) y navegan con poca profundidad | 2 o más sesiones, rebote < 25 % y ≤ 12 páginas por sesión |
| **Recurrentes con rebote** | 1.565 (15,7 %) | Vuelven, pero el 41 % de sus sesiones termina en una sola página; usan móvil o tableta casi 4 veces más | 2 o más sesiones y rebote ≥ 25 % |
| **Visitantes de fin de semana** | 1.181 (11,8 %) | Casi toda su actividad cae en sábado o domingo | ≥ 50 % de sus sesiones en sábado o domingo |

Los porcentajes suman 100,1 % por redondeo. Las reglas se aplican en ese orden de prioridad: fin de semana, rebote, ágiles y, por descarte, Exploradores.

## Recomendación

![Matriz de priorización](figuras/03_matriz_priorizacion.png)

1. **Recurrentes con rebote: primera acción.** Alto impacto con poco esfuerzo. Son visitantes que ya conocen el sitio, así que reducir su rebote 10 puntos equivale a unas **819 sesiones más con 2 o más páginas** (≈ 2,3 % de las sesiones del sitio).
2. **Exploradores intensivos: segundo frente, por tamaño.** Son casi la mitad de los visitantes. Hacer que el 10 % de los de una sola sesión vuelva suma unas 258 sesiones.
3. **Recurrentes ágiles** y **Visitantes de fin de semana**: acciones de menor impacto, a planificar o aprovechar si sobra capacidad.

Los escenarios son ilustrativos, no predicciones. Para medir el impacto real, el informe calcula el tamaño de muestra de una prueba A/B: **1.484 visitantes por variante**.

## Metodología

El análisis sigue un flujo de siete etapas, cada una con su función en `segmentacion_clientes.py`:

```
cargar → limpiar → transformar → entrenar → perfilar → graficar → exportar
```

1. **Calidad de datos.** Se detecta que el archivo ya viene agregado: una fila por visitante y `sessionId` actúa como su número de sesiones.
2. **Variables.** Cinco variables de comportamiento: log de sesiones, log de páginas, interacciones por página, rebote y fin de semana. Los extremos se recortan al percentil 99,5 y se estandarizan.
3. **Elección de k.** Se comparan k = 2 a 8 con inercia, silueta, Calinski-Harabasz y Davies-Bouldin, y se analiza qué cambia entre k = 3, 4 y 5.
4. **Validación.** Estabilidad entre semillas y por remuestreo, sensibilidad a añadir hora o canal, comparación con GMM, Ward y DBSCAN, y robustez al quitar el tráfico Referral sospechoso.
5. **Perfilado.** Pruebas estadísticas entre segmentos, canal, dispositivo y jornada.
6. **Reglas.** Cada segmento se traduce a una regla simple, con su captura y su precisión.
7. **Producción.** El modelo se guarda y se comprueba que reproduce exactamente la segmentación.

![Selección de k](figuras/A3_seleccion_k.png)

### Decisiones y límites

Una parte importante del análisis es decir con claridad lo que **no** se puede afirmar:

- **k = 4 se elige por utilidad de negocio, no por una ventaja estadística.** La silueta de k = 3, 4 y 5 es parecida. Con k = 3 se mezclarían los Recurrentes ágiles y los de rebote, que piden acciones opuestas.
- **La frontera entre Recurrentes ágiles y con rebote es difusa.** Equivale a un umbral de rebote de ≈ 25 %. Sus tácticas deben validarse con experimentos.
- **Añadir la hora baja la silueta** (de 0,33 a 0,21), y añadir canal y dispositivo genera segmentos "por canal" y no "por comportamiento". Por eso se agrupa solo por comportamiento.
- **Parte del perfil es estructural.** Un visitante de una sola sesión no puede tener rebote, y su proporción de fin de semana solo puede ser 0 % o 100 %.
- **Sin datos de compra.** Los segmentos describen navegación, no valor.

## Cómo ejecutarlo

Requiere Python 3.12 o superior.

```bash
git clone https://github.com/JoseRomo16/segmentacion-visitantes-web.git
cd segmentacion-visitantes-web

python -m venv .venv
.venv\Scripts\activate             # en macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Coloca data_customers.csv en la carpeta data/ antes de ejecutar
python segmentacion_clientes.py    # análisis completo, tarda unos 5 minutos
jupyter notebook segmentacion_clientes.ipynb
```

Las semillas están fijas (`SEED = 42`, `N_INIT = 50`), así que los resultados se repiten.

> **Datos:** `data_customers.csv` pertenece a Artefact y se entregó solo para la prueba, por lo que **no se incluye en el repositorio**. Colócalo en `data/` antes de ejecutar el script o el cuaderno. Los resultados del análisis (perfiles, métricas y modelo) sí están incluidos. La asignación de segmento por visitante, `resultados/segmentos_por_visitante.csv`, **no se versiona** porque contiene los identificadores de los visitantes: se genera al ejecutar el análisis.

> **Aviso:** ejecutar el script o el cuaderno completo **sobrescribe** los archivos de `figuras/` y `resultados/`.

### Asignar un visitante nuevo

```python
from segmentacion_clientes import asignar_segmento, cargar_modelo

modelo = cargar_modelo()   # lee resultados/modelo_segmentacion.json
asignar_segmento({"sessionId": 6, "totals.hits": 20, "totals.pageviews": 18,
                  "bounce_prop": 0.4, "weekend_prop": 0.0}, modelo)
# 'Recurrentes con rebote'
```

`sessionId` es el número de sesiones del visitante, y `bounce_prop` y `weekend_prop` van entre 0 y 1. También acepta un `DataFrame` con esas columnas.

## Estructura del repositorio

```
.
├── segmentacion_clientes.py        # flujo completo: funciones y main()
├── segmentacion_clientes.ipynb     # cuaderno ejecutado, con la explicación paso a paso
├── requirements.txt
├── data/
│   └── README.md                   # diccionario de variables (data_customers.csv va aquí, no se versiona)
├── figuras/                        # gráficos (01-03 del cuerpo, A1-A7 del anexo)
├── resultados/
│   ├── segmentos_por_visitante.csv # fullVisitorId + segmento (se genera al ejecutar; no se versiona)
│   ├── perfil_segmentos.csv        # perfil de cada segmento
│   ├── metricas_k.csv              # métricas por número de segmentos
│   ├── modelo_segmentacion.json    # escalador, centroides y límites
│   └── resultados.json             # todas las cifras citadas en el informe
└── informe/
    ├── informe_segmentacion_clientes.pdf
    └── informe_segmentacion_clientes.docx
```

## Próximos pasos

- Confirmar con el negocio cómo se agregaron las variables, la zona horaria de `hour` y el origen del tráfico Referral.
- Incorporar datos de compra para priorizar por valor (RFM / CLV) y medir cada acción con pruebas A/B.
- Recalcular la segmentación cada mes para detectar cambios.
