# Datos

> **Coloca `data_customers.csv` en esta carpeta antes de ejecutar el script o el cuaderno.** El archivo pertenece a Artefact, se entregó solo para la prueba y por eso no se versiona (`data/*.csv` está en `.gitignore`).

`data_customers.csv` contiene **una fila por visitante** (9.996 identificadores únicos) de una tienda online, con datos de navegación de Google Analytics.

El conjunto **ya viene agregado por visitante**: `sessionId` se comporta como el número de sesiones del visitante (de 1 a 278) y cerca del 20 % de los valores de `hour`, `totals.hits` y `totals.pageviews` tienen decimales, porque son promedios por sesión.

## Variables

| Columna | Tipo | Descripción |
|---|---|---|
| `fullVisitorId` | identificador | Visitante |
| `sessionId` | numérica | Número de sesiones del visitante |
| `totals.hits` | numérica | Interacciones registradas (promedio por sesión) |
| `totals.pageviews` | numérica | Páginas vistas (promedio por sesión) |
| `bounce_prop` | numérica, 0 a 1 | Proporción de sus sesiones que terminan en una sola página (rebote) |
| `weekend_prop` | numérica, 0 a 1 | Proporción de sus sesiones en sábado o domingo |
| `hour` | numérica | Hora del día de la visita |
| `channelGrouping` | categórica | Canal de adquisición (Direct, Referral, búsqueda pagada, etc.) |
| `trafficSource.medium` | categórica | Medio de la fuente de tráfico. `(none)` es tráfico Directo, no un nulo |
| `device.deviceCategory` | categórica | Escritorio, móvil o tableta |
| `device.isMobile` | binaria | Indicador de dispositivo móvil |
| `device.browser` | categórica | Navegador |
| `device.operatingSystem` | categórica | Sistema operativo |

Los valores `(not set)` y `(Other)` se tratan como nulos. Las variables de canal, dispositivo y hora no se usan para agrupar: solo sirven para describir los segmentos.

## Por confirmar con el negocio

- Cómo se agregaron las variables por visitante.
- La zona horaria de `hour`.
- El origen del tráfico Referral con sistema Macintosh, que podría ser interno (el análisis de robustez muestra que no cambia los segmentos).
