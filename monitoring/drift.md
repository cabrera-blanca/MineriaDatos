# Análisis de Data Drift

**Pregunta:** ¿los clientes que llegan hoy se parecen a los clientes con los que aprendió el modelo?

```bash
dvc pull
python -m monitoring.drift
```

- **Referencia:** partición de entrenamiento (5.634 clientes).
- **Producción:** `data/production/customer_churn_current.csv` (2.500 clientes, **sin la columna `Churn`**).
- **Resultados:** [reporte de Evidently](reports/drift_report.html) (descargar y abrir en el navegador) y
  [resumen en JSON](reports/drift_summary.json).
- **Criterio (el que usa Evidently por defecto):** hay drift en una variable si la distancia llega a 0,1.
  Numéricas: distancia de Wasserstein normalizada por el desvío; categóricas: distancia de Jensen-Shannon.

## Qué cambió

**11 de las 19 variables** (58 %) presentan drift.

| Variable | Distancia | Entrenamiento → producción | Magnitud |
|---|---|---|---|
| `MonthlyCharges` | 0,48 | promedio 68,16 → 80,30 | grande |
| `tenure` | 0,48 | promedio 35,3 → 26,2 meses | grande |
| `TotalCharges` | 0,18 | promedio 2.324 → 2.044 | moderada |
| `Contract` | 0,11 | mes a mes 54 % → 67 %; dos años 24 % → 14 % | apenas sobre el umbral |
| `InternetService` | 0,11 | fibra 45 % → 59 %; sin internet 22 % → 11 % | apenas sobre el umbral |
| 6 servicios adicionales | 0,10 a 0,12 | | apenas sobre el umbral |

Los seis servicios adicionales (`OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`,
`StreamingMovies`) tienen la categoría *No internet service*, que bajó junto con *sin internet*. No son seis cambios
independientes: en buena parte es **el mismo cambio** (hay más clientes con internet), contado varias veces.

**Calidad de datos:** no aparecen categorías nuevas. Hay 19 `TotalCharges` vacíos, todos con `tenure = 0` (el mismo caso
que el modelo ya imputa con 0) y 9 cargos mensuales apenas por encima del máximo visto (118,67 contra 114,41).

## Posible impacto sobre el modelo

Crecieron los grupos que históricamente más abandonaban (tasa global: 26,4 %):

| Grupo | Abandono en entrenamiento |
|---|---|
| Contrato mes a mes | 38,7 % (contra 8,4 % con contrato de dos años) |
| Fibra óptica | 40,5 % (contra 7,7 % sin internet) |
| Antigüedad de hasta 12 meses | 39,8 % (contra 16,3 % con más de 48) |
| Cargo mensual de 80 o más | 40,4 % (contra 7,7 % con menos de 40) |

Las predicciones acompañan ese cambio:

| | Entrenamiento | Producción |
|---|---|---|
| Probabilidad media de abandono | 0,26 | 0,44 |
| Clientes marcados `CHURN` | 51 % | 79 % |
| Riesgo `LOW` / `MEDIUM` / `HIGH` | 49 / 33 / 18 % | 21 / 36 / 43 % |

**Lo que esto no demuestra:** drift no es lo mismo que pérdida de calidad. Producción no trae `Churn`, así que no se
puede saber si el modelo acierta menos. Las predicciones más altas pueden ser correctas, si estos clientes de verdad
abandonan más.

**Efecto práctico:** si cada `CHURN` dispara una acción de retención, pasar de 51 % a 79 % de clientes marcados cambia
el costo de la campaña aunque el modelo siga siendo bueno.

## Acción propuesta

No reentrenar automáticamente. En este orden:

1. **Investigar el origen:** ¿hubo una promoción de fibra, un cambio de precios, una nueva forma de armar el lote? Si es un
   error de datos, se corrige el dato, no el modelo.
2. **Conseguir las etiquetas reales:** registrar quiénes de este lote abandonan.
3. **Medir el desempeño** sobre esos clientes (recall, precisión, ROC-AUC) y la calibración (probabilidad estimada contra
   abandono observado).
4. **Decidir según el resultado:**
   - se mantiene el desempeño → no actuar; si la campaña no alcanza, usar el nivel `HIGH` para priorizar;
   - las probabilidades quedan corridas → recalibrar o ajustar el threshold;
   - cae el desempeño → reentrenar incluyendo datos recientes, registrar la nueva versión y desplegarla con un tag nuevo.

## Limitaciones

- Es un análisis de un solo lote, ejecutado a mano; en un sistema real se programaría sobre ventanas de tiempo.
- Compara cada variable por separado; no detecta cambios en la relación entre variables.
- El umbral de 0,1 es una convención: con él, varias categóricas quedan "con drift" por muy poco.
