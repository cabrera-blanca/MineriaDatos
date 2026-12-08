# Customer Churn ML

Laboratorio de Minería de Datos · ISTEA · 2° cuatrimestre 2026 · Prof. Diego Mosquera

Servicio que estima la probabilidad de que un cliente de una empresa de telecomunicaciones abandone, desde los datos
versionados hasta una API desplegada en Linux y monitoreada.

- Repositorio: https://github.com/cabrera-blanca/MineriaDatos
- Experimentos y Model Registry: https://dagshub.com/luciac996/MineriaDatos
- Imagen: `ghcr.io/cabrera-blanca/customer-churn-api` ([versiones publicadas](https://github.com/cabrera-blanca/MineriaDatos/releases))
- Operación: [runbook](docs/runbook.md) · Drift: [análisis](monitoring/drift.md)

## Problema de negocio y objetivo

Perder un cliente cuesta el ingreso recurrente completo; ofrecerle algo para que se quede cuesta bastante menos. El
objetivo es **detectar a tiempo a quienes probablemente se vayan** para actuar antes.

Es una clasificación binaria supervisada: la variable objetivo es `Churn` (Yes / No). Como no detectar a un cliente que se
va (falso negativo) es más caro que alertar de más (falso positivo), se prioriza el **recall**.

## Datos

Dataset sintético de telecomunicaciones provisto por la cátedra (diccionario en `metadata/`).

| Archivo | Filas | Uso |
|---|---|---|
| `data/raw/customer_churn_historical.csv` | 7.043 (26,4 % de abandono) | entrenamiento y test |
| `data/production/customer_churn_current.csv` | 2.500, sin `Churn` | solo análisis de drift |
| `data/scoring/scoring_batch.csv` | 100, sin `Churn` | pruebas de integración |

19 variables predictoras (demografía, servicios contratados, contrato y cargos); `customerID` se excluye por ser un
identificador.

**Preparación:**
- Partición 80/20 estratificada por `Churn`, `random_state=42`. El test **no interviene en la selección** del modelo.
- 26 `TotalCharges` vacíos, todos con `tenure = 0` (clientes sin facturación todavía): se imputan con 0.
- El preprocesamiento (imputación, One-Hot, escalado en modelos lineales) va **dentro del `Pipeline`** de scikit-learn:
  entrenamiento e inferencia aplican exactamente las mismas transformaciones.

## Arquitectura

```mermaid
flowchart LR
    D[("Datos<br/>DVC + DagsHub")] --> T["Entrenamiento<br/>src/training"]
    T --> M["MLflow<br/>runs y Model Registry"]
    M --> E["models/<br/>exportado y versionado con DVC"]
    G["git push / tag"] --> CI["GitHub Actions<br/>pytest, build y prueba"]
    E --> CI
    CI --> R["GHCR<br/>imagen versionada"]
    R --> L["Linux con Docker Compose<br/>API FastAPI"]
    C["Cliente"] -->|"POST /predict"| L
    L --> LOG["Logs con request_id"]
    D --> DR["Evidently<br/>análisis de drift"]
```

El entrenamiento y la inferencia están separados: la imagen que se despliega no incluye MLflow, DVC ni datos, solo la API
y el modelo ya entrenado.

## Modelos evaluados y selección

9 configuraciones: baseline `DummyClassifier`, `LogisticRegression` (4), `RandomForest` (3) y `GradientBoosting` (1).
La mejor de cada familia:

| Modelo | ROC-AUC (CV) | ROC-AUC (test) | Recall (test) | Precision (test) |
|---|---|---|---|---|
| **`logreg_C0.1`** (elegido) | **0,827** | 0,812 | 0,839 | 0,437 |
| `gb_d3` | 0,821 | 0,808 | 0,847 | 0,418 |
| `rf_d10_balanced` | 0,818 | 0,802 | 0,796 | 0,439 |
| `dummy_prior` (baseline) | 0,500 | 0,500 | 0,000 | 0,000 |

Tabla completa y análisis en [docs/informe_entrega1.md](docs/informe_entrega1.md).

- **Criterio:** mayor ROC-AUC en validación cruzada de 5 folds sobre train (desempate por F2). Se definió antes de
  mirar el test.
- **Por qué regresión logística:** obtiene el mejor resultado y además es el modelo más simple, rápido e interpretable.
  Las variantes de regresión logística difieren en milésimas.
- **Threshold 0,18 en lugar de 0,5:** se elige maximizando F1.5, que da más peso al recall. En el test detecta el 84 % de
  quienes abandonan (312 de 372), a cambio de que solo el 44 % de las alertas termine en abandono (402 falsas alarmas).

## Estructura

```
├── .github/workflows/ci.yml        # integración continua y publicación
├── app/                            # API FastAPI: main.py (endpoints y logging) y schemas.py (Pydantic)
├── src/data/split.py               # partición reproducible
├── src/features/preprocessing.py   # ColumnTransformer
├── src/training/train.py           # entrena, compara, loguea en MLflow y registra el candidato
├── src/evaluation/metrics.py       # métricas, threshold y gráficos
├── src/inference/                  # predictor.py (usado por la API) y export_model.py
├── monitoring/                     # drift.py, drift.md y reportes de Evidently
├── tests/                          # pytest
├── data/                           # CSV versionados con DVC (en Git solo los .dvc)
├── models/                         # pipeline exportado y metadata (versionado con DVC)
├── notebooks/01_eda.ipynb          # análisis exploratorio
├── docs/                           # informe de la Entrega 1 y runbook
├── Dockerfile / compose.yaml       # construir y levantar en desarrollo
├── compose.deploy.yaml             # desplegar la imagen publicada
├── params.yaml                     # configuración (seed, CV, modelos, umbrales)
└── dvc.yaml / dvc.lock             # pipeline de datos
```

## Instalación

Python 3.12.

```bash
git clone https://github.com/cabrera-blanca/MineriaDatos.git
cd MineriaDatos
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Datos y modelo (DVC)

```bash
# Credenciales de DagsHub (una vez; quedan en .dvc/config.local, fuera de Git)
dvc remote modify --local dagshub user <usuario>
dvc remote modify --local dagshub password <token>
dvc pull                        # trae los datos y models/
```

Los CSV y el modelo **no** están en Git. Quien crea el remote por primera vez usa `scripts/setup_remotes.sh`.

## Entrenamiento, MLflow y DagsHub

```bash
dvc repro                       # data/raw -> data/processed/{train,test}.csv
python -m src.training.train    # 9 runs en MLflow y registro del candidato
```

Por defecto MLflow usa `sqlite:///mlflow.db` local. Para registrar en DagsHub se exportan `MLFLOW_TRACKING_URI`,
`MLFLOW_TRACKING_USERNAME` y `MLFLOW_TRACKING_PASSWORD` (ver `.env.example`). **Nunca commitear credenciales.**

Cada run guarda `git_commit`, `data_md5`, `params.yaml`, métricas, gráficos y modelo. El candidato se registra como
`customer-churn-classifier` con el alias `candidate`.

Para exportar el modelo registrado a `models/`:

```bash
python -m src.inference.export_model
dvc add models && dvc push      # solo si cambia el modelo; luego commitear models.dvc
```

## API

```bash
uvicorn app.main:app --port 8000
```

Documentación interactiva en http://localhost:8000/docs.

### `GET /health`

```json
{"status": "ok", "model_loaded": true, "model_name": "customer-churn-classifier", "model_version": "1", "app_version": "1.1.0"}
```

Responde **503** si el modelo no se pudo cargar.

### `POST /predict`

Recibe las 19 variables del cliente:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @examples/predict_request_valid.json
```

```json
{"prediction": "CHURN", "probability": 0.7694, "risk_level": "HIGH", "model_version": "1", "request_id": "..."}
```

| Código | Cuándo |
|---|---|
| 200 | Predicción correcta |
| 422 | Entrada inválida (campo faltante o desconocido, tipo o valor incorrecto). El detalle indica qué campo falló. Probar con `examples/predict_request_invalid.json` |
| 503 | El modelo no está cargado |
| 500 | Error interno: mensaje genérico y `request_id` (el detalle queda en el log) |

Toda respuesta lleva la cabecera `X-Request-ID`. Variables de entorno: `MODEL_DIR` (default `models`) y `LOG_LEVEL`
(default `INFO`).

### Niveles de riesgo

`LOW` si p < 0,18 (no se predice abandono), `MEDIUM` si 0,18 ≤ p < 0,50 y `HIGH` si p ≥ 0,50. Abandono real dentro de
cada nivel, con probabilidades de validación cruzada sobre train y, solo como reporte, sobre el test:

| Nivel | Clientes (train, CV) | Abandono real (train, CV) | Clientes (test) | Abandono real (test) |
|---|---|---|---|---|
| LOW | 2.733 | 7,4 % | 695 | 8,6 % |
| MEDIUM | 1.868 | 30,9 % | 462 | 31,8 % |
| HIGH | 1.033 | 68,2 % | 252 | 65,5 % |

Para el límite de `HIGH` se compararon 0,40 / 0,50 / 0,60 en train: con 0,50 la alerta acierta unas 2 de cada 3 veces y
concentra el 47 % de los abandonos; con 0,60 mejora poco la precisión (73 %) y deja afuera a muchos que sí se van (solo
33 % de los abandonos). Se configura en `params.yaml` (`risk_levels.high_min`).

## Tests

```bash
pytest -q
```

La mayoría usa un modelo mínimo entrenado con datos sintéticos. Las pruebas de integración con el modelo real
(`tests/test_real_model.py`) necesitan `dvc pull`: en desarrollo se omiten si faltan los artefactos, y **para publicar
una versión son obligatorias** (`REQUIRE_REAL_MODEL=1`: si falta el modelo o el lote de scoring, `pytest` falla).

```bash
REQUIRE_REAL_MODEL=1 pytest -q      # PowerShell: $env:REQUIRE_REAL_MODEL="1"; pytest -q
```

## Ejecución local con Docker Compose

```bash
dvc pull                        # el build copia models/ dentro de la imagen
docker compose up --build       # API en http://localhost:8000 (cambiar con API_PORT en .env)
docker compose ps
docker compose logs -f api
docker compose down
```

La imagen usa `requirements-api.txt`, corre con un usuario sin privilegios, trae un `HEALTHCHECK` sobre `/health` y no
contiene secretos ni datos.

## CI/CD y publicación (GitHub Actions + GHCR)

`.github/workflows/ci.yml` se ejecuta en cada push a `main`, en cada pull request y a mano:

```
checkout → dependencias → dvc pull → pytest (modelo real obligatorio) → docker build → prueba de /health y /predict
```

Si un paso falla, los siguientes no se ejecutan. Usa los secrets del repositorio `DAGSHUB_USER` y `DAGSHUB_TOKEN`.

Al subir un tag de versión, y solo si todo lo anterior pasó, **publica en GHCR la misma imagen que se probó** y crea el
release:

```bash
git tag -a v1.2.3 -m "Descripción"
git push origin v1.2.3
```

No se usa `latest`: cada despliegue indica la versión exacta.

## Despliegue y actualización en Linux

```bash
docker compose -f compose.deploy.yaml pull
docker compose -f compose.deploy.yaml up -d
```

Descarga la imagen publicada, sin construir. La versión se elige con `API_VERSION` en `.env`; actualizar o volver atrás
es cambiar ese número y repetir los dos comandos. Se desplegó y actualizó en GitHub Codespaces (Ubuntu); procedimiento y
evidencia en el [runbook](docs/runbook.md). La imagen es pública y los pedidos de `examples/` alcanzan para verificarlo
sin ninguna credencial.

## Logging y health checks

Cada request queda registrado con `request_id`, método, ruta, status, duración y versiones de aplicación y modelo; las
predicciones agregan resultado y probabilidad, y los rechazos los nombres de los campos inválidos (nunca sus valores).
Docker consulta `/health` cada 30 segundos. Cómo detectar caídas, errores y latencia:
[runbook](docs/runbook.md#7-logs).

## Drift

```bash
python -m monitoring.drift
```

11 de 19 variables cambiaron entre entrenamiento y producción (sobre todo cargo mensual y antigüedad) y la probabilidad
media de abandono pasa de 0,26 a 0,44. **No demuestra que el modelo acierte menos**, porque producción no trae etiquetas.
Interpretación y acción propuesta en [monitoring/drift.md](monitoring/drift.md).

## Trazabilidad: de una predicción a su origen

| Pregunta | Dónde se responde | Valor actual |
|---|---|---|
| ¿Qué versión de la aplicación y del modelo respondió? | log del `request_id` y `/health` | `app_version`, `model_version: 1` |
| ¿Qué imagen está corriendo? | `docker compose -f compose.deploy.yaml ps` | `ghcr.io/…/customer-churn-api:vX.Y.Z` |
| ¿De qué commit salió la imagen? | `docker image inspect` (etiqueta `org.opencontainers.image.revision`) | commit del release |
| ¿De qué ejecución salió el modelo? | `docker exec churn-api cat /app/models/model_meta.json` | run `f8b894e8620144399f1f111cffc7b947` |
| ¿Con qué código se entrenó? | mismo archivo y tags del run en MLflow | commit `672d838` (tag `entrega-1`) |
| ¿Con qué datos? | mismo archivo y `data/raw/…csv.dvc` | md5 `178571792c566f067e3d16b5fb913026` |

## Limitaciones conocidas

- **Datos y modelo:** datos sintéticos; ROC-AUC cercano a 0,81; con el threshold elegido más de la mitad de las alertas
  son falsas. El threshold debería fijarse con los costos reales del área comercial.
- **Equidad:** se usan `gender` y `SeniorCitizen` como variables y no se analizó si el modelo trata distinto a esos
  grupos.
- **Producción:** no hay etiquetas reales, así que no se mide el desempeño del modelo en producción. El drift se ejecuta
  a mano sobre un solo lote.
- **Operación:** sin alertas automáticas; los logs se pierden al reemplazar el contenedor.
- **Seguridad:** la API no tiene autenticación ni HTTPS propios; en la demostración el puerto es privado en Codespaces.
- **Despliegue:** Codespaces es un entorno de demostración que se apaga por inactividad, no un servidor permanente. Un
  modelo nuevo exige publicar una versión nueva.
