# Customer Churn ML — Entregas 1 y 2

Laboratorio de Minería de Datos · ISTEA · 2° cuatrimestre 2026 · Prof. Diego Mosquera

Predice la probabilidad de abandono (`Churn`) de clientes de una telco. Clasificación binaria supervisada.

- **Entrega 1** — proyecto Python reproducible, versionado y trazable:
  `dataset → proyecto Python → Git → DVC → MLflow → Model Registry`.
- **Entrega 2** — servicio de inferencia:
  `modelo registrado → capa de inferencia → FastAPI/Pydantic → pytest → Docker → Docker Compose`.

## Estructura

```
├── data/{raw,production,scoring}   # CSV versionados con DVC (solo los .dvc están en Git)
├── data/processed/                 # train.csv / test.csv generados por `dvc repro`
├── notebooks/01_eda.ipynb          # EDA (ejecutado, con salidas)
├── src/data/split.py               # partición estratificada reproducible (seed en params.yaml)
├── src/features/preprocessing.py   # ColumnTransformer: imputación + escalado + One-Hot
├── src/training/train.py           # entrena/compara modelos, loguea en MLflow y registra el candidato
├── src/evaluation/metrics.py       # métricas, threshold, gráficos
├── src/inference/predictor.py      # carga del modelo + predicción + nivel de riesgo (usado por la API)
├── src/inference/export_model.py   # exporta el modelo del Model Registry a models/
├── app/                            # API FastAPI: main.py (endpoints) y schemas.py (contratos Pydantic)
├── models/                         # churn_pipeline.joblib + model_meta.json (versionado con DVC)
├── tests/                          # pytest (split, features, pipeline, predictor, API)
├── Dockerfile / .dockerignore      # imagen de la API
├── compose.yaml                    # `docker compose up`
├── requirements.txt                # entorno de desarrollo completo
├── requirements-api.txt            # solo lo necesario para ejecutar la API (lo usa Docker)
├── params.yaml                     # TODA la configuración (seed, CV, modelos, umbrales)
├── dvc.yaml / dvc.lock             # pipeline de datos
├── reports/                        # comparación de modelos y figuras del EDA
├── docs/informe_entrega1.md        # resultados y justificación de la selección del modelo
└── scripts/setup_remotes.sh        # configura DagsHub (DVC remote)
```
(`.github/workflows/ci.yml` es la integración continua; `monitoring/` es el análisis de drift.)

## Instalación

```bash
git clone <url-del-repo> customer-churn-ml && cd customer-churn-ml
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Recuperar los datos (DVC)

```bash
# Credenciales de DagsHub (una vez; se guardan en .dvc/config.local, fuera de Git)
dvc remote modify --local dagshub user <usuario>
dvc remote modify --local dagshub password <token>
dvc pull
```
Quien crea el remote por primera vez usa `DAGSHUB_USER=... DAGSHUB_TOKEN=... bash scripts/setup_remotes.sh`.
Los CSV **no** están en Git.

## Reproducir el entrenamiento

```bash
dvc repro                       # data/raw -> data/processed/{train,test}.csv (seed y test_size de params.yaml)
python -m src.training.train    # 9 runs en MLflow + registro del candidato
pytest -q                       # tests
```

Por defecto MLflow usa `sqlite:///mlflow.db` local (`mlflow ui --backend-store-uri sqlite:///mlflow.db`).
Para loguear en DagsHub: copiar `.env.example` a `.env`, completarlo y exportar esas variables
(`MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`, `MLFLOW_TRACKING_PASSWORD`). **Nunca commitear credenciales.**

## Entrega 2 — API de inferencia

### 1. Obtener el modelo (`models/`)

El modelo viaja como `models/churn_pipeline.joblib` (pipeline completo: imputación + encoding + escalado + modelo)
y `models/model_meta.json` (versión, run de origen, threshold, niveles de riesgo, `data_md5` y `git_commit`).
Está versionado con DVC, así que después de clonar:

```bash
dvc pull                        # trae datos y models/
```

Para regenerarlo a partir del Model Registry (alias `candidate`), con las variables de DagsHub exportadas:

```bash
export MLFLOW_TRACKING_URI=https://dagshub.com/<usuario>/MineriaDatos.mlflow
export MLFLOW_TRACKING_USERNAME=<usuario>
export MLFLOW_TRACKING_PASSWORD=<token>
python -m src.inference.export_model
dvc add models && dvc push      # solo si cambia el modelo; luego commitear models.dvc
```

### 2. Ejecutar la API localmente

```bash
uvicorn app.main:app --port 8000
```

- Swagger / OpenAPI: http://localhost:8000/docs
- `GET /health` → `{"status":"ok","model_loaded":true,"model_name":"customer-churn-classifier","model_version":"1"}`
  (responde **503** si el modelo no se pudo cargar).
- `POST /predict` → recibe las 19 características del cliente (sin `customerID`) y responde:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @examples/predict_request_valid.json
```
```json
{"prediction": "CHURN", "probability": 0.7694, "risk_level": "HIGH", "model_version": "1", "request_id": "..."}
```

| Código | Cuándo |
|---|---|
| 200 | Predicción correcta |
| 422 | Entrada inválida (campo faltante o desconocido, tipo incorrecto, valor fuera de dominio). El detalle indica qué campo falló. Probar con `examples/predict_request_invalid.json` |
| 503 | El modelo no está cargado |
| 500 | Error interno: mensaje genérico + `request_id` (el detalle queda solo en el log) |

**Niveles de riesgo** (`params.yaml` + threshold del modelo): `LOW` si p < 0,18 (el modelo no predice churn),
`MEDIUM` si 0,18 ≤ p < 0,50 y `HIGH` si p ≥ 0,50. `prediction` es `CHURN` cuando el riesgo no es `LOW`.

*Justificación con datos.* Tasa real de abandono dentro de cada nivel, con probabilidades de validación cruzada sobre
**train** (el test no se usa para decidir) y, solo como reporte, sobre el test aislado:

| Nivel | Clientes (train, CV) | Abandono real (train, CV) | Clientes (test) | Abandono real (test) |
|---|---|---|---|---|
| LOW | 2.733 | 7,4 % | 695 | 8,6 % |
| MEDIUM | 1.868 | 30,9 % | 462 | 31,8 % |
| HIGH | 1.033 | 68,2 % | 252 | 65,5 % |

Los niveles ordenan bien el riesgo y se mantienen en el test. Para el límite de HIGH se compararon 0,40 / 0,50 / 0,60 en train:
con 0,50 la alerta acierta unas 2 de cada 3 veces (68 %) y concentra el 47 % de los abandonos; con 0,60 mejora poco la
precisión (73 %) pero deja afuera a muchos clientes que sí se van (solo 33 % de los abandonos), y un falso negativo es un
cliente perdido. El valor se parametriza en `params.yaml` (`risk_levels.high_min`).

Variables de entorno: `MODEL_DIR` (carpeta del modelo, default `models`) y `LOG_LEVEL` (default `INFO`).

### 3. Tests

```bash
pytest -q
```
Los tests de la API y del predictor usan un modelo mínimo entrenado con datos sintéticos, por lo que no necesitan
`dvc pull` ni acceso a DagsHub.

Las pruebas de integración con el modelo real (`tests/test_real_model.py`) necesitan `dvc pull`. En desarrollo se
omiten si faltan los artefactos. **Para aceptar una entrega o release son obligatorias**: con `REQUIRE_REAL_MODEL=1`,
si falta el modelo o el lote de scoring, `pytest` falla y la versión no se publica.

```bash
dvc pull
REQUIRE_REAL_MODEL=1 pytest -q                  # PowerShell: $env:REQUIRE_REAL_MODEL="1"; pytest -q
```

### 4. Docker y Docker Compose

```bash
dvc pull                        # el build copia models/ dentro de la imagen
docker build --load -t customer-churn-api:entrega-2 .
docker compose up --build       # API en http://localhost:8000 (cambiar con API_PORT en .env)
docker compose logs -f api      # logs
docker compose down
```

La imagen se construye con `requirements-api.txt` (sin MLflow ni DVC), corre con un usuario sin privilegios y
trae un `HEALTHCHECK` sobre `/health`. No contiene secretos: `.env`, `.dvc/config.local` y los datos están en `.dockerignore`.

### Flujo end-to-end de la entrega

```
git clone → pip install -r requirements.txt → dvc pull → pytest → docker build → docker compose up → POST /predict → respuesta
```

Ejecutado así en la Entrega 2: en un clon limpio con `dvc pull` pasaron sus 40 tests; con Docker el contenedor queda `healthy`
(imagen de unos 660 MB, usuario `appuser`) y `/predict` con `examples/predict_request_valid.json` responde `CHURN`,
probabilidad 0,7694 y riesgo `HIGH`; con `predict_request_invalid.json` responde 422.
El modelo cargado es la versión 1 del Model Registry de DagsHub (run `f8b894e8…`, commit `672d838` = tag `entrega-1`).

## Integración continua (GitHub Actions)

`.github/workflows/ci.yml` se ejecuta en cada push a `main`, en cada pull request y a mano (*Run workflow*):

```
checkout → instalar dependencias → dvc pull → pytest (REQUIRE_REAL_MODEL=1) → docker build → /health y /predict
```

Si un paso falla, los siguientes no se ejecutan. Requiere dos secrets del repositorio
(*Settings → Secrets and variables → Actions*): `DAGSHUB_USER` y `DAGSHUB_TOKEN`.

## Publicación de versiones (GHCR)

La imagen se publica solo cuando se crea un tag de versión, y solo si pasaron las pruebas, el build y la
comprobación del contenedor:

```bash
git tag -a v1.0.0 -m "Primera versión publicada"
git push origin v1.0.0
```

GitHub Actions publica `ghcr.io/cabrera-blanca/customer-churn-api:v1.0.0` y crea el release. No se usa `latest`:
cada despliegue indica la versión exacta. Para descargarla: `docker pull ghcr.io/cabrera-blanca/customer-churn-api:v1.0.0`.

## Despliegue en Linux

```bash
docker compose -f compose.deploy.yaml pull
docker compose -f compose.deploy.yaml up -d
```

Descarga la imagen publicada (no construye). Configuración, verificación, logs y actualización en
[docs/runbook.md](docs/runbook.md).

## Observabilidad

Cada request tiene un `request_id` (cabecera `X-Request-ID`) y queda registrado con status, duración y versiones de
aplicación y modelo. `/health` informa ambas versiones. Cómo detectar caídas, errores y latencia:
[docs/runbook.md](docs/runbook.md#7-logs).

## Monitoreo de drift

```bash
python -m monitoring.drift       # compara entrenamiento contra data/production con Evidently
```

11 de 19 variables cambiaron (sobre todo cargo mensual y antigüedad) y la probabilidad media de abandono pasa de 0,26 a
0,44. Interpretación, impacto y acción propuesta en [monitoring/drift.md](monitoring/drift.md).

## Decisiones de diseño

- **Partición**: 80/20 estratificada por `Churn`, `random_state=42`. El test se evalúa una sola vez por modelo y **no interviene en la selección**.
- **Preprocesamiento dentro del `Pipeline`** (mismo código en train e inferencia): `TotalCharges` nulo → 0 (todos los nulos son `tenure = 0`, ver EDA); escalado solo en modelos lineales; `OneHotEncoder(handle_unknown="ignore")`; `customerID` excluido.
- **Modelos**: baseline `DummyClassifier`, `LogisticRegression` (4 configs), `RandomForest` (3), `GradientBoosting` (1) → 9 runs.
- **Selección**: mayor ROC-AUC en CV de 5 folds sobre train (desempate por F2 en CV).
- **Threshold**: se ajusta con las predicciones out-of-fold maximizando F1.5 (favorece recall; ver informe).
- **Trazabilidad**: cada run guarda `git_commit`, `data_md5` (hash DVC del dataset), `params.yaml`, parámetros, métricas, gráficos y modelo. El Model Registry (`customer-churn-classifier`, alias `candidate`) guarda `source_run_id`, `data_md5` y `git_commit` como tags.

## Resultados y modelo candidato

Ver [docs/informe_entrega1.md](docs/informe_entrega1.md).
