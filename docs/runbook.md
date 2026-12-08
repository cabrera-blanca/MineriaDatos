# Runbook — API de predicción de churn

Cómo desplegar y operar el servicio en un host Linux con Docker Engine y Docker Compose.
El host no necesita Python, DVC ni acceso a DagsHub: la imagen ya incluye el código y el modelo.

## 1. Requisitos

```bash
docker --version
docker compose version
```

## 2. Obtener los archivos de despliegue

```bash
git clone https://github.com/cabrera-blanca/MineriaDatos.git
cd MineriaDatos
```

Solo se usan `compose.deploy.yaml` y los ejemplos de `examples/`.

## 3. Login en el registro

La imagen es pública y **no requiere login**. Si el paquete pasara a ser privado, se necesita un token de GitHub
con permiso `read:packages`, ingresado por el operador (nunca se guarda en el repositorio):

```bash
docker login ghcr.io -u <usuario-de-github>     # pide el token como contraseña
```

## 4. Configuración

Crear un archivo `.env` junto a `compose.deploy.yaml`:

```bash
printf 'API_VERSION=v1.1.0\nAPI_PORT=8000\nLOG_LEVEL=INFO\n' > .env
```

| Variable | Para qué sirve | Default |
|---|---|---|
| `API_VERSION` | Versión de la imagen a desplegar | `v1.1.0` |
| `API_PORT` | Puerto publicado en el host | `8000` |
| `LOG_LEVEL` | Nivel de log | `INFO` |

## 5. Arranque

```bash
docker compose -f compose.deploy.yaml pull
docker compose -f compose.deploy.yaml up -d
```

## 6. Verificación

```bash
docker compose -f compose.deploy.yaml ps        # debe figurar (healthy) después de unos 30 segundos
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @examples/predict_request_valid.json
curl -i -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @examples/predict_request_invalid.json   # 422
```

Resultado esperado: `/health` con `"model_loaded":true` y la predicción válida con `"prediction":"CHURN"`.

## 7. Logs

```bash
docker compose -f compose.deploy.yaml logs -f api                 # en vivo (salir con Ctrl+C)
docker compose -f compose.deploy.yaml logs api | grep <request_id>   # seguir una predicción puntual
```

Desde `v1.0.1`, **todo** request deja una línea con `request_id`, método, ruta, status, duración, versión de la
aplicación y del modelo (nivel `INFO`, `WARNING` para 4xx y `ERROR` para 5xx). Las predicciones agregan resultado,
probabilidad y riesgo; los rechazos (422) agregan los nombres de los campos inválidos, nunca sus valores. El
`request_id` vuelve al cliente en la cabecera `X-Request-ID`. Los `/health` correctos se registran en `DEBUG`.

### Cómo detectar problemas

**Servicio caído.** Docker consulta `/health` cada 30 segundos y marca el contenedor `unhealthy` tras 3 fallos.

```bash
docker compose -f compose.deploy.yaml ps
curl -fsS http://localhost:8000/health || echo "SERVICIO CAIDO O SIN MODELO"
```

`restart: unless-stopped` reinicia el contenedor si el proceso termina, pero no solo por estar `unhealthy`.

**Errores HTTP** de la última hora, contados por status:

```bash
docker compose -f compose.deploy.yaml logs --since 1h api | grep -o "status=[45][0-9]*" | sort | uniq -c
```

Muchos 422 indican un cliente que está mandando mal los datos; cualquier 500 o 503 se investiga buscando su
`request_id` en los logs.

**Aumento de latencia** de `/predict` (mediana, percentil 95 y máximo, en milisegundos):

```bash
docker compose -f compose.deploy.yaml logs --since 1h api | grep "path='/predict'" | grep -o " ms=[0-9.]*" | cut -d= -f2 | sort -n | awk '{a[NR]=$1} END {if (NR) printf "pedidos=%d p50=%s p95=%s max=%s\n", NR, a[int((NR+1)/2)], a[int(NR*0.95+0.5)], a[NR]}'
```

En el despliegue de prueba una predicción tardó unos 24 ms; conviene investigar si el percentil 95 supera varias veces
ese valor (por ejemplo, 200 ms).

**Limitaciones:** son revisiones manuales, sin alertas automáticas, y los logs se pierden al reemplazar el contenedor.
En un sistema real se enviarían a una plataforma de monitoreo que avise sola.

## 8. Actualización y vuelta atrás

Ejemplo: de `v1.0.0` a `v1.0.1`. Para otra versión, cambiar el número.

```bash
sed -i 's/^API_VERSION=.*/API_VERSION=v1.0.1/' .env     # la versión a desplegar
docker compose -f compose.deploy.yaml pull
docker compose -f compose.deploy.yaml up -d             # reemplaza el contenedor
curl http://localhost:8000/health
```

Para volver a la versión anterior, repetir los mismos pasos con el número anterior.

## 9. Detener

```bash
docker compose -f compose.deploy.yaml down
```

## Evidencia de ejecución (8/12/2026)

Host: GitHub Codespaces (`Linux ... 22.04.1-Ubuntu x86_64`, Docker 29.9.2), distinto del equipo de desarrollo (Windows).

```text
docker compose -f compose.deploy.yaml ps
  churn-api   ghcr.io/cabrera-blanca/customer-churn-api:v1.0.0   Up (healthy)   0.0.0.0:8000->8000/tcp

GET /health  ->  HTTP/1.1 200 OK
  {"status":"ok","model_loaded":true,"model_name":"customer-churn-classifier","model_version":"1"}

POST /predict (ejemplo válido)
  {"prediction":"CHURN","probability":0.7694,"risk_level":"HIGH","model_version":"1",
   "request_id":"3001b9d4-470d-467a-974d-fd0384008249"}

POST /predict (ejemplo inválido)
  rechazado, con el detalle de tenure (-12), Contract ("Weekly") y MonthlyCharges ("not-a-number")

logs
  2026-12-08 17:52:47,400 INFO churn-api - predict request_id=3001b9d4-470d-467a-974d-fd0384008249
  prediction=CHURN probability=0.7694 risk=HIGH model_version=1 ms=23.7
```

### Actualización de `v1.0.0` a `v1.0.1` (8/12/2026)

```text
docker compose -f compose.deploy.yaml ps
  churn-api   ghcr.io/cabrera-blanca/customer-churn-api:v1.0.1   Up (healthy)

GET /health
  {"status":"ok","model_loaded":true,"model_name":"customer-churn-classifier","model_version":"1","app_version":"1.0.1"}

POST /predict (ejemplo inválido), según los logs
  WARNING churn-api - validacion request_id=cb57ef1a-999e-4716-bcd4-733efcd742ab
      campos_invalidos=['tenure', 'Contract', 'MonthlyCharges']
  WARNING churn-api - request request_id=cb57ef1a-999e-4716-bcd4-733efcd742ab method=POST path='/predict'
      status=422 ms=1.6 app_version=1.0.1 model_version=1
```

## 10. Problemas frecuentes

| Síntoma | Qué revisar |
|---|---|
| `manifest unknown` al hacer `pull` | `API_VERSION` no corresponde a una versión publicada (ver *Releases* en GitHub) |
| `denied` al hacer `pull` | El paquete es privado: hacer login (paso 3) |
| `port is already allocated` | Cambiar `API_PORT` en `.env` |
| `/health` responde 503 | El modelo no se cargó: revisar los logs |
| El contenedor se reinicia solo | `docker compose -f compose.deploy.yaml logs api` |
