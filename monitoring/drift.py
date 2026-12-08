"""Análisis de Data Drift con Evidently: datos de entrenamiento (referencia) contra el lote de producción.

Uso:  python -m monitoring.drift        (requiere `dvc pull`)

Genera:
  monitoring/reports/drift_report.html    reporte interactivo de Evidently
  monitoring/reports/drift_summary.json   resumen: drift por variable, cambios, predicciones y calidad de datos
"""
import json
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import DataDriftPreset

from src.data.split import load_params, split_data
from src.features.preprocessing import BINARY_NUM, CATEGORICAL, FEATURES, NUMERIC
from src.inference.predictor import ChurnPredictor, risk_level

CURRENT = Path("data/production/customer_churn_current.csv")
OUT = Path("monitoring/reports")
PROBABILITY = "churn_probability"


def load_frames(predictor: ChurnPredictor):
    """Referencia = la partición de entrenamiento (con la que aprendió el modelo). Se agrega la probabilidad predicha."""
    p = load_params()["data"]
    train, _ = split_data(pd.read_csv(p["raw_path"]), p["target"], p["test_size"], p["seed"])
    frames = []
    for df in (train, pd.read_csv(CURRENT)):
        data = df[FEATURES].copy()
        data[NUMERIC] = data[NUMERIC].astype(float)
        data[PROBABILITY] = predictor.pipeline.predict_proba(data[FEATURES])[:, 1]
        frames.append(data)
    return frames


def run_evidently(reference: pd.DataFrame, current: pd.DataFrame):
    definition = DataDefinition(
        numerical_columns=NUMERIC + [PROBABILITY],
        categorical_columns=BINARY_NUM + CATEGORICAL,
    )
    report = Report([DataDriftPreset(columns=FEATURES), ValueDrift(column=PROBABILITY)])
    return report.run(
        reference_data=Dataset.from_pandas(reference, data_definition=definition),
        current_data=Dataset.from_pandas(current, data_definition=definition),
    )


def drift_by_column(snapshot) -> dict:
    """Por variable: método, distancia, umbral y si hay drift (distancia >= umbral)."""
    result = {}
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if "column" not in config or "ValueDrift" not in str(config.get("type", metric.get("metric_name", ""))):
            continue
        score, threshold = float(metric["value"]), float(config["threshold"])
        result[config["column"]] = {
            "metodo": config["method"],
            "distancia": round(score, 4),
            "umbral": threshold,
            "drift": score >= threshold,
        }
    return result


def describe_changes(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    """Qué cambió, en unidades entendibles: promedios y porcentajes por categoría."""
    numeric = {
        c: {"referencia": round(float(reference[c].mean()), 2), "produccion": round(float(current[c].mean()), 2)}
        for c in NUMERIC
    }
    categorical = {}
    for c in BINARY_NUM + CATEGORICAL:
        shares = pd.concat(
            [reference[c].value_counts(normalize=True), current[c].value_counts(normalize=True)], axis=1
        ).fillna(0)
        shares.columns = ["referencia", "produccion"]
        categorical[c] = {str(k): {n: round(float(v) * 100, 1) for n, v in row.items()} for k, row in shares.iterrows()}
    return {"promedios": numeric, "porcentajes": categorical}


def describe_predictions(reference: pd.DataFrame, current: pd.DataFrame, predictor: ChurnPredictor) -> dict:
    out = {}
    for name, data in (("referencia", reference), ("produccion", current)):
        levels = data[PROBABILITY].map(lambda p: risk_level(p, predictor.low_max, predictor.high_min))
        shares = levels.value_counts(normalize=True)
        out[name] = {
            "probabilidad_media": round(float(data[PROBABILITY].mean()), 4),
            "porcentaje_churn": round(float((data[PROBABILITY] >= predictor.threshold).mean()) * 100, 1),
            "niveles_de_riesgo": {k: round(float(shares.get(k, 0)) * 100, 1) for k in ("LOW", "MEDIUM", "HIGH")},
        }
    return out


def data_quality(reference: pd.DataFrame, current: pd.DataFrame) -> dict:
    return {
        "faltantes_en_produccion": {c: int(n) for c, n in current[FEATURES].isna().sum().items() if n},
        "categorias_nuevas": {
            c: sorted(map(str, new))
            for c in CATEGORICAL
            if (new := set(current[c].dropna()) - set(reference[c].dropna()))
        },
        "fuera_del_rango_de_entrenamiento": {
            c: int(((current[c] < reference[c].min()) | (current[c] > reference[c].max())).sum())
            for c in NUMERIC
        },
    }


def main() -> None:
    predictor = ChurnPredictor.load("models")
    reference, current = load_frames(predictor)
    snapshot = run_evidently(reference, current)

    OUT.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(OUT / "drift_report.html"))
    drift = drift_by_column(snapshot)
    drifted = [c for c in FEATURES if drift[c]["drift"]]
    summary = {
        "model_version": predictor.model_version,
        "filas": {"referencia": len(reference), "produccion": len(current)},
        "variables_con_drift": drifted,
        "proporcion_con_drift": round(len(drifted) / len(FEATURES), 3),
        "drift_por_variable": drift,
        "cambios": describe_changes(reference, current),
        "predicciones": describe_predictions(reference, current, predictor),
        "calidad_de_datos": data_quality(reference, current),
    }
    (OUT / "drift_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Variables con drift: {len(drifted)} de {len(FEATURES)}: {', '.join(drifted) or 'ninguna'}")
    print(f"Reporte: {OUT / 'drift_report.html'}")


if __name__ == "__main__":
    main()
