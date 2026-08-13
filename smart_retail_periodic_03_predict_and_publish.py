#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SMART RETAIL — FASE 15
ETAPA 15.4 — PREDICCIÓN PERIÓDICA Y PUBLICACIÓN

Propósito
---------
Cargar la matriz de inferencia creada en la Etapa 15.3, aplicar el
Random Forest vigente sin ningún reajuste y publicar los pronósticos
de los próximos siete días.

Este script:
- carga el bundle oficial de Random Forest;
- valida que contiene el modelo, codificador y orden de 1,443 variables;
- aplica las transformaciones almacenadas sin fit, fit_transform,
  partial_fit ni set_params;
- genera predicciones deterministas en bloques;
- aplica la regla aprobada de ajustar a cero únicamente predicciones
  negativas;
- añade descripciones de artículos y tiendas desde PostgreSQL;
- publica CSV, JSON y TXT;
- no modifica tablas de PostgreSQL;
- no entrena, no compara modelos, no usa validación y no usa prueba.

Modo de prueba
--------------
Lee:
    /SmartRetail/test/periodic_sales/output/
    inferencia.csv

Consulta descripciones en:
    smart_retail_periodic_test.lacteos_maestro_items
    smart_retail_periodic_test.lacteos_maestro_tiendas

Escribe solamente en:
    /SmartRetail/test/periodic_sales/output/<cutoff_after>

Ejecución:
    source /SmartRetail/venv-ml/bin/activate

    python \
    /SmartRetail/engine/smart_retail_periodic_03_predict_and_publish.py \
    --test-mode \
    --cutoff-after 2026-08-07

Modo operacional
----------------
Consulta descripciones en:
    smart_retail_datasets.lacteos_maestro_items
    smart_retail_datasets.lacteos_maestro_tiendas

Escribe en:
    /SmartRetail/output/<cutoff_after>

Ejecución:
    python \
    /SmartRetail/engine/smart_retail_periodic_03_predict_and_publish.py \
    --cutoff-after 2026-08-07

Entrada
-------
Debe indicarse la fecha que identifica la carpeta estándar:

    --cutoff-after YYYY-MM-DD

El script localiza automáticamente:

    SMARTRETAIL_OUTPUT_DIR/<cutoff_after>/inferencia.csv
    SMARTRETAIL_OUTPUT_DIR/<cutoff_after>/inferencia.json

El run_id no se solicita como parámetro. Se obtiene del JSON generado por
la Etapa 15.3 y se valida contra el run_id registrado en forecast_input.

Archivos generados
------------------
Dentro de la misma carpeta fechada de la inferencia:

    prediccion.csv
    prediccion.json
    prediccion.txt

Las versiones anteriores se archivan en
SMARTRETAIL_OUTPUT_DIR/<cutoff_after>/archive_predicciones/.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import math
import os
import re
import sys
import traceback
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import joblib
import numpy as np
import pandas as pd
import psycopg
import sklearn
from psycopg import sql
from scipy import sparse

from smart_retail_postgres_config import get_smart_retail_config

try:
    import fcntl
except ImportError:
    import msvcrt

    class _WindowsFcntl:
        LOCK_EX = 2
        LOCK_NB = 4
        LOCK_UN = 8

        @staticmethod
        def flock(file_descriptor: int, operation: int) -> None:
            os.lseek(file_descriptor, 0, os.SEEK_SET)
            if operation & _WindowsFcntl.LOCK_UN:
                mode = msvcrt.LK_UNLCK
            elif operation & _WindowsFcntl.LOCK_NB:
                mode = msvcrt.LK_NBLCK
            else:
                mode = msvcrt.LK_LOCK
            try:
                msvcrt.locking(file_descriptor, mode, 1)
            except OSError as error:
                if operation & _WindowsFcntl.LOCK_NB:
                    raise BlockingIOError(
                        "Otro proceso mantiene el bloqueo de publicación."
                    ) from error
                raise

    fcntl = _WindowsFcntl()


# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================

SCRIPT_REVISION = "STANDARDIZED_CUTOFF_INPUT_V3"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

MODEL_CUTOFF = "2026-06-22"
MODEL_KEY = "random_forest_global"
MODEL_NAME = "Random Forest global"
EXPECTED_SKLEARN_VERSION = "1.8.0"
EXPECTED_TRANSFORMED_FEATURES = 1_443

_SHARED_CONFIG = get_smart_retail_config()

ARTIFACT_DIRECTORY = _SHARED_CONFIG.paths.artifact_directory
PREDICTION_ARCHIVE_DIRECTORY = (
    _SHARED_CONFIG.paths.prediction_archive_directory
)
MODEL_BUNDLE_PATH = ARTIFACT_DIRECTORY / (
    f"phase11_07_random_forest_bundle_cutoff_{MODEL_CUTOFF}.joblib"
)
MODELING_SCHEMA_PATH = ARTIFACT_DIRECTORY / (
    f"phase11_03_modeling_schema_cutoff_{MODEL_CUTOFF}.json"
)
PRODUCTION_SCHEMA = _SHARED_CONFIG.database.schema
TEST_SCHEMA = "smart_retail_periodic_test"
TARGET_SCHEMA = PRODUCTION_SCHEMA

ITEM_MASTER_TABLE = "lacteos_maestro_items"
LOCATION_MASTER_TABLE = "lacteos_maestro_tiendas"

PRODUCTION_OUTPUT_DIRECTORY = _SHARED_CONFIG.paths.output_directory
TEST_ROOT_DIRECTORY = _SHARED_CONFIG.paths.test_root_directory
TEST_OUTPUT_DIRECTORY = TEST_ROOT_DIRECTORY / "output"

OUTPUT_DIRECTORY = PRODUCTION_OUTPUT_DIRECTORY
RUN_MODE = "PRODUCTION"

DB_HOST = _SHARED_CONFIG.database.host
DB_PORT = _SHARED_CONFIG.database.port
DB_NAME = _SHARED_CONFIG.database.database
DB_USER = _SHARED_CONFIG.database.user
DB_CONNECT_TIMEOUT = _SHARED_CONFIG.database.connect_timeout

PREDICT_CHUNK_SIZE = 50_000
CONTROL_PREDICTION_ROWS = 10_000

EXPECTED_INPUT_COLUMNS = [
    "forecast_origin",
    "target_date",
    "horizon_day",
    "split",
    "item",
    "location",
    "item_code",
    "location_code",
    "history_days",
    "last_observed_qty",
    "qty_lag_7",
    "qty_lag_14",
    "qty_lag_21",
    "qty_lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_14",
    "rolling_std_28",
    "days_since_last_sale",
    "current_zero_streak",
    "nonzero_days_7",
    "nonzero_days_14",
    "nonzero_days_28",
    "sales_frequency_7",
    "sales_frequency_14",
    "sales_frequency_28",
    "positive_sales_mean_28",
    "target_day_of_week",
    "target_week_of_year",
    "target_month",
    "target_is_weekend",
]

EXPECTED_MODEL_PREDICTORS = [
    "horizon_day",
    "item_code",
    "location_code",
    "history_days",
    "last_observed_qty",
    "qty_lag_7",
    "qty_lag_14",
    "qty_lag_21",
    "qty_lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
    "rolling_std_14",
    "rolling_std_28",
    "days_since_last_sale",
    "current_zero_streak",
    "nonzero_days_7",
    "nonzero_days_14",
    "nonzero_days_28",
    "sales_frequency_7",
    "sales_frequency_14",
    "sales_frequency_28",
    "positive_sales_mean_28",
    "target_day_of_week",
    "target_week_of_year",
    "target_month",
    "target_is_weekend",
]

EXPECTED_CATEGORICAL_COLUMNS = [
    "item_code",
    "location_code",
    "horizon_day",
    "target_day_of_week",
]

EXPECTED_FOREST_PARAMETERS = {
    "n_estimators": 100,
    "criterion": "squared_error",
    "max_depth": 12,
    "min_samples_split": 1000,
    "min_samples_leaf": 500,
    "min_weight_fraction_leaf": 0.0,
    "max_features": 0.33,
    "max_leaf_nodes": 1024,
    "min_impurity_decrease": 0.0,
    "bootstrap": True,
    "oob_score": False,
    "n_jobs": 2,
    "random_state": 20260622,
    "verbose": 1,
    "warm_start": False,
    "ccp_alpha": 0.0,
    "max_samples": 0.75,
}

EXPECTED_CATEGORY_COUNTS = [1363, 23, 7, 7]

OUTPUT_COLUMNS = [
    "forecast_origin",
    "target_date",
    "horizon_day",
    "descripcion_item",
    "item",
    "item_code",
    "descripcion_tienda",
    "location",
    "location_code",
    "forecast_qty_vendida",
    "raw_prediction",
    "was_clipped_to_zero",
    "unknown_item",
    "unknown_location",
    "history_days",
    "model_key",
    "model_name",
    "model_cutoff",
    "generated_utc",
]


# =============================================================================
# 2. UTILIDADES
# =============================================================================

def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_text(value: datetime | None = None) -> str:
    return (value or utc_now()).isoformat()


def utc_token(value: datetime | None = None) -> str:
    return (value or utc_now()).strftime("%Y%m%dT%H%M%S%fZ")


def normalize_run_id(value: str) -> str:
    run_id = value.strip()

    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise ValueError(
            "run_id inválido. Use únicamente letras, números, punto, "
            "guion o guion bajo; máximo 128 caracteres."
        )

    return run_id


def parse_cutoff_after(value: str) -> date:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise argparse.ArgumentTypeError(
            "cutoff_after debe tener formato exacto YYYY-MM-DD."
        )
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "cutoff_after debe ser una fecha válida en formato YYYY-MM-DD."
        ) from error



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Genera y publica los pronósticos periódicos de Smart Retail."
        )
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help=(
            "Usa solamente el ambiente aislado bajo "
            "SMARTRETAIL_TEST_ROOT y el schema de prueba."
        ),
    )
    parser.add_argument(
        "--cutoff-after",
        type=parse_cutoff_after,
        required=True,
        help=(
            "Fecha de corte YYYY-MM-DD que identifica la carpeta estándar "
            "con inferencia.csv e inferencia.json."
        ),
    )
    return parser.parse_args()

def configure_runtime(test_mode: bool) -> None:
    global TARGET_SCHEMA
    global OUTPUT_DIRECTORY
    global RUN_MODE

    if test_mode:
        TARGET_SCHEMA = TEST_SCHEMA
        OUTPUT_DIRECTORY = TEST_OUTPUT_DIRECTORY
        RUN_MODE = "TEST"
    else:
        TARGET_SCHEMA = PRODUCTION_SCHEMA
        OUTPUT_DIRECTORY = PRODUCTION_OUTPUT_DIRECTORY
        RUN_MODE = "PRODUCTION"


def assert_runtime_isolation(test_mode: bool) -> None:
    resolved_output = OUTPUT_DIRECTORY.resolve()

    if test_mode:
        if TARGET_SCHEMA != TEST_SCHEMA:
            raise RuntimeError(
                "PROTECCIÓN TEST: schema inesperado."
            )

        if TARGET_SCHEMA == PRODUCTION_SCHEMA:
            raise RuntimeError(
                "PROTECCIÓN TEST: no se permite consultar producción."
            )

        if not resolved_output.is_relative_to(
            TEST_ROOT_DIRECTORY.resolve()
        ):
            raise RuntimeError(
                "PROTECCIÓN TEST: salida fuera de "
                "SMARTRETAIL_TEST_ROOT."
            )

        if resolved_output == PRODUCTION_OUTPUT_DIRECTORY.resolve():
            raise RuntimeError(
                "PROTECCIÓN TEST: no se permite publicar en "
                "SMARTRETAIL_OUTPUT_DIR."
            )
    elif TARGET_SCHEMA != PRODUCTION_SCHEMA:
        raise RuntimeError(
            "PROTECCIÓN PRODUCCIÓN: schema inesperado."
        )


def database_password() -> str:
    return _SHARED_CONFIG.database.password


def qualified(schema: str, table: str) -> sql.Composed:
    return sql.SQL("{}.{}").format(
        sql.Identifier(schema),
        sql.Identifier(table),
    )


def require_readable(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró {label}: {path}"
        )

    if not os.access(path, os.R_OK):
        raise PermissionError(
            f"No se puede leer {label}: {path}"
        )


def load_json(path: Path, label: str) -> dict[str, Any]:
    require_readable(path, label)

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if not isinstance(payload, dict):
        raise ValueError(
            f"{label} no contiene un objeto JSON."
        )

    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )


def write_text(path: Path, lines: list[str]) -> None:
    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path

    return path.with_name(
        f"{path.stem}_run_{utc_token()}{path.suffix}"
    )


def preserve_failed_staging(path: Path | None) -> Path | None:
    if path is None or not path.exists():
        return None

    destination = path.with_name(
        f"z_failed_{utc_token()}_{path.name}"
    )
    os.replace(path, destination)
    return destination


def normalize_item_value(value: object) -> str:
    return "" if value is None else str(value).strip()


def normalize_location_value(value: object) -> str:
    text = "" if value is None else str(value).strip()

    if text.endswith(".0") and text[:-2].lstrip("+-").isdigit():
        return text[:-2]

    return text


def acquire_file_lock() -> tuple[Any, Path]:
    lock_path = OUTPUT_DIRECTORY / (
        ".smart_retail_periodic_prediction.lock"
    )
    lock_handle = lock_path.open("a+", encoding="utf-8")

    try:
        fcntl.flock(
            lock_handle.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError as error:
        lock_handle.close()
        raise RuntimeError(
            "Ya existe otra predicción periódica en ejecución."
        ) from error

    lock_handle.seek(0)
    lock_handle.truncate()
    lock_handle.write(
        f"mode={RUN_MODE}\nstarted_utc={utc_text()}\n"
    )
    lock_handle.flush()
    os.fsync(lock_handle.fileno())

    return lock_handle, lock_path


# =============================================================================
# 3. LOCALIZAR Y VALIDAR LA MATRIZ DE INFERENCIA
# =============================================================================


def resolve_standardized_inputs(
    cutoff_after: date,
) -> tuple[Path, Path, dict[str, Any], str]:
    output_root = (
        TEST_OUTPUT_DIRECTORY
        if RUN_MODE == "TEST"
        else PRODUCTION_OUTPUT_DIRECTORY
    ).resolve()
    grouped_directory = (
        output_root / cutoff_after.isoformat()
    ).resolve()
    input_path = grouped_directory / "inferencia.csv"
    input_json_path = grouped_directory / "inferencia.json"

    require_readable(
        input_path,
        "matriz de inferencia",
    )
    require_readable(
        input_json_path,
        "resultado JSON de la Etapa 15.3",
    )

    payload = load_json(
        input_json_path,
        "resultado JSON de la Etapa 15.3",
    )

    if payload.get("status") != "SUCCESS":
        raise ValueError(
            "El JSON de la Etapa 15.3 no informa Status: SUCCESS."
        )

    if payload.get("mode") != RUN_MODE:
        raise ValueError(
            "El modo del JSON de la Etapa 15.3 no coincide."
        )

    payload_run_id = payload.get("run_id")

    if not isinstance(payload_run_id, str):
        raise ValueError(
            "El JSON de la Etapa 15.3 no contiene un run_id válido."
        )

    run_id = normalize_run_id(payload_run_id)

    if payload_run_id != run_id:
        raise ValueError(
            "El run_id del JSON de la Etapa 15.3 no está normalizado."
        )

    forecast_input = payload.get("forecast_input")

    if not isinstance(forecast_input, dict):
        raise ValueError(
            "El JSON de la Etapa 15.3 no contiene forecast_input."
        )

    if forecast_input.get("run_id") != run_id:
        raise ValueError(
            "El run_id de forecast_input no coincide."
        )

    recorded_path = Path(
        str(forecast_input.get("path", ""))
    ).expanduser().resolve()

    if recorded_path != input_path:
        raise ValueError(
            "La ruta estándar de inferencia.csv no coincide con el JSON."
        )

    if forecast_input.get("structural_validation") != "VALID":
        raise ValueError(
            "La matriz no tiene una validación estructural aprobada."
        )

    if int(forecast_input.get("columns", 0)) != len(
        EXPECTED_INPUT_COLUMNS
    ):
        raise ValueError(
            "El JSON no registra las 33 columnas esperadas."
        )

    if int(forecast_input.get("file_size_bytes", 0)) != (
        input_path.stat().st_size
    ):
        raise ValueError(
            "El tamaño de la matriz no coincide con el JSON."
        )

    if forecast_input.get("target_column_present") is not False:
        raise ValueError(
            "El JSON indica presencia de target_qty_vendida."
        )

    if forecast_input.get("horizons") != list(range(1, 8)):
        raise ValueError(
            "El JSON no contiene los horizontes 1 a 7."
        )

    return input_path, input_json_path, payload, run_id


def configure_output_group_from_input(
    input_path: Path,
    input_json_path: Path,
    payload: dict[str, Any],
    requested_cutoff_after: date,
) -> str:
    """Deriva y valida OUTPUT_DIRECTORY/YYYY-MM-DD desde inferencia.json."""
    global OUTPUT_DIRECTORY

    forecast_input = payload.get("forecast_input")
    if not isinstance(forecast_input, dict):
        raise ValueError(
            "El JSON de la Etapa 15.3 no contiene forecast_input."
        )

    cutoff_text = forecast_input.get("cutoff_after")
    if not isinstance(cutoff_text, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", cutoff_text
    ):
        raise ValueError(
            "El cutoff_after de inferencia.json debe usar YYYY-MM-DD."
        )

    try:
        cutoff_after = date.fromisoformat(cutoff_text)
    except ValueError as error:
        raise ValueError(
            "El cutoff_after de inferencia.json no es una fecha válida."
        ) from error

    cutoff_group = cutoff_after.isoformat()
    if cutoff_group != cutoff_text:
        raise ValueError(
            "El cutoff_after de inferencia.json no está normalizado."
        )

    if cutoff_after != requested_cutoff_after:
        raise ValueError(
            "El cutoff_after solicitado no coincide con inferencia.json."
        )

    if forecast_input.get("forecast_origin") != cutoff_group:
        raise ValueError(
            "cutoff_after no coincide con forecast_origin."
        )

    output_root = (
        TEST_OUTPUT_DIRECTORY
        if RUN_MODE == "TEST"
        else PRODUCTION_OUTPUT_DIRECTORY
    ).resolve()
    grouped_directory = (output_root / cutoff_group).resolve()

    if input_path.parent != grouped_directory:
        raise ValueError(
            "La inferencia CSV no pertenece a la carpeta de cutoff_after."
        )

    if input_json_path.parent != grouped_directory:
        raise ValueError(
            "El JSON de inferencia no pertenece a la carpeta de cutoff_after."
        )

    result_group = payload.get("result_group")
    if not isinstance(result_group, dict):
        raise ValueError(
            "El JSON de la Etapa 15.3 no contiene result_group."
        )

    if result_group.get("cutoff_after") != cutoff_group:
        raise ValueError(
            "El cutoff_after de result_group no coincide."
        )

    recorded_directory = Path(
        str(result_group.get("directory", ""))
    ).expanduser().resolve()
    if recorded_directory != grouped_directory:
        raise ValueError(
            "El directorio de result_group no coincide con la entrada."
        )

    OUTPUT_DIRECTORY = grouped_directory
    return cutoff_group

def validate_input_header(path: Path) -> None:
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as error:
            raise ValueError(
                "La matriz de inferencia está vacía."
            ) from error

    if header != EXPECTED_INPUT_COLUMNS:
        raise ValueError(
            "La matriz de inferencia no conserva las 33 columnas "
            "esperadas en el orden oficial."
        )

    if "target_qty_vendida" in header:
        raise ValueError(
            "La matriz operacional no puede contener "
            "target_qty_vendida."
        )


# =============================================================================
# 4. BUNDLE Y MATRIZ TRANSFORMADA
# =============================================================================


def load_and_validate_bundle() -> tuple[dict[str, Any], dict[str, Any]]:
    require_readable(
        MODEL_BUNDLE_PATH,
        "bundle de Random Forest",
    )
    require_readable(
        MODELING_SCHEMA_PATH,
        "esquema de modelado",
    )

    if MODEL_BUNDLE_PATH.stat().st_size <= 0:
        raise ValueError(
            "El bundle de Random Forest está vacío."
        )

    schema = load_json(
        MODELING_SCHEMA_PATH,
        "esquema de modelado",
    )
    bundle = joblib.load(MODEL_BUNDLE_PATH)

    if not isinstance(bundle, dict):
        raise ValueError(
            "El bundle no contiene un diccionario reproducible."
        )

    required = {
        "model",
        "categorical_encoder",
        "feature_names",
        "approved_model_predictors",
        "categorical_columns",
        "categorical_categories",
        "cyclical_feature_names",
        "binary_feature_names",
        "numeric_columns_unscaled",
        "structural_missing_columns",
        "missing_indicator_names",
        "forest_parameters",
        "hyperparameter_search_performed",
        "validation_used_to_fit",
        "test_dataset_read",
        "negative_prediction_rule",
    }

    missing = required - set(bundle)

    if missing:
        raise ValueError(
            f"Bundle incompleto: {sorted(missing)}"
        )

    if bundle["approved_model_predictors"] != EXPECTED_MODEL_PREDICTORS:
        raise ValueError(
            "Los predictores del bundle no coinciden con los "
            "28 predictores operacionales."
        )

    if bundle["approved_model_predictors"] != schema.get(
        "model_predictors"
    ):
        raise ValueError(
            "Los predictores del bundle y del esquema no coinciden."
        )

    if schema.get("target_column") != "target_qty_vendida":
        raise ValueError(
            "El esquema no conserva la variable objetivo esperada."
        )

    if schema.get("unknown_category_code") != 0:
        raise ValueError(
            "El esquema no conserva el código desconocido 0."
        )

    if bundle["categorical_columns"] != EXPECTED_CATEGORICAL_COLUMNS:
        raise ValueError(
            "Columnas categóricas inesperadas en el bundle."
        )

    encoder = bundle["categorical_encoder"]
    encoder_categories = getattr(encoder, "categories_", None)

    if encoder_categories is None:
        raise ValueError(
            "El codificador no contiene categorías ajustadas."
        )

    category_counts = [
        len(values)
        for values in encoder_categories
    ]

    if category_counts != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(
            "Los niveles categóricos del bundle no concilian."
        )

    expected_category_values = [
        list(range(0, 1363)),
        list(range(0, 23)),
        list(range(1, 8)),
        list(range(1, 8)),
    ]

    for observed, expected in zip(
        encoder_categories,
        expected_category_values,
        strict=True,
    ):
        observed_values = [
            int(value)
            for value in np.asarray(observed).tolist()
        ]
        if observed_values != expected:
            raise ValueError(
                "Los valores categóricos del bundle no concilian."
            )

    feature_names = [
        *encoder.get_feature_names_out(
            bundle["categorical_columns"]
        ).tolist(),
        *bundle["cyclical_feature_names"],
        *bundle["binary_feature_names"],
        *bundle["numeric_columns_unscaled"],
        *bundle["missing_indicator_names"],
    ]

    if feature_names != bundle["feature_names"]:
        raise ValueError(
            "El orden transformado del bundle no concilia."
        )

    if len(feature_names) != EXPECTED_TRANSFORMED_FEATURES:
        raise ValueError(
            "El bundle no contiene 1,443 variables transformadas."
        )

    model = bundle["model"]

    if model.__class__.__name__ != "RandomForestRegressor":
        raise ValueError(
            "El bundle no contiene un RandomForestRegressor."
        )

    if int(model.n_features_in_) != EXPECTED_TRANSFORMED_FEATURES:
        raise ValueError(
            "El Random Forest no espera 1,443 variables."
        )

    if len(getattr(model, "estimators_", [])) != 100:
        raise ValueError(
            "El Random Forest no contiene 100 árboles."
        )

    observed_parameters = model.get_params(deep=False)
    bundle_parameters = bundle["forest_parameters"]

    for name, expected in EXPECTED_FOREST_PARAMETERS.items():
        observed = observed_parameters.get(name)
        recorded = bundle_parameters.get(name)

        if isinstance(expected, float):
            if (
                observed is None
                or recorded is None
                or not math.isclose(
                    float(observed),
                    expected,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    float(recorded),
                    expected,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise ValueError(
                    f"Parámetro inesperado en el modelo: {name}."
                )
        elif observed != expected or recorded != expected:
            raise ValueError(
                f"Parámetro inesperado en el modelo: {name}."
            )

    if bundle["negative_prediction_rule"] != (
        "clip_to_zero_before_metrics"
    ):
        raise ValueError(
            "Regla de predicciones negativas inesperada."
        )

    if bundle["hyperparameter_search_performed"] is not False:
        raise ValueError(
            "Gobierno del bundle inválido."
        )

    if bundle["validation_used_to_fit"] is not False:
        raise ValueError(
            "El bundle indica ajuste con validación."
        )

    if bundle["test_dataset_read"] is not False:
        raise ValueError(
            "El bundle indica lectura de prueba durante entrenamiento."
        )

    if sklearn.__version__ != EXPECTED_SKLEARN_VERSION:
        raise RuntimeError(
            "Versión de scikit-learn inesperada. "
            f"Esperada={EXPECTED_SKLEARN_VERSION}; "
            f"observada={sklearn.__version__}"
        )

    return bundle, {
        "path": str(MODEL_BUNDLE_PATH.resolve()),
        "file_size_bytes": MODEL_BUNDLE_PATH.stat().st_size,
        "model_key": MODEL_KEY,
        "model_name": MODEL_NAME,
        "model_cutoff": MODEL_CUTOFF,
        "model_class": model.__class__.__name__,
        "transformed_features": len(feature_names),
        "categorical_level_counts": category_counts,
        "estimators": len(model.estimators_),
        "sklearn_version": sklearn.__version__,
        "parameters": {
            name: observed_parameters[name]
            for name in EXPECTED_FOREST_PARAMETERS
        },
        "structural_validation": "VALID",
    }

def integer_array(
    series: pd.Series,
    name: str,
    low: int,
    high: int,
) -> np.ndarray:
    values = pd.to_numeric(
        series,
        errors="raise",
    ).to_numpy(np.float64)
    rounded = np.rint(values)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name}: contiene valores no finitos."
        )

    if not np.array_equal(values, rounded):
        raise ValueError(
            f"{name}: contiene valores no enteros."
        )

    output = rounded.astype(np.int64)

    if (output < low).any() or (output > high).any():
        raise ValueError(
            f"{name}: contiene valores fuera de rango."
        )

    return output


def build_design_matrix(
    frame: pd.DataFrame,
    bundle: dict[str, Any],
) -> sparse.csr_matrix:
    categorical = np.column_stack(
        [
            integer_array(
                frame["item_code"],
                "item_code",
                0,
                1362,
            ),
            integer_array(
                frame["location_code"],
                "location_code",
                0,
                22,
            ),
            integer_array(
                frame["horizon_day"],
                "horizon_day",
                1,
                7,
            ),
            integer_array(
                frame["target_day_of_week"],
                "target_day_of_week",
                1,
                7,
            ),
        ]
    )

    week = integer_array(
        frame["target_week_of_year"],
        "target_week_of_year",
        1,
        53,
    )
    month = integer_array(
        frame["target_month"],
        "target_month",
        1,
        12,
    )
    weekend = integer_array(
        frame["target_is_weekend"],
        "target_is_weekend",
        0,
        1,
    )

    expected_weekend = np.isin(
        categorical[:, 3],
        [6, 7],
    ).astype(np.int64)

    if not np.array_equal(weekend, expected_weekend):
        raise ValueError(
            "La variable de fin de semana es incoherente."
        )

    week_angle = (
        2 * np.pi * (week - 1) / 53
    )
    month_angle = (
        2 * np.pi * (month - 1) / 12
    )

    cyclical = np.column_stack(
        [
            np.sin(week_angle),
            np.cos(week_angle),
            np.sin(month_angle),
            np.cos(month_angle),
        ]
    )

    numeric_columns = bundle["numeric_columns_unscaled"]
    numeric = frame[numeric_columns].to_numpy(
        np.float64,
        copy=True,
    )

    if np.isinf(numeric).any():
        raise ValueError(
            "La matriz contiene infinitos numéricos."
        )

    structural_columns = bundle[
        "structural_missing_columns"
    ]
    structural_positions = [
        numeric_columns.index(column)
        for column in structural_columns
    ]

    missing = np.isnan(numeric)
    nonstructural_positions = [
        index
        for index, column in enumerate(numeric_columns)
        if column not in structural_columns
    ]

    if missing[:, nonstructural_positions].any():
        raise ValueError(
            "Existen faltantes fuera del contrato."
        )

    missing_indicators = missing[
        :,
        structural_positions,
    ].astype(np.float64)

    numeric = np.nan_to_num(
        numeric,
        nan=0.0,
        copy=False,
    )

    dense = np.hstack(
        [
            cyclical,
            weekend.reshape(-1, 1),
            numeric,
            missing_indicators,
        ]
    ).astype(np.float32)

    one_hot = bundle["categorical_encoder"].transform(
        categorical
    )

    if one_hot.dtype != np.float32:
        one_hot = one_hot.astype(np.float32)

    matrix = sparse.hstack(
        [
            one_hot,
            sparse.csr_matrix(dense),
        ],
        format="csr",
        dtype=np.float32,
    )

    if matrix.shape[1] != EXPECTED_TRANSFORMED_FEATURES:
        raise ValueError(
            "La matriz transformada no contiene 1,443 variables."
        )

    if not np.isfinite(matrix.data).all():
        raise ValueError(
            "La matriz transformada contiene valores no finitos."
        )

    return matrix


def fixed_order_forest_predict(
    model: Any,
    matrix: sparse.csr_matrix,
) -> np.ndarray:
    estimators = list(
        getattr(model, "estimators_", [])
    )

    if not estimators:
        raise ValueError(
            "Random Forest no contiene árboles entrenados."
        )

    total = np.zeros(
        matrix.shape[0],
        dtype=np.float64,
    )

    for estimator in estimators:
        total += np.asarray(
            estimator.predict(matrix),
            dtype=np.float64,
        )

    return total / float(len(estimators))


# =============================================================================
# 5. DESCRIPCIONES COMERCIALES
# =============================================================================

def read_description_map(
    connection: psycopg.Connection[Any],
    *,
    table: str,
    key_column: str,
) -> dict[str, str]:
    query = sql.SQL(
        """
        SELECT
            BTRIM({key}::TEXT) AS key_value,
            NULLIF(BTRIM(descripcion::TEXT), '') AS description
        FROM {table}
        WHERE {key} IS NOT NULL
        ORDER BY BTRIM({key}::TEXT)
        """
    ).format(
        key=sql.Identifier(key_column),
        table=qualified(TARGET_SCHEMA, table),
    )

    descriptions: dict[str, set[str]] = {}

    for key_value, description in connection.execute(query):
        key = (
            normalize_item_value(key_value)
            if key_column == "item"
            else normalize_location_value(key_value)
        )

        if not key:
            continue

        descriptions.setdefault(key, set())

        if description is not None:
            descriptions[key].add(str(description).strip())

    conflicts = {
        key: values
        for key, values in descriptions.items()
        if len(values) > 1
    }

    if conflicts:
        examples = list(conflicts)[:5]
        raise ValueError(
            f"{table}: descripciones conflictivas para {examples}."
        )

    return {
        key: next(iter(values)) if values else ""
        for key, values in descriptions.items()
    }


def load_descriptions() -> tuple[
    dict[str, str],
    dict[str, str],
    dict[str, Any],
]:
    password = database_password()

    with psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=password,
        connect_timeout=DB_CONNECT_TIMEOUT,
        autocommit=False,
    ) as connection:
        connection.execute(
            "SET TRANSACTION READ ONLY"
        )

        item_descriptions = read_description_map(
            connection,
            table=ITEM_MASTER_TABLE,
            key_column="item",
        )
        location_descriptions = read_description_map(
            connection,
            table=LOCATION_MASTER_TABLE,
            key_column="location",
        )

        connection.rollback()

    return (
        item_descriptions,
        location_descriptions,
        {
            "schema": TARGET_SCHEMA,
            "item_master": (
                f"{TARGET_SCHEMA}.{ITEM_MASTER_TABLE}"
            ),
            "item_rows": len(item_descriptions),
            "location_master": (
                f"{TARGET_SCHEMA}.{LOCATION_MASTER_TABLE}"
            ),
            "location_rows": len(location_descriptions),
            "database_modified": False,
        },
    )


# =============================================================================
# 6. PUBLICACIÓN
# =============================================================================


def output_paths() -> tuple[Path, Path, Path, Path, Path, Path]:
    csv_path = OUTPUT_DIRECTORY / "prediccion.csv"
    json_path = OUTPUT_DIRECTORY / "prediccion.json"
    txt_path = OUTPUT_DIRECTORY / "prediccion.txt"

    csv_staging_path = OUTPUT_DIRECTORY / ".prediccion.csv.building"
    json_staging_path = OUTPUT_DIRECTORY / ".prediccion.json.building"
    txt_staging_path = OUTPUT_DIRECTORY / ".prediccion.txt.building"

    for path in (
        csv_staging_path,
        json_staging_path,
        txt_staging_path,
    ):
        if path.exists():
            raise FileExistsError(
                f"Ya existe un archivo temporal de predicción: {path}"
            )

    return (
        csv_path,
        json_path,
        txt_path,
        csv_staging_path,
        json_staging_path,
        txt_staging_path,
    )


def archive_existing_outputs(
    paths: tuple[Path, Path, Path],
    cutoff_after: str,
) -> dict[str, str]:
    archive_directory = (
        OUTPUT_DIRECTORY / PREDICTION_ARCHIVE_DIRECTORY.name
    )
    archive_directory.mkdir(parents=True, exist_ok=True)
    existing = [path for path in paths if path.exists()]
    if not existing:
        return {}

    token = utc_token()
    archived: dict[str, str] = {}

    for path in existing:
        destination = unique_path(
            archive_directory
            / f"prediccion_{token}{path.suffix}"
        )
        os.replace(path, destination)
        archived[path.name] = str(destination.resolve())

    return archived

def prepare_output_frame(
    frame: pd.DataFrame,
    raw_prediction: np.ndarray,
    generated_utc: str,
    item_descriptions: dict[str, str],
    location_descriptions: dict[str, str],
) -> pd.DataFrame:
    item_values = (
        frame["item"]
        .astype("string")
        .str.strip()
    )
    location_values = (
        frame["location"]
        .astype("string")
        .str.strip()
        .str.replace(r"\.0$", "", regex=True)
    )

    negative = raw_prediction < 0
    final_prediction = np.clip(
        raw_prediction,
        0,
        None,
    )

    output = pd.DataFrame(
        {
            "forecast_origin": frame["forecast_origin"],
            "target_date": frame["target_date"],
            "horizon_day": frame["horizon_day"],
            "descripcion_item": (
                item_values.map(item_descriptions).fillna("")
            ),
            "item": item_values,
            "item_code": frame["item_code"],
            "descripcion_tienda": (
                location_values.map(
                    location_descriptions
                ).fillna("")
            ),
            "location": location_values,
            "location_code": frame["location_code"],
            "forecast_qty_vendida": final_prediction,
            "raw_prediction": raw_prediction,
            "was_clipped_to_zero": negative,
            "unknown_item": pd.to_numeric(
                frame["item_code"],
                errors="raise",
            ).eq(0),
            "unknown_location": pd.to_numeric(
                frame["location_code"],
                errors="raise",
            ).eq(0),
            "history_days": frame["history_days"],
            "model_key": MODEL_KEY,
            "model_name": MODEL_NAME,
            "model_cutoff": MODEL_CUTOFF,
            "generated_utc": generated_utc,
        }
    )

    if list(output.columns) != OUTPUT_COLUMNS:
        raise ValueError(
            "La salida no conserva las columnas oficiales."
        )

    return output


# =============================================================================
# 7. PROCESO PRINCIPAL
# =============================================================================


def inspect_published_forecast(
    path: Path,
    *,
    expected_origin: str,
    expected_rows: int,
    expected_series: int,
    expected_target_dates: set[str],
    expected_horizons: set[int],
    run_id: str,
) -> dict[str, Any]:
    require_readable(path, "archivo final de pronósticos")

    rows = 0
    pairs: set[tuple[str, str]] = set()
    origins: set[str] = set()
    target_dates: set[str] = set()
    horizons: set[int] = set()
    forecast_min = math.inf
    forecast_max = -math.inf
    raw_min = math.inf
    raw_max = -math.inf
    clipped_rows = 0

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        if list(reader.fieldnames or []) != OUTPUT_COLUMNS:
            raise ValueError(
                "El archivo final no conserva las columnas esperadas."
            )

        for row in reader:
            rows += 1

            origin = row["forecast_origin"].strip()
            target = row["target_date"].strip()
            horizon = int(row["horizon_day"])
            forecast = float(row["forecast_qty_vendida"])
            raw = float(row["raw_prediction"])
            clipped = row["was_clipped_to_zero"].strip().lower() in {
                "true",
                "1",
            }

            if not math.isfinite(forecast) or not math.isfinite(raw):
                raise ValueError(
                    "El archivo final contiene predicciones no finitas."
                )

            if forecast < 0:
                raise ValueError(
                    "El archivo final contiene una predicción negativa."
                )

            if clipped:
                clipped_rows += 1
                if raw >= 0 or forecast != 0:
                    raise ValueError(
                        "El indicador de ajuste a cero es incoherente."
                    )
            elif not math.isclose(
                forecast,
                raw,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "La predicción final no concilia con la predicción bruta."
                )

            origins.add(origin)
            target_dates.add(target)
            horizons.add(horizon)
            pairs.add(
                (
                    normalize_item_value(row["item"]),
                    normalize_location_value(row["location"]),
                )
            )

            forecast_min = min(forecast_min, forecast)
            forecast_max = max(forecast_max, forecast)
            raw_min = min(raw_min, raw)
            raw_max = max(raw_max, raw)

    if rows != expected_rows:
        raise ValueError(
            "El archivo final no conserva la cantidad esperada de filas."
        )

    if len(pairs) != expected_series:
        raise ValueError(
            "El archivo final no conserva la cantidad esperada "
            "de combinaciones."
        )

    if origins != {expected_origin}:
        raise ValueError(
            "El archivo final contiene un forecast_origin inesperado."
        )

    if target_dates != expected_target_dates:
        raise ValueError(
            "El archivo final no contiene las siete fechas objetivo."
        )

    if horizons != expected_horizons:
        raise ValueError(
            "El archivo final no contiene los horizontes 1 a 7."
        )

    return {
        "run_id": run_id,
        "path": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        "rows": rows,
        "columns": len(OUTPUT_COLUMNS),
        "series": len(pairs),
        "forecast_origin": expected_origin,
        "target_date_min": min(target_dates),
        "target_date_max": max(target_dates),
        "horizons": sorted(horizons),
        "raw_prediction_min": raw_min,
        "raw_prediction_max": raw_max,
        "final_prediction_min": forecast_min,
        "final_prediction_max": forecast_max,
        "negative_predictions_before_clip": clipped_rows,
        "deterministic_control": "EXACT_MATCH",
        "grain": "item + location + target_date",
        "structural_validation": "VALID",
    }


def main() -> int:
    args = parse_args()
    configure_runtime(args.test_mode)
    assert_runtime_isolation(args.test_mode)

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    started = utc_now()
    generated_utc = utc_text(started)

    lines: list[str] = [
        "SMART RETAIL — FASE 15 — ETAPA 15.4",
        "PREDICCIÓN PERIÓDICA Y PUBLICACIÓN",
        f"Inicio UTC: {utc_text(started)}",
        f"Script revision: {SCRIPT_REVISION}",
        f"Modo: {RUN_MODE}",
        f"Schema de descripciones: {TARGET_SCHEMA}",
        "Entrenamiento: NO",
        "Ajuste de transformaciones: NO",
        "Validación utilizada: NO",
        "Prueba utilizada: NO",
        "Postselección de modelo: NO",
        "",
    ]

    lock_handle = None
    lock_path = None
    csv_staging_path: Path | None = None
    json_staging_path: Path | None = None
    txt_staging_path: Path | None = None

    try:
        (
            input_path,
            input_json_path,
            input_summary,
            run_id,
        ) = resolve_standardized_inputs(args.cutoff_after)
        lines.insert(4, f"Run ID: {run_id}")

        cutoff_after = configure_output_group_from_input(
            input_path,
            input_json_path,
            input_summary,
            args.cutoff_after,
        )
        OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
        lines.insert(7, f"Cutoff after: {cutoff_after}")
        lines.insert(8, f"Resultados: {OUTPUT_DIRECTORY}")

        lock_handle, lock_path = acquire_file_lock()

        validate_input_header(input_path)

        bundle, model_summary = load_and_validate_bundle()
        model = bundle["model"]

        (
            item_descriptions,
            location_descriptions,
            description_summary,
        ) = load_descriptions()

        forecast_input = input_summary.get(
            "forecast_input",
            {},
        )
        expected_rows = int(
            forecast_input.get("rows", 0)
        )
        expected_series = int(
            forecast_input.get("series", 0)
        )
        expected_origin = str(
            forecast_input.get("forecast_origin", "")
        )
        expected_target_date_min = str(
            forecast_input.get("target_date_min", "")
        )
        expected_target_date_max = str(
            forecast_input.get("target_date_max", "")
        )
        expected_horizons = {
            int(value)
            for value in forecast_input.get("horizons", [])
        }

        if expected_rows <= 0 or expected_series <= 0:
            raise ValueError(
                "El JSON de la Etapa 15.3 contiene conteos inválidos."
            )

        if expected_rows != expected_series * 7:
            raise ValueError(
                "El JSON de la Etapa 15.3 no concilia filas con series × 7."
            )

        if expected_horizons != set(range(1, 8)):
            raise ValueError(
                "El JSON de la Etapa 15.3 no contiene horizontes 1 a 7."
            )

        if not expected_origin:
            raise ValueError(
                "El JSON de la Etapa 15.3 no contiene forecast_origin."
            )

        if not expected_target_date_min or not expected_target_date_max:
            raise ValueError(
                "El JSON de la Etapa 15.3 no contiene fechas objetivo."
            )

        first_chunk = True
        rows_written = 0
        pairs: set[tuple[str, str]] = set()
        origins: set[str] = set()
        target_dates: set[str] = set()
        horizons: set[int] = set()
        negative_predictions = 0
        missing_item_descriptions = 0
        missing_location_descriptions = 0
        raw_min = math.inf
        raw_max = -math.inf
        final_min = math.inf
        final_max = -math.inf
        deterministic_control = "NOT_EXECUTED"

        (
            csv_path,
            json_path,
            txt_path,
            csv_staging_path,
            json_staging_path,
            txt_staging_path,
        ) = output_paths()

        with csv_staging_path.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as output_handle:
            for chunk_number, frame in enumerate(
                pd.read_csv(
                    input_path,
                    dtype={
                        "forecast_origin": "string",
                        "target_date": "string",
                        "split": "string",
                        "item": "string",
                        "location": "string",
                    },
                    chunksize=PREDICT_CHUNK_SIZE,
                    low_memory=False,
                ),
                start=1,
            ):
                if list(frame.columns) != EXPECTED_INPUT_COLUMNS:
                    raise ValueError(
                        "Un bloque de entrada cambió su estructura."
                    )

                if not frame["split"].eq("inference").all():
                    raise ValueError(
                        "La matriz contiene filas que no son inference."
                    )

                origin_dates = pd.to_datetime(
                    frame["forecast_origin"],
                    format="%Y-%m-%d",
                    errors="raise",
                )
                target_dates_parsed = pd.to_datetime(
                    frame["target_date"],
                    format="%Y-%m-%d",
                    errors="raise",
                )
                horizon_values = integer_array(
                    frame["horizon_day"],
                    "horizon_day",
                    1,
                    7,
                )

                expected_targets = origin_dates + pd.to_timedelta(
                    horizon_values,
                    unit="D",
                )

                if not np.array_equal(
                    target_dates_parsed.to_numpy(),
                    expected_targets.to_numpy(),
                ):
                    raise ValueError(
                        "target_date no coincide con origin + horizon."
                    )

                matrix = build_design_matrix(
                    frame,
                    bundle,
                )

                if first_chunk:
                    control_rows = min(
                        CONTROL_PREDICTION_ROWS,
                        len(frame),
                    )
                    control_matrix = matrix[:control_rows]

                    first_control = fixed_order_forest_predict(
                        model,
                        control_matrix,
                    )
                    second_control = fixed_order_forest_predict(
                        model,
                        control_matrix,
                    )

                    if not np.array_equal(
                        first_control,
                        second_control,
                    ):
                        raise ValueError(
                            "La predicción de control no es determinista."
                        )

                    deterministic_control = "EXACT_MATCH"

                raw_prediction = fixed_order_forest_predict(
                    model,
                    matrix,
                )

                if raw_prediction.shape != (len(frame),):
                    raise ValueError(
                        "La predicción tiene una dimensión inesperada."
                    )

                if not np.isfinite(raw_prediction).all():
                    raise ValueError(
                        "La predicción contiene valores no finitos."
                    )

                output_frame = prepare_output_frame(
                    frame,
                    raw_prediction,
                    generated_utc,
                    item_descriptions,
                    location_descriptions,
                )

                output_frame.to_csv(
                    output_handle,
                    index=False,
                    header=first_chunk,
                    lineterminator="\n",
                )

                negative_predictions += int(
                    (raw_prediction < 0).sum()
                )
                missing_item_descriptions += int(
                    output_frame[
                        "descripcion_item"
                    ].eq("").sum()
                )
                missing_location_descriptions += int(
                    output_frame[
                        "descripcion_tienda"
                    ].eq("").sum()
                )

                raw_min = min(
                    raw_min,
                    float(raw_prediction.min()),
                )
                raw_max = max(
                    raw_max,
                    float(raw_prediction.max()),
                )

                final_values = output_frame[
                    "forecast_qty_vendida"
                ].to_numpy(np.float64)

                final_min = min(
                    final_min,
                    float(final_values.min()),
                )
                final_max = max(
                    final_max,
                    float(final_values.max()),
                )

                rows_written += len(frame)

                item_values = (
                    frame["item"]
                    .astype("string")
                    .str.strip()
                )
                location_values = (
                    frame["location"]
                    .astype("string")
                    .str.strip()
                    .str.replace(r"\.0$", "", regex=True)
                )

                pairs.update(
                    zip(
                        item_values.astype(str),
                        location_values.astype(str),
                    )
                )
                origins.update(
                    frame["forecast_origin"].astype(str)
                )
                target_dates.update(
                    frame["target_date"].astype(str)
                )
                horizons.update(
                    int(value)
                    for value in horizon_values
                )

                print(
                    f"Predicciones: {rows_written:,}",
                    flush=True,
                )

                first_chunk = False

            output_handle.flush()
            os.fsync(output_handle.fileno())

        if rows_written == 0:
            raise ValueError(
                "La matriz no produjo predicciones."
            )

        if rows_written != expected_rows:
            raise ValueError(
                "La cantidad de predicciones no coincide con "
                "la matriz de la Etapa 15.3."
            )

        if len(pairs) != expected_series:
            raise ValueError(
                "La cantidad de combinaciones no coincide con "
                "la Etapa 15.3."
            )

        if len(origins) != 1:
            raise ValueError(
                "La matriz contiene más de un forecast_origin."
            )

        forecast_origin = next(iter(origins))

        if forecast_origin != expected_origin:
            raise ValueError(
                "El forecast_origin no coincide con el JSON "
                "de la Etapa 15.3."
            )

        if horizons != expected_horizons:
            raise ValueError(
                "La salida no contiene los horizontes esperados."
            )

        if len(target_dates) != 7:
            raise ValueError(
                "La salida no contiene siete fechas objetivo."
            )

        if (
            min(target_dates) != expected_target_date_min
            or max(target_dates) != expected_target_date_max
        ):
            raise ValueError(
                "Las fechas objetivo no coinciden con el JSON "
                "de la Etapa 15.3."
            )

        expected_total = len(pairs) * 7

        if rows_written != expected_total:
            raise ValueError(
                "Las predicciones no concilian con "
                "combinaciones × 7."
            )

        published_summary = inspect_published_forecast(
            csv_staging_path,
            expected_origin=forecast_origin,
            expected_rows=rows_written,
            expected_series=len(pairs),
            expected_target_dates=target_dates,
            expected_horizons=horizons,
            run_id=run_id,
        )
        published_summary["path"] = str(csv_path.resolve())
        archived_outputs = archive_existing_outputs(
            (csv_path, json_path, txt_path),
            cutoff_after,
        )
        completed = utc_now()


        payload = {
            "project": "Smart Retail",
            "phase": "15",
            "stage": "15.4",
            "process": "periodic_prediction_and_publication",
            "script_revision": SCRIPT_REVISION,
            "run_id": run_id,
            "mode": RUN_MODE,
            "status": "SUCCESS",
            "started_utc": utc_text(started),
            "completed_utc": utc_text(completed),
            "result_group": {
                "cutoff_after": cutoff_after,
                "directory": str(OUTPUT_DIRECTORY.resolve()),
                "prediction_archive_directory": str(
                    (
                        OUTPUT_DIRECTORY
                        / PREDICTION_ARCHIVE_DIRECTORY.name
                    ).resolve()
                ),
            },
            "input": {
                "run_id": run_id,
                "cutoff_after": cutoff_after,
                "path": str(input_path),
                "file_size_bytes": input_path.stat().st_size,
                "result_json": str(input_json_path),
                "rows": rows_written,
                "series": len(pairs),
                "columns": len(EXPECTED_INPUT_COLUMNS),
                "forecast_origin": forecast_origin,
                "target_date_min": min(target_dates),
                "target_date_max": max(target_dates),
                "horizons": sorted(horizons),
                "target_column_present": False,
                "structural_validation": "VALID",
            },
            "model": model_summary,
            "descriptions": {
                **description_summary,
                "missing_item_description_rows": (
                    missing_item_descriptions
                ),
                "missing_location_description_rows": (
                    missing_location_descriptions
                ),
            },
            "archived_previous_outputs": archived_outputs,
            "predictions": {
                **published_summary,
                "deterministic_control": deterministic_control,
                "negative_predictions_before_clip": (
                    negative_predictions
                ),
            },
            "controls": {
                "model_trained": False,
                "transformations_fitted": False,
                "model_reselected": False,
                "validation_used": False,
                "test_used": False,
                "database_modified": False,
                "production_output_modified": (
                    RUN_MODE == "PRODUCTION"
                ),
                "standardized_input_paths_used": True,
                "run_id_link_validated": True,
                "cutoff_group_validated": True,
            },
        }


        write_json(json_staging_path, payload)

        lines.extend(
            [
                f"Run ID: {run_id}",
                f"Entrada: {input_path}",
                f"JSON de entrada: {input_json_path}",
                f"Tamaño de entrada: {input_path.stat().st_size:,} bytes",
                f"Modelo: {MODEL_NAME}",
                f"Modelo cutoff: {MODEL_CUTOFF}",
                (
                    "Variables transformadas: "
                    f"{EXPECTED_TRANSFORMED_FEATURES:,}"
                ),
                (
                    "Control determinista: "
                    f"{deterministic_control}"
                ),
                f"Forecast origin: {forecast_origin}",
                (
                    "Target dates: "
                    f"{min(target_dates)} a {max(target_dates)}"
                ),
                "Horizontes: 1 a 7",
                (
                    "Combinaciones item + location: "
                    f"{len(pairs):,}"
                ),
                f"Predicciones generadas: {rows_written:,}",
                (
                    "Predicciones negativas antes de ajuste: "
                    f"{negative_predictions:,}"
                ),
                f"Predicción mínima final: {final_min:.12g}",
                f"Predicción máxima final: {final_max:.12g}",
                (
                    "Filas sin descripción de artículo: "
                    f"{missing_item_descriptions:,}"
                ),
                (
                    "Filas sin descripción de tienda: "
                    f"{missing_location_descriptions:,}"
                ),
                f"Archivo CSV: {csv_path}",
                f"Tamaño CSV: {csv_staging_path.stat().st_size:,} bytes",
                "Validación estructural CSV: VALID",
                f"Resultado JSON: {json_path}",
                (
                    "Resultados anteriores archivados: "
                    f"{len(archived_outputs)}"
                ),
                "Base de datos modificada: NO",
                "Entrenamiento ejecutado: NO",
                "Ajuste de transformaciones ejecutado: NO",
                "Validación utilizada: NO",
                "Prueba utilizada: NO",
                "Errores detectados: 0",
                "Status: SUCCESS",
                f"Fin UTC: {utc_text(completed)}",
            ]
        )
        write_text(txt_staging_path, lines)

        os.replace(csv_staging_path, csv_path)
        csv_staging_path = None
        os.replace(json_staging_path, json_path)
        json_staging_path = None
        os.replace(txt_staging_path, txt_path)
        txt_staging_path = None

        print("\n".join(lines))
        print(f"Resultado TXT: {txt_path}")
        return 0

    except Exception as error:
        failed_staging = [
            preserved
            for staging in (
                csv_staging_path,
                json_staging_path,
                txt_staging_path,
            )
            if staging is not None
            for preserved in (preserve_failed_staging(staging),)
            if preserved is not None
        ]
        completed = utc_now()

        lines.extend(
            [
                f"ERROR: {error}",
                (
                    "Archivos parciales preservados: "
                    + ", ".join(str(path) for path in failed_staging)
                    if failed_staging
                    else "Archivos parciales preservados: NO CREADOS"
                ),
                "",
                "DETALLE TÉCNICO",
                traceback.format_exc(),
                "Status: FAILED",
                f"Fin UTC: {utc_text(completed)}",
            ]
        )

        failure_path = unique_path(
            OUTPUT_DIRECTORY
            / (
                "prediccion_error_"
                f"{RUN_MODE.lower()}_{utc_token()}.txt"
            )
        )
        write_text(failure_path, lines)

        print("\n".join(lines), file=sys.stderr)
        print(
            f"Resultado de falla: {failure_path}",
            file=sys.stderr,
        )
        return 1

    finally:
        if lock_handle is not None:
            try:
                fcntl.flock(
                    lock_handle.fileno(),
                    fcntl.LOCK_UN,
                )
            finally:
                lock_handle.close()


if __name__ == "__main__":
    sys.exit(main())
