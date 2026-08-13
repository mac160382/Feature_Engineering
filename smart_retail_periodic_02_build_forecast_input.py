#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SMART RETAIL — FASE 15
ETAPA 15.3 — CONSTRUCCIÓN DE LA MATRIZ PERIÓDICA DE INFERENCIA

Propósito
---------
Crear, para la fecha de origen más reciente, las variables que necesita el
Random Forest vigente para pronosticar los próximos siete días.

Este script:
- lee el historial de ventas actualizado;
- recibe cutoff_after por parámetro y lo concilia con MAX(fecha);
- agrega transacciones por fecha + item + location;
- crea los 21 predictores históricos oficiales;
- crea las cuatro variables calendario para los horizontes 1 a 7;
- aplica los mapeos de item y location aprendidos con entrenamiento;
- conserva item y location originales para la publicación posterior;
- genera una matriz de inferencia sin target_qty_vendida;
- no entrena modelos;
- no reajusta transformaciones;
- no usa validación;
- no usa prueba;
- no modifica PostgreSQL.

Modo de prueba
--------------
Schema leído:
    smart_retail_periodic_test

Resultados:
    /SmartRetail/test/periodic_sales/output/<cutoff_after>

Ejecución:
    source /SmartRetail/venv-ml/bin/activate

    python \
    /SmartRetail/engine/smart_retail_periodic_02_build_forecast_input.py \
    --test-mode \
    --cutoff-after 2026-08-07

Modo operacional
----------------
Schema leído:
    smart_retail_datasets

Resultados:
    /SmartRetail/output/<cutoff_after>

Ejecución:
    python \
    /SmartRetail/engine/smart_retail_periodic_02_build_forecast_input.py \
    --cutoff-after 2026-08-07

Artefactos vigentes de solo lectura
-----------------------------------
    /SmartRetail/output/
    phase10_12_item_category_mapping_cutoff_2026-06-22.csv

    /SmartRetail/output/
    phase10_12_location_category_mapping_cutoff_2026-06-22.csv

    /SmartRetail/output/
    phase10_12_ml_preprocessing_contract_cutoff_2026-06-22.json

    /SmartRetail/output/
    phase11_03_modeling_schema_cutoff_2026-06-22.json

Archivos generados
------------------
Dentro de SMARTRETAIL_OUTPUT_DIR/<cutoff_after>/:

    inferencia.csv
    inferencia.json
    inferencia.txt

Las versiones anteriores se archivan en
SMARTRETAIL_OUTPUT_DIR/<cutoff_after>/archive_inferencias/.

La salida CSV contiene:
- forecast_origin;
- target_date;
- horizon_day;
- split = inference;
- item y location originales;
- item_code y location_code;
- las 21 variables históricas;
- las cuatro variables calendario.

No contiene target_qty_vendida.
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
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterator

import psycopg
from psycopg import sql

from smart_retail_postgres_config import get_smart_retail_config


# =============================================================================
# 1. CONFIGURACIÓN
# =============================================================================

SCRIPT_REVISION = "CUTOFF_GROUPED_OUTPUT_V2"
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_SHARED_CONFIG = get_smart_retail_config()

PRODUCTION_SCHEMA = _SHARED_CONFIG.database.schema
TEST_SCHEMA = "smart_retail_periodic_test"

TARGET_SCHEMA = PRODUCTION_SCHEMA
SALES_TABLE = "lacteos_ventas_historicas"

PRODUCTION_OUTPUT_DIRECTORY = _SHARED_CONFIG.paths.output_directory
TEST_ROOT_DIRECTORY = _SHARED_CONFIG.paths.test_root_directory
TEST_OUTPUT_DIRECTORY = TEST_ROOT_DIRECTORY / "output"

OUTPUT_DIRECTORY = PRODUCTION_OUTPUT_DIRECTORY
RUN_MODE = "PRODUCTION"

MODEL_CUTOFF = "2026-06-22"
ARTIFACT_DIRECTORY = _SHARED_CONFIG.paths.artifact_directory
INFERENCE_ARCHIVE_DIRECTORY = (
    _SHARED_CONFIG.paths.inference_archive_directory
)

ITEM_MAPPING_PATH = ARTIFACT_DIRECTORY / (
    f"phase10_12_item_category_mapping_cutoff_{MODEL_CUTOFF}.csv"
)
LOCATION_MAPPING_PATH = ARTIFACT_DIRECTORY / (
    f"phase10_12_location_category_mapping_cutoff_{MODEL_CUTOFF}.csv"
)
PREPROCESSING_CONTRACT_PATH = ARTIFACT_DIRECTORY / (
    f"phase10_12_ml_preprocessing_contract_cutoff_{MODEL_CUTOFF}.json"
)
MODELING_SCHEMA_PATH = ARTIFACT_DIRECTORY / (
    f"phase11_03_modeling_schema_cutoff_{MODEL_CUTOFF}.json"
)

DB_HOST = _SHARED_CONFIG.database.host
DB_PORT = _SHARED_CONFIG.database.port
DB_NAME = _SHARED_CONFIG.database.database
DB_USER = _SHARED_CONFIG.database.user
DB_CONNECT_TIMEOUT = _SHARED_CONFIG.database.connect_timeout

PRODUCTION_ADVISORY_LOCK_KEY = 1500302601
TEST_ADVISORY_LOCK_KEY = 1500302699
ADVISORY_LOCK_KEY = PRODUCTION_ADVISORY_LOCK_KEY

UNKNOWN_CATEGORY_CODE = 0
UNKNOWN_CATEGORY_LABEL = "__UNKNOWN__"
HORIZONS = tuple(range(1, 8))
WRITE_PROGRESS_EVERY = 100_000

HISTORICAL_COLUMNS = [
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
]

CALENDAR_COLUMNS = [
    "target_day_of_week",
    "target_week_of_year",
    "target_month",
    "target_is_weekend",
]

EXPECTED_MODEL_PREDICTORS = [
    "horizon_day",
    "item_code",
    "location_code",
    *HISTORICAL_COLUMNS,
    *CALENDAR_COLUMNS,
]

OUTPUT_COLUMNS = [
    "forecast_origin",
    "target_date",
    "horizon_day",
    "split",
    "item",
    "location",
    "item_code",
    "location_code",
    *HISTORICAL_COLUMNS,
    *CALENDAR_COLUMNS,
]

STRUCTURAL_MISSING_COLUMNS = [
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
    "nonzero_days_7",
    "nonzero_days_14",
    "nonzero_days_28",
    "sales_frequency_7",
    "sales_frequency_14",
    "sales_frequency_28",
    "positive_sales_mean_28",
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


def normalize_run_id(value: str | None) -> str:
    run_id = value.strip() if value else utc_token()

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
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "cutoff_after debe tener formato YYYY-MM-DD y ser una fecha válida."
        ) from error
    return parsed



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Construye la matriz periódica de inferencia de Smart Retail."
        )
    )
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help=(
            "Lee exclusivamente smart_retail_periodic_test y escribe "
            "únicamente bajo SMARTRETAIL_TEST_ROOT."
        ),
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help=(
            "Identificador de la corrida. El controlador debe proporcionarlo. "
            "Si se omite en una ejecución manual, se genera uno en UTC."
        ),
    )
    parser.add_argument(
        "--cutoff-after",
        type=parse_cutoff_after,
        required=True,
        help=(
            "Fecha de corte obligatoria en formato YYYY-MM-DD. Debe "
            "coincidir con MAX(fecha) del historial de ventas."
        ),
    )
    return parser.parse_args()

def configure_runtime(test_mode: bool) -> None:
    global TARGET_SCHEMA
    global OUTPUT_DIRECTORY
    global RUN_MODE
    global ADVISORY_LOCK_KEY

    if test_mode:
        TARGET_SCHEMA = TEST_SCHEMA
        OUTPUT_DIRECTORY = TEST_OUTPUT_DIRECTORY
        RUN_MODE = "TEST"
        ADVISORY_LOCK_KEY = TEST_ADVISORY_LOCK_KEY
    else:
        TARGET_SCHEMA = PRODUCTION_SCHEMA
        OUTPUT_DIRECTORY = PRODUCTION_OUTPUT_DIRECTORY
        RUN_MODE = "PRODUCTION"
        ADVISORY_LOCK_KEY = PRODUCTION_ADVISORY_LOCK_KEY


def configure_output_group(cutoff_after: date) -> None:
    """Agrupa los resultados bajo OUTPUT_DIRECTORY/YYYY-MM-DD."""
    global OUTPUT_DIRECTORY

    output_root = (
        TEST_OUTPUT_DIRECTORY
        if RUN_MODE == "TEST"
        else PRODUCTION_OUTPUT_DIRECTORY
    )
    OUTPUT_DIRECTORY = output_root / cutoff_after.isoformat()


def assert_runtime_isolation(test_mode: bool) -> None:
    resolved_output = OUTPUT_DIRECTORY.resolve()

    if test_mode:
        expected_root = TEST_ROOT_DIRECTORY.resolve()

        if TARGET_SCHEMA != TEST_SCHEMA:
            raise RuntimeError(
                "PROTECCIÓN TEST: schema inesperado."
            )

        if TARGET_SCHEMA == PRODUCTION_SCHEMA:
            raise RuntimeError(
                "PROTECCIÓN TEST: no se permite leer producción."
            )

        if not resolved_output.is_relative_to(expected_root):
            raise RuntimeError(
                "PROTECCIÓN TEST: resultados fuera de "
                "SMARTRETAIL_TEST_ROOT."
            )

        if resolved_output == PRODUCTION_OUTPUT_DIRECTORY.resolve():
            raise RuntimeError(
                "PROTECCIÓN TEST: no se permite escribir en "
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


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path

    return path.with_name(
        f"{path.stem}_run_{utc_token()}{path.suffix}"
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=False,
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


def normalize_item(value: object) -> str:
    return "" if value is None else str(value).strip()


def normalize_location(value: object) -> str:
    text = "" if value is None else str(value).strip()

    if re.fullmatch(r"[+-]?\d+\.0+", text):
        return text.split(".", 1)[0]

    return text


def to_output_value(value: Any) -> Any:
    if value is None:
        return ""

    if isinstance(value, Decimal):
        return format(value, "f")

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                "Se intentó escribir un valor numérico no finito."
            )
        return format(value, ".12g")

    if isinstance(value, (date, datetime)):
        return value.isoformat()

    return value


def preserve_failed_staging(path: Path) -> Path | None:
    if not path.exists():
        return None

    destination = path.with_name(
        f"z_failed_{utc_token()}_{path.name}"
    )
    os.replace(path, destination)
    return destination


# =============================================================================
# 3. ARTEFACTOS DEL MODELO
# =============================================================================


def load_mapping(
    path: Path,
    *,
    label: str,
    normalizer,
) -> tuple[dict[str, int], dict[str, Any]]:
    require_readable(path, label)

    mapping: dict[str, int] = {}
    codes: set[int] = set()
    unknown_valid = False
    rows = 0

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)
        required = {"category_code", "category_value"}
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"{label}: faltan columnas {sorted(missing)}."
            )

        for row in reader:
            rows += 1
            code = int(str(row["category_code"]).strip())
            value = normalizer(row["category_value"])

            if code in codes:
                raise ValueError(
                    f"{label}: código duplicado {code}."
                )
            codes.add(code)

            if code == UNKNOWN_CATEGORY_CODE:
                if value != UNKNOWN_CATEGORY_LABEL:
                    raise ValueError(
                        f"{label}: la categoría 0 no es "
                        f"{UNKNOWN_CATEGORY_LABEL}."
                    )
                unknown_valid = True
                continue

            if not value:
                raise ValueError(
                    f"{label}: categoría vacía para código {code}."
                )

            if value in mapping:
                raise ValueError(
                    f"{label}: categoría duplicada {value!r}."
                )

            mapping[value] = code

    if not unknown_valid:
        raise ValueError(
            f"{label}: falta la categoría desconocida 0."
        )

    return mapping, {
        "path": str(path.resolve()),
        "size_bytes": path.stat().st_size,
        "rows": rows,
        "known_categories": len(mapping),
        "unknown_code": UNKNOWN_CATEGORY_CODE,
        "structural_validation": "VALID",
    }


def validate_model_artifacts() -> dict[str, Any]:
    modeling_schema = load_json(
        MODELING_SCHEMA_PATH,
        "esquema oficial de modelado",
    )
    contract = load_json(
        PREPROCESSING_CONTRACT_PATH,
        "contrato oficial de preprocesamiento",
    )

    observed_predictors = modeling_schema.get("model_predictors")

    if observed_predictors != EXPECTED_MODEL_PREDICTORS:
        raise ValueError(
            "El esquema de modelado no contiene los 28 predictores "
            "esperados en el orden oficial."
        )

    if modeling_schema.get("target_column") != "target_qty_vendida":
        raise ValueError(
            "Variable objetivo inesperada en el esquema."
        )

    if modeling_schema.get("unknown_category_code") != 0:
        raise ValueError(
            "El esquema no reserva el código 0 para categorías nuevas."
        )

    contract_predictors = contract.get("predictor_columns")
    source_predictors = modeling_schema.get("source_predictors")

    if (
        contract_predictors is not None
        and source_predictors is not None
        and contract_predictors != source_predictors
    ):
        raise ValueError(
            "El contrato y el esquema no coinciden en los predictores."
        )

    if contract.get("unknown_category_code") not in (None, 0):
        raise ValueError(
            "El contrato no conserva el código 0 para categorías nuevas."
        )

    return {
        "modeling_schema_path": str(MODELING_SCHEMA_PATH.resolve()),
        "modeling_schema_size_bytes": MODELING_SCHEMA_PATH.stat().st_size,
        "preprocessing_contract_path": str(
            PREPROCESSING_CONTRACT_PATH.resolve()
        ),
        "preprocessing_contract_size_bytes": (
            PREPROCESSING_CONTRACT_PATH.stat().st_size
        ),
        "model_predictor_count": len(observed_predictors),
        "model_cutoff": MODEL_CUTOFF,
        "structural_validation": "VALID",
    }


# =============================================================================
# 4. CONTROLES DE POSTGRESQL
# =============================================================================

def relation_exists(
    connection: psycopg.Connection[Any],
    schema: str,
    table: str,
) -> bool:
    result = connection.execute(
        "SELECT to_regclass(%s) IS NOT NULL",
        (f"{schema}.{table}",),
    ).fetchone()

    return bool(result and result[0])



def validate_database_sources(
    connection: psycopg.Connection[Any],
    cutoff_after: date,
) -> dict[str, Any]:
    if not relation_exists(
        connection,
        TARGET_SCHEMA,
        SALES_TABLE,
    ):
        raise FileNotFoundError(
            f"No existe {TARGET_SCHEMA}.{SALES_TABLE}."
        )

    summary = connection.execute(
        sql.SQL(
            """
            SELECT
                COUNT(*)::BIGINT,
                COALESCE(SUM(qty_vendida), 0)::NUMERIC,
                MIN(fecha::DATE),
                MAX(fecha::DATE),
                COUNT(*) FILTER (
                    WHERE fecha IS NULL
                       OR item IS NULL
                       OR location IS NULL
                       OR qty_vendida IS NULL
                       OR qty_vendida < 0
                )::BIGINT
            FROM {}
            """
        ).format(qualified(TARGET_SCHEMA, SALES_TABLE))
    ).fetchone()

    if summary is None or int(summary[0]) == 0:
        raise ValueError(
            "La tabla histórica está vacía."
        )

    if int(summary[4]) != 0:
        raise ValueError(
            "La tabla histórica contiene filas inválidas."
        )

    table_cutoff = summary[3]

    if table_cutoff != cutoff_after:
        raise ValueError(
            "cutoff_after no coincide con MAX(fecha) del historial de "
            f"ventas; recibido={cutoff_after.isoformat()}; "
            f"máximo={table_cutoff.isoformat()}."
        )

    return {
        "rows": int(summary[0]),
        "qty_total": str(summary[1]),
        "date_min": summary[2].isoformat(),
        "date_max": table_cutoff.isoformat(),
        "forecast_origin": cutoff_after.isoformat(),
        "cutoff_after": cutoff_after.isoformat(),
        "cutoff_source": "CLI_PARAMETER",
    }

def feature_query() -> sql.Composed:
    sales = qualified(TARGET_SCHEMA, SALES_TABLE)

    return sql.SQL(
        """
        WITH parameters AS (
            SELECT %s::DATE AS forecast_origin
        ),
        daily AS (
            SELECT
                fecha::DATE AS sale_date,
                BTRIM(item::TEXT) AS item,
                BTRIM(location::TEXT) AS location,
                SUM(qty_vendida)::NUMERIC AS qty
            FROM {sales}
            CROSS JOIN parameters prm
            WHERE fecha::DATE <= prm.forecast_origin
            GROUP BY
                fecha::DATE,
                BTRIM(item::TEXT),
                BTRIM(location::TEXT)
        ),
        pairs AS (
            SELECT
                item,
                location,
                MIN(sale_date) AS first_date,
                MAX(sale_date) FILTER (
                    WHERE qty > 0
                ) AS last_positive_date
            FROM daily
            GROUP BY
                item,
                location
        ),
        pair_context AS (
            SELECT
                p.item,
                p.location,
                p.first_date,
                p.last_positive_date,
                prm.forecast_origin,
                (
                    prm.forecast_origin - p.first_date + 1
                )::INTEGER AS history_days
            FROM pairs p
            CROSS JOIN parameters prm
        ),
        window_days AS (
            SELECT
                pc.item,
                pc.location,
                pc.first_date,
                pc.last_positive_date,
                pc.forecast_origin,
                pc.history_days,
                generated.day::DATE AS day,
                COALESCE(d.qty, 0::NUMERIC) AS qty
            FROM pair_context pc
            CROSS JOIN LATERAL generate_series(
                (pc.forecast_origin - 28)::TIMESTAMP,
                pc.forecast_origin::TIMESTAMP,
                INTERVAL '1 day'
            ) AS generated(day)
            LEFT JOIN daily d
                ON d.item = pc.item
               AND d.location = pc.location
               AND d.sale_date = generated.day::DATE
        )
        SELECT
            item,
            location,
            forecast_origin,
            history_days,

            MAX(qty) FILTER (
                WHERE day = forecast_origin
            ) AS last_observed_qty,

            CASE WHEN history_days >= 8 THEN
                MAX(qty) FILTER (
                    WHERE day = forecast_origin - 7
                )
            END AS qty_lag_7,

            CASE WHEN history_days >= 15 THEN
                MAX(qty) FILTER (
                    WHERE day = forecast_origin - 14
                )
            END AS qty_lag_14,

            CASE WHEN history_days >= 22 THEN
                MAX(qty) FILTER (
                    WHERE day = forecast_origin - 21
                )
            END AS qty_lag_21,

            CASE WHEN history_days >= 29 THEN
                MAX(qty) FILTER (
                    WHERE day = forecast_origin - 28
                )
            END AS qty_lag_28,

            CASE WHEN history_days >= 7 THEN
                AVG(qty) FILTER (
                    WHERE day BETWEEN forecast_origin - 6
                                  AND forecast_origin
                )
            END AS rolling_mean_7,

            CASE WHEN history_days >= 14 THEN
                AVG(qty) FILTER (
                    WHERE day BETWEEN forecast_origin - 13
                                  AND forecast_origin
                )
            END AS rolling_mean_14,

            CASE WHEN history_days >= 28 THEN
                AVG(qty) FILTER (
                    WHERE day BETWEEN forecast_origin - 27
                                  AND forecast_origin
                )
            END AS rolling_mean_28,

            CASE WHEN history_days >= 7 THEN
                STDDEV_POP(qty) FILTER (
                    WHERE day BETWEEN forecast_origin - 6
                                  AND forecast_origin
                )
            END AS rolling_std_7,

            CASE WHEN history_days >= 14 THEN
                STDDEV_POP(qty) FILTER (
                    WHERE day BETWEEN forecast_origin - 13
                                  AND forecast_origin
                )
            END AS rolling_std_14,

            CASE WHEN history_days >= 28 THEN
                STDDEV_POP(qty) FILTER (
                    WHERE day BETWEEN forecast_origin - 27
                                  AND forecast_origin
                )
            END AS rolling_std_28,

            CASE
                WHEN last_positive_date IS NULL
                    THEN history_days
                ELSE forecast_origin - last_positive_date
            END::INTEGER AS days_since_last_sale,

            CASE
                WHEN last_positive_date IS NULL
                    THEN history_days
                ELSE forecast_origin - last_positive_date
            END::INTEGER AS current_zero_streak,

            CASE WHEN history_days >= 7 THEN
                COUNT(*) FILTER (
                    WHERE day BETWEEN forecast_origin - 6
                                  AND forecast_origin
                      AND qty > 0
                )
            END::INTEGER AS nonzero_days_7,

            CASE WHEN history_days >= 14 THEN
                COUNT(*) FILTER (
                    WHERE day BETWEEN forecast_origin - 13
                                  AND forecast_origin
                      AND qty > 0
                )
            END::INTEGER AS nonzero_days_14,

            CASE WHEN history_days >= 28 THEN
                COUNT(*) FILTER (
                    WHERE day BETWEEN forecast_origin - 27
                                  AND forecast_origin
                      AND qty > 0
                )
            END::INTEGER AS nonzero_days_28,

            CASE WHEN history_days >= 7 THEN
                COUNT(*) FILTER (
                    WHERE day BETWEEN forecast_origin - 6
                                  AND forecast_origin
                      AND qty > 0
                ) / 7.0
            END::DOUBLE PRECISION AS sales_frequency_7,

            CASE WHEN history_days >= 14 THEN
                COUNT(*) FILTER (
                    WHERE day BETWEEN forecast_origin - 13
                                  AND forecast_origin
                      AND qty > 0
                ) / 14.0
            END::DOUBLE PRECISION AS sales_frequency_14,

            CASE WHEN history_days >= 28 THEN
                COUNT(*) FILTER (
                    WHERE day BETWEEN forecast_origin - 27
                                  AND forecast_origin
                      AND qty > 0
                ) / 28.0
            END::DOUBLE PRECISION AS sales_frequency_28,

            CASE WHEN history_days >= 28 THEN
                AVG(qty) FILTER (
                    WHERE day BETWEEN forecast_origin - 27
                                  AND forecast_origin
                      AND qty > 0
                )
            END AS positive_sales_mean_28

        FROM window_days
        GROUP BY
            item,
            location,
            forecast_origin,
            history_days,
            last_positive_date
        ORDER BY
            item,
            location
        """
    ).format(sales=sales)


def iter_features(
    connection: psycopg.Connection[Any],
    cutoff_after: date,
) -> Iterator[dict[str, Any]]:
    with connection.cursor(
        name="smart_retail_periodic_feature_cursor"
    ) as cursor:
        cursor.itersize = 5_000
        cursor.execute(feature_query(), (cutoff_after,))

        columns = [
            description.name
            for description in cursor.description
        ]

        for row in cursor:
            yield dict(zip(columns, row, strict=True))


# =============================================================================
# 5. CONSTRUCCIÓN DE LA MATRIZ
# =============================================================================

def target_calendar(target: date) -> dict[str, int]:
    iso = target.isocalendar()
    day_of_week = target.isoweekday()

    return {
        "target_day_of_week": day_of_week,
        "target_week_of_year": iso.week,
        "target_month": target.month,
        "target_is_weekend": int(day_of_week in (6, 7)),
    }


def build_output_row(
    base: dict[str, Any],
    *,
    horizon_day: int,
    item_mapping: dict[str, int],
    location_mapping: dict[str, int],
) -> dict[str, Any]:
    item = normalize_item(base["item"])
    location = normalize_location(base["location"])
    forecast_origin = base["forecast_origin"]
    target = forecast_origin + timedelta(days=horizon_day)

    row: dict[str, Any] = {
        "forecast_origin": forecast_origin,
        "target_date": target,
        "horizon_day": horizon_day,
        "split": "inference",
        "item": item,
        "location": location,
        "item_code": item_mapping.get(
            item,
            UNKNOWN_CATEGORY_CODE,
        ),
        "location_code": location_mapping.get(
            location,
            UNKNOWN_CATEGORY_CODE,
        ),
    }

    for column in HISTORICAL_COLUMNS:
        row[column] = base[column]

    row.update(target_calendar(target))
    return row


def validate_output_row(row: dict[str, Any]) -> None:
    if list(row) != OUTPUT_COLUMNS:
        raise ValueError(
            "La fila de inferencia no conserva el orden esperado."
        )

    horizon = int(row["horizon_day"])
    if horizon not in HORIZONS:
        raise ValueError(
            f"Horizonte fuera de 1 a 7: {horizon}."
        )

    origin = row["forecast_origin"]
    target = row["target_date"]

    if target != origin + timedelta(days=horizon):
        raise ValueError(
            "target_date no coincide con forecast_origin + horizon_day."
        )

    if row["split"] != "inference":
        raise ValueError(
            "split debe ser inference."
        )

    if "target_qty_vendida" in row:
        raise ValueError(
            "La matriz de inferencia no puede contener el objetivo."
        )

    for column in (
        "history_days",
        "last_observed_qty",
        "days_since_last_sale",
        "current_zero_streak",
    ):
        value = row[column]

        if value is None:
            raise ValueError(
                f"{column} no puede estar vacío."
            )

        if float(value) < 0:
            raise ValueError(
                f"{column} no puede ser negativo."
            )

    for column in HISTORICAL_COLUMNS + CALENDAR_COLUMNS:
        value = row[column]

        if value is None:
            if column not in STRUCTURAL_MISSING_COLUMNS:
                raise ValueError(
                    f"Faltante no permitido en {column}."
                )
            continue

        numeric = float(value)

        if not math.isfinite(numeric):
            raise ValueError(
                f"Valor no finito en {column}."
            )

        if numeric < 0:
            raise ValueError(
                f"Valor negativo inesperado en {column}."
            )



def inspect_published_forecast_input(
    path: Path,
    *,
    expected_origin: date,
    expected_rows: int,
    expected_series: int,
    run_id: str,
) -> dict[str, Any]:
    require_readable(path, "matriz de inferencia publicada")

    rows = 0
    pairs: set[tuple[str, str]] = set()
    origins: set[str] = set()
    target_dates: set[str] = set()
    horizons: set[int] = set()

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        if list(reader.fieldnames or []) != OUTPUT_COLUMNS:
            raise ValueError(
                "La matriz publicada no conserva las 33 columnas "
                "esperadas en el orden oficial."
            )

        if "target_qty_vendida" in (reader.fieldnames or []):
            raise ValueError(
                "La matriz publicada contiene target_qty_vendida."
            )

        for row in reader:
            rows += 1

            if row["split"] != "inference":
                raise ValueError(
                    "La matriz publicada contiene un split inesperado."
                )

            origin = date.fromisoformat(row["forecast_origin"])
            target = date.fromisoformat(row["target_date"])
            horizon = int(row["horizon_day"])

            if horizon not in HORIZONS:
                raise ValueError(
                    "La matriz publicada contiene un horizonte inválido."
                )

            if target != origin + timedelta(days=horizon):
                raise ValueError(
                    "La matriz publicada no conserva la relación temporal."
                )

            origins.add(origin.isoformat())
            target_dates.add(target.isoformat())
            horizons.add(horizon)
            pairs.add(
                (
                    normalize_item(row["item"]),
                    normalize_location(row["location"]),
                )
            )

    if rows != expected_rows:
        raise ValueError(
            "La matriz publicada no conserva la cantidad esperada "
            "de filas."
        )

    if len(pairs) != expected_series:
        raise ValueError(
            "La matriz publicada no conserva la cantidad esperada "
            "de combinaciones."
        )

    if origins != {expected_origin.isoformat()}:
        raise ValueError(
            "La matriz publicada contiene un forecast_origin inesperado."
        )

    if horizons != set(HORIZONS):
        raise ValueError(
            "La matriz publicada no contiene los horizontes 1 a 7."
        )

    expected_targets = {
        (expected_origin + timedelta(days=horizon)).isoformat()
        for horizon in HORIZONS
    }

    if target_dates != expected_targets:
        raise ValueError(
            "La matriz publicada no contiene las siete fechas objetivo."
        )

    return {
        "run_id": run_id,
        "path": str(path.resolve()),
        "file_size_bytes": path.stat().st_size,
        "columns": len(OUTPUT_COLUMNS),
        "rows": rows,
        "series": len(pairs),
        "forecast_origin": expected_origin.isoformat(),
        "target_date_min": min(target_dates),
        "target_date_max": max(target_dates),
        "horizons": sorted(horizons),
        "split": "inference",
        "target_column_present": False,
        "structural_validation": "VALID",
    }



def output_paths() -> tuple[Path, Path, Path, Path, Path, Path]:
    csv_path = OUTPUT_DIRECTORY / "inferencia.csv"
    json_path = OUTPUT_DIRECTORY / "inferencia.json"
    txt_path = OUTPUT_DIRECTORY / "inferencia.txt"

    csv_staging_path = OUTPUT_DIRECTORY / ".inferencia.csv.building"
    json_staging_path = OUTPUT_DIRECTORY / ".inferencia.json.building"
    txt_staging_path = OUTPUT_DIRECTORY / ".inferencia.txt.building"

    for path in (
        csv_staging_path,
        json_staging_path,
        txt_staging_path,
    ):
        if path.exists():
            raise FileExistsError(
                f"Ya existe un archivo temporal de inferencia: {path}"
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
    cutoff_after: date,
) -> dict[str, str]:
    archive_directory = (
        OUTPUT_DIRECTORY / INFERENCE_ARCHIVE_DIRECTORY.name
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
            / f"inferencia_{token}{path.suffix}"
        )
        os.replace(path, destination)
        archived[path.name] = str(destination.resolve())

    return archived


# =============================================================================
# 6. PROCESO PRINCIPAL
# =============================================================================

def main() -> int:
    args = parse_args()
    run_id = normalize_run_id(args.run_id)
    configure_runtime(args.test_mode)
    configure_output_group(args.cutoff_after)
    assert_runtime_isolation(args.test_mode)

    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)

    started = utc_now()
    lines: list[str] = [
        "SMART RETAIL — FASE 15 — ETAPA 15.3",
        "CONSTRUCCIÓN DE LA MATRIZ PERIÓDICA DE INFERENCIA",
        f"Inicio UTC: {utc_text(started)}",
        f"Script revision: {SCRIPT_REVISION}",
        f"Run ID: {run_id}",
        f"Modo: {RUN_MODE}",
        f"Schema: {TARGET_SCHEMA}",
        f"Tabla: {TARGET_SCHEMA}.{SALES_TABLE}",
        f"Cutoff after: {args.cutoff_after.isoformat()}",
        f"Resultados: {OUTPUT_DIRECTORY}",
        "Entrenamiento: NO",
        "Ajuste de transformaciones: NO",
        "Validación utilizada: NO",
        "Prueba utilizada: NO",
        "",
    ]

    lock_acquired = False
    connection: psycopg.Connection[Any] | None = None
    csv_staging_path: Path | None = None
    json_staging_path: Path | None = None
    txt_staging_path: Path | None = None

    try:
        artifact_summary = validate_model_artifacts()

        item_mapping, item_mapping_summary = load_mapping(
            ITEM_MAPPING_PATH,
            label="mapeo de artículos",
            normalizer=normalize_item,
        )
        (
            location_mapping,
            location_mapping_summary,
        ) = load_mapping(
            LOCATION_MAPPING_PATH,
            label="mapeo de tiendas",
            normalizer=normalize_location,
        )

        password = database_password()

        connection = psycopg.connect(
            host=DB_HOST,
            port=DB_PORT,
            dbname=DB_NAME,
            user=DB_USER,
            password=password,
            connect_timeout=DB_CONNECT_TIMEOUT,
            autocommit=False,
        )

        lock_row = connection.execute(
            "SELECT pg_try_advisory_lock(%s)",
            (ADVISORY_LOCK_KEY,),
        ).fetchone()

        lock_acquired = bool(lock_row and lock_row[0])

        if not lock_acquired:
            raise RuntimeError(
                "Ya existe otra construcción periódica en ejecución."
            )

        database_summary = validate_database_sources(
            connection,
            args.cutoff_after,
        )
        forecast_origin = date.fromisoformat(
            database_summary["forecast_origin"]
        )

        (
            csv_path,
            json_path,
            txt_path,
            csv_staging_path,
            json_staging_path,
            txt_staging_path,
        ) = output_paths()

        rows_written = 0
        series_count = 0
        unknown_item_rows = 0
        unknown_location_rows = 0
        unknown_items: set[str] = set()
        unknown_locations: set[str] = set()
        missing_counts = {
            column: 0
            for column in STRUCTURAL_MISSING_COLUMNS
        }
        history_min: int | None = None
        history_max: int | None = None

        with csv_staging_path.open(
            "x",
            encoding="utf-8",
            newline="",
        ) as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=OUTPUT_COLUMNS,
                lineterminator="\n",
            )
            writer.writeheader()

            for base in iter_features(connection, forecast_origin):
                series_count += 1
                history_days = int(base["history_days"])

                history_min = (
                    history_days
                    if history_min is None
                    else min(history_min, history_days)
                )
                history_max = (
                    history_days
                    if history_max is None
                    else max(history_max, history_days)
                )

                for horizon in HORIZONS:
                    row = build_output_row(
                        base,
                        horizon_day=horizon,
                        item_mapping=item_mapping,
                        location_mapping=location_mapping,
                    )
                    validate_output_row(row)

                    if int(row["item_code"]) == 0:
                        unknown_item_rows += 1
                        unknown_items.add(str(row["item"]))

                    if int(row["location_code"]) == 0:
                        unknown_location_rows += 1
                        unknown_locations.add(
                            str(row["location"])
                        )

                    for column in STRUCTURAL_MISSING_COLUMNS:
                        if row[column] is None:
                            missing_counts[column] += 1

                    writer.writerow(
                        {
                            column: to_output_value(row[column])
                            for column in OUTPUT_COLUMNS
                        }
                    )
                    rows_written += 1

                    if (
                        rows_written
                        % WRITE_PROGRESS_EVERY
                        == 0
                    ):
                        print(
                            "Filas de inferencia escritas: "
                            f"{rows_written:,}",
                            flush=True,
                        )

            handle.flush()
            os.fsync(handle.fileno())

        if series_count == 0:
            raise ValueError(
                "No se encontraron combinaciones item + location."
            )

        expected_rows = series_count * len(HORIZONS)

        if rows_written != expected_rows:
            raise ValueError(
                "La cantidad de filas no coincide con "
                "series × 7 horizontes."
            )

        published_summary = inspect_published_forecast_input(
            csv_staging_path,
            expected_origin=forecast_origin,
            expected_rows=rows_written,
            expected_series=series_count,
            run_id=run_id,
        )
        published_summary["path"] = str(csv_path.resolve())
        archived_outputs = archive_existing_outputs(
            (csv_path, json_path, txt_path),
            forecast_origin,
        )
        completed = utc_now()

        payload = {
            "project": "Smart Retail",
            "phase": "15",
            "stage": "15.3",
            "process": "periodic_forecast_input_build",
            "script_revision": SCRIPT_REVISION,
            "run_id": run_id,
            "mode": RUN_MODE,
            "status": "SUCCESS",
            "started_utc": utc_text(started),
            "completed_utc": utc_text(completed),
            "result_group": {
                "cutoff_after": forecast_origin.isoformat(),
                "directory": str(OUTPUT_DIRECTORY.resolve()),
                "inference_archive_directory": str(
                    (
                        OUTPUT_DIRECTORY
                        / INFERENCE_ARCHIVE_DIRECTORY.name
                    ).resolve()
                ),
            },
            "database": {
                "host": DB_HOST,
                "port": DB_PORT,
                "dbname": DB_NAME,
                "schema": TARGET_SCHEMA,
                "table": SALES_TABLE,
                **database_summary,
            },
            "model_artifacts": {
                **artifact_summary,
                "item_mapping": item_mapping_summary,
                "location_mapping": location_mapping_summary,
            },
            "archived_previous_outputs": archived_outputs,
            "forecast_input": {
                **published_summary,
                "cutoff_after": database_summary["cutoff_after"],
                "cutoff_source": database_summary["cutoff_source"],
                "history_days_min": history_min,
                "history_days_max": history_max,
                "unknown_item_rows": unknown_item_rows,
                "unknown_item_categories": len(unknown_items),
                "unknown_items": sorted(unknown_items),
                "unknown_location_rows": unknown_location_rows,
                "unknown_location_categories": len(
                    unknown_locations
                ),
                "unknown_locations": sorted(unknown_locations),
                "structural_missing_counts": missing_counts,
            },
            "controls": {
                "model_trained": False,
                "transformations_fitted": False,
                "validation_used": False,
                "test_used": False,
                "production_schema_modified": False,
                "source_table_modified": False,
            },
        }

        write_json(json_staging_path, payload)

        lines.extend(
            [
                f"Forecast origin: {forecast_origin.isoformat()}",
                (
                    "Target dates: "
                    f"{forecast_origin + timedelta(days=1)} "
                    f"a {forecast_origin + timedelta(days=7)}"
                ),
                f"Combinaciones item + location: {series_count:,}",
                "Horizontes: 1 a 7",
                f"Filas generadas: {rows_written:,}",
                f"Columnas: {len(OUTPUT_COLUMNS)}",
                f"Items desconocidos: {len(unknown_items):,}",
                f"Filas con item_code=0: {unknown_item_rows:,}",
                (
                    "Locations desconocidas: "
                    f"{len(unknown_locations):,}"
                ),
                (
                    "Filas con location_code=0: "
                    f"{unknown_location_rows:,}"
                ),
                f"Archivo CSV: {csv_path}",
                f"Tamaño CSV: {csv_staging_path.stat().st_size:,} bytes",
                "Validación estructural CSV: VALID",
                f"Resultado JSON: {json_path}",
                (
                    "Resultados anteriores archivados: "
                    f"{len(archived_outputs)}"
                ),
                "target_qty_vendida presente: NO",
                "Datos de producción modificados: NO",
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

        connection.commit()

        print("\n".join(lines))
        print(f"Resultado TXT: {txt_path}")
        return 0

    except Exception as error:
        if connection is not None:
            connection.rollback()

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
                "inferencia_error_"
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
        if connection is not None:
            if lock_acquired:
                try:
                    connection.execute(
                        "SELECT pg_advisory_unlock(%s)",
                        (ADVISORY_LOCK_KEY,),
                    )
                    connection.commit()
                except Exception:
                    connection.rollback()
            connection.close()


if __name__ == "__main__":
    sys.exit(main())
