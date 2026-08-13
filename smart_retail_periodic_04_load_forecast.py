#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Carga transaccional de prediccion.csv en PostgreSQL."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
import traceback
import uuid
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import psycopg
from psycopg import sql

from smart_retail_postgres_config import load_smart_retail_config
from smart_retail_rabbitmq_publisher import (
    load_forecast_publisher_config,
    publish_forecast_loaded,
)


SCRIPT_REVISION = "FORECAST_DATABASE_LOAD_AND_NOTIFY_V2"
FORECAST_TABLE = "pronostico"
TEMP_TABLE = "smart_retail_periodic_forecast_stage"

EXPECTED_COLUMNS = [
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

EXPECTED_TABLE_DEFINITION = [
    ("forecast_origin", "date", None),
    ("target_date", "date", None),
    ("horizon_day", "integer", None),
    ("descripcion_item", "text", None),
    ("item", "character varying", 50),
    ("item_code", "integer", None),
    ("descripcion_tienda", "character varying", 150),
    ("location", "integer", None),
    ("location_code", "integer", None),
    ("forecast_qty_vendida", "double precision", None),
    ("raw_prediction", "double precision", None),
    ("was_clipped_to_zero", "boolean", None),
    ("unknown_item", "boolean", None),
    ("unknown_location", "boolean", None),
    ("history_days", "integer", None),
    ("model_key", "character varying", 100),
    ("model_name", "character varying", 150),
    ("model_cutoff", "date", None),
    ("generated_utc", "timestamp with time zone", None),
]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_text(value: datetime | None = None) -> str:
    return (value or utc_now()).isoformat()


def utc_token(value: datetime | None = None) -> str:
    return (value or utc_now()).strftime("%Y%m%dT%H%M%S%fZ")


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


def parse_uuid(value: str) -> str:
    try:
        return str(uuid.UUID(value))
    except (ValueError, AttributeError) as error:
        raise argparse.ArgumentTypeError(
            "correlation_id debe ser un UUID válido."
        ) from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reemplaza en PostgreSQL el pronóstico de una fecha de corte."
        )
    )
    parser.add_argument(
        "--production",
        action="store_true",
        required=True,
        help="Confirma expresamente la modificación de PostgreSQL.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        help=(
            "Archivo .env obligatorio. Si se omite, se exige .env junto "
            "a los scripts."
        ),
    )
    parser.add_argument(
        "--cutoff-after",
        type=parse_cutoff_after,
        required=True,
        help=(
            "Fecha YYYY-MM-DD de la carpeta que contiene prediccion.csv "
            "y prediccion.json."
        ),
    )
    parser.add_argument(
        "--correlation-id",
        type=parse_uuid,
        help=(
            "UUID de correlación del evento que originó la ejecución. "
            "Si se omite, se genera uno nuevo."
        ),
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"No se encontró prediccion.json: {path}"
        )
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("prediccion.json no contiene un objeto JSON.")
    return payload


def validate_prediction_files(
    output_root: Path,
    cutoff_after: date,
) -> tuple[Path, Path, dict[str, Any], int]:
    cutoff_text = cutoff_after.isoformat()
    group_directory = (output_root / cutoff_text).resolve()
    csv_path = group_directory / "prediccion.csv"
    json_path = group_directory / "prediccion.json"

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"No se encontró prediccion.csv: {csv_path}"
        )

    payload = load_json(json_path)
    if payload.get("status") != "SUCCESS":
        raise ValueError("prediccion.json no informa status SUCCESS.")
    if payload.get("mode") != "PRODUCTION":
        raise ValueError("prediccion.json no corresponde a producción.")

    result_group = payload.get("result_group")
    if not isinstance(result_group, dict):
        raise ValueError("prediccion.json no contiene result_group.")
    if result_group.get("cutoff_after") != cutoff_text:
        raise ValueError("result_group.cutoff_after no coincide.")
    recorded_group = Path(
        str(result_group.get("directory", ""))
    ).expanduser().resolve()
    if recorded_group != group_directory:
        raise ValueError("result_group.directory no coincide.")

    input_summary = payload.get("input")
    predictions = payload.get("predictions")
    if not isinstance(input_summary, dict) or not isinstance(
        predictions, dict
    ):
        raise ValueError(
            "prediccion.json no contiene input y predictions válidos."
        )
    if input_summary.get("cutoff_after") != cutoff_text:
        raise ValueError("input.cutoff_after no coincide.")
    if input_summary.get("forecast_origin") != cutoff_text:
        raise ValueError("input.forecast_origin no coincide.")
    if predictions.get("forecast_origin") != cutoff_text:
        raise ValueError("predictions.forecast_origin no coincide.")
    if predictions.get("structural_validation") != "VALID":
        raise ValueError("prediccion.csv no tiene validación estructural.")

    recorded_csv = Path(
        str(predictions.get("path", ""))
    ).expanduser().resolve()
    if recorded_csv != csv_path.resolve():
        raise ValueError("La ruta de prediccion.csv no coincide con el JSON.")
    if int(predictions.get("file_size_bytes", 0)) != csv_path.stat().st_size:
        raise ValueError("El tamaño de prediccion.csv no coincide.")
    if int(predictions.get("columns", 0)) != len(EXPECTED_COLUMNS):
        raise ValueError("prediccion.json no registra las 19 columnas.")

    expected_rows = int(predictions.get("rows", 0))
    if expected_rows <= 0:
        raise ValueError("prediccion.json registra cero filas.")

    return csv_path.resolve(), json_path.resolve(), payload, expected_rows


def parse_integer(value: str, label: str, row_number: int) -> int:
    text = value.strip()
    if not re.fullmatch(r"[+-]?\d+", text):
        raise ValueError(
            f"Fila {row_number}: {label} no es un entero válido."
        )
    return int(text)


def parse_float(value: str, label: str, row_number: int) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise ValueError(
            f"Fila {row_number}: {label} no es numérico."
        ) from error
    if not math.isfinite(parsed):
        raise ValueError(
            f"Fila {row_number}: {label} no es finito."
        )
    return parsed


def parse_boolean(value: str, label: str, row_number: int) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(
            f"Fila {row_number}: {label} no es booleano."
        )
    return normalized == "true"


def parse_iso_date(value: str, label: str, row_number: int) -> date:
    try:
        return date.fromisoformat(value.strip())
    except ValueError as error:
        raise ValueError(
            f"Fila {row_number}: {label} no es una fecha ISO válida."
        ) from error


def parse_timestamp(value: str, row_number: int) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError as error:
        raise ValueError(
            f"Fila {row_number}: generated_utc no es válido."
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(
            f"Fila {row_number}: generated_utc no contiene zona horaria."
        )
    return parsed


def limited_text(
    value: str,
    label: str,
    maximum: int,
    row_number: int,
) -> str:
    text = value.strip()
    if not text:
        raise ValueError(f"Fila {row_number}: {label} está vacío.")
    if "\x00" in text:
        raise ValueError(
            f"Fila {row_number}: {label} contiene un byte nulo."
        )
    if len(text) > maximum:
        raise ValueError(
            f"Fila {row_number}: {label} supera {maximum} caracteres."
        )
    return text


def iter_prediction_rows(
    csv_path: Path,
    cutoff_after: date,
) -> Iterator[tuple[Any, ...]]:
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if list(reader.fieldnames or []) != EXPECTED_COLUMNS:
            raise ValueError(
                "prediccion.csv no conserva las 19 columnas esperadas."
            )

        for row_number, row in enumerate(reader, start=2):
            origin = parse_iso_date(
                row["forecast_origin"], "forecast_origin", row_number
            )
            target = parse_iso_date(
                row["target_date"], "target_date", row_number
            )
            horizon = parse_integer(
                row["horizon_day"], "horizon_day", row_number
            )
            if origin != cutoff_after:
                raise ValueError(
                    f"Fila {row_number}: forecast_origin no coincide."
                )
            if horizon not in range(1, 8):
                raise ValueError(
                    f"Fila {row_number}: horizon_day fuera de 1 a 7."
                )
            if target != origin + timedelta(days=horizon):
                raise ValueError(
                    f"Fila {row_number}: target_date no concilia."
                )

            item = limited_text(row["item"], "item", 50, row_number)
            item_code = parse_integer(
                row["item_code"], "item_code", row_number
            )
            location = parse_integer(
                row["location"], "location", row_number
            )
            location_code = parse_integer(
                row["location_code"], "location_code", row_number
            )
            forecast = parse_float(
                row["forecast_qty_vendida"],
                "forecast_qty_vendida",
                row_number,
            )
            raw = parse_float(
                row["raw_prediction"], "raw_prediction", row_number
            )
            clipped = parse_boolean(
                row["was_clipped_to_zero"],
                "was_clipped_to_zero",
                row_number,
            )
            if forecast < 0:
                raise ValueError(
                    f"Fila {row_number}: forecast_qty_vendida es negativa."
                )
            if clipped != (raw < 0):
                raise ValueError(
                    f"Fila {row_number}: was_clipped_to_zero no concilia."
                )
            if clipped and forecast != 0:
                raise ValueError(
                    f"Fila {row_number}: predicción ajustada distinta de 0."
                )
            if not clipped and not math.isclose(
                forecast, raw, rel_tol=0.0, abs_tol=1e-12
            ):
                raise ValueError(
                    f"Fila {row_number}: predicción final no concilia."
                )

            unknown_item = parse_boolean(
                row["unknown_item"], "unknown_item", row_number
            )
            unknown_location = parse_boolean(
                row["unknown_location"], "unknown_location", row_number
            )
            if unknown_item != (item_code == 0):
                raise ValueError(
                    f"Fila {row_number}: unknown_item no concilia."
                )
            if unknown_location != (location_code == 0):
                raise ValueError(
                    f"Fila {row_number}: unknown_location no concilia."
                )

            history_days = parse_integer(
                row["history_days"], "history_days", row_number
            )
            if history_days < 0:
                raise ValueError(
                    f"Fila {row_number}: history_days es negativo."
                )

            item_description = row["descripcion_item"].strip()
            location_description = row["descripcion_tienda"].strip()
            if "\x00" in item_description or "\x00" in location_description:
                raise ValueError(
                    f"Fila {row_number}: una descripción contiene byte nulo."
                )
            if len(location_description) > 150:
                raise ValueError(
                    f"Fila {row_number}: descripcion_tienda supera 150."
                )

            yield (
                origin,
                target,
                horizon,
                item_description,
                item,
                item_code,
                location_description,
                location,
                location_code,
                forecast,
                raw,
                clipped,
                unknown_item,
                unknown_location,
                history_days,
                limited_text(row["model_key"], "model_key", 100, row_number),
                limited_text(
                    row["model_name"], "model_name", 150, row_number
                ),
                parse_iso_date(row["model_cutoff"], "model_cutoff", row_number),
                parse_timestamp(row["generated_utc"], row_number),
            )


def qualified(schema: str, table: str) -> sql.Composed:
    return sql.SQL("{}.{}").format(
        sql.Identifier(schema), sql.Identifier(table)
    )


def validate_table_definition(
    connection: psycopg.Connection[Any],
    schema: str,
) -> None:
    rows = connection.execute(
        """
        SELECT column_name, data_type, character_maximum_length
        FROM information_schema.columns
        WHERE table_schema = %s AND table_name = %s
        ORDER BY ordinal_position
        """,
        (schema, FORECAST_TABLE),
    ).fetchall()
    observed = [
        (str(name), str(data_type), maximum)
        for name, data_type, maximum in rows
    ]
    if observed != EXPECTED_TABLE_DEFINITION:
        raise ValueError(
            f"La definición de {schema}.{FORECAST_TABLE} no coincide con "
            "las 19 columnas requeridas."
        )


def load_forecast(
    connection: psycopg.Connection[Any],
    schema: str,
    csv_path: Path,
    cutoff_after: date,
    expected_rows: int,
) -> tuple[int, int]:
    target = qualified(schema, FORECAST_TABLE)
    temp = sql.Identifier(TEMP_TABLE)
    connection.execute(
        sql.SQL(
            "CREATE TEMP TABLE {} (LIKE {} INCLUDING DEFAULTS) "
            "ON COMMIT DROP"
        ).format(temp, target)
    )

    columns = sql.SQL(", ").join(
        sql.Identifier(column) for column in EXPECTED_COLUMNS
    )
    copy_statement = sql.SQL("COPY {} ({}) FROM STDIN").format(
        temp, columns
    )

    copied_rows = 0
    with connection.cursor() as cursor:
        with cursor.copy(copy_statement) as copy:
            for values in iter_prediction_rows(csv_path, cutoff_after):
                copy.write_row(values)
                copied_rows += 1

    if copied_rows != expected_rows:
        raise ValueError(
            "Las filas copiadas no coinciden con prediccion.json; "
            f"esperadas={expected_rows}; copiadas={copied_rows}."
        )

    duplicate_rows = connection.execute(
        sql.SQL(
            "SELECT COUNT(*) - COUNT(DISTINCT "
            "(forecast_origin, target_date, item, location, model_key)) "
            "FROM {}"
        ).format(temp)
    ).fetchone()
    if duplicate_rows is None or int(duplicate_rows[0]) != 0:
        raise ValueError("La predicción contiene filas duplicadas.")

    connection.execute(
        "SELECT pg_advisory_xact_lock(hashtext(%s))",
        (f"{schema}.{FORECAST_TABLE}:{cutoff_after.isoformat()}",),
    )
    deleted = connection.execute(
        sql.SQL("DELETE FROM {} WHERE forecast_origin = %s").format(target),
        (cutoff_after,),
    ).rowcount
    inserted = connection.execute(
        sql.SQL("INSERT INTO {} ({}) SELECT {} FROM {}").format(
            target, columns, columns, temp
        )
    ).rowcount

    if inserted != copied_rows:
        raise RuntimeError(
            "Las filas insertadas no concilian con la tabla temporal."
        )
    stored = connection.execute(
        sql.SQL("SELECT COUNT(*) FROM {} WHERE forecast_origin = %s").format(
            target
        ),
        (cutoff_after,),
    ).fetchone()
    if stored is None or int(stored[0]) != copied_rows:
        raise RuntimeError(
            "La cantidad final en pronostico no concilia."
        )

    return int(deleted), int(inserted)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    staging = path.with_name(f".{path.name}.writing_{os.getpid()}")
    staging.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, path)


def main() -> int:
    args = parse_args()
    config = load_smart_retail_config(args.env_file)
    cutoff_after = args.cutoff_after
    cutoff_text = cutoff_after.isoformat()
    correlation_id = args.correlation_id or str(uuid.uuid4())
    load_forecast_publisher_config(config)
    output_directory = (
        config.paths.output_directory / cutoff_text
    ).resolve()
    csv_path, json_path, prediction_payload, expected_rows = (
        validate_prediction_files(
            config.paths.output_directory,
            cutoff_after,
        )
    )

    started = utc_now()
    result_path = output_directory / (
        f"carga_pronostico_{utc_token(started)}.json"
    )
    connection: psycopg.Connection[Any] | None = None
    database = config.database
    transaction_committed = False
    rollback_executed = False
    event_published = False
    event_id: str | None = None
    deleted_rows = 0
    inserted_rows = 0

    try:
        connection = psycopg.connect(
            host=database.host,
            port=database.port,
            dbname=database.database,
            user=database.user,
            password=database.password,
            connect_timeout=database.connect_timeout,
            autocommit=False,
        )
        validate_table_definition(connection, database.schema)
        deleted_rows, inserted_rows = load_forecast(
            connection,
            database.schema,
            csv_path,
            cutoff_after,
            expected_rows,
        )
        connection.commit()
        transaction_committed = True
        committed = utc_now()

        event_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                (
                    f"smart-retail:{correlation_id}:forecast.loaded:"
                    f"{cutoff_text}:{database.schema}.{FORECAST_TABLE}"
                ),
            )
        )
        event = {
            "event_id": event_id,
            "event_type": "forecast.loaded",
            "event_version": 1,
            "occurred_at": utc_text(committed),
            "correlation_id": correlation_id,
            "data": {
                "forecast_origin": cutoff_text,
                "inserted_rows": inserted_rows,
                "deleted_rows": deleted_rows,
                "destination": f"{database.schema}.{FORECAST_TABLE}",
                "output_file": str(csv_path),
                "run_id": prediction_payload.get("run_id"),
                "status": "completed",
            },
        }
        print(
            "Publicando evento RabbitMQ "
            f"event_type=forecast.loaded event_id={event_id} "
            f"correlation_id={correlation_id}"
        )
        publication = publish_forecast_loaded(config, event)
        event_published = True
        completed = utc_now()
        print(
            "Evento RabbitMQ confirmado "
            f"exchange={publication['exchange']} "
            f"queue={publication['queue']} "
            f"routing_key={publication['routing_key']}"
        )

        payload = {
            "project": "Smart Retail",
            "process": "periodic_forecast_database_load",
            "script_revision": SCRIPT_REVISION,
            "status": "SUCCESS",
            "mode": "PRODUCTION",
            "run_id": prediction_payload.get("run_id"),
            "correlation_id": correlation_id,
            "started_utc": utc_text(started),
            "completed_utc": utc_text(completed),
            "cutoff_after": cutoff_text,
            "source": {
                "csv": str(csv_path),
                "json": str(json_path),
                "rows": expected_rows,
            },
            "database": {
                "host": database.host,
                "port": database.port,
                "dbname": database.database,
                "schema": database.schema,
                "table": FORECAST_TABLE,
                "deleted_rows": deleted_rows,
                "inserted_rows": inserted_rows,
                "transaction_committed": True,
            },
            "event": {
                **event,
                "publication": publication,
            },
            "controls": {
                "existing_cutoff_deleted_before_insert": True,
                "row_reconciliation": inserted_rows == expected_rows,
                "database_modified": True,
                "event_published_after_commit": True,
                "publisher_confirmed": True,
                "partial_insert_possible": False,
            },
        }
        atomic_write_json(result_path, payload)
        print(
            f"Pronóstico cargado: {database.schema}.{FORECAST_TABLE}; "
            f"eliminados={deleted_rows}; insertados={inserted_rows}"
        )
        print(f"Resultado JSON: {result_path}")
        return 0

    except Exception as error:
        if connection is not None and not transaction_committed:
            connection.rollback()
            rollback_executed = True
        failure_path = output_directory / (
            f"carga_pronostico_error_{utc_token()}.json"
        )
        atomic_write_json(
            failure_path,
            {
                "project": "Smart Retail",
                "process": "periodic_forecast_database_load",
                "script_revision": SCRIPT_REVISION,
                "status": "FAILED",
                "mode": "PRODUCTION",
                "correlation_id": correlation_id,
                "cutoff_after": cutoff_text,
                "completed_utc": utc_text(),
                "database": {
                    "host": database.host,
                    "port": database.port,
                    "dbname": database.database,
                    "schema": database.schema,
                    "table": FORECAST_TABLE,
                    "deleted_rows": deleted_rows,
                    "inserted_rows": inserted_rows,
                    "transaction_committed": transaction_committed,
                },
                "event": {
                    "event_id": event_id,
                    "event_type": "forecast.loaded",
                    "published": event_published,
                },
                "error": {
                    "type": type(error).__name__,
                    "message": str(error),
                    "traceback": traceback.format_exc(),
                },
                "controls": {
                    "transaction_committed": transaction_committed,
                    "rollback_executed": rollback_executed,
                    "event_published_after_commit": event_published,
                    "partial_insert_possible": False,
                },
            },
        )
        print(f"ERROR: {error}", file=sys.stderr)
        print(f"Resultado de falla: {failure_path}", file=sys.stderr)
        return 1
    finally:
        if connection is not None:
            connection.close()


if __name__ == "__main__":
    sys.exit(main())
