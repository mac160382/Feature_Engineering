#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Punto único de entrada para el proceso periódico 02 -> 03 -> 04."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import traceback
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from smart_retail_postgres_config import load_smart_retail_config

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
                        "Otra ejecución mantiene el bloqueo."
                    ) from error
                raise

    fcntl = _WindowsFcntl()


SCRIPT_REVISION = "PERIODIC_ORCHESTRATOR_02_03_04_V2"
SCRIPT_DIRECTORY = Path(__file__).resolve().parent
PYTHON_EXECUTABLE = Path(sys.executable).resolve()

SCRIPT_02 = SCRIPT_DIRECTORY / (
    "smart_retail_periodic_02_build_forecast_input_portable.py"
)
SCRIPT_03 = SCRIPT_DIRECTORY / (
    "smart_retail_periodic_03_predict_and_publish_portable.py"
)
SCRIPT_04 = SCRIPT_DIRECTORY / (
    "smart_retail_periodic_04_load_forecast.py"
)

RESULT_JSON_PREFIX = "Resultado JSON:"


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
            "Ejecuta en orden los procesos 02, 03 y 04 de Smart Retail."
        )
    )
    parser.add_argument(
        "--production",
        action="store_true",
        required=True,
        help="Confirma expresamente la ejecución completa en producción.",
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
        help="Fecha de corte obligatoria en formato YYYY-MM-DD.",
    )
    parser.add_argument(
        "--correlation-id",
        type=parse_uuid,
        help=(
            "UUID del evento que originó la ejecución. Si se omite, "
            "se genera uno nuevo."
        ),
    )
    return parser.parse_args()


def normalize_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"No se encontró {label}: {path}")
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} no contiene un objeto JSON.")
    return payload


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    staging = path.with_name(f".{path.name}.writing_{os.getpid()}")
    staging.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, path)


def atomic_write_text(path: Path, lines: list[str]) -> None:
    staging = path.with_name(f".{path.name}.writing_{os.getpid()}")
    staging.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(staging, path)


def validate_scripts() -> dict[str, dict[str, str]]:
    if not PYTHON_EXECUTABLE.is_file():
        raise FileNotFoundError(
            f"No existe el intérprete Python: {PYTHON_EXECUTABLE}"
        )

    summary: dict[str, dict[str, str]] = {}
    for script in (SCRIPT_02, SCRIPT_03, SCRIPT_04):
        if not script.is_file():
            raise FileNotFoundError(f"No existe el script: {script}")
        source = script.read_text(encoding="utf-8")
        compile(source, str(script), "exec")
        summary[script.name] = {
            "path": str(script),
            "syntax": "VALID",
        }
    return summary


def acquire_lock(output_directory: Path) -> tuple[Any, Path]:
    lock_path = output_directory / ".smart_retail_periodic_run.lock"
    handle = lock_path.open("a+", encoding="utf-8")
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(" ")
        handle.flush()

    try:
        fcntl.flock(
            handle.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB,
        )
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(
            "Ya existe una ejecución para el mismo cutoff_after."
        ) from error

    handle.seek(0)
    handle.truncate()
    handle.write(
        f"pid={os.getpid()}\nstarted_utc={utc_text()}\n"
    )
    handle.flush()
    os.fsync(handle.fileno())
    return handle, lock_path


def release_lock(handle: Any | None) -> None:
    if handle is None:
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


def result_json_from_lines(lines: list[str]) -> Path:
    matches = [
        line[len(RESULT_JSON_PREFIX) :].strip()
        for line in lines
        if line.startswith(RESULT_JSON_PREFIX)
    ]
    if len(matches) != 1 or not matches[0]:
        raise ValueError(
            "El proceso hijo no informó exactamente un Resultado JSON."
        )
    return normalize_path(matches[0])


def run_child(
    *,
    step: int,
    name: str,
    command: list[str],
    environment: dict[str, str],
    log_path: Path,
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    started = utc_now()
    captured: list[str] = []

    with log_path.open("w", encoding="utf-8") as log_handle:
        log_handle.write(f"Paso: {step}\nNombre: {name}\n")
        log_handle.write(f"Inicio UTC: {utc_text(started)}\n")
        log_handle.write(
            "Comando: " + " ".join(command) + "\n\n"
        )
        log_handle.flush()

        process = subprocess.Popen(
            command,
            cwd=str(SCRIPT_DIRECTORY),
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            shell=False,
        )
        assert process.stdout is not None
        try:
            for raw_line in process.stdout:
                line = raw_line.rstrip("\r\n")
                captured.append(line)
                print(f"[{step:02d}] {line}", flush=True)
                log_handle.write(line + "\n")
            return_code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        completed = utc_now()
        log_handle.write(f"\nFin UTC: {utc_text(completed)}\n")
        log_handle.write(f"Código de salida: {return_code}\n")

    if return_code != 0:
        raise RuntimeError(
            f"Paso {step} ({name}) terminó con código {return_code}. "
            f"Consulte {log_path}."
        )

    result_path = result_json_from_lines(captured)
    payload = load_json(result_path, f"resultado del paso {step}")
    if payload.get("status") != "SUCCESS":
        raise ValueError(
            f"Paso {step}: el JSON no informa status SUCCESS."
        )

    return result_path, payload, {
        "step": step,
        "name": name,
        "status": "SUCCESS",
        "started_utc": utc_text(started),
        "completed_utc": utc_text(completed),
        "return_code": return_code,
        "log_path": str(log_path),
        "result_json": str(result_path),
    }


def validate_step_02(
    payload: dict[str, Any],
    *,
    run_id: str,
    cutoff_text: str,
    output_directory: Path,
) -> dict[str, Any]:
    if payload.get("mode") != "PRODUCTION":
        raise ValueError("Paso 02: modo distinto de PRODUCTION.")
    if payload.get("run_id") != run_id:
        raise ValueError("Paso 02: run_id inesperado.")

    group = payload.get("result_group", {})
    forecast = payload.get("forecast_input", {})
    if group.get("cutoff_after") != cutoff_text:
        raise ValueError("Paso 02: result_group.cutoff_after no coincide.")
    if normalize_path(group.get("directory", "")) != output_directory:
        raise ValueError("Paso 02: directorio de resultados inesperado.")
    if forecast.get("cutoff_after") != cutoff_text:
        raise ValueError("Paso 02: forecast_input.cutoff_after no coincide.")
    if forecast.get("forecast_origin") != cutoff_text:
        raise ValueError("Paso 02: forecast_origin no coincide.")
    if forecast.get("run_id") != run_id:
        raise ValueError("Paso 02: forecast_input.run_id no coincide.")

    csv_path = normalize_path(forecast.get("path", ""))
    expected_csv = output_directory / "inferencia.csv"
    if csv_path != expected_csv or not csv_path.is_file():
        raise ValueError("Paso 02: no se publicó inferencia.csv estándar.")

    rows = int(forecast.get("rows", 0))
    series = int(forecast.get("series", 0))
    if rows <= 0 or series <= 0 or rows != series * 7:
        raise ValueError("Paso 02: filas no concilian con series × 7.")
    if forecast.get("horizons") != list(range(1, 8)):
        raise ValueError("Paso 02: horizontes incompletos.")

    return {
        "run_id": run_id,
        "cutoff_after": cutoff_text,
        "path": str(csv_path),
        "rows": rows,
        "series": series,
        "target_date_min": str(forecast.get("target_date_min")),
        "target_date_max": str(forecast.get("target_date_max")),
    }


def validate_step_03(
    payload: dict[str, Any],
    *,
    step_02: dict[str, Any],
    output_directory: Path,
) -> dict[str, Any]:
    if payload.get("mode") != "PRODUCTION":
        raise ValueError("Paso 03: modo distinto de PRODUCTION.")
    if payload.get("run_id") != step_02["run_id"]:
        raise ValueError("Paso 03: run_id distinto al paso 02.")

    group = payload.get("result_group", {})
    input_summary = payload.get("input", {})
    predictions = payload.get("predictions", {})
    controls = payload.get("controls", {})
    if group.get("cutoff_after") != step_02["cutoff_after"]:
        raise ValueError("Paso 03: cutoff_after distinto al paso 02.")
    if normalize_path(group.get("directory", "")) != output_directory:
        raise ValueError("Paso 03: directorio de resultados inesperado.")
    if input_summary.get("cutoff_after") != step_02["cutoff_after"]:
        raise ValueError("Paso 03: cutoff_after de entrada no coincide.")
    if normalize_path(input_summary.get("path", "")) != normalize_path(
        step_02["path"]
    ):
        raise ValueError("Paso 03: no utilizó la inferencia del paso 02.")

    csv_path = normalize_path(predictions.get("path", ""))
    expected_csv = output_directory / "prediccion.csv"
    if csv_path != expected_csv or not csv_path.is_file():
        raise ValueError("Paso 03: no se publicó prediccion.csv estándar.")
    rows = int(predictions.get("rows", 0))
    if rows != step_02["rows"]:
        raise ValueError("Paso 03: filas distintas al paso 02.")
    if int(predictions.get("series", 0)) != step_02["series"]:
        raise ValueError("Paso 03: series distintas al paso 02.")
    if predictions.get("deterministic_control") != "EXACT_MATCH":
        raise ValueError("Paso 03: control determinista no aprobado.")
    if controls.get("standardized_input_paths_used") is not True:
        raise ValueError("Paso 03: no utilizó rutas estándar.")

    return {
        "run_id": step_02["run_id"],
        "cutoff_after": step_02["cutoff_after"],
        "path": str(csv_path),
        "rows": rows,
        "series": step_02["series"],
        "target_date_min": str(predictions.get("target_date_min")),
        "target_date_max": str(predictions.get("target_date_max")),
    }


def validate_step_04(
    payload: dict[str, Any],
    *,
    step_03: dict[str, Any],
    correlation_id: str,
) -> dict[str, Any]:
    if payload.get("mode") != "PRODUCTION":
        raise ValueError("Paso 04: modo distinto de PRODUCTION.")
    if payload.get("run_id") != step_03["run_id"]:
        raise ValueError("Paso 04: run_id distinto al paso 03.")
    if payload.get("cutoff_after") != step_03["cutoff_after"]:
        raise ValueError("Paso 04: cutoff_after distinto al paso 03.")
    if payload.get("correlation_id") != correlation_id:
        raise ValueError("Paso 04: correlation_id no coincide.")

    source = payload.get("source", {})
    database = payload.get("database", {})
    event = payload.get("event", {})
    event_data = event.get("data", {})
    publication = event.get("publication", {})
    controls = payload.get("controls", {})
    if normalize_path(source.get("csv", "")) != normalize_path(
        step_03["path"]
    ):
        raise ValueError("Paso 04: no utilizó prediccion.csv del paso 03.")
    if int(source.get("rows", 0)) != step_03["rows"]:
        raise ValueError("Paso 04: filas de origen no coinciden.")
    if int(database.get("inserted_rows", -1)) != step_03["rows"]:
        raise ValueError("Paso 04: filas insertadas no coinciden.")
    if database.get("transaction_committed") is not True:
        raise ValueError("Paso 04: la transacción no fue confirmada.")
    if controls.get("row_reconciliation") is not True:
        raise ValueError("Paso 04: conciliación de filas no aprobada.")
    if controls.get("database_modified") is not True:
        raise ValueError("Paso 04: no confirmó modificación de PostgreSQL.")
    if event.get("event_type") != "forecast.loaded":
        raise ValueError("Paso 04: event_type distinto de forecast.loaded.")
    if event.get("event_version") != 1:
        raise ValueError("Paso 04: versión del evento distinta de 1.")
    if event.get("correlation_id") != correlation_id:
        raise ValueError("Paso 04: correlación del evento no coincide.")
    if event_data.get("forecast_origin") != step_03["cutoff_after"]:
        raise ValueError("Paso 04: forecast_origin del evento no coincide.")
    if int(event_data.get("inserted_rows", -1)) != step_03["rows"]:
        raise ValueError("Paso 04: filas del evento no coinciden.")
    if publication.get("confirmed") is not True:
        raise ValueError("Paso 04: RabbitMQ no confirmó el evento.")
    if controls.get("event_published_after_commit") is not True:
        raise ValueError("Paso 04: el evento no se publicó después del COMMIT.")
    if controls.get("publisher_confirmed") is not True:
        raise ValueError("Paso 04: publisher confirms no fue aprobado.")
    if controls.get("partial_insert_possible") is not False:
        raise ValueError("Paso 04: no confirmó atomicidad.")

    return {
        "run_id": step_03["run_id"],
        "cutoff_after": step_03["cutoff_after"],
        "schema": str(database.get("schema")),
        "table": str(database.get("table")),
        "deleted_rows": int(database.get("deleted_rows", 0)),
        "inserted_rows": int(database.get("inserted_rows", 0)),
        "transaction_committed": True,
        "event_id": str(event.get("event_id")),
        "correlation_id": correlation_id,
        "event_type": "forecast.loaded",
        "event_exchange": str(publication.get("exchange")),
        "event_queue": str(publication.get("queue")),
        "event_routing_key": str(publication.get("routing_key")),
        "publisher_confirmed": True,
    }


def main() -> int:
    args = parse_args()
    config = load_smart_retail_config(args.env_file)
    scripts = validate_scripts()
    cutoff_text = args.cutoff_after.isoformat()
    run_started = utc_now()
    run_id = utc_token(run_started)
    correlation_id = args.correlation_id or str(uuid.uuid4())

    output_directory = (
        config.paths.output_directory / cutoff_text
    ).resolve()
    log_directory = output_directory / "logs"
    output_directory.mkdir(parents=True, exist_ok=True)
    log_directory.mkdir(parents=True, exist_ok=True)

    result_json = output_directory / f"ejecucion_periodica_{run_id}.json"
    result_txt = output_directory / f"ejecucion_periodica_{run_id}.txt"
    step_logs = {
        step: log_directory / f"{run_id}_paso_{step:02d}.log"
        for step in (2, 3, 4)
    }

    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["SMARTRETAIL_ENV_FILE"] = str(
        config.database.env_file
    )

    base_command = [
        str(PYTHON_EXECUTABLE),
    ]
    common_arguments = [
        "--production",
        "--env-file",
        str(config.database.env_file),
        "--cutoff-after",
        cutoff_text,
    ]
    steps: list[dict[str, Any]] = []
    lock_handle = None

    started_payload = {
        "project": "Smart Retail",
        "process": "periodic_orchestrator_02_03_04",
        "script_revision": SCRIPT_REVISION,
        "run_id": run_id,
        "correlation_id": correlation_id,
        "mode": "PRODUCTION",
        "status": "STARTED",
        "started_utc": utc_text(run_started),
        "cutoff_after": cutoff_text,
        "output_directory": str(output_directory),
        "python": str(PYTHON_EXECUTABLE),
        "scripts": scripts,
        "steps": [],
    }
    atomic_write_json(result_json, started_payload)

    try:
        lock_handle, lock_path = acquire_lock(output_directory)

        _, payload_02, summary_02 = run_child(
            step=2,
            name="Construir inferencia",
            command=(
                base_command
                + [str(SCRIPT_02)]
                + common_arguments
                + ["--run-id", run_id]
            ),
            environment=environment,
            log_path=step_logs[2],
        )
        result_02 = validate_step_02(
            payload_02,
            run_id=run_id,
            cutoff_text=cutoff_text,
            output_directory=output_directory,
        )
        summary_02["validated_result"] = result_02
        steps.append(summary_02)

        _, payload_03, summary_03 = run_child(
            step=3,
            name="Predecir y publicar",
            command=base_command + [str(SCRIPT_03)] + common_arguments,
            environment=environment,
            log_path=step_logs[3],
        )
        result_03 = validate_step_03(
            payload_03,
            step_02=result_02,
            output_directory=output_directory,
        )
        summary_03["validated_result"] = result_03
        steps.append(summary_03)

        _, payload_04, summary_04 = run_child(
            step=4,
            name="Cargar pronóstico en PostgreSQL",
            command=(
                base_command
                + [str(SCRIPT_04)]
                + common_arguments
                + ["--correlation-id", correlation_id]
            ),
            environment=environment,
            log_path=step_logs[4],
        )
        result_04 = validate_step_04(
            payload_04,
            step_03=result_03,
            correlation_id=correlation_id,
        )
        summary_04["validated_result"] = result_04
        steps.append(summary_04)

        completed = utc_now()
        final_payload = {
            **started_payload,
            "status": "SUCCESS",
            "completed_utc": utc_text(completed),
            "controller_lock": str(lock_path),
            "steps": steps,
            "result": {
                "forecast_origin": cutoff_text,
                "target_date_min": result_03["target_date_min"],
                "target_date_max": result_03["target_date_max"],
                "inference_rows": result_02["rows"],
                "prediction_rows": result_03["rows"],
                "prediction_path": result_03["path"],
                "database_schema": result_04["schema"],
                "database_table": result_04["table"],
                "deleted_rows": result_04["deleted_rows"],
                "inserted_rows": result_04["inserted_rows"],
                "event_id": result_04["event_id"],
                "event_type": result_04["event_type"],
                "event_exchange": result_04["event_exchange"],
                "event_queue": result_04["event_queue"],
                "event_routing_key": result_04["event_routing_key"],
            },
            "controls": {
                "steps_executed_in_order": True,
                "stopped_on_error": True,
                "same_run_id": True,
                "same_cutoff_after": True,
                "database_transaction_committed": True,
                "forecast_loaded_event_confirmed": True,
                "partial_insert_possible": False,
            },
        }
        atomic_write_json(result_json, final_payload)
        lines = [
            "SMART RETAIL — EJECUCIÓN PERIÓDICA",
            f"Run ID: {run_id}",
            "Modo: PRODUCTION",
            f"Cutoff after: {cutoff_text}",
            f"Inicio UTC: {utc_text(run_started)}",
            f"Fin UTC: {utc_text(completed)}",
            "Paso 02: SUCCESS",
            "Paso 03: SUCCESS",
            "Paso 04: SUCCESS",
            f"Filas de inferencia: {result_02['rows']}",
            f"Predicciones: {result_03['rows']}",
            f"Registros eliminados: {result_04['deleted_rows']}",
            f"Registros insertados: {result_04['inserted_rows']}",
            "Transacción PostgreSQL: COMMIT",
            f"Evento RabbitMQ: {result_04['event_type']}",
            f"Event ID: {result_04['event_id']}",
            f"Correlation ID: {correlation_id}",
            "Publisher confirm: SUCCESS",
            "Status: SUCCESS",
            f"Resultado JSON: {result_json}",
        ]
        atomic_write_text(result_txt, lines)
        print("\n".join(lines))
        print(f"Resultado TXT: {result_txt}")
        return 0

    except Exception as error:
        completed = utc_now()
        failure_payload = {
            **started_payload,
            "status": "FAILED",
            "completed_utc": utc_text(completed),
            "steps": steps,
            "error": {
                "type": type(error).__name__,
                "message": str(error),
                "traceback": traceback.format_exc(),
            },
            "controls": {
                "next_step_executed_after_failure": False,
                "partial_insert_possible": False,
            },
        }
        atomic_write_json(result_json, failure_payload)
        failure_lines = [
            "SMART RETAIL — EJECUCIÓN PERIÓDICA",
            f"Run ID: {run_id}",
            f"Cutoff after: {cutoff_text}",
            f"ERROR: {error}",
            "Status: FAILED",
            f"Resultado JSON: {result_json}",
        ]
        atomic_write_text(result_txt, failure_lines)
        print("\n".join(failure_lines), file=sys.stderr)
        print(f"Resultado TXT: {result_txt}", file=sys.stderr)
        return 1
    finally:
        release_lock(lock_handle)


if __name__ == "__main__":
    sys.exit(main())
