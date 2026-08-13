#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Escucha historical_sales.imported e invoca el proceso periódico."""

from __future__ import annotations

import argparse
import json
import logging
import logging.handlers
import os
import re
import signal
import ssl
import subprocess
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

try:
    import pika
except ImportError:
    pika = None

from smart_retail_postgres_config import (
    SmartRetailConfig,
    load_smart_retail_config,
    required_env_value,
)


SCRIPT_REVISION = "RABBITMQ_HISTORICAL_SALES_LISTENER_V1"
SCRIPT_DIRECTORY = Path(__file__).resolve().parent
ORCHESTRATOR_PATH = SCRIPT_DIRECTORY / "smart_retail_periodic_run.py"
PYTHON_EXECUTABLE = Path(sys.executable).resolve()
EXPECTED_EVENT_TYPE = "historical_sales.imported"
EXPECTED_EVENT_VERSION = 1
EXPECTED_CONTENT_TYPE = "application/json"
RESULT_JSON_PREFIX = "Resultado JSON:"


@dataclass(frozen=True)
class RabbitMQConfig:
    host: str
    port: int
    user: str
    password: str
    virtual_host: str
    exchange: str
    queue: str
    routing_key: str
    tls_enabled: bool
    tls_ca_file: Path | None
    heartbeat: int
    prefetch_count: int
    connection_timeout: int
    blocked_connection_timeout: int
    reconnect_delay_seconds: int
    retry_limit: int
    retry_delay_seconds: int
    process_timeout_seconds: int
    log_max_bytes: int
    log_backup_count: int


@dataclass(frozen=True)
class HistoricalSalesEvent:
    event_id: str
    event_type: str
    event_version: int
    occurred_at: datetime
    correlation_id: str
    fecha: date
    mode: str
    filename: str
    inserted_rows: int
    rejected_rows: int
    destination: str


@dataclass(frozen=True)
class ProcessingResult:
    success: bool
    event: HistoricalSalesEvent
    return_code: int
    controller_result: Path | None
    run_id: str | None
    error: str | None


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_text(value: datetime | None = None) -> str:
    return (value or utc_now()).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Escucha eventos RabbitMQ e invoca Smart Retail 02 -> 03 -> 04."
        )
    )
    parser.add_argument(
        "--production",
        action="store_true",
        required=True,
        help="Confirma expresamente la ejecución del listener en producción.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        help=(
            "Archivo .env obligatorio. Si se omite, se exige .env junto "
            "a los scripts."
        ),
    )
    return parser.parse_args()


def parse_integer(
    values: dict[str, str | None],
    name: str,
    *,
    minimum: int,
    maximum: int | None = None,
) -> int:
    raw = required_env_value(values, name)
    try:
        parsed = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} debe ser un entero.") from error
    if parsed < minimum or (maximum is not None and parsed > maximum):
        limit = (
            f"mayor o igual que {minimum}"
            if maximum is None
            else f"entre {minimum} y {maximum}"
        )
        raise ValueError(f"{name} debe estar {limit}.")
    return parsed


def parse_boolean(values: dict[str, str | None], name: str) -> bool:
    raw = required_env_value(values, name).lower()
    if raw not in {"true", "false"}:
        raise ValueError(f"{name} debe contener true o false.")
    return raw == "true"


def load_rabbitmq_config(shared: SmartRetailConfig) -> RabbitMQConfig:
    values = shared.values
    tls_enabled = parse_boolean(values, "RABBITMQ_TLS_ENABLED")
    tls_ca_file: Path | None = None
    if tls_enabled:
        raw_ca = required_env_value(values, "RABBITMQ_TLS_CA_FILE")
        tls_ca_file = Path(raw_ca).expanduser()
        if not tls_ca_file.is_absolute():
            raise ValueError("RABBITMQ_TLS_CA_FILE debe ser una ruta absoluta.")
        tls_ca_file = tls_ca_file.resolve()
        if not tls_ca_file.is_file():
            raise FileNotFoundError(
                f"No existe RABBITMQ_TLS_CA_FILE: {tls_ca_file}"
            )

    return RabbitMQConfig(
        host=required_env_value(values, "RABBITMQ_HOST"),
        port=parse_integer(
            values, "RABBITMQ_PORT", minimum=1, maximum=65535
        ),
        user=required_env_value(values, "RABBITMQ_USER"),
        password=required_env_value(values, "RABBITMQ_PASSWORD"),
        virtual_host=required_env_value(values, "RABBITMQ_VIRTUAL_HOST"),
        exchange=required_env_value(values, "RABBITMQ_EXCHANGE"),
        queue=required_env_value(values, "RABBITMQ_QUEUE"),
        routing_key=required_env_value(values, "RABBITMQ_ROUTING_KEY"),
        tls_enabled=tls_enabled,
        tls_ca_file=tls_ca_file,
        heartbeat=parse_integer(values, "RABBITMQ_HEARTBEAT", minimum=1),
        prefetch_count=parse_integer(
            values, "RABBITMQ_PREFETCH_COUNT", minimum=1
        ),
        connection_timeout=parse_integer(
            values, "RABBITMQ_CONNECTION_TIMEOUT", minimum=1
        ),
        blocked_connection_timeout=parse_integer(
            values, "RABBITMQ_BLOCKED_CONNECTION_TIMEOUT", minimum=1
        ),
        reconnect_delay_seconds=parse_integer(
            values, "RABBITMQ_RECONNECT_DELAY_SECONDS", minimum=1
        ),
        retry_limit=parse_integer(
            values, "RABBITMQ_RETRY_LIMIT", minimum=0
        ),
        retry_delay_seconds=parse_integer(
            values, "RABBITMQ_RETRY_DELAY_SECONDS", minimum=1
        ),
        process_timeout_seconds=parse_integer(
            values, "RABBITMQ_PROCESS_TIMEOUT_SECONDS", minimum=1
        ),
        log_max_bytes=parse_integer(
            values, "RABBITMQ_LOG_MAX_BYTES", minimum=1024
        ),
        log_backup_count=parse_integer(
            values, "RABBITMQ_LOG_BACKUP_COUNT", minimum=1
        ),
    )


def configure_logging(
    shared: SmartRetailConfig,
    rabbit: RabbitMQConfig,
) -> tuple[logging.Logger, Path]:
    log_directory = shared.paths.output_directory / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / "rabbitmq_listener.log"

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(threadName)s %(message)s"
    )
    file_handler = logging.handlers.RotatingFileHandler(
        log_path,
        maxBytes=rabbit.log_max_bytes,
        backupCount=rabbit.log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger = logging.getLogger("smart_retail.rabbitmq")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger, log_path


def parse_uuid(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} debe ser texto UUID.")
    try:
        parsed = uuid.UUID(value)
    except ValueError as error:
        raise ValueError(f"{label} no es un UUID válido.") from error
    return str(parsed)


def parse_event_timestamp(value: Any) -> datetime:
    if not isinstance(value, str):
        raise ValueError("occurred_at debe ser texto ISO-8601.")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError("occurred_at no es un timestamp válido.") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("occurred_at debe incluir zona horaria.")
    return parsed


def parse_event_date(value: Any) -> date:
    if not isinstance(value, str) or not re.fullmatch(
        r"\d{4}-\d{2}-\d{2}", value
    ):
        raise ValueError("data.fecha debe usar el formato YYYY-MM-DD.")
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise ValueError("data.fecha no es una fecha válida.") from error


def nonnegative_event_integer(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} debe ser un entero no negativo.")
    return value


def validate_event(
    body: bytes,
    *,
    properties: Any,
    exchange: str,
    routing_key: str,
    rabbit: RabbitMQConfig,
    expected_destination: str,
) -> HistoricalSalesEvent:
    if exchange != rabbit.exchange:
        raise ValueError(
            f"Exchange inesperado: {exchange!r}."
        )
    if routing_key != rabbit.routing_key:
        raise ValueError(
            f"Routing key inesperada: {routing_key!r}."
        )
    if properties.content_type != EXPECTED_CONTENT_TYPE:
        raise ValueError(
            "Content-Type debe ser application/json."
        )
    if properties.delivery_mode != 2:
        raise ValueError("El mensaje no está marcado como persistente.")

    try:
        decoded = body.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("El mensaje no utiliza UTF-8.") from error
    try:
        payload = json.loads(decoded)
    except json.JSONDecodeError as error:
        raise ValueError("El cuerpo no contiene JSON válido.") from error
    if not isinstance(payload, dict):
        raise ValueError("El evento debe ser un objeto JSON.")

    event_type = payload.get("event_type")
    if event_type != EXPECTED_EVENT_TYPE:
        raise ValueError(f"event_type inesperado: {event_type!r}.")
    if payload.get("event_version") != EXPECTED_EVENT_VERSION:
        raise ValueError("Solo se admite event_version=1.")

    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError("data debe ser un objeto JSON.")
    mode = data.get("mode")
    if mode != "incremental":
        raise ValueError("Solo se admite data.mode=incremental.")
    filename = data.get("filename")
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("data.filename es obligatorio.")
    destination = data.get("destination")
    if destination != expected_destination:
        raise ValueError(
            f"data.destination debe ser {expected_destination!r}."
        )

    return HistoricalSalesEvent(
        event_id=parse_uuid(payload.get("event_id"), "event_id"),
        event_type=event_type,
        event_version=EXPECTED_EVENT_VERSION,
        occurred_at=parse_event_timestamp(payload.get("occurred_at")),
        correlation_id=parse_uuid(
            payload.get("correlation_id"), "correlation_id"
        ),
        fecha=parse_event_date(data.get("fecha")),
        mode=mode,
        filename=filename.strip(),
        inserted_rows=nonnegative_event_integer(
            data.get("inserted_rows"), "data.inserted_rows"
        ),
        rejected_rows=nonnegative_event_integer(
            data.get("rejected_rows"), "data.rejected_rows"
        ),
        destination=destination,
    )


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    staging = path.with_name(f".{path.name}.writing_{os.getpid()}")
    staging.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, path)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path} no contiene un objeto JSON.")
    return payload


class RabbitMQListener:
    def __init__(
        self,
        shared: SmartRetailConfig,
        rabbit: RabbitMQConfig,
        logger: logging.Logger,
    ) -> None:
        self.shared = shared
        self.rabbit = rabbit
        self.logger = logger
        self.connection: Any | None = None
        self.channel: Any | None = None
        self.stopping = False
        self.stop_event = threading.Event()
        self.executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="smart-retail-worker",
        )
        self.active_future: Future[ProcessingResult] | None = None
        self.future_lock = threading.Lock()
        self.retry_attempts: dict[str, int] = {}
        self.audit_directory = (
            shared.paths.output_directory / "rabbitmq_events"
        )
        self.audit_directory.mkdir(parents=True, exist_ok=True)

    def request_stop(self, reason: str) -> None:
        """Solicita apagado ordenado desde SIGTERM, SIGINT o consola."""
        if self.stopping:
            return
        self.stopping = True
        self.stop_event.set()
        self.logger.info("Apagado ordenado solicitado reason=%s", reason)

        with self.future_lock:
            active_future = self.active_future
        if active_future is not None:
            self.logger.info(
                "Se esperará el proceso periódico activo antes de cerrar "
                "el consumidor RabbitMQ."
            )
            return

        connection = self.connection
        channel = self.channel
        if (
            connection is not None
            and connection.is_open
            and channel is not None
            and channel.is_open
        ):
            try:
                connection.add_callback_threadsafe(channel.stop_consuming)
            except Exception as error:
                self.logger.warning(
                    "No fue posible solicitar stop_consuming: %s", error
                )

    def connection_parameters(self) -> Any:
        credentials = pika.PlainCredentials(
            self.rabbit.user,
            self.rabbit.password,
            erase_on_connect=True,
        )
        ssl_options = None
        if self.rabbit.tls_enabled:
            context = ssl.create_default_context(
                cafile=str(self.rabbit.tls_ca_file)
            )
            context.check_hostname = True
            context.verify_mode = ssl.CERT_REQUIRED
            ssl_options = pika.SSLOptions(context, self.rabbit.host)

        return pika.ConnectionParameters(
            host=self.rabbit.host,
            port=self.rabbit.port,
            virtual_host=self.rabbit.virtual_host,
            credentials=credentials,
            heartbeat=self.rabbit.heartbeat,
            blocked_connection_timeout=(
                self.rabbit.blocked_connection_timeout
            ),
            socket_timeout=self.rabbit.connection_timeout,
            stack_timeout=self.rabbit.connection_timeout * 2,
            connection_attempts=1,
            retry_delay=0,
            ssl_options=ssl_options,
            client_properties={
                "connection_name": "smart-retail-periodic-listener"
            },
        )

    def event_audit_path(self, event: HistoricalSalesEvent) -> Path:
        return self.audit_directory / f"{event.event_id}.json"

    def already_processed(self, event: HistoricalSalesEvent) -> bool:
        path = self.event_audit_path(event)
        if not path.is_file():
            return False
        try:
            payload = load_json(path)
        except Exception as error:
            self.logger.warning(
                "No se pudo leer auditoría previa event_id=%s error=%s",
                event.event_id,
                error,
            )
            return False
        recorded_date = payload.get("cutoff_after")
        if recorded_date != event.fecha.isoformat():
            raise ValueError(
                "event_id ya existe asociado a otra fecha."
            )
        return payload.get("status") == "SUCCESS"

    def write_event_audit(
        self,
        event: HistoricalSalesEvent,
        *,
        status: str,
        attempt: int,
        controller_result: Path | None = None,
        run_id: str | None = None,
        error: str | None = None,
    ) -> None:
        atomic_write_json(
            self.event_audit_path(event),
            {
                "project": "Smart Retail",
                "process": "rabbitmq_historical_sales_listener",
                "script_revision": SCRIPT_REVISION,
                "status": status,
                "event_id": event.event_id,
                "event_type": event.event_type,
                "event_version": event.event_version,
                "correlation_id": event.correlation_id,
                "occurred_at": event.occurred_at.isoformat(),
                "cutoff_after": event.fecha.isoformat(),
                "mode": event.mode,
                "filename": event.filename,
                "inserted_rows": event.inserted_rows,
                "rejected_rows": event.rejected_rows,
                "destination": event.destination,
                "attempt": attempt,
                "controller_result": (
                    str(controller_result) if controller_result else None
                ),
                "run_id": run_id,
                "error": error,
                "updated_utc": utc_text(),
            },
        )

    def on_message(
        self,
        channel: Any,
        method: Any,
        properties: Any,
        body: bytes,
    ) -> None:
        self.logger.info(
            "Comunicación recibida desde RabbitMQ exchange=%s "
            "routing_key=%s delivery_tag=%s redelivered=%s bytes=%s",
            method.exchange,
            method.routing_key,
            method.delivery_tag,
            method.redelivered,
            len(body),
        )

        expected_destination = (
            f"{self.shared.database.schema}.lacteos_ventas_historicas"
        )
        try:
            event = validate_event(
                body,
                properties=properties,
                exchange=method.exchange,
                routing_key=method.routing_key,
                rabbit=self.rabbit,
                expected_destination=expected_destination,
            )
            self.logger.info(
                "Evento válido event_id=%s correlation_id=%s fecha=%s "
                "inserted_rows=%s rejected_rows=%s filename=%s",
                event.event_id,
                event.correlation_id,
                event.fecha.isoformat(),
                event.inserted_rows,
                event.rejected_rows,
                event.filename,
            )
            if event.rejected_rows > 0:
                self.logger.warning(
                    "El evento informa filas rechazadas event_id=%s "
                    "rejected_rows=%s; se continuará el procesamiento",
                    event.event_id,
                    event.rejected_rows,
                )
            if self.already_processed(event):
                self.logger.info(
                    "Evento duplicado ya procesado; se confirma sin "
                    "repetir event_id=%s",
                    event.event_id,
                )
                channel.basic_ack(delivery_tag=method.delivery_tag)
                return
        except Exception as error:
            self.logger.error(
                "Mensaje rechazado permanentemente delivery_tag=%s "
                "error=%s",
                method.delivery_tag,
                error,
            )
            channel.basic_reject(
                delivery_tag=method.delivery_tag,
                requeue=False,
            )
            return

        attempt = self.retry_attempts.get(event.event_id, 0) + 1
        self.logger.info(
            "Invocando proceso periódico event_id=%s cutoff_after=%s "
            "attempt=%s",
            event.event_id,
            event.fecha.isoformat(),
            attempt,
        )
        self.write_event_audit(event, status="STARTED", attempt=attempt)
        future = self.executor.submit(self.process_event, event, attempt)
        with self.future_lock:
            self.active_future = future
        future.add_done_callback(
            partial(
                self.processing_completed,
                channel=channel,
                delivery_tag=method.delivery_tag,
            )
        )

    def process_event(
        self,
        event: HistoricalSalesEvent,
        attempt: int,
    ) -> ProcessingResult:
        command = [
            str(PYTHON_EXECUTABLE),
            str(ORCHESTRATOR_PATH),
            "--production",
            "--env-file",
            str(self.shared.database.env_file),
            "--cutoff-after",
            event.fecha.isoformat(),
            "--correlation-id",
            event.correlation_id,
        ]
        environment = os.environ.copy()
        environment["PYTHONUNBUFFERED"] = "1"
        environment["PYTHONIOENCODING"] = "utf-8"
        environment["SMARTRETAIL_ENV_FILE"] = str(
            self.shared.database.env_file
        )

        try:
            process = subprocess.Popen(
                command,
                cwd=str(SCRIPT_DIRECTORY),
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
            )
            try:
                output, _ = process.communicate(
                    timeout=self.rabbit.process_timeout_seconds
                )
            except subprocess.TimeoutExpired as error:
                process.terminate()
                try:
                    output, _ = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    output, _ = process.communicate()
                raise TimeoutError(
                    "smart_retail_periodic_run.py superó el timeout "
                    f"de {self.rabbit.process_timeout_seconds} segundos."
                ) from error

            for line in output.splitlines():
                self.logger.info(
                    "Orquestador event_id=%s | %s",
                    event.event_id,
                    line,
                )
            if process.returncode != 0:
                raise RuntimeError(
                    "smart_retail_periodic_run.py terminó con código "
                    f"{process.returncode}."
                )

            matches = [
                line[len(RESULT_JSON_PREFIX) :].strip()
                for line in output.splitlines()
                if line.startswith(RESULT_JSON_PREFIX)
            ]
            if len(matches) != 1:
                raise ValueError(
                    "El orquestador no informó exactamente un Resultado JSON."
                )
            result_path = Path(matches[0]).expanduser().resolve()
            controller_payload = load_json(result_path)
            if controller_payload.get("status") != "SUCCESS":
                raise ValueError(
                    "El JSON del orquestador no informa status SUCCESS."
                )
            if controller_payload.get("cutoff_after") != event.fecha.isoformat():
                raise ValueError(
                    "El cutoff_after del orquestador no coincide."
                )
            if controller_payload.get("correlation_id") != event.correlation_id:
                raise ValueError(
                    "El correlation_id del orquestador no coincide."
                )
            run_id = controller_payload.get("run_id")
            if not isinstance(run_id, str) or not run_id:
                raise ValueError("El orquestador no informó run_id.")

            self.write_event_audit(
                event,
                status="SUCCESS",
                attempt=attempt,
                controller_result=result_path,
                run_id=run_id,
            )
            return ProcessingResult(
                success=True,
                event=event,
                return_code=process.returncode,
                controller_result=result_path,
                run_id=run_id,
                error=None,
            )
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            self.logger.error(
                "Falló procesamiento event_id=%s attempt=%s error=%s\n%s",
                event.event_id,
                attempt,
                detail,
                traceback.format_exc(),
            )
            self.write_event_audit(
                event,
                status="FAILED",
                attempt=attempt,
                error=detail,
            )
            return ProcessingResult(
                success=False,
                event=event,
                return_code=-1,
                controller_result=None,
                run_id=None,
                error=detail,
            )

    def processing_completed(
        self,
        future: Future[ProcessingResult],
        *,
        channel: Any,
        delivery_tag: int,
    ) -> None:
        try:
            result = future.result()
        except Exception as error:
            self.logger.critical(
                "Error no controlado en worker delivery_tag=%s error=%s",
                delivery_tag,
                error,
            )
            with self.future_lock:
                self.active_future = None
            return

        if not result.success:
            attempts = self.retry_attempts.get(result.event.event_id, 0) + 1
            self.retry_attempts[result.event.event_id] = attempts
            if attempts <= self.rabbit.retry_limit:
                self.logger.warning(
                    "Reintento programado event_id=%s intento_fallido=%s "
                    "espera_segundos=%s",
                    result.event.event_id,
                    attempts,
                    self.rabbit.retry_delay_seconds,
                )
                time.sleep(self.rabbit.retry_delay_seconds)

        callback = partial(
            self.finish_delivery,
            channel=channel,
            delivery_tag=delivery_tag,
            result=result,
        )
        try:
            if self.connection is None or self.connection.is_closed:
                raise RuntimeError("La conexión RabbitMQ ya está cerrada.")
            self.connection.add_callback_threadsafe(callback)
        except Exception as error:
            self.logger.warning(
                "No fue posible confirmar el mensaje; RabbitMQ podrá "
                "reentregarlo event_id=%s error=%s",
                result.event.event_id,
                error,
            )
        finally:
            with self.future_lock:
                self.active_future = None

    def finish_delivery(
        self,
        *,
        channel: Any,
        delivery_tag: int,
        result: ProcessingResult,
    ) -> None:
        if channel.is_closed:
            self.logger.warning(
                "Canal cerrado antes de confirmar event_id=%s",
                result.event.event_id,
            )
            return
        if result.success:
            channel.basic_ack(delivery_tag=delivery_tag)
            self.retry_attempts.pop(result.event.event_id, None)
            self.logger.info(
                "Mensaje confirmado ACK event_id=%s run_id=%s "
                "controller_result=%s",
                result.event.event_id,
                result.run_id,
                result.controller_result,
            )
            if self.stopping:
                channel.stop_consuming()
            return

        attempts = self.retry_attempts.get(result.event.event_id, 1)
        if attempts <= self.rabbit.retry_limit:
            channel.basic_nack(delivery_tag=delivery_tag, requeue=True)
            self.logger.warning(
                "Mensaje NACK con requeue event_id=%s intento_fallido=%s",
                result.event.event_id,
                attempts,
            )
        else:
            channel.basic_reject(delivery_tag=delivery_tag, requeue=False)
            self.logger.error(
                "Mensaje rechazado sin requeue tras agotar reintentos "
                "event_id=%s intentos_fallidos=%s",
                result.event.event_id,
                attempts,
            )
        if self.stopping:
            channel.stop_consuming()

    def wait_for_active_worker(self) -> None:
        with self.future_lock:
            future = self.active_future
        if future is not None and not future.done():
            self.logger.info(
                "Esperando finalización del proceso periódico activo."
            )
            future.result()

    def consume_once(self) -> None:
        self.connection = pika.BlockingConnection(
            self.connection_parameters()
        )
        self.channel = self.connection.channel()
        self.channel.queue_declare(
            queue=self.rabbit.queue,
            passive=True,
        )
        self.channel.basic_qos(
            prefetch_count=self.rabbit.prefetch_count
        )
        self.channel.basic_consume(
            queue=self.rabbit.queue,
            on_message_callback=self.on_message,
            auto_ack=False,
        )
        self.logger.info(
            "Conexión RabbitMQ establecida host=%s port=%s vhost=%s "
            "queue=%s exchange=%s routing_key=%s TLS=%s",
            self.rabbit.host,
            self.rabbit.port,
            self.rabbit.virtual_host,
            self.rabbit.queue,
            self.rabbit.exchange,
            self.rabbit.routing_key,
            self.rabbit.tls_enabled,
        )
        self.logger.info(
            "Esperando comunicación RabbitMQ para event_type=%s",
            EXPECTED_EVENT_TYPE,
        )
        self.channel.start_consuming()

    def run(self) -> int:
        while not self.stopping:
            try:
                self.consume_once()
            except KeyboardInterrupt:
                self.request_stop("KeyboardInterrupt")
            except Exception as error:
                self.logger.error(
                    "Conexión/consumo RabbitMQ interrumpido error=%s\n%s",
                    error,
                    traceback.format_exc(),
                )
                self.wait_for_active_worker()
                if not self.stopping:
                    self.logger.info(
                        "Reconexión RabbitMQ en %s segundos.",
                        self.rabbit.reconnect_delay_seconds,
                    )
                    self.stop_event.wait(
                        self.rabbit.reconnect_delay_seconds
                    )
            finally:
                if self.connection is not None and self.connection.is_open:
                    try:
                        self.connection.close()
                    except Exception as error:
                        self.logger.warning(
                            "Error al cerrar conexión RabbitMQ: %s", error
                        )
                self.connection = None
                self.channel = None

        self.wait_for_active_worker()
        self.executor.shutdown(wait=True, cancel_futures=False)
        self.logger.info("Listener RabbitMQ detenido correctamente.")
        return 0


def main() -> int:
    args = parse_args()
    if pika is None:
        print(
            "ERROR: Falta la dependencia pika. Instálela con: "
            "pip install -r requirements-rabbitmq.txt",
            file=sys.stderr,
        )
        return 2

    try:
        shared = load_smart_retail_config(args.env_file)
        rabbit = load_rabbitmq_config(shared)
        logger, log_path = configure_logging(shared, rabbit)
        if not ORCHESTRATOR_PATH.is_file():
            raise FileNotFoundError(
                f"No existe el orquestador: {ORCHESTRATOR_PATH}"
            )
        compile(
            ORCHESTRATOR_PATH.read_text(encoding="utf-8"),
            str(ORCHESTRATOR_PATH),
            "exec",
        )
        logger.info(
            "Listener RabbitMQ iniciando revision=%s python=%s log=%s",
            SCRIPT_REVISION,
            PYTHON_EXECUTABLE,
            log_path,
        )
        listener = RabbitMQListener(shared, rabbit, logger)

        def handle_signal(signum: int, _frame: Any) -> None:
            try:
                reason = signal.Signals(signum).name
            except ValueError:
                reason = str(signum)
            listener.request_stop(reason)

        signal.signal(signal.SIGTERM, handle_signal)
        signal.signal(signal.SIGINT, handle_signal)
        return listener.run()
    except Exception as error:
        print(f"ERROR DE CONFIGURACIÓN: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
