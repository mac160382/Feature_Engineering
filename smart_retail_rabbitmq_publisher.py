#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publicador confirmado de eventos forecast.loaded para Smart Retail."""

from __future__ import annotations

import json
import ssl
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import pika
except ImportError:
    pika = None

from smart_retail_postgres_config import (
    SmartRetailConfig,
    required_env_value,
)


@dataclass(frozen=True)
class ForecastPublisherConfig:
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
    connection_timeout: int
    blocked_connection_timeout: int
    retry_limit: int
    retry_delay_seconds: int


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


def load_forecast_publisher_config(
    shared: SmartRetailConfig,
) -> ForecastPublisherConfig:
    values = shared.values
    tls_enabled = parse_boolean(values, "RABBITMQ_TLS_ENABLED")
    tls_ca_file: Path | None = None
    if tls_enabled:
        raw_ca = required_env_value(values, "RABBITMQ_TLS_CA_FILE")
        tls_ca_file = Path(raw_ca).expanduser()
        if not tls_ca_file.is_absolute():
            raise ValueError(
                "RABBITMQ_TLS_CA_FILE debe ser una ruta absoluta."
            )
        tls_ca_file = tls_ca_file.resolve()
        if not tls_ca_file.is_file():
            raise FileNotFoundError(
                f"No existe RABBITMQ_TLS_CA_FILE: {tls_ca_file}"
            )

    return ForecastPublisherConfig(
        host=required_env_value(values, "RABBITMQ_HOST"),
        port=parse_integer(
            values, "RABBITMQ_PORT", minimum=1, maximum=65535
        ),
        user=required_env_value(values, "RABBITMQ_USER"),
        password=required_env_value(values, "RABBITMQ_PASSWORD"),
        virtual_host=required_env_value(values, "RABBITMQ_VIRTUAL_HOST"),
        exchange=required_env_value(values, "RABBITMQ_EXCHANGE"),
        queue=required_env_value(values, "RABBITMQ_FORECAST_QUEUE"),
        routing_key=required_env_value(
            values, "RABBITMQ_FORECAST_ROUTING_KEY"
        ),
        tls_enabled=tls_enabled,
        tls_ca_file=tls_ca_file,
        heartbeat=parse_integer(
            values, "RABBITMQ_HEARTBEAT", minimum=1
        ),
        connection_timeout=parse_integer(
            values, "RABBITMQ_CONNECTION_TIMEOUT", minimum=1
        ),
        blocked_connection_timeout=parse_integer(
            values, "RABBITMQ_BLOCKED_CONNECTION_TIMEOUT", minimum=1
        ),
        retry_limit=parse_integer(
            values, "RABBITMQ_PUBLISH_RETRY_LIMIT", minimum=0
        ),
        retry_delay_seconds=parse_integer(
            values, "RABBITMQ_PUBLISH_RETRY_DELAY_SECONDS", minimum=1
        ),
    )


def connection_parameters(config: ForecastPublisherConfig) -> Any:
    credentials = pika.PlainCredentials(
        config.user,
        config.password,
        erase_on_connect=True,
    )
    ssl_options = None
    if config.tls_enabled:
        context = ssl.create_default_context(
            cafile=str(config.tls_ca_file)
        )
        context.check_hostname = True
        context.verify_mode = ssl.CERT_REQUIRED
        ssl_options = pika.SSLOptions(context, config.host)

    return pika.ConnectionParameters(
        host=config.host,
        port=config.port,
        virtual_host=config.virtual_host,
        credentials=credentials,
        heartbeat=config.heartbeat,
        blocked_connection_timeout=config.blocked_connection_timeout,
        socket_timeout=config.connection_timeout,
        stack_timeout=config.connection_timeout * 2,
        connection_attempts=1,
        retry_delay=0,
        ssl_options=ssl_options,
        client_properties={
            "connection_name": "smart-retail-forecast-publisher"
        },
    )


def publish_forecast_loaded(
    shared: SmartRetailConfig,
    event: dict[str, Any],
) -> dict[str, Any]:
    """Publica un evento persistente y exige confirmación del broker."""
    if pika is None:
        raise RuntimeError(
            "Se requiere pika para publicar en RabbitMQ. "
            "Instálelo con: pip install -r requirements-rabbitmq.txt"
        )

    config = load_forecast_publisher_config(shared)
    body = json.dumps(
        event,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    total_attempts = config.retry_limit + 1
    last_error: Exception | None = None

    for attempt in range(1, total_attempts + 1):
        connection = None
        try:
            print(
                "Intento de publicación RabbitMQ "
                f"event_id={event['event_id']} attempt={attempt}/"
                f"{total_attempts} exchange={config.exchange} "
                f"routing_key={config.routing_key}",
                flush=True,
            )
            connection = pika.BlockingConnection(
                connection_parameters(config)
            )
            channel = connection.channel()
            channel.exchange_declare(
                exchange=config.exchange,
                passive=True,
            )
            channel.queue_declare(
                queue=config.queue,
                durable=True,
                exclusive=False,
                auto_delete=False,
            )
            channel.queue_bind(
                exchange=config.exchange,
                queue=config.queue,
                routing_key=config.routing_key,
            )
            channel.confirm_delivery()
            confirmed = channel.basic_publish(
                exchange=config.exchange,
                routing_key=config.routing_key,
                body=body,
                properties=pika.BasicProperties(
                    content_type="application/json",
                    content_encoding="utf-8",
                    delivery_mode=2,
                    message_id=str(event["event_id"]),
                    correlation_id=str(event["correlation_id"]),
                    type=str(event["event_type"]),
                    timestamp=int(time.time()),
                ),
                mandatory=True,
            )
            if confirmed is False:
                raise RuntimeError(
                    "RabbitMQ no confirmó la publicación del evento."
                )
            return {
                "confirmed": True,
                "attempt": attempt,
                "exchange": config.exchange,
                "exchange_verified": True,
                "queue": config.queue,
                "routing_key": config.routing_key,
                "persistent": True,
            }
        except Exception as error:
            last_error = error
            print(
                "ERROR de publicación RabbitMQ "
                f"event_id={event['event_id']} attempt={attempt}/"
                f"{total_attempts} error={error}",
                file=sys.stderr,
                flush=True,
            )
            if attempt < total_attempts:
                time.sleep(config.retry_delay_seconds)
        finally:
            if connection is not None and connection.is_open:
                connection.close()

    raise RuntimeError(
        "No fue posible publicar forecast.loaded después de "
        f"{total_attempts} intento(s): {last_error}"
    ) from last_error
