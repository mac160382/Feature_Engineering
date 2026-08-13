#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Healthcheck Docker: valida configuración y conectividad RabbitMQ."""

from __future__ import annotations

import sys

from smart_retail_postgres_config import load_smart_retail_config
from smart_retail_rabbitmq_listener import (
    RabbitMQListener,
    load_rabbitmq_config,
)


def main() -> int:
    connection = None
    try:
        shared = load_smart_retail_config(None)
        rabbit = load_rabbitmq_config(shared)
        listener = object.__new__(RabbitMQListener)
        listener.rabbit = rabbit
        connection = __import__("pika").BlockingConnection(
            RabbitMQListener.connection_parameters(listener)
        )
        channel = connection.channel()
        channel.exchange_declare(exchange=rabbit.exchange, passive=True)
        channel.queue_declare(queue=rabbit.queue, passive=True)
        return 0
    except Exception as error:
        print(f"UNHEALTHY: {error}", file=sys.stderr)
        return 1
    finally:
        if connection is not None and connection.is_open:
            connection.close()


if __name__ == "__main__":
    sys.exit(main())
