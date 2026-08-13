#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Punto de entrada configurable para el Paso 02 de Smart Retail.

Reutiliza la lógica de ``smart_retail_periodic_02_build_forecast_input.py``
y obtiene la configuración PostgreSQL del módulo compartido
``smart_retail_postgres_config.py``.

Variables PostgreSQL obligatorias del archivo ``.env``:

    SMARTRETAIL_DB_HOST
    SMARTRETAIL_DB_PORT
    SMARTRETAIL_DB_NAME
    SMARTRETAIL_DB_USER
    SMARTRETAIL_DB_PASSWORD
    SMARTRETAIL_DB_SCHEMA
    SMARTRETAIL_DB_CONNECT_TIMEOUT

Variables de rutas obligatorias del mismo archivo:

    SMARTRETAIL_HOME
    SMARTRETAIL_INPUT_DIR
    SMARTRETAIL_INCOMING_DIR
    SMARTRETAIL_ARCHIVE_DIR
    SMARTRETAIL_OUTPUT_DIR
    SMARTRETAIL_ARTIFACT_DIR
    SMARTRETAIL_INFERENCE_ARCHIVE_DIR
    SMARTRETAIL_PREDICTION_ARCHIVE_DIR
    SMARTRETAIL_TEST_ROOT

Si no se proporciona ``--env-file``, se exige un archivo ``.env`` junto a
los scripts. No se utilizan valores predeterminados para la conexión y la
contraseña nunca se muestra.

Ejemplo de producción:

    python .\smart_retail_periodic_02_build_forecast_input_portable.py `
        --production `
        --env-file .\.env `
        --run-id local_20260806_01 `
        --cutoff-after 2026-08-07

Los resultados se escriben en
``SMARTRETAIL_OUTPUT_DIR/2026-08-07/`` y las reejecuciones se archivan
bajo ``SMARTRETAIL_OUTPUT_DIR/2026-08-07/archive_inferencias/``.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path
from types import ModuleType

from smart_retail_postgres_config import (
    SmartRetailConfig,
    load_smart_retail_config,
)


def parse_cutoff_after(value: str) -> date:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise argparse.ArgumentTypeError(
            "cutoff_after debe tener formato exacto YYYY-MM-DD."
        )
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "cutoff_after debe tener formato YYYY-MM-DD y ser una fecha válida."
        ) from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Construye la matriz periódica de inferencia con configuración "
            "PostgreSQL compartida desde .env."
        )
    )
    parser.add_argument(
        "--production",
        action="store_true",
        required=True,
        help="Confirma expresamente la ejecución en producción.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        help=(
            "Archivo .env obligatorio. Si se omite la ruta, se exige "
            ".env junto a los scripts."
        ),
    )
    parser.add_argument(
        "--run-id",
        help="Identificador de corrida. Si se omite, el Paso 02 genera uno.",
    )
    parser.add_argument(
        "--cutoff-after",
        type=parse_cutoff_after,
        required=True,
        help=(
            "Fecha de corte obligatoria YYYY-MM-DD; debe coincidir con "
            "MAX(fecha) del historial."
        ),
    )
    return parser.parse_args()


def import_core_module() -> ModuleType:
    try:
        import smart_retail_periodic_02_build_forecast_input as core
    except ImportError as error:
        if error.name == "psycopg":
            raise RuntimeError(
                "Falta psycopg. Instálelo con: pip install 'psycopg[binary]'"
            ) from error
        raise
    return core


def configure_core(
    core: ModuleType,
    config: SmartRetailConfig,
    args: argparse.Namespace,
) -> None:
    database = config.database
    paths = config.paths
    core.DB_HOST = database.host
    core.DB_PORT = database.port
    core.DB_NAME = database.database
    core.DB_USER = database.user
    core.DB_CONNECT_TIMEOUT = database.connect_timeout
    core.PRODUCTION_SCHEMA = database.schema
    core.TARGET_SCHEMA = database.schema
    core.database_password = lambda: database.password
    core.PRODUCTION_OUTPUT_DIRECTORY = paths.output_directory
    core.OUTPUT_DIRECTORY = paths.output_directory
    core.ARTIFACT_DIRECTORY = paths.artifact_directory
    core.INFERENCE_ARCHIVE_DIRECTORY = (
        paths.inference_archive_directory
    )
    core.ITEM_MAPPING_PATH = paths.artifact_directory / (
        f"phase10_12_item_category_mapping_cutoff_{core.MODEL_CUTOFF}.csv"
    )
    core.LOCATION_MAPPING_PATH = paths.artifact_directory / (
        f"phase10_12_location_category_mapping_cutoff_{core.MODEL_CUTOFF}.csv"
    )
    core.PREPROCESSING_CONTRACT_PATH = paths.artifact_directory / (
        f"phase10_12_ml_preprocessing_contract_cutoff_{core.MODEL_CUTOFF}.json"
    )
    core.MODELING_SCHEMA_PATH = paths.artifact_directory / (
        f"phase11_03_modeling_schema_cutoff_{core.MODEL_CUTOFF}.json"
    )
    core.parse_args = lambda: argparse.Namespace(
        test_mode=False,
        run_id=args.run_id,
        cutoff_after=args.cutoff_after,
    )


def print_runtime_config(config: SmartRetailConfig) -> None:
    database = config.database
    paths = config.paths
    print("Configuración PostgreSQL compartida cargada", flush=True)
    print("Modo solicitado: PRODUCTION", flush=True)
    print(f"Host: {database.host}", flush=True)
    print(f"Puerto: {database.port}", flush=True)
    print(f"Base de datos: {database.database}", flush=True)
    print(f"Usuario: {database.user}", flush=True)
    print(f"Schema: {database.schema}", flush=True)
    print(f"Timeout: {database.connect_timeout} segundos", flush=True)
    print(f"Resultados: {paths.output_directory}", flush=True)
    print(f"Artefactos: {paths.artifact_directory}", flush=True)
    print(
        f"Archivo de inferencias: {paths.inference_archive_directory}",
        flush=True,
    )
    print("Contraseña: CONFIGURADA EN .env", flush=True)
    print(f"Archivo .env: {database.env_file}", flush=True)


def main() -> int:
    try:
        args = parse_args()
        config = load_smart_retail_config(args.env_file)
        core = import_core_module()
        configure_core(core, config, args)
        print_runtime_config(config)
        return int(core.main())
    except Exception as error:
        print(f"ERROR DE CONFIGURACIÓN: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
