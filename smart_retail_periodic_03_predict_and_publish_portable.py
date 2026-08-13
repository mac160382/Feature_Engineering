#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
Punto de entrada portátil de producción para el Paso 03 de Smart Retail.

Reutiliza la lógica de ``smart_retail_periodic_03_predict_and_publish.py``
y obtiene la configuración PostgreSQL del módulo compartido
``smart_retail_postgres_config.py``. Las rutas específicas del Paso 03 se
leen del mismo archivo ``.env``.

Variables PostgreSQL obligatorias:

    SMARTRETAIL_DB_HOST
    SMARTRETAIL_DB_PORT
    SMARTRETAIL_DB_NAME
    SMARTRETAIL_DB_USER
    SMARTRETAIL_DB_PASSWORD
    SMARTRETAIL_DB_SCHEMA
    SMARTRETAIL_DB_CONNECT_TIMEOUT

Variables de rutas obligatorias:

    SMARTRETAIL_HOME
    SMARTRETAIL_INPUT_DIR
    SMARTRETAIL_INCOMING_DIR
    SMARTRETAIL_ARCHIVE_DIR
    SMARTRETAIL_ARTIFACT_DIR
    SMARTRETAIL_OUTPUT_DIR
    SMARTRETAIL_INFERENCE_ARCHIVE_DIR
    SMARTRETAIL_PREDICTION_ARCHIVE_DIR
    SMARTRETAIL_TEST_ROOT

Ejemplo Windows PowerShell:

    python .\smart_retail_periodic_03_predict_and_publish_portable.py `
        --production `
        --env-file .\.env `
        --cutoff-after 2026-08-07

Ejemplo Linux:

    python3 smart_retail_periodic_03_predict_and_publish_portable.py \
        --production \
        --env-file .env \
        --cutoff-after 2026-08-07

El proceso recibe ``cutoff_after``, localiza los archivos estándar y valida
la fecha contra el JSON de inferencia. Publica sus resultados en la misma
carpeta fechada. Las reejecuciones se archivan bajo
``SMARTRETAIL_OUTPUT_DIR/<cutoff_after>/archive_predicciones/``.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import ModuleType

from smart_retail_postgres_config import (
    PostgreSQLConfig,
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
            "cutoff_after debe ser una fecha válida en formato YYYY-MM-DD."
        ) from error


@dataclass(frozen=True)
class PortableRuntimeConfig:
    database: PostgreSQLConfig
    artifact_directory: Path
    output_directory: Path
    prediction_archive_directory: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aplica el modelo y publica pronósticos con configuración "
            "compartida cargada desde .env."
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
        "--cutoff-after",
        type=parse_cutoff_after,
        required=True,
        help=(
            "Fecha YYYY-MM-DD de la carpeta que contiene inferencia.csv "
            "e inferencia.json."
        ),
    )
    return parser.parse_args()


def build_runtime_config(
    shared: SmartRetailConfig,
) -> PortableRuntimeConfig:
    return PortableRuntimeConfig(
        database=shared.database,
        artifact_directory=shared.paths.artifact_directory,
        output_directory=shared.paths.output_directory,
        prediction_archive_directory=(
            shared.paths.prediction_archive_directory
        ),
    )


def install_windows_fcntl_compatibility() -> None:
    """Proporciona la parte de fcntl utilizada por el archivo base."""
    if os.name != "nt":
        return

    import msvcrt

    compatibility = ModuleType("fcntl")
    compatibility.LOCK_EX = 2
    compatibility.LOCK_NB = 4
    compatibility.LOCK_UN = 8

    def flock(file_descriptor: int, operation: int) -> None:
        os.lseek(file_descriptor, 0, os.SEEK_SET)

        if operation & compatibility.LOCK_UN:
            mode = msvcrt.LK_UNLCK
        elif operation & compatibility.LOCK_NB:
            mode = msvcrt.LK_NBLCK
        else:
            mode = msvcrt.LK_LOCK

        try:
            msvcrt.locking(file_descriptor, mode, 1)
        except OSError as error:
            if operation & compatibility.LOCK_NB:
                raise BlockingIOError(
                    "Otro proceso mantiene el bloqueo de publicación."
                ) from error
            raise

    compatibility.flock = flock
    sys.modules["fcntl"] = compatibility


def import_core_module() -> ModuleType:
    install_windows_fcntl_compatibility()

    try:
        import smart_retail_periodic_03_predict_and_publish as core
    except ImportError as error:
        dependencies = {
            "joblib": "joblib",
            "numpy": "numpy",
            "pandas": "pandas",
            "psycopg": "psycopg[binary]",
            "sklearn": "scikit-learn==1.8.0",
            "scipy": "scipy",
        }
        package = dependencies.get(str(error.name))
        if package:
            raise RuntimeError(
                f"Falta la dependencia {error.name}. "
                f"Instálela con: pip install '{package}'"
            ) from error
        raise
    return core


def configure_core(
    core: ModuleType,
    config: PortableRuntimeConfig,
    args: argparse.Namespace,
) -> None:
    database = config.database
    core.DB_HOST = database.host
    core.DB_PORT = database.port
    core.DB_NAME = database.database
    core.DB_USER = database.user
    core.DB_CONNECT_TIMEOUT = database.connect_timeout
    core.database_password = lambda: database.password
    core.PRODUCTION_SCHEMA = database.schema
    core.TARGET_SCHEMA = database.schema

    core.ARTIFACT_DIRECTORY = config.artifact_directory
    core.MODEL_BUNDLE_PATH = config.artifact_directory / (
        f"phase11_07_random_forest_bundle_cutoff_{core.MODEL_CUTOFF}.joblib"
    )
    core.MODELING_SCHEMA_PATH = config.artifact_directory / (
        f"phase11_03_modeling_schema_cutoff_{core.MODEL_CUTOFF}.json"
    )
    core.PRODUCTION_OUTPUT_DIRECTORY = config.output_directory
    core.OUTPUT_DIRECTORY = config.output_directory
    core.PREDICTION_ARCHIVE_DIRECTORY = (
        config.prediction_archive_directory
    )
    core.parse_args = lambda: argparse.Namespace(
        test_mode=False,
        cutoff_after=args.cutoff_after,
    )


def print_runtime_config(config: PortableRuntimeConfig) -> None:
    database = config.database
    platform_name = "Windows" if os.name == "nt" else "POSIX"
    print("Configuración portátil compartida cargada", flush=True)
    print(f"Sistema operativo: {platform_name}", flush=True)
    print("Modo solicitado: PRODUCTION", flush=True)
    print(f"Host: {database.host}", flush=True)
    print(f"Puerto: {database.port}", flush=True)
    print(f"Base de datos: {database.database}", flush=True)
    print(f"Usuario: {database.user}", flush=True)
    print(f"Schema: {database.schema}", flush=True)
    print(f"Artefactos: {config.artifact_directory}", flush=True)
    print(f"Resultados: {config.output_directory}", flush=True)
    print(
        f"Archivo de predicciones: {config.prediction_archive_directory}",
        flush=True,
    )
    print("Contraseña: CONFIGURADA EN .env", flush=True)
    print(f"Archivo .env: {database.env_file}", flush=True)


def main() -> int:
    try:
        args = parse_args()
        shared = load_smart_retail_config(args.env_file)
        config = build_runtime_config(shared)
        core = import_core_module()
        configure_core(core, config, args)
        print_runtime_config(config)
        return int(core.main())
    except Exception as error:
        print(f"ERROR DE CONFIGURACIÓN: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
