#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Configuración compartida de PostgreSQL y rutas de Smart Retail."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_ENV_FILE = SCRIPT_DIRECTORY / ".env"


@dataclass(frozen=True)
class PostgreSQLConfig:
    """Valores PostgreSQL validados y obtenidos de un único .env."""

    host: str
    port: int
    database: str
    user: str
    schema: str
    connect_timeout: int
    env_file: Path
    password: str = field(repr=False)


@dataclass(frozen=True)
class SmartRetailPaths:
    """Directorios operativos compartidos bajo una sola raíz."""

    home: Path
    input_directory: Path
    incoming_directory: Path
    archive_directory: Path
    output_directory: Path
    artifact_directory: Path
    inference_archive_directory: Path
    prediction_archive_directory: Path
    test_root_directory: Path


@dataclass(frozen=True)
class SmartRetailConfig:
    """Configuración completa compartida por los procesos periódicos."""

    database: PostgreSQLConfig
    paths: SmartRetailPaths
    values: dict[str, str | None] = field(repr=False)


_ACTIVE_CONFIG: SmartRetailConfig | None = None


def normalized_path(value: Path | str) -> Path:
    return Path(value).expanduser().resolve()


def load_environment(
    requested_path: Path | None,
) -> tuple[Path, dict[str, str | None]]:
    """Lee el .env solicitado, o el .env común junto a este módulo."""
    inherited_path = os.getenv("SMARTRETAIL_ENV_FILE")
    candidate = normalized_path(
        requested_path or inherited_path or DEFAULT_ENV_FILE
    )

    if not candidate.is_file():
        raise FileNotFoundError(
            f"No existe el archivo .env requerido: {candidate}"
        )

    try:
        from dotenv import dotenv_values
    except ImportError as error:
        raise RuntimeError(
            "Se requiere python-dotenv para leer el archivo .env. "
            "Instálelo con: pip install python-dotenv"
        ) from error

    values = dotenv_values(
        dotenv_path=candidate,
        encoding="utf-8",
        interpolate=False,
    )
    if not values:
        raise RuntimeError(
            f"El archivo .env está vacío o no contiene variables: {candidate}"
        )

    return candidate, dict(values)


def required_text(value: str, label: str) -> str:
    if value == "" or value != value.strip():
        raise ValueError(
            f"{label} no puede estar vacío ni contener espacios externos."
        )
    if "\x00" in value:
        raise ValueError(f"{label} no puede contener bytes nulos.")
    return value


def required_env_value(
    values: dict[str, str | None],
    name: str,
) -> str:
    if name not in values or values[name] is None:
        raise ValueError(
            f"Falta la variable obligatoria {name} en el archivo .env."
        )
    return required_text(str(values[name]), name)


def required_absolute_directory(
    values: dict[str, str | None],
    name: str,
) -> Path:
    raw_value = required_env_value(values, name)
    configured = Path(raw_value).expanduser()
    if not configured.is_absolute():
        raise ValueError(
            f"{name} debe contener una ruta absoluta; valor={raw_value!r}."
        )
    return configured.resolve()


def require_under_home(path: Path, home: Path, label: str) -> None:
    if path != home and not path.is_relative_to(home):
        raise ValueError(
            f"{label} debe estar dentro de SMARTRETAIL_HOME; "
            f"home={home}; ruta={path}."
        )


def positive_integer(
    value: str,
    *,
    label: str,
    maximum: int | None = None,
) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(
            f"{label} debe ser un entero; valor={value!r}."
        ) from error

    if parsed <= 0 or (maximum is not None and parsed > maximum):
        expected = (
            "mayor que cero"
            if maximum is None
            else f"entre 1 y {maximum}"
        )
        raise ValueError(
            f"{label} debe estar {expected}; valor={parsed}."
        )
    return parsed


def validated_schema(value: str) -> str:
    schema = required_text(value, "SMARTRETAIL_DB_SCHEMA")
    if len(schema.encode("utf-8")) > 63:
        raise ValueError(
            "SMARTRETAIL_DB_SCHEMA supera el límite de 63 bytes."
        )
    return schema


def postgres_config(
    env_file: Path,
    values: dict[str, str | None],
) -> PostgreSQLConfig:
    """Construye y valida la configuración PostgreSQL común."""
    return PostgreSQLConfig(
        host=required_env_value(values, "SMARTRETAIL_DB_HOST"),
        port=positive_integer(
            required_env_value(values, "SMARTRETAIL_DB_PORT"),
            label="SMARTRETAIL_DB_PORT",
            maximum=65535,
        ),
        database=required_env_value(values, "SMARTRETAIL_DB_NAME"),
        user=required_env_value(values, "SMARTRETAIL_DB_USER"),
        password=required_env_value(values, "SMARTRETAIL_DB_PASSWORD"),
        schema=validated_schema(
            required_env_value(values, "SMARTRETAIL_DB_SCHEMA")
        ),
        connect_timeout=positive_integer(
            required_env_value(
                values,
                "SMARTRETAIL_DB_CONNECT_TIMEOUT",
            ),
            label="SMARTRETAIL_DB_CONNECT_TIMEOUT",
        ),
        env_file=env_file,
    )


def smart_retail_paths(
    values: dict[str, str | None],
) -> SmartRetailPaths:
    """Construye y valida la jerarquía única de directorios."""
    paths = SmartRetailPaths(
        home=required_absolute_directory(values, "SMARTRETAIL_HOME"),
        input_directory=required_absolute_directory(
            values,
            "SMARTRETAIL_INPUT_DIR",
        ),
        incoming_directory=required_absolute_directory(
            values,
            "SMARTRETAIL_INCOMING_DIR",
        ),
        archive_directory=required_absolute_directory(
            values,
            "SMARTRETAIL_ARCHIVE_DIR",
        ),
        output_directory=required_absolute_directory(
            values,
            "SMARTRETAIL_OUTPUT_DIR",
        ),
        artifact_directory=required_absolute_directory(
            values,
            "SMARTRETAIL_ARTIFACT_DIR",
        ),
        inference_archive_directory=required_absolute_directory(
            values,
            "SMARTRETAIL_INFERENCE_ARCHIVE_DIR",
        ),
        prediction_archive_directory=required_absolute_directory(
            values,
            "SMARTRETAIL_PREDICTION_ARCHIVE_DIR",
        ),
        test_root_directory=required_absolute_directory(
            values,
            "SMARTRETAIL_TEST_ROOT",
        ),
    )

    for label, path in (
        ("SMARTRETAIL_INPUT_DIR", paths.input_directory),
        ("SMARTRETAIL_INCOMING_DIR", paths.incoming_directory),
        ("SMARTRETAIL_ARCHIVE_DIR", paths.archive_directory),
        ("SMARTRETAIL_OUTPUT_DIR", paths.output_directory),
        ("SMARTRETAIL_ARTIFACT_DIR", paths.artifact_directory),
        (
            "SMARTRETAIL_INFERENCE_ARCHIVE_DIR",
            paths.inference_archive_directory,
        ),
        (
            "SMARTRETAIL_PREDICTION_ARCHIVE_DIR",
            paths.prediction_archive_directory,
        ),
        ("SMARTRETAIL_TEST_ROOT", paths.test_root_directory),
    ):
        require_under_home(path, paths.home, label)

    if not paths.incoming_directory.is_relative_to(paths.input_directory):
        raise ValueError(
            "SMARTRETAIL_INCOMING_DIR debe estar dentro de "
            "SMARTRETAIL_INPUT_DIR."
        )

    if not paths.archive_directory.is_relative_to(paths.input_directory):
        raise ValueError(
            "SMARTRETAIL_ARCHIVE_DIR debe estar dentro de "
            "SMARTRETAIL_INPUT_DIR."
        )

    for label, archive_path in (
        (
            "SMARTRETAIL_INFERENCE_ARCHIVE_DIR",
            paths.inference_archive_directory,
        ),
        (
            "SMARTRETAIL_PREDICTION_ARCHIVE_DIR",
            paths.prediction_archive_directory,
        ),
    ):
        if archive_path.parent != paths.output_directory:
            raise ValueError(
                f"{label} debe ser un directorio hijo directo de "
                "SMARTRETAIL_OUTPUT_DIR. Su nombre se reutiliza dentro "
                "de cada carpeta cutoff_after."
            )

    return paths


def load_postgres_config(
    requested_path: Path | None,
) -> tuple[PostgreSQLConfig, dict[str, str | None]]:
    """Carga una vez el .env y devuelve conexión más valores auxiliares."""
    env_file, values = load_environment(requested_path)
    return postgres_config(env_file, values), values


def load_smart_retail_config(
    requested_path: Path | None,
) -> SmartRetailConfig:
    """Carga PostgreSQL y rutas desde el mismo archivo .env."""
    global _ACTIVE_CONFIG
    env_file, values = load_environment(requested_path)
    _ACTIVE_CONFIG = SmartRetailConfig(
        database=postgres_config(env_file, values),
        paths=smart_retail_paths(values),
        values=values,
    )
    return _ACTIVE_CONFIG


def get_smart_retail_config() -> SmartRetailConfig:
    """Devuelve la configuración activa o carga el .env común."""
    if _ACTIVE_CONFIG is not None:
        return _ACTIVE_CONFIG
    return load_smart_retail_config(None)
