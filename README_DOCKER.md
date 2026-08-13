# Ejecución de Smart Retail en Docker

El contenedor ejecuta permanentemente `smart_retail_rabbitmq_listener.py`.
Cuando recibe `historical_sales.imported`, invoca en orden los procesos 02,
03 y 04 y, después del `COMMIT`, publica `forecast.loaded`.

## Preparación

1. Copie `docker.env.example` como `docker.env` y coloque credenciales reales.
2. No use `localhost` para servicios externos al contenedor. En Docker Desktop
   use `host.docker.internal`; en una red de Compose use el nombre del servicio.
3. Cree `docker-data/artifacts` y copie allí todos los artefactos del modelo.
4. Asegure que RabbitMQ ya contenga el exchange `smart_retail.events`, la cola
   `jaimito` y el binding `historical_sales.imported`. El listener los valida en
   modo pasivo. La cola `smart_retail.forecast.loaded` se crea al publicar.
5. En Linux, otorgue al UID/GID `10001` acceso de escritura a `docker-data`.

En Windows PowerShell puede preparar la estructura con:

```text
Copy-Item docker.env.example docker.env
New-Item -ItemType Directory -Force docker-data/artifacts
Copy-Item C:/SmartRetail/artifacts/* docker-data/artifacts/
```

En Linux:

```text
cp docker.env.example docker.env
mkdir -p docker-data/artifacts
cp /SmartRetail/artifacts/* docker-data/artifacts/
sudo chown -R 10001:10001 docker-data
```

La jerarquía persistente queda bajo `docker-data`:

```text
docker-data/
├── artifacts/
├── input/periodic_sales/incoming/
├── output/
└── test/periodic_sales/
```

## Construcción y ejecución

```text
docker compose config
docker compose build
docker compose up -d
docker compose logs -f smart-retail-periodic
```

Estado y apagado ordenado:

```text
docker compose ps
docker inspect --format='{{json .State.Health}}' smart-retail-periodic
docker compose down
```

El periodo de gracia de apagado es superior al timeout máximo del proceso para
permitir que una ejecución activa termine antes de detener el contenedor.

## Datos y seguridad

- `docker.env` está excluido de Git y de la imagen.
- `/app` es de solo lectura durante la ejecución.
- `/SmartRetail` es un volumen persistente de entrada/salida/artefactos.
- El proceso se ejecuta como usuario sin privilegios con UID/GID `10001`.
- El healthcheck confirma que el exchange y la cola de entrada existen y que
  RabbitMQ es accesible.
