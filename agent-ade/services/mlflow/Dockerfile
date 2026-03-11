FROM python:3.12-slim

# gosu: lightweight privilege-drop utility, standard for Debian-based Docker images
RUN apt-get update && apt-get install -y --no-install-recommends libpq-dev gcc curl gosu \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "mlflow[extras]>=3.5.0" \
    psycopg2-binary>=2.9.10 \
    boto3>=1.35.0

RUN useradd -m -u 1001 mlflowuser \
    && mkdir -p /mlflow/artifacts \
    && chown -R mlflowuser:mlflowuser /mlflow

COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 5000

# Entrypoint runs as root, fixes volume permissions, then drops to mlflowuser
ENTRYPOINT ["/entrypoint.sh"]
