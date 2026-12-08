FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --shell /bin/bash appuser

WORKDIR /app

COPY requirements-lock.txt ./requirements-lock.txt
COPY demo/requirements.txt ./demo/requirements.txt
COPY web/api/requirements.txt ./web/api/requirements.txt
RUN python -m pip install --no-cache-dir -r web/api/requirements.txt

COPY src/fedmml_triage ./src/fedmml_triage
COPY demo/__init__.py ./demo/__init__.py
COPY demo/inference.py ./demo/inference.py
COPY demo/batch.py ./demo/batch.py
COPY demo/policy.py ./demo/policy.py
COPY demo/reporting.py ./demo/reporting.py
COPY demo/artifacts ./demo/artifacts

COPY outputs/v3_ordinal/summary_v3.json ./outputs/v3_ordinal/summary_v3.json
COPY outputs/latest_v3_ordinal.json ./outputs/latest_v3_ordinal.json
COPY outputs/latest_stability.json ./outputs/latest_stability.json
COPY outputs/stability/ce0302bc4a643c2f/summary.json ./outputs/stability/ce0302bc4a643c2f/summary.json
COPY outputs/latest_specialist_45.json ./outputs/latest_specialist_45.json
COPY outputs/specialist_45/2b141a247c81f58d/report.json ./outputs/specialist_45/2b141a247c81f58d/report.json
COPY outputs/latest_balancing.json ./outputs/latest_balancing.json
COPY outputs/balancing/ceca64f75da026d8/final_report.json ./outputs/balancing/ceca64f75da026d8/final_report.json
COPY outputs/latest_demo_review.json ./outputs/latest_demo_review.json
COPY outputs/demo_review/6bd3b9114c4adb75/report.json ./outputs/demo_review/6bd3b9114c4adb75/report.json
COPY outputs/experiments/fd81afda6ebcb7ea/model_lock.json ./outputs/experiments/fd81afda6ebcb7ea/model_lock.json
COPY outputs/reports/preprocessing.json ./outputs/reports/preprocessing.json

COPY web/api ./web/api
COPY web/ui/dist ./web/ui/dist

RUN chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["sh", "-c", "uvicorn web.api.main:app --host 0.0.0.0 --port ${PORT}"]
