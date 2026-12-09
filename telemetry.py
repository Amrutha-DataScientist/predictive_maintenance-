

# =========================================================
# GRAFANA CLOUD MONITORING
# OpenTelemetry + Predictive Maintenance
# =========================================================

import os
from urllib.parse import unquote

from opentelemetry import metrics
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader

from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
    OTLPMetricExporter
)

# =========================================================
# 1. GRAFANA CONFIGURATION
# =========================================================

endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
headers_env = os.getenv("OTEL_EXPORTER_OTLP_HEADERS", "").strip()

prediction_counter = None
failure_counter = None
normal_counter = None
prediction_latency = None

provider = None

# =========================================================
# 2. INITIALIZE GRAFANA METRICS
# =========================================================

if endpoint and headers_env:

    try:
        # Normalize endpoint to avoid duplicate paths
        endpoint = endpoint.rstrip("/")

        if endpoint.endswith("/v1/metrics"):
            metrics_endpoint = endpoint

        elif endpoint.endswith("/otlp"):
            metrics_endpoint = endpoint + "/v1/metrics"

        else:
            metrics_endpoint = endpoint + "/v1/metrics"

        # Parse Grafana authorization headers
        headers = {}

        for item in headers_env.split(","):
            if "=" not in item:
                continue

            key, value = item.split("=", 1)

            headers[key.strip()] = unquote(value.strip())

        if "Authorization" not in headers:
            raise ValueError("Authorization header is missing")

        # Configure OTLP HTTP exporter
        exporter = OTLPMetricExporter(
            endpoint=metrics_endpoint,
            headers=headers,
            timeout=15
        )

        reader = PeriodicExportingMetricReader(
            exporter,
            export_interval_millis=15000
        )

        provider = MeterProvider(
            resource=Resource.create({
                "service.name": os.getenv(
                    "OTEL_SERVICE_NAME",
                    "predictive-maintenance"
                )
            }),
            metric_readers=[reader]
        )

        metrics.set_meter_provider(provider)

        meter = metrics.get_meter("predictive-maintenance")

        # =================================================
        # 3. CREATE METRICS
        # =================================================

        prediction_counter = meter.create_counter(
            "machine_predictions",
            description="Total machine predictions"
        )

        failure_counter = meter.create_counter(
            "machine_failures",
            description="Predicted machine failures"
        )

        normal_counter = meter.create_counter(
            "machine_normal",
            description="Predicted normal machines"
        )

        prediction_latency = meter.create_histogram(
            "prediction_latency_ms",
            unit="ms",
            description="Machine prediction execution time"
        )

        print("Grafana Cloud telemetry initialized")
        print("OTLP metrics endpoint configured")
        print("Service name: predictive-maintenance")

    except Exception as e:
        print("Grafana telemetry initialization failed:", str(e))

else:
    print("Grafana credentials missing. Telemetry disabled.")

# =========================================================
# 4. RECORD PREDICTION METRICS
# =========================================================

def record_prediction(is_failure, latency_ms=0):

    if prediction_counter is None:
        return

    prediction_counter.add(1)

    if is_failure:
        failure_counter.add(1)
    else:
        normal_counter.add(1)

    prediction_latency.record(float(latency_ms))



