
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

endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
headers_env = os.getenv("OTEL_EXPORTER_OTLP_HEADERS")

prediction_counter = None
failure_counter = None
normal_counter = None
prediction_latency = None

provider = None

# =========================================================
# 2. INITIALIZE GRAFANA METRICS
# =========================================================

if endpoint and headers_env:

    headers = {}

    for item in headers_env.split(","):
        key, value = item.split("=", 1)
        headers[key.strip()] = unquote(value.strip())

    exporter = OTLPMetricExporter(
        endpoint=endpoint.rstrip("/") + "/v1/metrics",
        headers=headers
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

    prediction_counter = meter.create_counter(
        "machine_predictions_total",
        description="Total machine predictions"
    )

    failure_counter = meter.create_counter(
        "machine_failures_total",
        description="Predicted machine failures"
    )

    normal_counter = meter.create_counter(
        "machine_normal_total",
        description="Predicted normal machines"
    )

    prediction_latency = meter.create_histogram(
        "prediction_latency_ms",
        unit="ms",
        description="Machine prediction execution time"
    )

    print("Grafana Cloud telemetry initialized")

else:
    print("Grafana credentials missing. Telemetry disabled.")


# =========================================================
# 3. RECORD PREDICTION METRICS
# =========================================================

def record_prediction(is_failure, latency_ms=0):

    if prediction_counter is None:
        return

    prediction_counter.add(1)

    if is_failure:
        failure_counter.add(1)
    else:
        normal_counter.add(1)

    prediction_latency.record(latency_ms)


