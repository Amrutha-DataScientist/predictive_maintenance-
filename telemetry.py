
import os
import base64
import time

from opentelemetry import metrics
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter

# Grafana Cloud credentials
endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
headers = os.getenv("OTEL_EXPORTER_OTLP_HEADERS")

# Configure metrics exporter
if endpoint and headers:
    exporter = OTLPMetricExporter(
        endpoint=endpoint.rstrip("/") + "/v1/metrics",
        headers=dict(
            item.split("=", 1)
            for item in headers.split(",")
        )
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
        "machine_predictions_total"
    )

    failure_counter = meter.create_counter(
        "machine_failures_total"
    )

    normal_counter = meter.create_counter(
        "machine_normal_total"
    )

    prediction_latency = meter.create_histogram(
        "prediction_latency_ms",
        unit="ms"
    )

else:
    prediction_counter = None
    failure_counter = None
    normal_counter = None
    prediction_latency = None


def record_prediction(result, latency_ms=0):
    if prediction_counter is None:
        print("Grafana telemetry is not configured")
        return

    prediction_counter.add(1)

    if result == 1:
        failure_counter.add(1)
    else:
        normal_counter.add(1)

    prediction_latency.record(latency_ms)


