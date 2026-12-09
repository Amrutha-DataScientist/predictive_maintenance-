
import os
import logging

from opentelemetry import metrics
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics.export import AggregationTemporality
from opentelemetry.sdk.metrics.view import (
    ExplicitBucketHistogramAggregation
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

endpoint = os.getenv("DT_OTLP_ENDPOINT")
token = os.getenv("DT_API_TOKEN")

logger.info("Endpoint configured: %s", bool(endpoint))
logger.info("Token configured: %s", bool(token))

meter = None
predictions_counter = None
failures_counter = None

if endpoint and token:
    try:
        exporter = OTLPMetricExporter(
            endpoint=f"{endpoint.rstrip('/')}/v1/metrics",
            headers={
                "Authorization": f"Bearer {token}"
            },
            preferred_temporality={
                __import__(
                    "opentelemetry.sdk.metrics"
                ).sdk.metrics.Counter: AggregationTemporality.DELTA
            }
        )

        reader = PeriodicExportingMetricReader(
            exporter,
            export_interval_millis=15000
        )

        provider = MeterProvider(
            resource=Resource.create({
                "service.name": os.getenv(
                    "OTEL_SERVICE_NAME",
                    "predictive-maintenance-ai"
                )
            }),
            metric_readers=[reader]
        )

        metrics.set_meter_provider(provider)
        meter = metrics.get_meter("predictive-maintenance")

        predictions_counter = meter.create_counter(
            "machine.predictions.total"
        )

        failures_counter = meter.create_counter(
            "machine.failures.total"
        )

        logger.info("OpenTelemetry metrics initialized")

    except Exception:
        logger.exception("OpenTelemetry initialization failed")
else:
    logger.error("Dynatrace endpoint or token is missing")


def record_prediction(is_failure):
    if predictions_counter is not None:
        predictions_counter.add(1)

    if is_failure and failures_counter is not None:
        failures_counter.add(1)

