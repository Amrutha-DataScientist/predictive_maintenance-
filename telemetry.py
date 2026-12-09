

import os
import logging

from opentelemetry import metrics
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import (
    PeriodicExportingMetricReader,
    AggregationTemporality
)
from opentelemetry.exporter.otlp.proto.http.metric_exporter import (
    OTLPMetricExporter
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------
# 1. Dynatrace configuration
# ---------------------------------------

endpoint = os.getenv("DT_OTLP_ENDPOINT", "").strip().rstrip("/")
token = os.getenv("DT_API_TOKEN", "").strip()

# Api-Token for Classic access tokens.
# Bearer for Platform tokens.
token_scheme = os.getenv("DT_TOKEN_SCHEME", "Api-Token").strip()

logger.info("Endpoint configured: %s", bool(endpoint))
logger.info("Token configured: %s", bool(token))

meter = None
predictions_counter = None
failures_counter = None

# ---------------------------------------
# 2. Initialize OpenTelemetry
# ---------------------------------------

if endpoint and token:

    try:
        # Accept either a base URL or a complete metrics URL
        if endpoint.endswith("/v1/metrics"):
            metrics_endpoint = endpoint
        else:
            metrics_endpoint = f"{endpoint}/v1/metrics"

        exporter = OTLPMetricExporter(
            endpoint=metrics_endpoint,
            headers={
                "Authorization": f"{token_scheme} {token}"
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
            "machine.predictions.total",
            description="Total machine predictions"
        )

        failures_counter = meter.create_counter(
            "machine.failures.total",
            description="Total predicted machine failures"
        )

        logger.info("OpenTelemetry metrics initialized")
        logger.info("Metrics endpoint configured")

    except Exception:
        logger.exception("OpenTelemetry initialization failed")

else:
    logger.error("Dynatrace endpoint or token is missing")


# ---------------------------------------
# 3. Record predictions
# ---------------------------------------

def record_prediction(is_failure):

    if predictions_counter is not None:
        predictions_counter.add(1)

    if is_failure and failures_counter is not None:
        failures_counter.add(1)


