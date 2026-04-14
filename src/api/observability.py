"""
observability.py — Layer 8: Monitoring & Observability
Configures:
  - OpenTelemetry tracing → Grafana Tempo (via OTLP)
  - Prometheus metrics   → Grafana Cloud (via remote_write)
  - Structured logging   → structlog → Grafana Loki
"""

import logging
import os
import time
from typing import Callable

import structlog
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
)
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

# ─────────────────────────────────────────────
# Structured logging (→ Grafana Loki via agent)
# ─────────────────────────────────────────────
def configure_logging() -> None:
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
    )


log = structlog.get_logger()

# ─────────────────────────────────────────────
# OpenTelemetry Tracing (→ Grafana Tempo)
# ─────────────────────────────────────────────
def configure_tracing(service_name: str = "stratrix-api") -> None:
    otlp_endpoint = os.getenv(
        "OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4318/v1/traces"
    )

    resource = Resource.create({"service.name": service_name, "service.version": "1.0.0"})
    provider = TracerProvider(resource=resource)
    exporter = OTLPSpanExporter(endpoint=otlp_endpoint)
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    # Auto-instrument HTTP clients & SQLAlchemy
    HTTPXClientInstrumentor().instrument()
    SQLAlchemyInstrumentor().instrument()

    log.info("tracing_configured", endpoint=otlp_endpoint)


# ─────────────────────────────────────────────
# Prometheus Metrics
# ─────────────────────────────────────────────
REGISTRY = CollectorRegistry()

REQUEST_COUNT = Counter(
    "stratrix_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status_code"],
    registry=REGISTRY,
)

REQUEST_LATENCY = Histogram(
    "stratrix_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "endpoint"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    registry=REGISTRY,
)

ACTIVE_CONNECTIONS = Gauge(
    "stratrix_active_connections",
    "Active WebSocket / streaming connections",
    registry=REGISTRY,
)

PIPELINE_EVENTS = Counter(
    "stratrix_pipeline_events_total",
    "Data pipeline events processed",
    ["sport", "event_type"],
    registry=REGISTRY,
)

ML_INFERENCE_LATENCY = Histogram(
    "stratrix_ml_inference_seconds",
    "ML model inference latency",
    ["model_name"],
    buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
    registry=REGISTRY,
)


class PrometheusMiddleware(BaseHTTPMiddleware):
    """Records request count + latency for every HTTP request."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start

        endpoint = request.url.path
        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=response.status_code,
        ).inc()
        REQUEST_LATENCY.labels(method=request.method, endpoint=endpoint).observe(duration)

        return response


async def metrics_endpoint(request: Request) -> Response:
    """Expose /metrics for Prometheus scraping (Grafana Agent → Grafana Cloud)."""
    data = generate_latest(REGISTRY)
    return Response(content=data, media_type=CONTENT_TYPE_LATEST)


# ─────────────────────────────────────────────
# One-call setup for FastAPI app
# ─────────────────────────────────────────────
def setup_observability(app) -> None:
    """Call once in main.py after creating the FastAPI app."""
    configure_logging()
    configure_tracing()

    app.add_middleware(PrometheusMiddleware)
    app.add_route("/metrics", metrics_endpoint)

    # FastAPI auto-instrumentation (must come after app is created)
    FastAPIInstrumentor.instrument_app(app)

    log.info("observability_ready", service="stratrix-api")