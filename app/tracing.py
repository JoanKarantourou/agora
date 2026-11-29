"""Opt-in OpenTelemetry tracing, exported over OTLP HTTP (e.g. to Jaeger from compose.yaml).

Off unless TRACING_ENABLED is true. While off nothing is set up: the spans app.timing creates are
no-ops and nothing tries to reach a collector, so tests and CI don't need Jaeger.
The exporter reads the standard OTEL_EXPORTER_OTLP_ENDPOINT (default http://localhost:4318) and
the service name comes from OTEL_SERVICE_NAME (default "agora").
"""

import os

from fastapi import FastAPI

from app.config import get_tracing_enabled


def setup_tracing(app: FastAPI) -> bool:
    """If tracing is enabled, export spans and trace every request to app; return whether it is."""
    if not get_tracing_enabled():
        return False

    # Imported here so the SDK and exporter only load when tracing is on.
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import SERVICE_NAME, Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({SERVICE_NAME: os.environ.get("OTEL_SERVICE_NAME", "agora")})
    provider = TracerProvider(resource=resource)
    # Batched in a background thread, so exporting never slows a request down.
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    # Without exclude_spans, /ask/stream would get one "http send" span per token.
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider, exclude_spans=["send", "receive"])
    return True
