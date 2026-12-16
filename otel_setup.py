"""OpenTelemetry setup: one instrumentation, fan-out via OTLP.

Spans go to a local OTel Collector (docker-compose) which forwards the
same traces to Langfuse and MLflow. Without a collector they are also
written to traces.jsonl so simulated runs are inspectable offline.
"""

import json
import os
from pathlib import Path

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

TRACES_FILE = Path(__file__).parent / "traces.jsonl"
_provider = None


class JsonlSpanExporter(SpanExporter):
    """Append finished spans as JSON lines to a local file."""

    def export(self, spans):
        """Write spans to traces.jsonl. Args: spans. Returns: SUCCESS."""
        with TRACES_FILE.open("a", encoding="utf-8") as fh:
            for span in spans:
                ctx = span.get_span_context()
                fh.write(json.dumps({
                    "trace_id": format(ctx.trace_id, "032x"),
                    "span_id": format(ctx.span_id, "016x"),
                    "parent_id": format(span.parent.span_id, "016x") if span.parent else None,
                    "name": span.name,
                    "attributes": dict(span.attributes or {}),
                }, ensure_ascii=False) + "\n")
        return SpanExportResult.SUCCESS

    def shutdown(self):
        """No-op shutdown."""


def setup_tracing(service_name: str = "agent-tracing-experiment"):
    """Configure the global tracer provider with OTLP + file exporters.

    Args:
        service_name: Value for the service.name resource attribute.

    Returns:
        Tracer for manual spans.
    """
    global _provider
    if _provider is None:
        _provider = TracerProvider(
            resource=Resource.create({"service.name": service_name}))
        endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        if endpoint:
            _provider.add_span_processor(BatchSpanProcessor(
                OTLPSpanExporter(endpoint=f"{endpoint}/v1/traces")))
        _provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter()))
        trace.set_tracer_provider(_provider)
    return trace.get_tracer(service_name)


def shutdown_tracing() -> None:
    """Flush and shut down span processors."""
    if _provider is not None:
        _provider.shutdown()
