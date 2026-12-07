"""Agentic thematic analysis with CrewAI + OpenRouter."""
import os

# Research data stays private: switch off CrewAI telemetry / tracing by default.
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("CREWAI_DISABLE_TRACKING", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")
os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")

__version__ = "0.1.0"
