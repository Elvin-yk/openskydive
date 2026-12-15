"""OpenSkydive Inference Gateway (openskydive.gateway.v1)."""

from .adapters import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterRegistry,
    AdapterSession,
    InferenceAdapter,
    RealtimeProviderAdapter,
    SessionConfig,
    StepProviderAdapter,
    TurnRequest,
    build_default_registry,
)
from .deepseek_realtime import DeepSeekRealtimeSimAdapter
from .server import GatewayServer, create_gateway_app, mount_gateway

__all__ = [
    "AdapterCapabilities",
    "AdapterEvent",
    "AdapterRegistry",
    "AdapterSession",
    "DeepSeekRealtimeSimAdapter",
    "GatewayServer",
    "InferenceAdapter",
    "RealtimeProviderAdapter",
    "SessionConfig",
    "StepProviderAdapter",
    "TurnRequest",
    "build_default_registry",
    "create_gateway_app",
    "mount_gateway",
]
