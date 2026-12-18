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
from .duplex_omni import DEFAULT_DUPLEX_BASE_URL, DEFAULT_DUPLEX_MODEL, DuplexOmniAdapter
from .local_omni import DEFAULT_OMNI_ADAPTER, DEFAULT_OMNI_BASE_MODEL, LocalOmniAdapter
from .local_realtime import LocalVllmRealtimeAdapter, LocalVllmRealtimeSession
from .sglang_realtime import (
    DEFAULT_SGLANG_BASE_URL,
    DEFAULT_SGLANG_MODEL,
    SGLangRealtimeAdapter,
    SGLangRealtimeSession,
)
from .server import GatewayServer, create_gateway_app, mount_gateway

__all__ = [
    "AdapterCapabilities",
    "AdapterEvent",
    "AdapterRegistry",
    "AdapterSession",
    "DEFAULT_DUPLEX_BASE_URL",
    "DEFAULT_DUPLEX_MODEL",
    "DEFAULT_OMNI_ADAPTER",
    "DEFAULT_OMNI_BASE_MODEL",
    "DEFAULT_SGLANG_BASE_URL",
    "DEFAULT_SGLANG_MODEL",
    "DeepSeekRealtimeSimAdapter",
    "DuplexOmniAdapter",
    "LocalVllmRealtimeAdapter",
    "LocalVllmRealtimeSession",
    "GatewayServer",
    "InferenceAdapter",
    "LocalOmniAdapter",
    "RealtimeProviderAdapter",
    "SGLangRealtimeAdapter",
    "SGLangRealtimeSession",
    "SessionConfig",
    "StepProviderAdapter",
    "TurnRequest",
    "build_default_registry",
    "create_gateway_app",
    "mount_gateway",
]
