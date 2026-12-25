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
from .qwen4 import Qwen4Adapter, Qwen4Session
from .local_omni import DEFAULT_OMNI_ADAPTER, DEFAULT_OMNI_BASE_MODEL, LocalOmniAdapter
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
    "DEFAULT_OMNI_ADAPTER",
    "DEFAULT_OMNI_BASE_MODEL",
    "DEFAULT_SGLANG_BASE_URL",
    "DEFAULT_SGLANG_MODEL",
    "DeepSeekRealtimeSimAdapter",
    "Qwen4Adapter",
    "Qwen4Session",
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
