"""Verda Inference provider profile."""

from typing import Any

from agent.reasoning_effort import clamp_effort, requested_effort
from providers import register_provider
from providers.base import ProviderProfile

KIMI = "kimi-k3-1-pro"
DEEPSEEK = "deepseek-4-1-flash-1017"
GLM = "glm-5-4"

# Verda documents per-model effort lists; the shared wire set across current
# models is none/low/high/max (Kimi defaults to max; DeepSeek defaults off).
_VERDA_EFFORTS: tuple[str, ...] = ("none", "low", "high", "max")


class VerdaProfile(ProviderProfile):
    """Map Hermes reasoning controls to Verda's top-level ``reasoning_effort``.

    Verda rejects a body field named ``extra_body``; the OpenAI SDK merges
    ``extra_body`` into the JSON body, so reasoning must ride the top-level
    kwargs return of ``build_api_kwargs_extras``. Unsupported parameters are
    ignored by Verda, so emitting ``reasoning_effort`` for every model is safe.
    """

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        return _VERDA_EFFORTS

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict | None = None,
        model: str | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if isinstance(reasoning_config, dict) and (
            reasoning_config.get("enabled") is False
            or str(reasoning_config.get("effort") or "").strip().lower() == "none"
        ):
            return {}, {"reasoning_effort": "none"}

        effort = requested_effort(reasoning_config)
        if effort is None:
            return {}, {}  # unset → keep Verda's per-model default

        # Active reasoning uses the Kimi-style low/high/max ladder; ``none`` is
        # handled above so ``minimal`` still clamps down to ``low``.
        clamped = clamp_effort(effort, ("low", "high", "max"))
        if clamped not in _VERDA_EFFORTS:
            return {}, {}
        return {}, {"reasoning_effort": clamped}


verda = VerdaProfile(
    name="verda",
    aliases=("verda-inference", "verda-ai"),
    catalog_aliases=True,  # so /model and normalize_provider resolve the aliases
    display_name="Verda Inference",
    description="Verda — OpenAI-compatible inference from EU datacenters",
    signup_url="https://docs.verda.com/inference/quickstart/",
    # VERDA_API_KEY matches third-party integrations / the user paste; Verda's
    # docs name VERDA_INFERENCE_API_KEY. VERDA_BASE_URL overrides the host.
    env_vars=("VERDA_API_KEY", "VERDA_INFERENCE_API_KEY", "VERDA_BASE_URL"),
    base_url="https://inference.verda.com/v1",
    auth_type="api_key",
    default_aux_model=DEEPSEEK,
    fallback_models=(KIMI, DEEPSEEK, GLM),
    model_capabilities={
        KIMI: {
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_tools": True,
            "context_window": 1_048_576,
        },
        DEEPSEEK: {
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_tools": True,
            "context_window": 1_048_576,
        },
        GLM: {
            "supports_reasoning": True,
            "supports_vision": True,
            "supports_tools": True,
            "context_window": 1_048_576,
        },
    },
)

register_provider(verda)
