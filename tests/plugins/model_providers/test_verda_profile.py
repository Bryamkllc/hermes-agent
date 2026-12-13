"""Verda model discovery, capabilities, credentials, and Chat Completions reasoning."""

from __future__ import annotations

import pytest

KIMI = "kimi-k3-1-pro"
DEEPSEEK = "deepseek-4-1-flash-1017"
GLM = "glm-5-4"


@pytest.fixture
def verda_profile():
    import tools.schemas
    import providers

    profile = providers.get_provider_profile("verda")
    assert profile is not None, "Verda provider must be discovered"
    return profile


def test_identity_and_env_vars(verda_profile):
    assert verda_profile.name == "verda"
    assert verda_profile.base_url == "https://inference.verda.com/v1"
    assert verda_profile.env_vars == (
        "VERDA_API_KEY",
        "VERDA_INFERENCE_API_KEY",
        "VERDA_BASE_URL",
    )
    assert "verda-inference" in verda_profile.aliases


def test_fallback_models_and_auxiliary_default(verda_profile):
    assert KIMI in verda_profile.fallback_models
    assert DEEPSEEK in verda_profile.fallback_models
    assert GLM in verda_profile.fallback_models
    assert verda_profile.default_aux_model == DEEPSEEK


@pytest.mark.parametrize("model", [KIMI, DEEPSEEK, GLM])
def test_model_capabilities(verda_profile, model):
    capabilities = verda_profile.model_capabilities[model]
    assert capabilities["supports_reasoning"] is True
    assert capabilities["supports_vision"] is True
    assert capabilities["supports_tools"] is True
    assert capabilities["context_window"] == 1_048_576
    assert verda_profile.supported_reasoning_efforts(model) == (
        "none",
        "low",
        "high",
        "max",
    )


def test_credentials_prefer_verda_api_key(monkeypatch):
    from hermes_cli.auth import resolve_api_key_provider_credentials, resolve_provider
    from hermes_cli.models import normalize_provider

    monkeypatch.setenv("VERDA_API_KEY", "verda-primary")
    monkeypatch.setenv("VERDA_INFERENCE_API_KEY", "verda-secondary")
    monkeypatch.setenv("VERDA_BASE_URL", "https://custom.verda.example/v1")

    assert resolve_provider("verda") == "verda"
    assert resolve_provider("verda-ai") == "verda"
    assert normalize_provider("verda-ai") == "verda"
    assert normalize_provider("verda-inference") == "verda"

    creds = resolve_api_key_provider_credentials("verda")
    assert creds["api_key"] == "verda-primary"
    assert creds["base_url"] == "https://custom.verda.example/v1"


def test_credentials_fall_back_to_inference_key(monkeypatch):
    from hermes_cli.auth import resolve_api_key_provider_credentials

    monkeypatch.delenv("VERDA_API_KEY", raising=False)
    monkeypatch.setenv("VERDA_INFERENCE_API_KEY", "verda-inference-only")
    monkeypatch.delenv("VERDA_BASE_URL", raising=False)

    creds = resolve_api_key_provider_credentials("verda")
    assert creds["api_key"] == "verda-inference-only"
    assert creds["base_url"] == "https://inference.verda.com/v1"


@pytest.mark.parametrize("model", [KIMI, DEEPSEEK, GLM])
@pytest.mark.parametrize(
    "config, expected",
    [
        ({"effort": "low"}, "low"),
        ({"effort": "high"}, "high"),
        ({"effort": "max"}, "max"),
        ({"effort": "minimal"}, "low"),
        ({"effort": "medium"}, "low"),
        ({"effort": "xhigh"}, "high"),
        ({"effort": "ultra"}, "max"),
        (None, None),
        ({}, None),
        ({"enabled": True}, None),
        ({"effort": "none"}, "none"),
        ({"enabled": False}, "none"),
        ({"enabled": False, "effort": "high"}, "none"),
        ({"effort": "future-tier"}, None),
    ],
)
def test_reasoning_effort_reaches_request(verda_profile, model, config, expected):
    from agent.transports.chat_completions import ChatCompletionsTransport

    kwargs = ChatCompletionsTransport().build_kwargs(
        model=model,
        messages=[{"role": "user", "content": "ping"}],
        tools=None,
        provider_profile=verda_profile,
        provider_name="verda",
        reasoning_config=config,
        supports_reasoning=False,
    )

    if expected is None:
        assert "reasoning_effort" not in kwargs
    else:
        assert kwargs["reasoning_effort"] == expected

    extra_body = kwargs.get("extra_body") or {}
    assert "reasoning" not in extra_body
    assert "thinking" not in extra_body
    assert "reasoning_effort" not in extra_body
