"""
OpenRouter LLM factory for CrewAI.

One OpenRouter API key gives access to GPT, Claude and Gemini. CrewAI talks to
OpenRouter in one of two ways:

* ``litellm`` (default): model string ``openrouter/<vendor>/<model>``. Recent
  CrewAI versions serve this through their built-in OpenRouter provider;
  older ones fall back to LiteLLM (installed via ``crewai[litellm]``).
* ``openai_compatible``: model string ``openai/<vendor>/<model>`` with
  ``base_url`` set to OpenRouter. Use this if the LiteLLM route ever breaks.
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any, Optional

import requests

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def get_api_key(explicit: Optional[str] = None) -> str:
    key = explicit or os.getenv("OPENROUTER_API_KEY", "")
    if not key:
        raise RuntimeError(
            "No OpenRouter API key found. Set OPENROUTER_API_KEY in .env "
            "or paste it in the UI sidebar."
        )
    return key


def build_llm(
    model_id: str,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: Optional[int] = 4096,
    seed: Optional[int] = 42,
    transport: str = "litellm",
):
    """Return a CrewAI ``LLM`` routed through OpenRouter."""
    from crewai import LLM

    key = get_api_key(api_key)
    # OpenRouter reads OPENROUTER_API_KEY for the litellm route.
    os.environ["OPENROUTER_API_KEY"] = key

    try:  # some reasoning models reject temperature/seed: drop silently
        import litellm

        litellm.drop_params = True
    except Exception:  # pragma: no cover - litellm optional for openai route
        pass

    prefix = "openrouter" if transport == "litellm" else "openai"
    kwargs: dict[str, Any] = dict(
        model=f"{prefix}/{model_id}",
        base_url=OPENROUTER_BASE_URL,
        api_key=key,
        temperature=temperature,
    )
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    if seed is not None:
        kwargs["seed"] = seed
    return LLM(**kwargs)


@lru_cache(maxsize=4)
def _fetch_models_cached(api_key: str) -> list[dict]:
    resp = requests.get(
        f"{OPENROUTER_BASE_URL}/models",
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("data", [])


def list_openrouter_models(api_key: str = "") -> list[dict]:
    """Live list of OpenRouter models: [{id, name, context_length, pricing}]."""
    out = []
    for m in _fetch_models_cached(api_key or ""):
        out.append(
            {
                "id": m.get("id"),
                "name": m.get("name", m.get("id")),
                "context_length": m.get("context_length"),
                "prompt_price": (m.get("pricing") or {}).get("prompt"),
                "completion_price": (m.get("pricing") or {}).get("completion"),
            }
        )
    return sorted(out, key=lambda x: x["id"] or "")


def model_exists(model_id: str, api_key: str = "") -> Optional[bool]:
    """True/False if the slug is (not) in OpenRouter's live catalog; None if the catalog
    could not be fetched (then nothing can be concluded)."""
    try:
        ids = {m["id"] for m in list_openrouter_models(api_key)}
    except Exception:
        return None
    return model_id in ids


def probe_model(model_id: str, api_key: Optional[str] = None) -> dict:
    """One tiny direct request to OpenRouter. Returns the model and provider that ACTUALLY
    served the request, so every run records what was really called."""
    key = get_api_key(api_key)
    resp = requests.post(
        f"{OPENROUTER_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={"model": model_id, "max_tokens": 16,
              "messages": [{"role": "user", "content": "Reply with the single word: OK"}]},
        timeout=60,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"OpenRouter returned {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    served = data.get("model", "")
    msg = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
    return {
        "requested_model": model_id,
        "served_model": served,
        "provider": data.get("provider", ""),
        "model_matches": same_model(model_id, served),
        "reply": str(msg)[:40],
    }


def _tokens(slug: str) -> tuple[str, set]:
    vendor, _, name = slug.lower().partition("/")
    return vendor, set(re.findall(r"[a-z]+|\d+", name))


def same_model(requested: str, served: str) -> bool:
    """True if ``served`` is the requested model, also when OpenRouter reports it under a
    dated or re-ordered alias (e.g. 'anthropic/claude-4.5-sonnet-20250929' for
    'anthropic/claude-sonnet-4.5'): same vendor and every name/version token present."""
    if not served:
        return False
    if served == requested or served.startswith(requested):
        return True
    rv, rt = _tokens(requested)
    sv, st = _tokens(served)
    return rv == sv and rt <= st


def verify_model(model_id: str, api_key: Optional[str] = None) -> dict:
    """Check that ``model_id`` exists on OpenRouter and record what serves it.
    Raises RuntimeError if the model does not exist or answers as a different model."""
    key = get_api_key(api_key)
    exists = model_exists(model_id, key)
    if exists is False:
        raise RuntimeError(
            f"Model '{model_id}' is not in OpenRouter's current model list. Check the exact "
            "slug (sidebar -> More models -> Load full live list).")
    info = probe_model(model_id, key)
    info["in_catalog"] = exists
    if not info["model_matches"]:
        raise RuntimeError(
            f"Requested '{model_id}' but OpenRouter answered with '{info['served_model']}'. "
            "Stopping so that results are not attributed to the wrong model.")
    return info


def check_connection(model_id: str, api_key: str, transport: str = "litellm") -> str:
    """Verify key + model id before a long run; report what actually answered."""
    info = verify_model(model_id, api_key)
    return (f"OK - served by {info['served_model']}"
            + (f" via {info['provider']}" if info.get("provider") else ""))
