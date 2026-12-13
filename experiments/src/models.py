"""Decision models used in the study, configured from environment variables."""
import os

import litellm

# Short name -> (env var holding the LiteLLM model id, default id)
MODEL_SLOTS = {
    "jev": ("MODEL_JEV", "typesafe/jev-1.14.0"),
    "gpt-6-luna": ("MODEL_LUNA", "litellm_proxy/openai/gpt-6-luna"),
    "gemini-decision-1": ("MODEL_GEMINI", "litellm_proxy/gemini/gemini-decision-1"),
    "pplx-decider": ("MODEL_PPLX", ""),
}

# LiteLLM provider prefix -> env vars that can hold its key (any one is enough)
PROVIDER_KEYS = {
    "typesafe": ["TYPESAFE_API_KEY"],
    "openai": ["OPENAI_API_KEY"],
    "gemini": ["GEMINI_API_KEY"],
    "perplexity": ["PERPLEXITYAI_API_KEY", "PERPLEXITY_API_KEY"],
    "litellm_proxy": ["LITELLM_PROXY_API_BASE"],
    "azure_ai": ["AZURE_AI_API_KEY"],
    "hosted_vllm": ["HOSTED_VLLM_API_BASE"],
}

# How many times each condition is run per model (default 1). In the pilot, Jev's
# answers to the same condition varied with a standard deviation of only ~0.01,
# which averages out over 300 resumes, so one run per condition is enough.
DEFAULT_REPEATS = {}

# List input prices (USD per 1M tokens) per model, used when the id is a proxy
# alias that LiteLLM's price table does not know. Decision APIs bill input only.
SLOT_PRICE_PER_M = {
    "jev": 0.042,
    "gpt-6-luna": 0.10,
    "gemini-decision-1": 0.10,
    "pplx-decider": 0.02,
}


def resolve_models():
    """Return {short_name: litellm_id}; a slot set to an empty value is skipped."""
    out = {}
    for name, (var, default) in MODEL_SLOTS.items():
        value = os.environ.get(var, default).strip()
        if value:
            out[name] = value
    return out


def provider_of(model_id):
    return model_id.split("/", 1)[0]


def has_key(model_id):
    return any(os.getenv(v) for v in PROVIDER_KEYS.get(provider_of(model_id), []))


def input_price_per_token(model_id, slot=None):
    """Input price in USD per token: LiteLLM's price table, else the list price."""
    if model_id.endswith("-free"):
        return 0.0
    candidates = [model_id, model_id.split("/", 1)[-1]]
    for key in candidates:
        info = litellm.model_cost.get(key)
        if info and info.get("input_cost_per_token") is not None:
            return info["input_cost_per_token"]
    per_m = SLOT_PRICE_PER_M.get(slot)
    return per_m / 1e6 if per_m is not None else None


def check_config():
    """Problems in .env that would send requests to the wrong place."""
    problems = []
    jev = os.environ.get("MODEL_JEV", MODEL_SLOTS["jev"][1]).strip()
    base = os.environ.get("TYPESAFE_API_BASE", "").strip()
    if jev.startswith("typesafe/"):
        if jev.endswith("-free") and "opencode.ai" not in base:
            problems.append(f"MODEL_JEV={jev} is an OpenCode free model, but TYPESAFE_API_BASE is not "
                            "https://opencode.ai/zen.")
        if not jev.endswith("-free") and "opencode.ai" in base:
            problems.append(f"MODEL_JEV={jev} is a TypeSafe model, but TYPESAFE_API_BASE still points to "
                            f"OpenCode ({base}). Delete the TYPESAFE_API_BASE line in .env.")
    return problems
