"""Talking to the LLM model: the client, turning token usage into dollars, and
a fingerprint of what we send.

Every module that calls the LLM model gets its client from get_client(), so
the API key handling lives in one place.
"""

import base64
import hashlib
import io
import json
import os
from pathlib import Path

import anthropic
from dotenv import dotenv_values, load_dotenv
from PIL import Image

from intake.config import (CACHE_READ_SHARE, CACHE_WRITE_SHARE, FALLBACK_PRICES_PER_MTOK, MODEL, PRICES_PER_MTOK,
                           REPO_ROOT, UNKNOWN_PRICES_PER_MTOK)

# =============================================================================
# 1. The client
# =============================================================================


def get_client() -> anthropic.Anthropic:
    """A Claude API client, with the key from the environment or a .env file.

    The key lives in .env (git-ignored), never in the code: code gets
    pushed to GitHub, and a key on GitHub is a stolen key within minutes.
    anthropic.Anthropic() reads ANTHROPIC_API_KEY from the environment
    variables, where the first of these puts it:
      1. the environment itself;
      2. the repository's .env, when the code runs from a copy of the
         repository: load_dotenv() copies its lines into the environment;
      3. the ANTHROPIC_API_KEY line of a .env in the current folder, for the
         installed command (claim-intake). That line only: a .env someone
         else left in a folder must not send the key to another server
         (ANTHROPIC_BASE_URL).
    """
    load_dotenv(REPO_ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        key = dotenv_values(Path.cwd() / ".env").get("ANTHROPIC_API_KEY")
        if key:
            os.environ["ANTHROPIC_API_KEY"] = key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. Set it in the environment, or write ANTHROPIC_API_KEY=<your key> "
            "in a .env file in the current folder (or in the repository's root folder, as .env.example shows)."
        )
    # The SDK already retries rate-limit and server errors (2 retries by
    # default), so we don't write our own retry loop.
    return anthropic.Anthropic()


# =============================================================================
# 2. Cost
# =============================================================================


def cost_in_dollars(usage, model: str = MODEL) -> float:
    """What one API call to `model` cost, from the `usage` object on the response.

    usage.input_tokens   tokens we sent (instructions + the claim)
    usage.output_tokens  tokens the LLM model wrote, INCLUDING any hidden
                         thinking, which is billed as output. With adaptive
                         thinking the LLM model decides how much to think,
                         sometimes not at all.
    usage.iterations     each attempt of the call. A request `model` declines
                         can be answered by a fallback model in the same call
                         (extractor.py): the counts above are then the
                         answer's only, and each attempt is billed at the
                         prices of the model that ran it (config.py).
    """
    attempts = getattr(usage, "iterations", None) or [usage]
    return sum(_attempt_cost(attempt, getattr(attempt, "model", None) or model) for attempt in attempts)


def _attempt_cost(attempt, model: str) -> float:
    prices = PRICES_PER_MTOK | FALLBACK_PRICES_PER_MTOK
    price_input, price_output = prices.get(model, UNKNOWN_PRICES_PER_MTOK)
    cache_read = (getattr(attempt, "cache_read_input_tokens", None) or 0) * CACHE_READ_SHARE.get(model, 0.1)
    cache_write = (getattr(attempt, "cache_creation_input_tokens", None) or 0) * CACHE_WRITE_SHARE
    return ((attempt.input_tokens + cache_read + cache_write) * price_input
            + attempt.output_tokens * price_output) / 1_000_000


# =============================================================================
# 3. What we send: a fingerprint of the requests
# =============================================================================
# A saved result is only worth something while the code still sends the same
# requests. Every run records this fingerprint; resuming a run, and every
# report, compares it with what today's code would send.


def _describe(value):
    """A request with each picture replaced by its size, colour mode and a hash of its pixels,
    and each PDF by a hash of its bytes.

    The pixels are hashed after decoding the PNG, so how the PNG was compressed
    does not count; what the LLM model would see does: the page or the part of
    it, the dpi, the orientation.
    """
    if isinstance(value, dict):
        source = value.get("source")
        if isinstance(source, dict) and source.get("type") == "base64":
            data = base64.b64decode(source["data"])
            if value.get("type") == "image":
                image = Image.open(io.BytesIO(data))
                pixels = hashlib.sha256(image.tobytes()).hexdigest()[:16]
                return {**value, "source": {**source, "data": f"{image.width}x{image.height} {image.mode} {pixels}"}}
            if value.get("type") == "document":
                return {**value, "source": {**source, "data": "sha256 " + hashlib.sha256(data).hexdigest()[:16]}}
        return {key: _describe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_describe(item) for item in value]
    return value


def request_fingerprint(requests: list[dict], details=None) -> str:
    """A short hash of every setting of the requests: the model, max_tokens, the effort,
    the prompts, the output schema and every content block (see _describe for pictures).
    details: anything else that decides what is asked (for the re-read: where each
    close-up was cut, which box each flagged value sends the LLM model to), as plain
    JSON values. Change any of them and the fingerprint changes."""
    text = json.dumps({"requests": [_describe(request) for request in requests], "details": details}, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
