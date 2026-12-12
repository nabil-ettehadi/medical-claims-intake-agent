"""Talking to Claude: the client, and turning token usage into dollars.

Every module that calls Claude gets its client from get_client(), so the
API key handling lives in one place.
"""

import os

import anthropic
from dotenv import load_dotenv

from intake.config import MODEL, PRICES_PER_MTOK, REPO_ROOT

# =============================================================================
# 1. The client
# =============================================================================


def get_client() -> anthropic.Anthropic:
    """A Claude API client that uses the key in the repo's .env file.

    The key lives in .env (git-ignored), never in the code: code gets
    pushed to GitHub, and a key on GitHub is a stolen key within minutes.
    load_dotenv() copies the lines of .env into this program's environment
    variables, and anthropic.Anthropic() reads ANTHROPIC_API_KEY from there.
    """
    load_dotenv(REPO_ROOT / ".env")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env (in the "
            "repo root) and put your key from the Claude Console in it."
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
    """
    price_input, price_output = PRICES_PER_MTOK[model]
    return (usage.input_tokens * price_input + usage.output_tokens * price_output) / 1_000_000
