"""Talking to Claude: the client, and turning token usage into dollars.

Every module that calls Claude gets its client from get_client(), so the
API key handling lives in one place.
"""

import os

import anthropic
from dotenv import load_dotenv

from intake.config import PRICE_PER_MTOK_INPUT, PRICE_PER_MTOK_OUTPUT, REPO_ROOT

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


def cost_in_dollars(usage) -> float:
    """What one API call cost, from the `usage` object on the response.

    usage.input_tokens   tokens we sent (instructions + the claim)
    usage.output_tokens  tokens the LLM model wrote, INCLUDING any hidden
                         thinking, which is billed as output. With adaptive
                         thinking the LLM model decides how much to think,
                         sometimes not at all.
    """
    return (
        usage.input_tokens * PRICE_PER_MTOK_INPUT
        + usage.output_tokens * PRICE_PER_MTOK_OUTPUT
    ) / 1_000_000
