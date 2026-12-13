"""Phase 0 smoke test: check that Claude answers with your credentials and settings.

Run from the project root:
    python scripts/smoke_test.py
"""

import sys

import anthropic

from restaurant_recs.config import get_settings


def main() -> int:
    settings = get_settings()
    print(f"Model: {settings.llm_model}")

    try:
        # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
        client = anthropic.Anthropic(timeout=settings.llm_timeout_seconds)
        response = client.messages.create(
            model=settings.llm_model,
            max_tokens=2000,
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": "Say hello in one short sentence."}],
        )
    except anthropic.AuthenticationError:
        return fail(
            "Authentication failed (401): your API key or sign-in is invalid or expired.\n"
            "Run `ant auth login` again, or set a valid ANTHROPIC_API_KEY."
        )
    except anthropic.PermissionDeniedError:
        return fail("Permission denied (403): this key or workspace can't use this model.")
    except anthropic.NotFoundError:
        return fail(f"Model not found (404): check LLM_MODEL in .env (now '{settings.llm_model}').")
    except anthropic.RateLimitError:
        return fail("Rate limited (429) even after retries. Wait a minute and try again.")
    except anthropic.APIConnectionError as exc:
        return fail(
            f"Could not reach api.anthropic.com: {exc}\n"
            "Behind a corporate proxy? Check HTTPS_PROXY. For SSL errors, point "
            "SSL_CERT_FILE at your company's CA bundle (see README)."
        )
    except anthropic.APIStatusError as exc:
        return fail(f"API error {exc.status_code}: {exc.message}")
    except (anthropic.AnthropicError, TypeError) as exc:
        # The SDK raises this when it finds no credentials at all.
        return fail(
            f"{exc}\nNo Anthropic credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY."
        )

    if response.stop_reason == "refusal":
        return fail("The model declined the request (stop_reason = refusal).")

    reply = "".join(block.text for block in response.content if block.type == "text").strip()
    print(f"Reply: {reply}")
    print(
        f"Tokens: {response.usage.input_tokens} in, {response.usage.output_tokens} out. "
        "Smoke test passed."
    )
    return 0


def fail(message: str) -> int:
    print(f"Smoke test FAILED.\n{message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
