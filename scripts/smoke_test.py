"""Phase 0 smoke test: check that the Groq model answers with your key and settings.

Run from the project root:
    python scripts/smoke_test.py
"""

import sys

import groq

from restaurant_recs.config import get_settings


def main() -> int:
    settings = get_settings()
    print(f"Model: {settings.llm_model}")

    try:
        # The key comes from GROQ_API_KEY (environment or .env). If it's unset here,
        # the SDK still looks for GROQ_API_KEY itself and raises GroqError if missing.
        api_key = settings.groq_api_key.get_secret_value() if settings.groq_api_key else None
        client = groq.Groq(api_key=api_key, timeout=settings.llm_timeout_seconds)
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "user", "content": "Say hello in one short sentence."}],
            reasoning_effort="low",
            include_reasoning=False,
            max_completion_tokens=1024,
        )
    except groq.AuthenticationError:
        return fail("Authentication failed (401): your GROQ_API_KEY is invalid or revoked.")
    except groq.PermissionDeniedError:
        return fail("Permission denied (403): this key can't use this model.")
    except groq.NotFoundError:
        return fail(f"Model not found (404): check LLM_MODEL in .env (now '{settings.llm_model}').")
    except groq.RateLimitError:
        return fail("Rate limited (429) even after retries. Wait a minute and try again.")
    except groq.APIConnectionError as exc:
        return fail(
            f"Could not reach api.groq.com: {exc}\n"
            "Behind a corporate proxy? Check HTTPS_PROXY. For SSL errors, point "
            "SSL_CERT_FILE at your company's CA bundle (see README)."
        )
    except groq.APIStatusError as exc:
        return fail(f"API error {exc.status_code}: {exc.message}")
    except groq.GroqError as exc:
        # Raised when no API key can be found at all.
        return fail(f"{exc}\nNo Groq API key found. Set GROQ_API_KEY (see README).")

    choice = response.choices[0]
    reply = (choice.message.content or "").strip()
    if not reply:
        return fail(f"Empty reply (finish_reason = {choice.finish_reason}).")
    print(f"Reply: {reply}")
    usage = response.usage
    if usage:
        print(f"Tokens: {usage.prompt_tokens} in, {usage.completion_tokens} out.")
    print("Smoke test passed.")
    return 0


def fail(message: str) -> int:
    print(f"Smoke test FAILED.\n{message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
