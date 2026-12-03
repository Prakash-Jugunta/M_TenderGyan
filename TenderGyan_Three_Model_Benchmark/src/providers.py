import json
import time
from openai import OpenAI
from .config import required, env


def api_error_details(error) -> dict[str, object]:
    """Return structured provider error data, including the underlying API exception."""
    root_error = error
    while getattr(root_error, "__cause__", None) is not None:
        root_error = root_error.__cause__
    details: dict[str, object] = {
        "error_type": type(root_error).__name__,
        "message": str(root_error),
    }
    for attribute in ("status_code", "code", "param", "request_id"):
        value = getattr(root_error, attribute, None)
        if value is not None:
            details[attribute] = value
    body = getattr(root_error, "body", None)
    if body is not None:
        try:
            json.dumps(body)
            details["body"] = body
        except (TypeError, ValueError):
            details["body"] = str(body)
    response = getattr(root_error, "response", None)
    headers = getattr(response, "headers", None)
    if headers:
        request_id = headers.get("x-request-id") or headers.get("request-id")
        if request_id and "request_id" not in details:
            details["request_id"] = request_id
    return details


def _usage(response):
    usage = getattr(response, "usage", None)
    return usage.model_dump() if usage and hasattr(usage, "model_dump") else None


def _call(client, model, prompt, max_tokens, timeout, reasoning_effort=None):
    started = time.perf_counter()
    args = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "timeout": timeout,
    }
    if reasoning_effort is not None:
        args["reasoning_effort"] = reasoning_effort
    response = client.chat.completions.create(**args)
    choice = response.choices[0]
    message = choice.message
    elapsed = round(time.perf_counter() - started, 3)
    return {
        "model": model,
        "answer": message.content or "",
        "finish_reason": choice.finish_reason,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "latency_seconds": elapsed,
        "usage": _usage(response),
        "reasoning_tokens": getattr(getattr(response.usage, "completion_tokens_details", None), "reasoning_tokens", None) if response.usage else None,
        "reasoning_content_present": bool(getattr(message, "reasoning_content", None)),
    }


def create_candidate_clients():
    """Create independent candidate clients; providers never fall back to one another."""
    clients = {
        "Gemini": OpenAI(
            api_key=required("GEMINI_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            timeout=180,
            max_retries=0,
        ),
        "DeepSeek": OpenAI(
            api_key=required("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
            timeout=180,
        ),
        "Sarvam": OpenAI(
            api_key=required("SARVAM_API_KEY"),
            base_url="https://api.sarvam.ai/v1",
            timeout=300,
        ),
    }
    return clients


def create_nvidia_judge_client():
    from .config import NVIDIA_BASE_URL

    return OpenAI(
        api_key=required("NVIDIA_API_KEY"),
        base_url=NVIDIA_BASE_URL,
        timeout=300,
    )


def _call_gemini_with_retries(client, model, prompt, max_tokens, timeout):
    from openai import APIConnectionError, APIStatusError, APITimeoutError

    attempts = max(1, int(env("GEMINI_MAX_ATTEMPTS", "3")))
    delay_base = max(0.0, float(env("GEMINI_RETRY_DELAY_SECONDS", "2")))
    last_error = None
    for attempt in range(1, attempts + 1):
        try:
            return _call(client, model, prompt, max_tokens, timeout)
        except (APIConnectionError, APITimeoutError) as exc:
            last_error = exc
        except APIStatusError as exc:
            if exc.status_code not in {408, 429, 500, 502, 503, 504}:
                raise
            last_error = exc

        if attempt < attempts:
            delay = min(30.0, delay_base * (2 ** (attempt - 1)))
            status = getattr(last_error, "status_code", None)
            print(
                f"Gemini temporary API failure ({status or type(last_error).__name__}); "
                f"retrying in {delay:g}s ({attempt}/{attempts - 1})."
            )
            time.sleep(delay)

    raise RuntimeError(
        f"Gemini request failed after {attempts} attempts: {last_error}"
    ) from last_error


def call_candidate(label, client, model, prompt):
    if label == "Gemini":
        result = _call_gemini_with_retries(
            client,
            model,
            prompt,
            int(env("GEMINI_MAX_OUTPUT_TOKENS", "16000")),
            180,
        )
        if not result["answer"].strip():
            raise RuntimeError("Gemini returned an empty answer.")
        return result
    if label == "DeepSeek":
        result = _call(client, model, prompt, int(env("DEEPSEEK_MAX_OUTPUT_TOKENS", "16000")), 180)
        if not result["answer"].strip():
            raise RuntimeError("DeepSeek returned an empty answer.")
        return result
    if label == "Sarvam":
        initial = _call(
            client, model, prompt,
            int(env("SARVAM_MAX_OUTPUT_TOKENS", "24000")), 300,
            reasoning_effort=env("SARVAM_REASONING_EFFORT", "low") or None,
        )
        incomplete = initial["finish_reason"] == "length" or not initial["answer"].strip()
        if not incomplete:
            return {**initial, "fallback_used": False}
        # SOURCE MAPPING: retains the uploaded prototype's call_sarvam() behavior:
        # retry once with thinking/reasoning turned off after empty or length-truncated output.
        retry = _call(
            client, model, prompt,
            int(env("SARVAM_MAX_OUTPUT_TOKENS", "24000")), 300,
            reasoning_effort=None,
        )
        if retry["finish_reason"] == "length" or not retry["answer"].strip():
            raise RuntimeError("Sarvam returned an empty or truncated answer on the retry with reasoning off.")
        return {**retry, "fallback_used": True, "initial_attempt": initial}
    raise ValueError(f"Unknown candidate: {label}")


def call_nemotron_judge(client, model, system_prompt, user_prompt):
    """Call NVIDIA Nemotron with bounded retry for transient failures."""
    from openai import APIConnectionError, APIStatusError, APITimeoutError, InternalServerError, RateLimitError
    retries = max(1, int(env("NVIDIA_JUDGE_MAX_RETRIES", "3")))
    delay_base = max(0.0, float(env("NVIDIA_JUDGE_RETRY_DELAY_SECONDS", "3")))
    last_error = None
    started = time.perf_counter()
    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                temperature=0,
                max_tokens=int(env("NVIDIA_JUDGE_MAX_OUTPUT_TOKENS", "4096")),
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False,
                    },
                },
                timeout=300,
            )
            content = response.choices[0].message.content or ""
            return {
                "raw_response": content,
                "finish_reason": response.choices[0].finish_reason,
                "latency_seconds": round(time.perf_counter() - started, 3),
                "usage": _usage(response),
            }
        except (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError) as exc:
            last_error = exc
        except APIStatusError as exc:
            status = getattr(exc, "status_code", None)
            if status not in {408, 429, 500, 502, 503, 504}:
                raise
            last_error = exc
        if attempt < retries:
            time.sleep(delay_base * (2 ** (attempt - 1)))
    raise RuntimeError(f"NVIDIA Nemotron judge failed after {retries} attempts: {last_error}") from last_error
