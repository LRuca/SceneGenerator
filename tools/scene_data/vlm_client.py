"""One Venus chat-completions entry point shared by the VLM pipeline stages.

The key is read from OPENAI_API_KEY only. Provider errors are reduced to their
type and HTTP status because they may echo request headers or image payloads.
"""
import base64
import json
import os
import sys
import time
from pathlib import Path

BASE_URL = "http://v2.open.venus.oa.com/llmproxy"
MODEL = "gpt-6.2-astra"


def image_part(image):
    """JPEG path or bytes -> one chat content part."""
    data = image if isinstance(image, (bytes, bytearray)) else Path(image).read_bytes()
    return {"type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")}}


def text_part(value):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return {"type": "text", "text": text}


RETRIES = int(os.environ.get("SCENE_VLM_RETRIES", "8"))  # attempts after the first one
WAIT_S = float(os.environ.get("SCENE_VLM_WAIT_S", "15"))  # first backoff; doubles, capped
MAX_WAIT_S = 300.0


def transient(exc):
    """Connection drops, timeouts, rate limits and 5xx are worth waiting for; 4xx are not."""
    from openai import APIConnectionError, APITimeoutError, APIStatusError

    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    return isinstance(exc, EmptyCompletion)


class EmptyCompletion(RuntimeError):
    pass


class VLMRequestError(RuntimeError):
    def __init__(self, label, attempts, status=None):
        super().__init__(f"Venus request failed ({label}) after {attempts} attempt(s)")
        self.status_code = status


def backoff(attempt, wait_s=None):
    base = WAIT_S if wait_s is None else wait_s
    return min(MAX_WAIT_S, base * 2 ** attempt)


def chat(system, parts, model=MODEL, base_url=BASE_URL, timeout=180, retries=None, wait_s=None, sleep=time.sleep):
    """One completion with bounded retry; transient failures wait base*2^k (<=300 s) and retry."""
    from openai import APIError, OpenAI

    if not base_url or not model:
        raise ValueError("The VLM model and provider endpoint must be explicit")
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("Set OPENAI_API_KEY for the Venus request")
    retries = RETRIES if retries is None else retries
    messages = [{"role": "system", "content": system}, {"role": "user", "content": parts}]
    for attempt in range(retries + 1):
        try:
            with OpenAI(base_url=base_url, timeout=timeout, max_retries=0) as client:
                response = client.chat.completions.create(model=model, messages=messages)
            if not getattr(response, "choices", None):
                raise EmptyCompletion("Venus endpoint returned no completion choices")
            return response.model_dump(mode="json")
        except (APIError, EmptyCompletion) as exc:
            status = getattr(exc, "status_code", None)
            label = f"{type(exc).__name__}, HTTP {status}"
            if attempt == retries or not transient(exc):
                raise VLMRequestError(label, attempt + 1, status) from None
            delay = backoff(attempt, wait_s)
            print(f"[vlm_client] {label}; retry {attempt + 1}/{retries} in {delay:.0f}s", file=sys.stderr, flush=True)
            sleep(delay)


def parse_json(raw):
    choice = raw["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("VLM response was truncated")
    text = choice["message"].get("content")
    if not isinstance(text, str):
        raise ValueError("No final text in VLM response")
    text = text.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Expected one JSON object")
    return result


def chat_json(system, parts, parse=None, parse_retries=2, sleep=time.sleep, **kwargs):
    """chat() plus re-asking when the reply is truncated or not the expected JSON; returns (raw, doc)."""
    parse = parse or parse_json
    for attempt in range(parse_retries + 1):
        raw = chat(system, parts, sleep=sleep, **kwargs)
        try:
            return raw, parse(raw)
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            if attempt == parse_retries:
                raise
            print(f"[vlm_client] unusable reply ({type(exc).__name__}); re-asking {attempt + 1}/{parse_retries}",
                  file=sys.stderr, flush=True)
            sleep(5)


def usage(raw):
    value = raw.get("usage") or {}
    return {key: int(value.get(key) or 0) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
