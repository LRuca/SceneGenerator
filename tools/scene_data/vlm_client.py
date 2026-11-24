"""One Venus chat-completions entry point shared by the VLM pipeline stages.

The key is read from OPENAI_API_KEY only. Provider errors are reduced to their
type and HTTP status because they may echo request headers or image payloads.
"""
import base64
import json
import os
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


def chat(system, parts, model=MODEL, base_url=BASE_URL, timeout=180):
    from openai import APIError, OpenAI

    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("Set OPENAI_API_KEY for the Venus request")
    try:
        with OpenAI(base_url=base_url, timeout=timeout, max_retries=0) as client:
            response = client.chat.completions.create(
                model=model, messages=[{"role": "system", "content": system},
                                       {"role": "user", "content": parts}])
    except APIError as exc:
        status = getattr(exc, "status_code", None)
        raise RuntimeError(f"Venus request failed ({type(exc).__name__}, HTTP {status})") from None
    if not getattr(response, "choices", None):
        raise RuntimeError("Venus endpoint returned no completion choices")
    return response.model_dump(mode="json")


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


def usage(raw):
    value = raw.get("usage") or {}
    return {key: int(value.get(key) or 0) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
