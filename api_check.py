#!/usr/bin/env python3
"""HTTP-only readiness for qwen4: single served model name, auth and generation are distinct assertions."""
from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request

EXPECTED: list[str] = []


class APIError(SystemExit):
    pass


class HTTP401(APIError):
    pass


def authorized(url: str, key: str, payload: dict | None = None) -> bool:
    action = "generation" if payload is not None else "auth/models"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    opener = urllib.request.build_opener(NoRedirect)
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    try:
        with opener.open(request, timeout=180) as response:
            if response.status != 200 or response.url != url:
                raise APIError("HTTP identity or redirect mismatch")
            body = json.loads(response.read().decode())
    except urllib.error.HTTPError as error:
        if error.code == 401:
            raise HTTP401(f"qwen4 401 ({action})") from error
        raise APIError(f"qwen4 HTTP {error.code} ({action})") from error
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as error:
        raise APIError(f"qwen4 API readiness read failed ({action}): {error}") from error
    if payload is None:
        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or [x.get("id") for x in data] != EXPECTED:
            raise APIError(f"qwen4 API model identity mismatch ({action})")
    else:
        choices = body.get("choices") if isinstance(body, dict) else None
        content = choices[0].get("message", {}).get("content") if isinstance(choices, list) and choices and isinstance(choices[0], dict) else None
        if not isinstance(body, dict) or body.get("model") != EXPECTED[0] or not isinstance(content, str) or not content.strip():
            raise APIError(f"qwen4 API generation missing or wrong model ({action}): model={body.get('model') if isinstance(body, dict) else None!r} content_empty={not bool(content and content.strip())}")
    return True


def check(base: str, key: str, model: str) -> None:
    EXPECTED[:] = [model]
    authorized(base + "/models", key)
    try:
        if authorized(base + "/models", "wrong-qwen4-only-key"):
            raise APIError("qwen4 API accepted wrong key (expected 401)")
    except HTTP401:
        pass
    probe = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "max_tokens": 8,
        "temperature": 0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if not authorized(base + "/chat/completions", key, probe):
        raise APIError("qwen4 API generation failed or output identity mismatch")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8889/v1")
    p.add_argument("--api-key", default=None)
    p.add_argument("--model", default="Qwen4-35B-A3B")
    args = p.parse_args(argv)
    key = args.api_key if args.api_key is not None else os.environ.get("QWEN4_API_KEY", "")
    if not key:
        raise APIError("qwen4 runtime secret absent")
    check(args.url, key, args.model)
    print("qwen4 API: identity, auth and generation OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
