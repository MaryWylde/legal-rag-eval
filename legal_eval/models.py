"""Minimal model clients (stdlib only). Each returns a Completion with text, latency and cost.

Providers:
  anthropic:<model>   Anthropic Messages API (ANTHROPIC_API_KEY)
  openai:<model>      OpenAI Chat Completions API (OPENAI_API_KEY)
  claude-cli:<model>  the local `claude` CLI in print mode (uses whatever login the CLI has)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    model: str
    latency_ms: float      # model/API time only
    cost_usd: float | None
    input_tokens: int | None = None
    output_tokens: int | None = None


def _post(url: str, headers: dict, body: dict, timeout: int = 120) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(5):
        req = urllib.request.Request(url, data=data, headers={**headers, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 529) or attempt == 4:
                raise RuntimeError(f"{url}: HTTP {e.code}: {e.read()[:300]!r}") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
        time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


class AnthropicModel:
    def __init__(self, model: str):
        self.model = model
        self.key = os.environ["ANTHROPIC_API_KEY"]

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> Completion:
        t = time.perf_counter()
        d = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
                  {"model": self.model, "max_tokens": max_tokens, "system": system,
                   "messages": [{"role": "user", "content": user}]})
        text = "".join(b.get("text", "") for b in d["content"] if b["type"] == "text")
        u = d.get("usage", {})
        return Completion(text, d.get("model", self.model), (time.perf_counter() - t) * 1000, None,
                          u.get("input_tokens"), u.get("output_tokens"))


class OpenAIModel:
    def __init__(self, model: str):
        self.model = model
        self.key = os.environ["OPENAI_API_KEY"]

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> Completion:
        t = time.perf_counter()
        d = _post("https://api.openai.com/v1/chat/completions", {"Authorization": f"Bearer {self.key}"},
                  {"model": self.model, "max_completion_tokens": max_tokens,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        u = d.get("usage", {})
        return Completion(d["choices"][0]["message"]["content"] or "", d.get("model", self.model),
                          (time.perf_counter() - t) * 1000, None, u.get("prompt_tokens"), u.get("completion_tokens"))


class ClaudeCLIModel:
    """Runs `claude -p` with tools disabled and our own system prompt. Reports API time and list-price cost."""

    def __init__(self, model: str):
        self.model = model

    def complete(self, system: str, user: str, max_tokens: int = 1024) -> Completion:
        cmd = ["claude", "-p", "--model", self.model, "--output-format", "json", "--system-prompt", system,
               "--tools", "", "--strict-mcp-config", "--no-session-persistence"]
        last = None
        for attempt in range(4):
            r = subprocess.run(cmd, input=user, capture_output=True, text=True, timeout=300, cwd="/tmp")
            try:
                d = json.loads(r.stdout)
                if not d.get("is_error"):
                    usage = d.get("modelUsage") or {}
                    model = next(iter(usage), self.model)
                    u = d.get("usage", {})
                    return Completion(d.get("result", ""), model, float(d.get("duration_api_ms") or 0),
                                      d.get("total_cost_usd"), u.get("input_tokens"), u.get("output_tokens"))
                last = d.get("result")
            except json.JSONDecodeError:
                last = (r.stderr or r.stdout)[:300]
            time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"claude CLI failed: {last}")


def get_model(spec: str):
    provider, _, model = spec.partition(":")
    cls = {"anthropic": AnthropicModel, "openai": OpenAIModel, "claude-cli": ClaudeCLIModel}.get(provider)
    if not cls or not model:
        raise ValueError(f"model spec must look like provider:model, got {spec!r}")
    return cls(model)
