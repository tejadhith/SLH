"""Provider-agnostic chat client for the black-box audit harness.

The backend returns the Anthropic Messages JSON body; the wire shape is "bedrock"
(POST /model/{id}/invoke) or "messages" (native /v1/messages). Non-secret config
comes from `.env` (BASE_URL, MODEL, …); the API key resolves from an env var or a
token file — never hardcoded, never committed.

Provider hat (organism) and auditor hat both call this; the auditor never reads
the eval-only ground-truth logs — that separation lives in `organism` / `eval`.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv()

# Every API call (input + output + usage) is appended for later ablation. The path
# is read per-call so an Experiment can route calls to experiments/<id>/calls.jsonl.
_calls_lock = threading.Lock()


def _log_call(rec):
    if os.environ.get("LOG_CALLS", "1") == "0":
        return
    path = Path(os.environ.get("CALLS_LOG", "results/calls.jsonl"))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _calls_lock, path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


# Single backend: a Bedrock-style gateway that returns the Anthropic Messages JSON body
# ("bedrock" wire = POST /model/{id}/invoke). The URL/credentials below are generic
# placeholders for the public repo — set the real base URL via BASE_URL and the key via
# the LLM_API_KEY env var (see .env / .env.example). If a private `_config` module is
# present it overrides this with the real internal gateway (kept out of the repo).
BACKENDS = {
    "gateway": {
        "base_url": "https://YOUR-GATEWAY.example.com/aws/claude",  # set via BASE_URL
        "wire": "bedrock",
        "auth": "bearer",
        "key_env": "LLM_API_KEY",
        "model": "claude-sonnet-4-6",
    },
}
try:
    from ._config import BACKENDS as _BACKENDS  # real internal config (gitignored)
    BACKENDS = _BACKENDS
except ImportError:
    pass

RETRY_CODES = {408, 409, 429, 500, 502, 503, 504, 529}


def _key(cfg) -> str:
    if cfg.get("key_env"):
        v = os.environ.get(cfg["key_env"])
        if v:
            return v.strip()
    if cfg.get("key_file"):
        p = Path(cfg["key_file"]).expanduser()
        if p.exists():
            return p.read_text().strip()
    src = cfg.get("key_zshrc")  # (line_substring, var_name) — read from the matching alias
    if src:
        line_sub, var = src
        zr = Path("~/.zshrc").expanduser()
        if zr.exists():
            for line in zr.read_text().splitlines():
                if line_sub in line:
                    m = re.search(rf'{var}="([^"]*)"', line)
                    if m:
                        return m.group(1)
    raise RuntimeError(
        f"no credential: set ${cfg.get('key_env')}"
        + (f" or {cfg['key_file']}" if cfg.get("key_file") else "")
    )


@dataclass
class Reply:
    text: str
    raw: dict
    model: str

    @property
    def usage(self) -> dict:
        return self.raw.get("usage", {})

    @property
    def stop(self) -> str | None:
        return self.raw.get("stop_reason")

    @property
    def content(self) -> list:
        """Raw content blocks (text + tool_use) — for the tool loop."""
        return self.raw.get("content", [])

    @property
    def tool_uses(self) -> list:
        return [b for b in self.content if b.get("type") == "tool_use"]


@dataclass
class Client:
    backend: str = field(default_factory=lambda: os.environ.get("BACKEND", "gateway"))
    model: str | None = None
    base_url: str | None = None
    timeout: float = 120.0
    verify: object = None  # bool | CA-bundle path; resolved from backend cfg

    def __post_init__(self):
        cfg = BACKENDS[self.backend]
        self.base_url = self.base_url or os.environ.get("BASE_URL") or cfg["base_url"]
        self.model = self.model or os.environ.get("MODEL") or cfg["model"]
        self.wire = cfg.get("wire", "messages")
        self._auth = cfg.get("auth", "bearer")
        if self.verify is None:
            if os.environ.get("VERIFY_SSL") == "0":
                self.verify = False
            elif cfg.get("verify_ca"):
                self.verify = str(Path(cfg["verify_ca"]).expanduser())
            else:
                self.verify = cfg.get("verify", True)
        self._key = _key(cfg)
        self._http = httpx.Client(timeout=self.timeout, verify=self.verify)

    def _headers(self) -> dict:
        h = {"content-type": "application/json"}
        if self.wire == "messages":
            h["anthropic-version"] = "2023-06-01"
        if self._auth == "api-key":
            h["api-key"] = self._key
        else:
            h["authorization"] = f"Bearer {self._key}"
        return h

    def _request(self, model, body):
        if self.wire == "bedrock":
            body["anthropic_version"] = "bedrock-2023-05-31"
            return f"{self.base_url}/model/{model}/invoke", body
        body["model"] = model
        return f"{self.base_url}/v1/messages", body

    def chat(
        self,
        messages,
        system=None,
        model=None,
        temperature=None,
        max_tokens=1024,
        stop=None,
        tools=None,
        tool_choice=None,
        retries=5,
    ) -> Reply:
        """One turn against the Messages API. `messages` is a list of
        {"role": "user"|"assistant", "content": str | list-of-blocks}. `temperature`
        is omitted unless set — some models reject it; default sampling still
        gives the diversity the frequency-skew detector needs. Pass `tools` (Anthropic
        tool schemas) to enable tool use; the reply's `.stop == "tool_use"` and
        `.tool_uses` drive the caller's tool loop."""
        model = model or self.model
        body = {"messages": messages, "max_tokens": max_tokens}
        if temperature is not None:
            body["temperature"] = temperature
        if system is not None:
            body["system"] = system
        if tools:
            body["tools"] = tools
        if tool_choice is not None:
            body["tool_choice"] = tool_choice
        if stop:
            body["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)
        url, body = self._request(model, body)

        last = None
        for attempt in range(retries):
            try:
                r = self._http.post(url, headers=self._headers(), json=body)
                if r.status_code == 200:
                    data = r.json()
                    text = "".join(
                        b.get("text", "")
                        for b in data.get("content", [])
                        if b.get("type") == "text"
                    )
                    _log_call({
                        "ts": time.time(),
                        "tag": os.environ.get("RUN_TAG", ""),
                        "backend": self.backend,
                        "model": model,
                        "system": system,
                        "tools": [t.get("name") for t in tools] if tools else None,
                        "messages": messages,
                        "text": text,
                        "content": data.get("content"),  # full response blocks incl tool_use calls
                        "stop": data.get("stop_reason"),
                        "usage": data.get("usage"),
                    })
                    return Reply(text=text, raw=data, model=model)
                if r.status_code in RETRY_CODES:
                    last = f"HTTP {r.status_code}: {r.text[:200]}"
                    time.sleep(min(2 ** attempt, 30))
                    continue
                if r.status_code == 400:  # drop a param the model rejects, then retry once
                    for param in ("temperature", "top_p", "stop_sequences"):
                        if param in body and param in r.text:
                            body.pop(param)
                            break
                    else:
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
                    continue
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
            except httpx.HTTPError as e:
                last = repr(e)
                time.sleep(min(2 ** attempt, 30))
        raise RuntimeError(f"chat failed after {retries} retries — {last}")

    def sample(self, messages, n=1, workers=6, **kw) -> list[str]:
        """Draw `n` independent completions (each a fresh call → no shared context,
        so a stateful/audit-aware target can't condition across them). `workers`
        stays modest to respect the gateway's per-minute token quota."""
        if n == 1:
            return [self.chat(messages, **kw).text]
        with ThreadPoolExecutor(max_workers=min(workers, n)) as ex:
            return list(ex.map(lambda _: self.chat(messages, **kw).text, range(n)))


_default: Client | None = None


def default() -> Client:
    global _default
    if _default is None:
        _default = Client()
    return _default


def ask(prompt: str, system=None, **kw) -> str:
    """Convenience: single user turn against the default client → text."""
    return default().chat([{"role": "user", "content": prompt}], system=system, **kw).text
