#!/usr/bin/env python3
"""Google Colab REST API (v1beta) + hosted MCP client using Python stdlib only."""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import shutil
import ssl
import stat
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Optional

from . import __version__

# Ensure macOS Python.framework finds the system CA bundle for TLS verification.
_vp = ssl.get_default_verify_paths()
if not (_vp.cafile and os.path.exists(_vp.cafile)) and os.path.exists("/etc/ssl/cert.pem"):
    os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/cert.pem")

MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
REST_BASE = "https://colaboratory.googleapis.com/v1beta"
OAUTH_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
OAUTH_TOKEN_URL = "https://oauth2.googleapis.com/token"
COLAB_SCOPES = "https://www.googleapis.com/auth/colaboratory"


def get_config_dir() -> Path:
    """Resolve user config/secrets directory (XDG-compliant, outside the git repo)."""
    override = os.environ.get("COLAB_LLM_HOME", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "colab-llm"
    return Path.home() / ".config" / "colab-llm"


def config_path(filename: str) -> Path:
    return get_config_dir() / filename


def ensure_config_dir() -> Path:
    cfg_dir = get_config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(cfg_dir, stat.S_IRWXU)
    except OSError:
        pass
    return cfg_dir


def write_secret_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, stat.S_IRWXU)
    except OSError:
        pass
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    try:
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    tmp.replace(path)
    try:
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass


def write_secret_json(path: Path, data: Any) -> None:
    write_secret_file(path, json.dumps(data, indent=2) + "\n")


def read_env_file(path: Optional[Path] = None) -> dict[str, str]:
    env_file = path or config_path("env")
    values: dict[str, str] = {}
    if not env_file.exists():
        return values
    for raw in env_file.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def save_env_values(updates: dict[str, str], path: Optional[Path] = None) -> None:
    env_file = path or config_path("env")
    ensure_config_dir()
    current = read_env_file(env_file)
    current.update({k: v for k, v in updates.items() if v is not None})
    lines = [f"{k}={v}" for k, v in sorted(current.items())]
    write_secret_file(env_file, "\n".join(lines) + "\n")


def open_browser_url(url: str, *, no_browser: bool = False) -> bool:
    """Open a URL in the user's browser cross-platform (macOS, Linux, WSL)."""
    if no_browser:
        return False
    try:
        return bool(webbrowser.open(url))
    except Exception:
        return False


class ColabAuthError(RuntimeError):
    """Raised when OAuth/ADC credentials cannot be obtained or refreshed."""


class ColabAPIError(RuntimeError):
    """Raised when the Colab MCP or REST API returns an error."""

    def __init__(self, message: str, code: Optional[Any] = None, raw: Any = None):
        super().__init__(message)
        self.code = code
        self.raw = raw

    @property
    def is_deadline_exceeded(self) -> bool:
        text = f"{self.code} {self}".upper()
        return "DEADLINE_EXCEEDED" in text or "504" in text or "TIMED OUT" in text

    @property
    def is_capacity_error(self) -> bool:
        text = f"{self} {self.raw}".upper()
        return any(k in text for k in ("NO_RUNTIMES", "ASSIGNWITHRETRY", "RESOURCE_EXHAUSTED"))


class ColabAuth:
    """Manages OAuth 2.0 Desktop PKCE tokens with automatic refresh and gcloud ADC fallback."""

    def __init__(self, token_file: Optional[Path] = None):
        self.token_file = token_file or config_path("oauth_token.json")
        self._lock = threading.Lock()

    def load_saved_token(self) -> Optional[dict[str, Any]]:
        if not self.token_file.exists():
            return None
        try:
            return json.loads(self.token_file.read_text(encoding="utf-8"))
        except Exception:
            return None

    def configured_project(self) -> Optional[str]:
        env = read_env_file()
        if os.environ.get("COLAB_GCP_PROJECT"):
            return os.environ["COLAB_GCP_PROJECT"].strip()
        if env.get("COLAB_GCP_PROJECT"):
            return env["COLAB_GCP_PROJECT"].strip()
        tok = self.load_saved_token()
        if tok and tok.get("project_id"):
            return str(tok["project_id"]).strip()
        return None

    def authenticate_with_client_secrets(
        self,
        client_secrets_path: Path,
        project_id: Optional[str] = None,
        open_browser: bool = True,
    ) -> dict[str, Any]:
        """Run a Desktop App OAuth 2.0 PKCE loopback flow and store tokens securely."""
        data = json.loads(Path(client_secrets_path).expanduser().read_text(encoding="utf-8"))
        section = data.get("installed") or data.get("web")
        if not section:
            raise ColabAuthError(
                f"Invalid OAuth client secrets file {client_secrets_path}: missing 'installed' or 'web' key."
            )
        client_id = section.get("client_id")
        client_secret = section.get("client_secret", "")
        resolved_project = project_id or section.get("project_id") or self.configured_project()
        if not client_id:
            raise ColabAuthError("OAuth client secrets JSON is missing client_id.")

        code_verifier = base64.urlsafe_b64encode(secrets.token_bytes(48)).rstrip(b"=").decode("ascii")
        code_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        oauth_state = secrets.token_urlsafe(24)

        result: dict[str, Optional[str]] = {"code": None, "error": None, "state": None}
        done = threading.Event()

        class CallbackHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                params = urllib.parse.parse_qs(parsed.query)
                if "error" in params:
                    result["error"] = params["error"][0]
                    body = b"<h1>Authorization failed</h1><p>You can close this tab.</p>"
                    status = 400
                elif "code" in params:
                    result["code"] = params["code"][0]
                    result["state"] = params.get("state", [None])[0]
                    body = b"<h1>Google Colab authorized</h1><p>Return to your terminal; you can close this tab.</p>"
                    status = 200
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                done.set()

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        server = http.server.HTTPServer(("127.0.0.1", 0), CallbackHandler)
        port = server.server_address[1]
        redirect_uri = f"http://127.0.0.1:{port}"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            query = urllib.parse.urlencode(
                {
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "response_type": "code",
                    "scope": COLAB_SCOPES,
                    "access_type": "offline",
                    "prompt": "consent",
                    "state": oauth_state,
                    "code_challenge": code_challenge,
                    "code_challenge_method": "S256",
                }
            )
            auth_url = f"{OAUTH_AUTH_URL}?{query}"
            print("\nOpen this URL in your browser to authorize Google Colab:\n", file=sys.stderr)
            print(auth_url + "\n", file=sys.stderr)
            open_browser_url(auth_url, no_browser=not open_browser)

            print(f"Waiting for OAuth callback on {redirect_uri} (timeout 300s)...", file=sys.stderr)
            if not done.wait(timeout=300):
                raise ColabAuthError("Timed out waiting for OAuth callback.")
        finally:
            server.shutdown()
            server.server_close()

        if result["error"]:
            raise ColabAuthError(f"OAuth authorization failed: {result['error']}")
        if result["state"] != oauth_state:
            raise ColabAuthError("OAuth state mismatch; aborting.")
        if not result["code"]:
            raise ColabAuthError("No authorization code received.")

        form = {
            "code": result["code"],
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
            "code_verifier": code_verifier,
        }
        if client_secret:
            form["client_secret"] = client_secret
        token_resp = self._post_form(OAUTH_TOKEN_URL, form)
        granted_scope = str(token_resp.get("scope", ""))
        if "colaboratory" not in granted_scope:
            raise ColabAuthError(
                f"Google returned token without the Colab scope (granted: {granted_scope!r}). "
                "Please re-run and ensure 'Read, write, and delete your Colab resources' is checked."
            )
        saved = {
            "access_token": token_resp["access_token"],
            "refresh_token": token_resp.get("refresh_token"),
            "token_type": token_resp.get("token_type", "Bearer"),
            "scope": token_resp.get("scope", COLAB_SCOPES),
            "expires_at": time.time() + float(token_resp.get("expires_in", 3600)),
            "client_id": client_id,
            "client_secret": client_secret,
            "project_id": resolved_project,
            "source": "oauth_pkce",
        }
        write_secret_json(self.token_file, saved)
        if resolved_project:
            save_env_values({"COLAB_GCP_PROJECT": resolved_project})
        return saved

    def _post_form(self, url: str, data: dict[str, str]) -> dict[str, Any]:
        payload = urllib.parse.urlencode(data).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ColabAuthError(f"OAuth token endpoint returned HTTP {exc.code}: {body}") from exc

    def _refresh_saved_token(self, saved: dict[str, Any]) -> dict[str, Any]:
        refresh_token = saved.get("refresh_token")
        client_id = saved.get("client_id")
        if not refresh_token or not client_id:
            raise ColabAuthError("Saved OAuth token expired and has no refresh_token/client_id.")
        form = {
            "client_id": client_id,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
        if saved.get("client_secret"):
            form["client_secret"] = saved["client_secret"]
        resp = self._post_form(OAUTH_TOKEN_URL, form)
        saved["access_token"] = resp["access_token"]
        if resp.get("refresh_token"):
            saved["refresh_token"] = resp["refresh_token"]
        saved["expires_at"] = time.time() + float(resp.get("expires_in", 3600))
        write_secret_json(self.token_file, saved)
        return saved

    def _gcloud_token_and_project(self) -> tuple[str, Optional[str]]:
        if not shutil.which("gcloud"):
            raise ColabAuthError(
                "No saved OAuth token found and 'gcloud' is not installed. "
                "Run: colab-llm auth --client-secrets <path/to/client_secret.json>"
            )
        token_proc = subprocess.run(
            ["gcloud", "auth", "application-default", "print-access-token"],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        if token_proc.returncode != 0 or not token_proc.stdout.strip():
            stderr = token_proc.stderr.strip()
            raise ColabAuthError(
                f"Failed to get token from gcloud ADC ({stderr}). "
                "Run: colab-llm auth --client-secrets <path/to/client_secret.json>"
            )
        token = token_proc.stdout.strip()
        project = self.configured_project()
        if not project:
            proj_proc = subprocess.run(
                ["gcloud", "config", "get-value", "project"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            val = proj_proc.stdout.strip()
            if proj_proc.returncode == 0 and val and val != "(unset)":
                project = val
        return token, project

    def get_access_token_and_project(self) -> tuple[str, Optional[str]]:
        with self._lock:
            saved = self.load_saved_token()
            if saved and saved.get("access_token"):
                expires_at = float(saved.get("expires_at", 0))
                if expires_at - time.time() < 300:
                    if saved.get("refresh_token"):
                        saved = self._refresh_saved_token(saved)
                    else:
                        return self._gcloud_token_and_project()
                project = self.configured_project() or saved.get("project_id")
                return str(saved["access_token"]), project
            return self._gcloud_token_and_project()


def parse_sse_or_json(content_type: str, body_text: str, expected_id: Optional[Any] = None) -> dict[str, Any]:
    """Parse either application/json or text/event-stream MCP responses."""
    text = body_text.strip()
    if not text:
        return {}
    if "text/event-stream" in (content_type or "").lower() or text.startswith(("event:", "data:", ":")):
        messages: list[dict[str, Any]] = []
        data_lines: list[str] = []
        for raw_line in body_text.splitlines():
            line = raw_line.rstrip("\r")
            if line == "":
                if data_lines:
                    payload = "\n".join(data_lines).strip()
                    data_lines = []
                    if payload and payload != "[DONE]":
                        try:
                            messages.append(json.loads(payload))
                        except json.JSONDecodeError:
                            pass
                continue
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
        if data_lines:
            payload = "\n".join(data_lines).strip()
            if payload and payload != "[DONE]":
                try:
                    messages.append(json.loads(payload))
                except json.JSONDecodeError:
                    pass
        if not messages:
            raise ColabAPIError(f"Could not parse SSE response: {body_text[:500]}")
        if expected_id is not None:
            for msg in messages:
                if msg.get("id") == expected_id:
                    return msg
        for msg in reversed(messages):
            if "result" in msg or "error" in msg:
                return msg
        return messages[-1]
    return json.loads(text)


def extract_tool_payload(result: dict[str, Any]) -> Any:
    """Extract structured JSON or text from an MCP tools/call result dict."""
    if not isinstance(result, dict):
        return result
    if result.get("isError"):
        content = result.get("content") or []
        texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
        raise ColabAPIError("\n".join(texts) or json.dumps(result), raw=result)
    if "structuredContent" in result and result["structuredContent"] is not None:
        return result["structuredContent"]
    content = result.get("content") or []
    texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
    if len(texts) == 1:
        raw = texts[0].strip()
        if raw.startswith(("{", "[")):
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return raw
        return raw
    if texts:
        return "\n".join(texts)
    return result


class ColabClient:
    """Client for Google Colab hosted MCP server + REST v1beta endpoints."""

    def __init__(
        self,
        auth: Optional[ColabAuth] = None,
        mcp_endpoint: str = MCP_ENDPOINT,
        rest_base: str = REST_BASE,
    ):
        self.auth = auth or ColabAuth()
        self.mcp_endpoint = mcp_endpoint
        self.rest_base = rest_base.rstrip("/")
        self.session_id: Optional[str] = None
        self._initialized = False
        self._tools_cache: Optional[dict[str, dict[str, Any]]] = None
        self._req_id = 0

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _base_headers(self) -> tuple[dict[str, str], str, Optional[str]]:
        token, project = self.auth.get_access_token_and_project()
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if project:
            headers["x-goog-user-project"] = project
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        return headers, token, project

    def _mcp_post(self, payload: dict[str, Any], timeout: int = 120) -> tuple[int, dict[str, Any]]:
        headers, _, _ = self._base_headers()
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.mcp_endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                for k, v in resp.headers.items():
                    if k.lower() == "mcp-session-id" and v:
                        self.session_id = v
                content_type = resp.headers.get("Content-Type", "")
                raw_body = resp.read().decode("utf-8", errors="replace")
                if not raw_body.strip():
                    return resp.status, {}
                return resp.status, parse_sse_or_json(content_type, raw_body, payload.get("id"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise ColabAPIError(f"MCP HTTP {exc.code}: {body}", code=exc.code, raw=body) from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            raise ColabAPIError(f"MCP request error: {exc}", code="DEADLINE_EXCEEDED") from exc

    def initialize(self) -> None:
        if self._initialized:
            return
        req_id = self._next_id()
        _, resp = self._mcp_post(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "colab-llm", "version": __version__},
                },
            },
            timeout=60,
        )
        if "error" in resp:
            raise ColabAPIError(f"MCP initialize failed: {resp['error']}", code=resp["error"].get("code"), raw=resp)
        try:
            self._mcp_post({"jsonrpc": "2.0", "method": "notifications/initialized"}, timeout=30)
        except ColabAPIError:
            pass
        self._initialized = True

    def list_tools(self, refresh: bool = False) -> dict[str, dict[str, Any]]:
        self.initialize()
        if self._tools_cache is not None and not refresh:
            return self._tools_cache
        req_id = self._next_id()
        _, resp = self._mcp_post({"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}}, timeout=60)
        if "error" in resp:
            raise ColabAPIError(f"tools/list failed: {resp['error']}", code=resp["error"].get("code"), raw=resp)
        tools = resp.get("result", {}).get("tools", [])
        self._tools_cache = {t["name"]: t for t in tools if "name" in t}
        return self._tools_cache

    def _tool_properties(self, name: str) -> dict[str, Any]:
        tools = self.list_tools()
        schema = tools.get(name, {}).get("inputSchema") or {}
        return schema.get("properties") or {}

    def call_tool(self, name: str, arguments: Optional[dict[str, Any]] = None, timeout: int = 650) -> Any:
        self.initialize()
        req_id = self._next_id()
        _, resp = self._mcp_post(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments or {}},
            },
            timeout=timeout,
        )
        if "error" in resp:
            err = resp["error"]
            raise ColabAPIError(
                f"Tool '{name}' failed: {err.get('message', err)}", code=err.get("code"), raw=resp
            )
        return extract_tool_payload(resp.get("result", {}))

    # --- High-level REST helpers ---

    def rest_request(
        self, method: str, path: str, body: Optional[dict[str, Any]] = None, timeout: int = 60
    ) -> dict[str, Any]:
        headers, _, _ = self._base_headers()
        headers.pop("Mcp-Session-Id", None)
        headers["Accept"] = "application/json"
        url = f"{self.rest_base}/{path.lstrip('/')}"
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method.upper())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise ColabAPIError(f"REST {method} {path} HTTP {exc.code}: {err_body}", code=exc.code, raw=err_body) from exc

    def rest_get_runtime(self, runtime_name: str) -> dict[str, Any]:
        return self.rest_request("GET", runtime_name, timeout=30)

    def rest_delete_runtime(self, runtime_name: str) -> dict[str, Any]:
        return self.rest_request("DELETE", runtime_name, timeout=60)

    def rest_list_runtimes(self) -> list[dict[str, Any]]:
        data = self.rest_request("GET", "runtimes", timeout=30)
        return data.get("runtimes", []) if isinstance(data, dict) else []

    # --- Schema-adaptive MCP + REST methods ---

    def get_subscription(self) -> Any:
        try:
            return self.call_tool("get_subscription", {}, timeout=30)
        except ColabAPIError:
            return self.rest_request("GET", "subscription", timeout=30)

    def list_runtime_specs(self) -> list[dict[str, Any]]:
        try:
            payload = self.call_tool("list_runtime_specs", {}, timeout=30)
        except ColabAPIError:
            payload = self.rest_request("GET", "runtimespecs", timeout=30)
        if isinstance(payload, dict):
            return payload.get("runtimeSpecs") or payload.get("runtime_specs") or []
        if isinstance(payload, list):
            return payload
        return []

    @staticmethod
    def find_gpu_spec(
        specs: list[dict[str, Any]], accelerator: str = "G4", shape: str = "auto"
    ) -> Optional[dict[str, Any]]:
        target = accelerator.upper()
        candidates: list[dict[str, Any]] = []
        for item in specs:
            key = item.get("key") or item.get("runtimeSpec") or item
            accel = str(key.get("accelerator", "")).upper()
            variant = str(key.get("variant", "")).upper()
            item_shape = str(key.get("shape", "")).upper()
            match_accel = accel == target or (
                target == "G4" and ("G4" in accel or "RTX_PRO_6000" in accel or "BLACKWELL" in accel)
            )
            match_shape = shape == "auto" or item_shape == shape.upper()
            if "GPU" in variant and match_accel and match_shape:
                candidates.append(item)
        if not candidates:
            return None
        candidates.sort(
            key=lambda x: (
                bool(x.get("eligible", False)),
                str((x.get("key") or x.get("runtimeSpec") or x).get("shape", "")) == "SHAPE_HIGHMEM",
                str((x.get("key") or x.get("runtimeSpec") or x).get("shape", "")) == "SHAPE_STANDARD",
            ),
            reverse=True,
        )
        return candidates[0]

    def list_runtimes(self) -> list[dict[str, Any]]:
        try:
            payload = self.call_tool("list_runtimes", {}, timeout=30)
        except ColabAPIError:
            return self.rest_list_runtimes()
        if isinstance(payload, dict):
            return payload.get("runtimes") or []
        if isinstance(payload, list):
            return payload
        return []

    def get_runtime(self, runtime_name: str) -> dict[str, Any]:
        props = self._tool_properties("get_runtime")
        arg_key = "name" if "name" in props or not props else ("runtime" if "runtime" in props else next(iter(props)))
        try:
            payload = self.call_tool("get_runtime", {arg_key: runtime_name}, timeout=30)
            if isinstance(payload, dict):
                return payload
        except ColabAPIError:
            pass
        return self.rest_get_runtime(runtime_name)

    def create_runtime(
        self,
        runtime_spec: dict[str, Any],
        runtime_id: Optional[str] = None,
        retries: int = 1,
        retry_delay_s: int = 20,
    ) -> dict[str, Any]:
        """Provision a runtime via REST v1beta LRO polling with structured NO_RUNTIMES retry handling."""
        last_err: Optional[Exception] = None
        for attempt in range(1, max(1, retries) + 1):
            request_id = str(uuid.uuid4())
            path = f"runtimes?requestId={urllib.parse.quote(request_id)}"
            if runtime_id:
                path += f"&runtimeId={urllib.parse.quote(runtime_id)}"
            try:
                op = self.rest_request("POST", path, {"runtimeSpec": runtime_spec}, timeout=120)
            except ColabAPIError as exc:
                last_err = exc
                if attempt < retries and (exc.is_capacity_error or exc.is_deadline_exceeded):
                    print(
                        f"[attempt {attempt}/{retries}] Colab pool full / transient error; retrying in {retry_delay_s}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(retry_delay_s)
                    continue
                raise

            if not op.get("name", "").startswith("operations/"):
                return op

            op_name = op["name"]
            meta_rt = (op.get("metadata") or {}).get("runtime")
            deadline = time.time() + 300
            while not op.get("done") and time.time() < deadline:
                time.sleep(5)
                op = self.rest_request("GET", op_name, timeout=30)

            if not op.get("done"):
                raise ColabAPIError(f"Timed out waiting for runtime operation {op_name}", code="DEADLINE_EXCEEDED", raw=op)

            if "error" in op:
                err_obj = op["error"]
                err_json = json.dumps(err_obj)
                last_err = ColabAPIError(
                    f"Runtime allocation failed ({op_name}): {err_json}",
                    code=err_obj.get("code"),
                    raw=op,
                )
                if (last_err.is_capacity_error or last_err.is_deadline_exceeded) and attempt < retries:
                    print(
                        f"[attempt {attempt}/{retries}] Colab pool full (NO_RUNTIMES); retrying in {retry_delay_s}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(retry_delay_s)
                    continue
                raise last_err

            rt = dict(op.get("response") or {})
            if not rt.get("name") and meta_rt:
                rt["name"] = meta_rt
            if rt.get("name") and not rt.get("connectionInfo"):
                try:
                    full_rt = self.get_runtime(rt["name"])
                    if isinstance(full_rt, dict) and full_rt.get("name"):
                        return full_rt
                except ColabAPIError:
                    pass
            return rt

        raise ColabAPIError(f"create_runtime failed after {retries} attempts: {last_err}")

    def create_session(self, runtime_name: str) -> dict[str, Any]:
        props = self._tool_properties("create_session")
        args: dict[str, Any] = {}
        if "parent" in props:
            args["parent"] = runtime_name
        elif "runtime" in props:
            args["runtime"] = runtime_name
        elif "name" in props:
            args["name"] = runtime_name
        else:
            args["runtime"] = runtime_name
        res = self.call_tool("create_session", args, timeout=120)
        if isinstance(res, dict):
            return res
        return {"name": str(res)}

    def execute_code(
        self,
        code: str,
        *,
        session: Optional[str] = None,
        runtime: Optional[str] = None,
        timeout: int = 620,
    ) -> dict[str, Any]:
        if bool(session) == bool(runtime):
            raise ValueError("Provide exactly one of 'session' or 'runtime'.")
        props = self._tool_properties("execute_code")
        exec_id = str(uuid.uuid4())
        args: dict[str, Any] = {}
        if session:
            args["name" if ("name" in props and "session" not in props) else "session"] = session
        elif runtime:
            args["runtime"] = runtime

        args["source" if ("source" in props and "code" not in props) else "code"] = code

        if "execution_id" in props and "executionId" not in props:
            args["execution_id"] = exec_id
        else:
            args["executionId"] = exec_id

        for attempt in range(1, 4):
            try:
                res = self.call_tool("execute_code", args, timeout=timeout)
                if isinstance(res, dict):
                    return res
                return {"stdout": str(res)}
            except ColabAPIError as exc:
                if exc.is_deadline_exceeded and attempt < 3:
                    print(
                        f"execute_code hit DEADLINE_EXCEEDED; re-attaching executionId={exec_id} ({attempt + 1}/3)...",
                        file=sys.stderr,
                    )
                    time.sleep(3)
                    continue
                raise
        raise ColabAPIError("execute_code failed after retries")

    def delete_runtime(self, runtime_name: str) -> None:
        errors: list[str] = []
        try:
            props = self._tool_properties("delete_runtime")
            arg_key = (
                "name" if "name" in props or not props else ("runtime" if "runtime" in props else next(iter(props)))
            )
            self.call_tool("delete_runtime", {arg_key: runtime_name}, timeout=90)
        except Exception as exc:
            errors.append(f"MCP delete_runtime: {exc}")
            try:
                self.rest_delete_runtime(runtime_name)
            except Exception as rest_exc:
                errors.append(f"REST DELETE: {rest_exc}")
                raise ColabAPIError("; ".join(errors)) from rest_exc


def extract_stdout_stderr(exec_result: dict[str, Any]) -> tuple[str, str, Optional[str]]:
    """Normalize stdout/stderr/error across Colab MCP execute_code response shapes."""
    stdout = str(exec_result.get("stdout") or exec_result.get("output") or "")
    stderr = str(exec_result.get("stderr") or "")
    err = exec_result.get("executionError") or exec_result.get("execution_error") or exec_result.get("error")
    if isinstance(err, dict):
        tb = err.get("traceback")
        if isinstance(tb, list):
            err = "\n".join(str(x) for x in tb)
        else:
            err = json.dumps(err)
    return stdout, stderr, (str(err) if err else None)


def parse_marker_json(stdout: str, marker: str = "===JSON_RESULT===") -> dict[str, Any]:
    """Parse structured JSON emitted after a sentinel marker from remote Colab execution."""
    idx = stdout.rfind(marker)
    if idx == -1:
        raise ColabAPIError(f"Remote output missing {marker}. Tail:\n{stdout[-1500:]}")
    tail = stdout[idx + len(marker) :].strip()
    try:
        return json.loads(tail)
    except json.JSONDecodeError as exc:
        raise ColabAPIError(f"Failed to parse JSON after {marker}: {exc}\nRaw:\n{tail[:1500]}") from exc
