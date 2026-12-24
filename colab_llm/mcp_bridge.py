#!/usr/bin/env python3
"""Stdio-to-Streamable-HTTP MCP bridge for Google Colab (https://colaboratory.googleapis.com/mcp).

Attaches fresh OAuth 2.0 Bearer tokens (from ~/.config/colab-llm/oauth_token.json or gcloud ADC)
and x-goog-user-project automatically so local MCP clients can call the hosted Colab MCP server.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

from .client import ColabAuth, MCP_ENDPOINT, parse_sse_or_json


def main() -> int:
    auth = ColabAuth()
    session_id: str | None = None

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"[colab-mcp-bridge] Invalid JSON on stdin: {exc}", file=sys.stderr, flush=True)
            continue

        msg_id = msg.get("id")
        is_notification = "id" not in msg or msg_id is None

        try:
            token, project = auth.get_access_token_and_project()
            headers = {
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            }
            if project:
                headers["x-goog-user-project"] = project
            if session_id:
                headers["Mcp-Session-Id"] = session_id

            req = urllib.request.Request(
                MCP_ENDPOINT,
                data=json.dumps(msg).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=650) as resp:
                for k, v in resp.headers.items():
                    if k.lower() == "mcp-session-id" and v:
                        session_id = v
                content_type = resp.headers.get("Content-Type", "")
                body = resp.read().decode("utf-8", errors="replace")
                if body.strip():
                    parsed = parse_sse_or_json(content_type, body, expected_id=msg_id)
                    if not is_notification or parsed:
                        sys.stdout.write(json.dumps(parsed) + "\n")
                        sys.stdout.flush()
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            print(f"[colab-mcp-bridge] HTTP {exc.code}: {err_body}", file=sys.stderr, flush=True)
            if not is_notification:
                sys.stdout.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": msg_id,
                            "error": {"code": -32000, "message": f"Colab MCP HTTP {exc.code}: {err_body}"},
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
        except Exception as exc:
            print(f"[colab-mcp-bridge] Error: {exc}", file=sys.stderr, flush=True)
            if not is_notification:
                sys.stdout.write(
                    json.dumps(
                        {
                            "jsonrpc": "2.0",
                            "id": msg_id,
                            "error": {"code": -32000, "message": f"Colab MCP bridge error: {exc}"},
                        }
                    )
                    + "\n"
                )
                sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
