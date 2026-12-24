# colab-llm

Headless, on-demand OpenAI-compatible LLM inference server on **Google Colab GPUs** (**G4 RTX PRO 6000 Blackwell 96 GB**, **A100 80 GB**, **L4 24 GB**, **T4 16 GB**) powered by `llama.cpp`, the **Google Colab REST API (`v1beta`) & hosted MCP endpoint**, private **Tailscale** or zero-account **Colab Proxy**, and automatic credit-safe teardown.

- **Any Hugging Face GGUF model:** Serve any single-file or multi-shard GGUF repo (`--repo org/model-GGUF --quant Q8_0`), optional LoRA (`--lora`), optional vision projector (`--mmproj auto`), or reusable JSON presets (`--preset`).
- **Zero local Python dependencies:** Runs on Python 3.10+ stdlib only — works out of the box in `bash`, `zsh`, or `sh` on **macOS and Linux**.
- **Fast cold starts:** Pulls prebuilt official `ggml-org/llama.cpp` CUDA binaries matching the VM's GPU driver (with prebuilt & source fallbacks) and downloads weights via `hf_transfer` / `hf_xet`.
- **Automatic GPU fallback & VRAM adaptation:** Tries `G4` (96 GB Blackwell) first and automatically falls back to `A100` (80 GB) if Colab's G4 pool returns `NO_RUNTIMES`, scaling quant/slots/context to fit the assigned GPU and disk.
- **Private & authenticated by default:** `llama-server` binds strictly to `127.0.0.1:18080`, requires a Bearer `--api-key`, and exposes HTTPS only inside your private Tailscale tailnet (or locally via `colab-llm proxy`).
- **Credit safety:** One-command `colab-llm down`, auto-teardown on bootstrap failure, plus a **dual 30-minute idle auto-shutdown** (in-VM watchdog using a short-lived access token + local background watcher).
- **MCP bridge included:** Ships `colab-mcp-bridge` (stdio-to-Streamable-HTTP) for connecting local MCP clients directly to `https://colaboratory.googleapis.com/mcp`.

---

## Architecture

```text
Your Machine (macOS / Linux — bash, zsh, or sh)
  ├── colab-llm CLI (Python 3.10+ stdlib, zero pip deps)
  │     ├── Google Colab REST v1beta  -> runtime provisioning (LRO), teardown, proxy tokens
  │     └── Hosted Colab MCP endpoint -> persistent sessions & remote code execution
  └── Clients (OpenCode, OpenAI SDK, curl, coding agents)
        ├── Private HTTPS via Tailscale (`https://colab-llm.<tailnet>.ts.net/v1`)
        └── OR zero-account local proxy (`colab-llm proxy` -> `http://127.0.0.1:8080/v1`)
              ▼
Google Colab GPU VM (G4 96 GB Blackwell / A100 80 GB / L4 24 GB / T4 16 GB)
  ├── Prebuilt CUDA llama-server on 127.0.0.1:18080 (--api-key required)
  ├── Tailscale userspace node (`tailscale serve --bg 18080`) [optional]
  └── In-VM idle watchdog (auto-deletes runtime via ephemeral access token)
```

---

## Installation

Requires **Python 3.10+**. Works in `bash`, `zsh`, or POSIX `sh` on macOS and Linux.

### Option 1: Install as a CLI tool (recommended)

```bash
# With uv
uv tool install git+https://github.com/velaia/colab-llm.git

# Or with pipx
pipx install git+https://github.com/velaia/colab-llm.git

# Or editable install from a local clone
git clone https://github.com/velaia/colab-llm.git
cd colab-llm
pip install -e .
```

This installs both `colab-llm` and `colab-mcp-bridge` onto your `PATH`.

### Option 2: Run directly from a git clone (zero install)

```bash
git clone https://github.com/velaia/colab-llm.git
cd colab-llm
./colab-llm --help
```

---

## One-Time Google Colab OAuth 2.0 Setup (~60 seconds)

Headless provisioning uses Google's official Colab API (`colaboratory.googleapis.com`). You need a free Google Cloud project and a Desktop App OAuth Client ID:

1. **Enable the Colab API** in any GCP project you own:
   ```bash
   gcloud services enable colaboratory.googleapis.com --project <YOUR_GCP_PROJECT_ID>
   ```
   *(Or enable **Colab API** in the Google Cloud Console -> APIs & Services -> Library.)*
2. **Configure the OAuth consent screen:**
   - Go to **Google Auth Platform -> Audience** and add your Google account email under **Test users** (required while the app is in `Testing` mode).
   - Go to **Data Access / Scopes** and add:
     `https://www.googleapis.com/auth/colaboratory`
3. **Create a Desktop App OAuth Client ID:**
   - Go to **Clients -> Create client -> Application type: Desktop app**.
   - Check **"Use this client for an AI-powered agent"** if shown (required for Google hosted MCP tools).
   - Download the JSON file (`client_secret_*.json`).
4. **Authorize `colab-llm`:**
   ```bash
   colab-llm auth \
     --client-secrets ~/Downloads/client_secret_*.json \
     --project <YOUR_GCP_PROJECT_ID>
   ```
   *(On headless Linux/SSH servers, pass `--no-browser` to print the authorization URL instead.)*

Tokens, API keys, and state are stored outside the repository in `~/.config/colab-llm/` (`chmod 700` dir, `chmod 600` files). Override with `COLAB_LLM_HOME` or `XDG_CONFIG_HOME`.

---

## Quick Start

### 1. Serve any Hugging Face GGUF model

```bash
# Auto-discovers single or multi-shard GGUF files matching the quant
colab-llm up --repo Qwen/Qwen3-32B-GGUF --quant Q8_0

# Shorthand repo:quant syntax
colab-llm up --repo bartowski/Llama-3.3-70B-Instruct-GGUF:Q4_K_M --ctx 65536

# Multimodal model (auto-detects mmproj F16 vision projector)
colab-llm up --repo unsloth/gemma-3-27b-it-GGUF --quant Q8_0 --mmproj auto

# Gated Hugging Face repo (e.g., official Llama / Gemma)
HF_TOKEN=hf_... colab-llm up --repo owner/gated-model-GGUF --quant Q6_K

# Exact file + custom llama-server flags
colab-llm up \
  --repo AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF \
  --quant Q8_0 \
  --lora Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf \
  --mmproj mmproj-Qwen4-35B-A3B-F16.gguf \
  --spec-type draft-mtp --spec-draft-n-max 3 \
  --extra-args "-ot per_layer_token_embd=CUDA0"
```

### 2. Or use built-in & custom presets

```bash
# List built-in and custom presets
colab-llm presets

# Launch a preset (tries G4 first, falls back to A100-80GB automatically)
colab-llm up --preset qwen3-32b
colab-llm up --preset qwen4-35b-a3b-uncensored
```

You can define your own presets in `~/.config/colab-llm/presets.json` (see [examples/presets.example.json](examples/presets.example.json)) and optionally set a default in `~/.config/colab-llm/env`:

```env
COLAB_LLM_DEFAULT_PRESET=my-coding-model
# Optional: zero-click ephemeral Tailscale auth key
TS_AUTHKEY=tskey-auth-...
```

Once a default preset/repo is set, plain `colab-llm up` starts your preferred model immediately.

### 3. GPU selection, benchmarking, status, and teardown

```bash
# Force G4 only (no fallback) with 6 retries
colab-llm up --preset qwen3-32b --gpu G4 --fallback-gpu none --retries 6

# Go straight to A100 or L4 (cheaper Compute Unit burn)
colab-llm up --preset qwen3-30b-a3b --gpu L4 --fallback-gpu none

# Check active runtimes, GPU VRAM, and idle countdown
colab-llm status

# Benchmark prefill t/s, decode t/s, and verify remote auth end-to-end
colab-llm bench --remote

# Immediately delete runtime and stop Compute Unit burn
colab-llm down
```

---

## Networking: Tailscale vs. Zero-Account Colab Proxy

### Tailscale (default)

By default, `colab-llm up` starts a userspace Tailscale node inside the Colab VM and runs `tailscale serve --bg 18080`, giving you a private HTTPS endpoint (`https://colab-llm.<your-tailnet>.ts.net/v1`) accessible from your laptop, phone, or shared tailnet devices.

- **Interactive login:** If `TS_AUTHKEY` is not set, `colab-llm up` prints (and opens) a one-click Tailscale login URL.
- **Zero-click setup (recommended):** Generate a **reusable, ephemeral** auth key in the Tailscale Admin Console and save `TS_AUTHKEY=tskey-auth-...` in `~/.config/colab-llm/env`. Ephemeral keys also auto-remove nodes from your tailnet when the VM shuts down.
- Customize the MagicDNS hostname with `--hostname my-gpu`.

### Zero-Account Local Proxy (no Tailscale required)

If you don't use Tailscale, pass `--tunnel proxy` and run the built-in local proxy in another terminal:

```bash
colab-llm up --preset qwen3-32b --tunnel proxy
colab-llm proxy --port 8080
```

This forwards `http://127.0.0.1:8080/v1` securely through Google Colab's authenticated `X-Colab-Runtime-Proxy-Token`.

---

## Connecting Clients

### OpenAI SDK / curl

```bash
API_KEY=$(cat ~/.config/colab-llm/api_key)
curl https://colab-llm.<your-tailnet>.ts.net/v1/chat/completions \
  -H "Authorization: Bearer ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3-32b",
    "messages": [{"role": "user", "content": "Hello from Colab GPU!"}]
  }'
```

### OpenCode

If `~/.config/opencode/opencode.jsonc` exists, `colab-llm up` automatically syncs the live endpoint URL, API key file reference, and active model metadata (use `--sync-opencode` to create it, `--opencode-provider <name>` to pick the provider ID, or `--no-opencode-sync` to disable). See [examples/opencode.json](examples/opencode.json).

### Hosted Google Colab MCP Bridge

Point any stdio MCP client at `colab-mcp-bridge` (see [examples/mcp_config.json](examples/mcp_config.json)) to expose all hosted Google Colab MCP tools (`list_runtime_specs`, `create_runtime`, `create_session`, `execute_code`, `delete_runtime`, etc.) with automatic OAuth token refresh.

### Interactive Fallback Notebook

If you prefer clicking through a browser notebook, open [notebooks/colab_llm.ipynb](notebooks/colab_llm.ipynb) in Google Colab, set `HF_REPO` and `QUANT` in Cell 1, and run all cells.

---

## Security & Credit Hygiene

- **No unauthenticated public exposure:** `llama-server` listens only on `127.0.0.1:18080` inside the VM and enforces `--api-key`.
- **Secrets stay out of git:** OAuth tokens, API keys, and runtime state live in `~/.config/colab-llm/` (`0700`/`0600`).
- **Least-privilege VM teardown:** Only a short-lived access token (never your OAuth refresh token or client secret) is pushed into `/tmp/.teardown_token` inside the Colab VM so the in-VM watchdog can self-delete the runtime after `--idle-minutes` (default `30`).
- **Fail-safe provisioning:** If download or server startup fails on a newly created runtime, `colab-llm up` automatically deletes it unless `--keep-on-error` is set.

---

## Development & Tests

```bash
# POSIX shell wrapper syntax check
sh -n ./colab-llm

# Run stdlib unit test suite
python3 -m unittest discover -s tests -v
```

---

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`LicenseRef-MITNC-1.0`). See [LICENSE](LICENSE) for full terms.
