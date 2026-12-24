#!/usr/bin/env python3
"""CLI for provisioning, benchmarking, and tearing down on-demand llama.cpp servers on Google Colab GPUs."""

from __future__ import annotations

import argparse
import http.server
import json
import os
import secrets
import shlex
import signal
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from . import __version__
from .client import (
    ColabAPIError,
    ColabAuth,
    ColabAuthError,
    ColabClient,
    config_path,
    ensure_config_dir,
    extract_stdout_stderr,
    get_config_dir,
    open_browser_url,
    parse_marker_json,
    read_env_file,
    save_env_values,
    write_secret_file,
    write_secret_json,
)
from .presets import (
    ModelSpec,
    all_presets,
    match_auxiliary_file,
    match_gguf_files,
    parse_repo_and_quant,
)
from .remote import (
    INTERNAL_PORT,
    stage_benchmark,
    stage_check_env,
    stage_install_tools,
    stage_launch_services,
    stage_list_repo_files,
    stage_poll_download,
    stage_refresh_token,
    stage_start_download,
    stage_status,
    stage_wait_tailscale,
)

OPENCODE_CONFIG = Path.home() / ".config" / "opencode" / "opencode.jsonc"


def state_file() -> Path:
    return config_path("runtime_state.json")


def watcher_pid_file() -> Path:
    return config_path("watcher.pid")


def watcher_log_file() -> Path:
    return config_path("watcher.log")


def api_key_file() -> Path:
    return config_path("api_key")


def load_state() -> Optional[dict[str, Any]]:
    sf = state_file()
    if not sf.exists():
        return None
    try:
        return json.loads(sf.read_text(encoding="utf-8"))
    except Exception:
        return None


def clear_state() -> None:
    sf = state_file()
    if sf.exists():
        sf.unlink()


def kill_pid_file(pid_file: Path) -> None:
    if not pid_file.exists():
        return
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
        os.kill(pid, signal.SIGTERM)
    except Exception:
        pass
    try:
        pid_file.unlink()
    except OSError:
        pass


def exec_json(client: ColabClient, session: str, code: str, timeout: int = 620) -> dict[str, Any]:
    res = client.execute_code(code, session=session, timeout=timeout)
    stdout, stderr, err = extract_stdout_stderr(res)
    if err:
        raise ColabAPIError(
            f"Remote execution error:\n{err}\n--- stdout ---\n{stdout[-1500:]}\n--- stderr ---\n{stderr[-800:]}"
        )
    return parse_marker_json(stdout)


def print_auth_setup_guide(project_id: Optional[str] = None) -> None:
    proj = project_id or "<YOUR_GCP_PROJECT_ID>"
    print(
        f"""
Google Colab API OAuth 2.0 setup (one-time, ~60 seconds):
  1. Enable the Colab API in a GCP project:
       gcloud services enable colaboratory.googleapis.com --project {proj}
  2. Configure the OAuth consent screen (add your Google account as a Test user if in 'Testing'):
       https://console.cloud.google.com/auth/scopes?project={proj}
     Add scope: https://www.googleapis.com/auth/colaboratory
  3. Create a Desktop App OAuth Client ID and download the JSON:
       https://console.cloud.google.com/auth/clients/create?project={proj}
     (Application type: Desktop app; check "Use this client for an AI-powered agent" if shown)
  4. Authorize this CLI:
       colab-llm auth --client-secrets ~/Downloads/client_secret_*.json --project {proj}
""".strip()
    )


def resolve_model_spec(args: argparse.Namespace, env_vals: dict[str, str]) -> ModelSpec:
    """Resolve the effective ModelSpec from CLI flags, presets, or default env config."""
    preset_file = Path(args.preset_file).expanduser() if getattr(args, "preset_file", None) else None
    presets = all_presets(preset_file)

    preset_name = getattr(args, "preset", "") or ""
    repo_arg = getattr(args, "repo", "") or ""

    if not preset_name and not repo_arg:
        preset_name = os.environ.get("COLAB_LLM_DEFAULT_PRESET") or env_vals.get("COLAB_LLM_DEFAULT_PRESET", "")
        repo_arg = os.environ.get("COLAB_LLM_DEFAULT_REPO") or env_vals.get("COLAB_LLM_DEFAULT_REPO", "")

    if preset_name and repo_arg:
        raise ValueError("Specify either --preset or --repo, not both.")

    if preset_name:
        if preset_name not in presets:
            avail = ", ".join(sorted(presets))
            raise ValueError(f"Unknown preset '{preset_name}'. Available presets: {avail}")
        base = presets[preset_name]
        spec = ModelSpec(**base.to_dict())
    elif repo_arg:
        repo, quant_from_repo = parse_repo_and_quant(repo_arg, getattr(args, "quant", "") or "")
        spec = ModelSpec(repo=repo, quant=quant_from_repo)
    else:
        avail = ", ".join(sorted(presets))
        raise ValueError(
            "No model specified. Pass --repo <org/model-GGUF> or --preset <name>.\n"
            f"Built-in presets: {avail}\n"
            "Examples:\n"
            "  colab-llm up --repo Qwen/Qwen3-32B-GGUF --quant Q8_0\n"
            "  colab-llm up --preset qwen3-32b\n"
            "  colab-llm presets"
        )

    # Apply explicit CLI overrides
    if getattr(args, "revision", None):
        spec.revision = args.revision
    if getattr(args, "quant", None):
        spec.quant = args.quant
    if getattr(args, "file", None):
        explicit: list[str] = []
        for item in args.file:
            explicit.extend([part.strip() for part in item.split(",") if part.strip()])
        spec.files = explicit
    if getattr(args, "lora", None) is not None:
        spec.lora = "" if args.lora.lower() == "none" else args.lora
    if getattr(args, "mmproj", None) is not None:
        spec.mmproj = args.mmproj
    if getattr(args, "alias", None):
        spec.alias = args.alias
    if getattr(args, "ctx", None) is not None:
        spec.ctx_size = args.ctx
    if getattr(args, "slots", None) is not None:
        spec.parallel_slots = args.slots
    if getattr(args, "kv_cache_type", None):
        spec.kv_cache_type = args.kv_cache_type
    if getattr(args, "ngl", None) is not None:
        spec.n_gpu_layers = args.ngl
    if getattr(args, "cache_reuse", None) is not None:
        spec.cache_reuse = args.cache_reuse
    if getattr(args, "temp", None) is not None:
        spec.temp = args.temp
    if getattr(args, "top_k", None) is not None:
        spec.top_k = args.top_k
    if getattr(args, "top_p", None) is not None:
        spec.top_p = args.top_p
    if getattr(args, "min_p", None) is not None:
        spec.min_p = args.min_p
    if getattr(args, "repeat_penalty", None) is not None:
        spec.repeat_penalty = args.repeat_penalty
    if getattr(args, "spec_type", None) is not None:
        spec.spec_type = "" if args.spec_type.lower() == "none" else args.spec_type
    if getattr(args, "spec_draft_n_max", None) is not None:
        spec.spec_draft_n_max = args.spec_draft_n_max
    if getattr(args, "extra_args", None):
        spec.extra_args = list(spec.extra_args) + shlex.split(args.extra_args)
    if getattr(args, "extra_arg", None):
        spec.extra_args = list(spec.extra_args) + list(args.extra_arg)

    spec.alias = spec.resolved_alias()
    return spec


def adapt_for_hardware(
    spec: ModelSpec,
    *,
    vram_mib: int,
    disk_free_gb: float,
    explicit_slots: bool = False,
    explicit_ctx: bool = False,
) -> dict[str, Any]:
    """Compute VRAM/disk budgets and safe runtime knobs for the assigned Colab GPU."""
    eff_ctx = spec.ctx_size
    eff_slots = spec.parallel_slots
    ple_device = "CUDA0"

    if vram_mib >= 90000:
        pass
    elif vram_mib >= 75000:
        if not explicit_slots:
            eff_slots = 1
    elif vram_mib >= 35000:
        if not explicit_slots:
            eff_slots = 1
        if spec.ple_tensor:
            ple_device = "CPU"
        if not explicit_ctx:
            eff_ctx = min(eff_ctx, 65536)
    else:
        # L4 (24 GB) or T4 (16 GB)
        if not explicit_slots:
            eff_slots = 1
        if spec.ple_tensor:
            ple_device = "CPU"
        if not explicit_ctx:
            eff_ctx = min(eff_ctx, 32768)

    # Leave ~18% VRAM headroom for KV cache + CUDA buffers (more if PLE stays on GPU)
    vram_bytes = int(vram_mib * 1024 * 1024 * (0.82 if not spec.ple_tensor or ple_device == "CUDA0" else 1.25))
    disk_bytes = int(max(disk_free_gb - 6.0, 1.0) * (1024**3))
    max_weight_bytes = min(vram_bytes, disk_bytes) if vram_mib > 0 else disk_bytes

    return {
        "ctx_size": eff_ctx,
        "parallel_slots": eff_slots,
        "ple_device": ple_device,
        "max_weight_bytes": max_weight_bytes,
    }


def sync_opencode_config(
    *,
    endpoint_v1: str,
    api_key: str,
    provider_id: str,
    model_alias: str,
    ctx_size: int,
    has_vision: bool,
    reasoning: bool,
    tool_call: bool,
    force_create: bool = False,
    disabled: bool = False,
) -> None:
    """Optionally keep ~/.config/opencode/opencode.jsonc synced with the live endpoint."""
    key_path = api_key_file()
    write_secret_file(key_path, api_key)
    if disabled or not endpoint_v1:
        return
    if not OPENCODE_CONFIG.exists() and not force_create:
        return
    try:
        if OPENCODE_CONFIG.exists():
            cfg = json.loads(OPENCODE_CONFIG.read_text(encoding="utf-8"))
        else:
            OPENCODE_CONFIG.parent.mkdir(parents=True, exist_ok=True)
            cfg = {"$schema": "https://opencode.ai/config.json", "provider": {}}

        providers = cfg.setdefault("provider", {})
        entry = providers.setdefault(
            provider_id,
            {
                "npm": "@ai-sdk/openai-compatible",
                "name": f"Colab LLM ({provider_id})",
                "options": {},
                "models": {},
            },
        )
        opts = entry.setdefault("options", {})
        opts["baseURL"] = endpoint_v1
        opts["apiKey"] = f"{{file:{key_path}}}"
        models = entry.setdefault("models", {})
        models[model_alias] = {
            "name": f"{model_alias} (Colab)",
            "tool_call": tool_call,
            "reasoning": reasoning,
            "modalities": {
                "input": ["text", "image"] if has_vision else ["text"],
                "output": ["text"],
            },
            "limit": {
                "context": ctx_size,
                "output": min(16384, max(4096, ctx_size // 4)),
            },
        }
        OPENCODE_CONFIG.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(f"  Synced OpenCode config: {OPENCODE_CONFIG} (model: {provider_id}/{model_alias})")
    except Exception as exc:
        print(f"Note: could not auto-sync {OPENCODE_CONFIG}: {exc}", file=sys.stderr)


def spawn_local_watcher() -> None:
    pid_file = watcher_pid_file()
    log_file = watcher_log_file()
    kill_pid_file(pid_file)
    ensure_config_dir()
    log_f = open(log_file, "a", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, "-m", "colab_llm.cli", "_watch"],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    pid_file.write_text(str(proc.pid) + "\n", encoding="utf-8")


def cmd_auth(args: argparse.Namespace) -> int:
    auth = ColabAuth()
    if args.project:
        save_env_values({"COLAB_GCP_PROJECT": args.project})

    if args.client_secrets:
        secrets_path = Path(args.client_secrets).expanduser()
        if not secrets_path.exists():
            print(f"ERROR: Client secrets file not found: {secrets_path}", file=sys.stderr)
            return 1
        saved = auth.authenticate_with_client_secrets(
            secrets_path,
            project_id=args.project,
            open_browser=not args.no_browser,
        )
        print(f"Saved OAuth 2.0 token to {auth.token_file} (project={saved.get('project_id')}).")

    try:
        token, project = auth.get_access_token_and_project()
    except ColabAuthError as exc:
        print(f"Auth error: {exc}", file=sys.stderr)
        print_auth_setup_guide(args.project or auth.configured_project())
        return 1

    print(f"Token acquired successfully (len={len(token)}, project={project or 'unset'}).")
    client = ColabClient(auth)
    try:
        sub = client.get_subscription()
        print("Subscription:", json.dumps(sub, indent=2))
        specs = client.list_runtime_specs()
        eligible_gpus = [
            s.get("key") or s.get("runtimeSpec") or s
            for s in specs
            if s.get("eligible") and "GPU" in str((s.get("key") or s.get("runtimeSpec") or s).get("variant", "")).upper()
        ]
        print(f"Eligible GPU runtime specs ({len(eligible_gpus)}):")
        for g in eligible_gpus:
            print(f"  - {g.get('accelerator')} ({g.get('shape')})")
        runtimes = client.list_runtimes()
        print(f"Active runtimes: {len(runtimes)}")
        if runtimes:
            print(json.dumps(runtimes, indent=2))
        return 0
    except ColabAPIError as exc:
        print(f"Colab API check failed: {exc}", file=sys.stderr)
        if "403" in str(exc) or "SCOPE" in str(exc).upper() or "insufficient" in str(exc).lower():
            print_auth_setup_guide(project)
        return 1


def cmd_presets(args: argparse.Namespace) -> int:
    extra = Path(args.preset_file).expanduser() if args.preset_file else None
    presets = all_presets(extra)
    print(f"Available model presets (user presets file: {config_path('presets.json')}):\n")
    for name, spec in sorted(presets.items()):
        q = spec.quant or "auto"
        extras = []
        if spec.mmproj and spec.mmproj != "none":
            extras.append(f"vision={spec.mmproj}")
        if spec.lora:
            extras.append("lora")
        if spec.spec_type:
            extras.append(f"spec={spec.spec_type}")
        extra_str = f" [{', '.join(extras)}]" if extras else ""
        print(f"  {name}")
        print(f"    repo:  {spec.repo} (quant={q}, ctx={spec.ctx_size}){extra_str}")
        if spec.description:
            print(f"    info:  {spec.description}")
    return 0


def cmd_mcp_tools(_args: argparse.Namespace) -> int:
    client = ColabClient()
    tools = client.list_tools(refresh=True)
    for name, spec in sorted(tools.items()):
        desc = (spec.get("description") or "").splitlines()[0]
        props = list((spec.get("inputSchema") or {}).get("properties", {}).keys())
        print(f"- {name}({', '.join(props)}): {desc}")
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    env_vals = read_env_file()
    try:
        spec = resolve_model_spec(args, env_vals)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    auth = ColabAuth()
    client = ColabClient(auth)

    sub = client.get_subscription()
    print("Subscription:", json.dumps(sub))
    specs = client.list_runtime_specs()
    gpu_item = client.find_gpu_spec(specs, accelerator=args.gpu, shape=args.shape)
    if not gpu_item:
        print(f"ERROR: No {args.gpu} (shape={args.shape}) spec found in list_runtime_specs:", file=sys.stderr)
        print(json.dumps(specs, indent=2), file=sys.stderr)
        return 2
    if not gpu_item.get("eligible", False):
        print(f"ERROR: {args.gpu} spec is not eligible on this account:", file=sys.stderr)
        print(json.dumps(gpu_item, indent=2), file=sys.stderr)
        return 2

    gpu_spec = gpu_item.get("key") or gpu_item.get("runtimeSpec") or gpu_item
    print("Using runtimeSpec:", json.dumps(gpu_spec))
    print(f"Target model: {spec.repo} (alias={spec.alias}, quant={spec.quant or 'auto'})")

    created_new = False
    runtime_obj: Optional[dict[str, Any]] = None
    if args.reuse:
        existing = client.list_runtimes()
        allowed_accels = {str(gpu_spec.get("accelerator", "")).upper()}
        if args.fallback_gpu and args.fallback_gpu != "none":
            allowed_accels.add(args.fallback_gpu.upper())
        for rt in existing:
            r_spec = rt.get("runtimeSpec") or {}
            accel = str(r_spec.get("accelerator", "")).upper()
            if accel in allowed_accels:
                runtime_obj = rt
                gpu_spec = r_spec
                print(f"Reusing existing {accel} runtime: {rt.get('name')}")
                break

    if runtime_obj is None:
        print(
            f"Provisioning fresh Google Colab {args.gpu} runtime "
            f"(retries={args.retries}, delay={args.retry_delay}s)...",
            flush=True,
        )
        try:
            runtime_obj = client.create_runtime(gpu_spec, retries=args.retries, retry_delay_s=args.retry_delay)
            created_new = True
        except ColabAPIError as exc:
            use_fallback = bool(args.fallback_gpu) and args.fallback_gpu != "none" and args.fallback_gpu != args.gpu
            if use_fallback and exc.is_capacity_error:
                fb_shape = "SHAPE_HIGHMEM" if args.shape == "auto" else args.shape
                fb_item = client.find_gpu_spec(specs, accelerator=args.fallback_gpu, shape=fb_shape)
                if not fb_item or not fb_item.get("eligible", False):
                    fb_item = client.find_gpu_spec(specs, accelerator=args.fallback_gpu, shape="auto")
                if not fb_item or not fb_item.get("eligible", False):
                    raise ColabAPIError(
                        f"{args.gpu} returned NO_RUNTIMES and fallback GPU {args.fallback_gpu} is unavailable/ineligible."
                    ) from exc
                gpu_spec = fb_item.get("key") or fb_item.get("runtimeSpec") or fb_item
                print(
                    f"{args.gpu} pool is full (NO_RUNTIMES). Falling back to {args.fallback_gpu}: {json.dumps(gpu_spec)}",
                    flush=True,
                )
                runtime_obj = client.create_runtime(gpu_spec, retries=4, retry_delay_s=args.retry_delay)
                created_new = True
            else:
                raise

    runtime_name = runtime_obj.get("name") or runtime_obj.get("runtime", {}).get("name")
    if not runtime_name:
        raise ColabAPIError(f"Could not determine runtime name from create_runtime response: {runtime_obj}")
    print(f"Runtime ready: {runtime_name}", flush=True)

    api_key = args.api_key or os.environ.get("COLAB_LLM_API_KEY") or env_vals.get("COLAB_LLM_API_KEY") or f"sk-colab-{secrets.token_hex(24)}"
    if not env_vals.get("COLAB_LLM_API_KEY") and not args.api_key:
        save_env_values({"COLAB_LLM_API_KEY": api_key})
    ts_authkey = args.ts_authkey or os.environ.get("TS_AUTHKEY") or env_vals.get("TS_AUTHKEY", "")
    hf_token = args.hf_token or os.environ.get("HF_TOKEN") or env_vals.get("HF_TOKEN", "")

    state: dict[str, Any] = {
        "runtime_name": runtime_name,
        "runtime_spec": gpu_spec,
        "repo": spec.repo,
        "revision": spec.revision,
        "model_alias": spec.alias,
        "quant": spec.quant or "auto",
        "ctx_size": spec.ctx_size,
        "parallel_slots": spec.parallel_slots,
        "idle_minutes": args.idle_minutes,
        "tunnel": args.tunnel,
        "api_key": api_key,
        "created_at": time.time(),
    }
    write_secret_json(state_file(), state)

    try:
        print("Opening persistent Jupyter session...", flush=True)
        sess_obj = client.create_session(runtime_name)
        session_name = sess_obj.get("name")
        if not session_name:
            raise ColabAPIError(f"Could not determine session name from create_session: {sess_obj}")
        state["session_name"] = session_name
        write_secret_json(state_file(), state)

        print("\n[Stage 1/4] Checking GPU & disk space...", flush=True)
        env_info = exec_json(client, session_name, stage_check_env(), timeout=90)
        print(f"  GPU: {env_info['gpu_csv']}")
        print(f"  Driver CUDA: {env_info['cuda_version']}  |  CPU: {env_info['cpu_count']}  |  RAM: {env_info['ram_total_gb']} GB")
        print(f"  Selected workdir: {env_info['workdir']} ({env_info['workdir_free_gb']} GB free)")
        state["workdir"] = env_info["workdir"]
        state["gpu_csv"] = env_info["gpu_csv"]
        state["vram_total_mib"] = env_info.get("vram_total_mib", 0)
        state["compute_cap"] = env_info.get("compute_cap", "")
        write_secret_json(state_file(), state)

        hw = adapt_for_hardware(
            spec,
            vram_mib=int(env_info.get("vram_total_mib") or 0),
            disk_free_gb=float(env_info.get("workdir_free_gb") or 0),
            explicit_slots=args.slots is not None,
            explicit_ctx=args.ctx is not None,
        )
        eff_ctx = hw["ctx_size"]
        eff_slots = hw["parallel_slots"]
        ple_device = hw["ple_device"]
        print(
            f"  Hardware profile: VRAM={env_info.get('vram_total_mib')} MiB -> "
            f"ctx={eff_ctx}, slots={eff_slots}, kv={spec.kv_cache_type}"
            + (f", {spec.ple_tensor}={ple_device}" if spec.ple_tensor else "")
        )

        print("\n[Stage 2/4] Installing prebuilt CUDA llama-server, hf_xet" + (", and Tailscale..." if args.tunnel == "tailscale" else "..."), flush=True)
        tools_info = exec_json(
            client,
            session_name,
            stage_install_tools(env_info["workdir"], install_tailscale=(args.tunnel == "tailscale")),
            timeout=600,
        )
        if not tools_info.get("llama_ok"):
            raise ColabAPIError(f"llama-server CUDA check failed: {tools_info}")
        print(f"  llama-server: {tools_info['llama_source']} ({tools_info['llama_bin']})")
        print(f"  devices: {tools_info['devices'].splitlines()[0] if tools_info.get('devices') else 'n/a'}")

        print(f"\n[Stage 3/4] Resolving & downloading GGUF files from {spec.repo}...", flush=True)
        tree_info = exec_json(
            client,
            session_name,
            stage_list_repo_files(spec.repo, spec.revision, hf_token=hf_token),
            timeout=90,
        )
        repo_files = tree_info.get("files") or []
        weight_entries, matched_quant = match_gguf_files(
            repo_files,
            quant=spec.quant,
            explicit_files=spec.files or None,
            quant_fallbacks=spec.quant_fallbacks,
            max_bytes=hw["max_weight_bytes"],
        )
        lora_entry = match_auxiliary_file(repo_files, spec.lora, kind="lora") if spec.lora else None
        mmproj_entry = match_auxiliary_file(repo_files, spec.mmproj, kind="mmproj") if spec.mmproj else None

        download_entries = list(weight_entries)
        if lora_entry:
            download_entries.append(lora_entry)
        if mmproj_entry:
            download_entries.append(mmproj_entry)

        total_bytes = sum(int(e.get("size") or 0) for e in download_entries)
        total_gb = total_bytes / (1024**3)
        if total_gb > 0 and env_info["workdir_free_gb"] < total_gb + 3.0:
            raise ColabAPIError(
                f"Insufficient disk space at {env_info['workdir']}: {env_info['workdir_free_gb']:.1f} GB free, "
                f"need ~{total_gb + 3.0:.1f} GB for {spec.repo} ({matched_quant})."
            )

        download_paths = [e["path"] for e in download_entries]
        state["quant"] = matched_quant
        state["ctx_size"] = eff_ctx
        state["parallel_slots"] = eff_slots
        state["files"] = download_paths
        write_secret_json(state_file(), state)

        dl_start = exec_json(
            client,
            session_name,
            stage_start_download(
                workdir=env_info["workdir"],
                repo=spec.repo,
                revision=spec.revision,
                files=download_paths,
                expected_bytes=total_bytes,
                hf_token=hf_token,
            ),
            timeout=60,
        )
        print(f"  quant={matched_quant} ({total_gb:.2f} GB)  files={dl_start['files']}")
        while True:
            st = exec_json(client, session_name, stage_poll_download(env_info["workdir"]), timeout=60)
            pct = 0.0
            if st.get("expected_bytes"):
                pct = min(100.0, 100.0 * st.get("bytes", 0) / st["expected_bytes"])
            print(
                f"  [{st.get('state')}] {st.get('gb', 0):.2f}/{st.get('expected_gb', 0):.2f} GB "
                f"({pct:.1f}%)  {st.get('mb_per_s', 0):.1f} MB/s  file={st.get('current', '')}  "
                f"done={len(st.get('done_files', []))}/{st.get('total_files', len(download_paths))}",
                flush=True,
            )
            if st.get("state") == "done":
                break
            if st.get("state") == "error":
                raise ColabAPIError(f"Model download failed: {st.get('error')}")
            time.sleep(10)

        print("\n[Stage 4/4] Launching llama-server, tunnel, and idle watchdog...", flush=True)
        token, project = auth.get_access_token_and_project()
        launch_info = exec_json(
            client,
            session_name,
            stage_launch_services(
                workdir=env_info["workdir"],
                model_file=weight_entries[0]["path"],
                lora_file=lora_entry["path"] if lora_entry else "",
                mmproj_file=mmproj_entry["path"] if mmproj_entry else "",
                alias=spec.alias,
                ctx_size=eff_ctx,
                parallel_slots=eff_slots,
                kv_cache_type=spec.kv_cache_type,
                n_gpu_layers=spec.n_gpu_layers,
                cache_reuse=spec.cache_reuse,
                api_key=api_key,
                tunnel=args.tunnel,
                ts_authkey=ts_authkey,
                ts_hostname=args.hostname,
                idle_minutes=args.idle_minutes,
                runtime_name=runtime_name,
                teardown_token=token,
                project_id=project or "",
                temp=spec.temp,
                top_k=spec.top_k,
                top_p=spec.top_p,
                min_p=spec.min_p,
                repeat_penalty=spec.repeat_penalty,
                spec_type=spec.spec_type,
                spec_draft_n_max=spec.spec_draft_n_max,
                ple_tensor=spec.ple_tensor,
                ple_device=ple_device,
                extra_args=spec.extra_args,
            ),
            timeout=360,
        )
        print("  Command:", " ".join(launch_info.get("cmd", [])))
        print("  VRAM (used, total, util%):", launch_info.get("vram_csv"))
        if not launch_info.get("healthy"):
            print("  ERROR: llama-server did not become healthy!", file=sys.stderr)
            print("\n".join(launch_info.get("tail_log", [])), file=sys.stderr)
            raise ColabAPIError("llama-server failed health check")

        ts_info = launch_info.get("tailscale") or {}
        if args.tunnel == "tailscale" and ts_info.get("status") == "needs_login" and ts_info.get("auth_url"):
            print(f"\n  Tailscale login required — open this URL once:\n    {ts_info['auth_url']}\n", flush=True)
            open_browser_url(ts_info["auth_url"], no_browser=args.no_browser)
            ts_info = exec_json(client, session_name, stage_wait_tailscale(env_info["workdir"], 240), timeout=270)

        endpoint_base = ts_info.get("serve_url") or (f"http://{ts_info['ip']}:{INTERNAL_PORT}" if ts_info.get("ip") else "")
        state["tailscale"] = ts_info
        state["endpoint_base"] = endpoint_base
        state["endpoint_v1"] = f"{endpoint_base}/v1" if endpoint_base else ""
        state["vram_csv"] = launch_info.get("vram_csv")
        write_secret_json(state_file(), state)

        sync_opencode_config(
            endpoint_v1=state["endpoint_v1"],
            api_key=api_key,
            provider_id=args.opencode_provider,
            model_alias=spec.alias,
            ctx_size=eff_ctx,
            has_vision=bool(mmproj_entry),
            reasoning=spec.reasoning,
            tool_call=spec.tool_call,
            force_create=args.sync_opencode,
            disabled=args.no_opencode_sync,
        )

        if args.idle_minutes > 0:
            spawn_local_watcher()

        print("\n=== Colab LLM Server Online ===")
        print(f"  Runtime:   {runtime_name}")
        print(f"  GPU:       {env_info['gpu_csv']}")
        print(f"  Model:     {spec.repo} ({matched_quant})")
        print(f"  Model ID:  {spec.alias}")
        if state["endpoint_v1"]:
            print(f"  Endpoint:  {state['endpoint_v1']}")
        else:
            print("  Endpoint:  Run `colab-llm proxy --port 8080` to access at http://127.0.0.1:8080/v1")
        print(f"  API Key:   stored in {api_key_file()} (and {config_path('env')})")
        if args.tunnel == "tailscale":
            print(f"  Tailscale: {json.dumps(ts_info)}")
        if args.idle_minutes > 0:
            print(f"  Idle cap:  {args.idle_minutes} min (dual in-VM + local watcher)")
        else:
            print("  Idle cap:  disabled (--idle-minutes 0)")
        print("\nTeardown anytime with:\n  colab-llm down")
        return 0
    except Exception:
        if created_new and not args.keep_on_error:
            print(f"\nStartup failed; tearing down newly created runtime {runtime_name} to save credits...", file=sys.stderr)
            try:
                client.delete_runtime(runtime_name)
                clear_state()
                print("Teardown confirmed.", file=sys.stderr)
            except Exception as del_exc:
                print(f"WARNING: Failed to delete runtime {runtime_name}: {del_exc}", file=sys.stderr)
        raise


def cmd_status(_args: argparse.Namespace) -> int:
    client = ColabClient()
    runtimes = client.list_runtimes()
    print(f"Active Colab runtimes ({len(runtimes)}):")
    print(json.dumps(runtimes, indent=2))
    state = load_state()
    if not state:
        return 0
    print("\nSaved state:")
    redacted = dict(state)
    if redacted.get("api_key"):
        redacted["api_key"] = redacted["api_key"][:12] + "..."
    print(json.dumps(redacted, indent=2))
    if state.get("session_name") and runtimes:
        try:
            rem = exec_json(client, state["session_name"], stage_status(), timeout=45)
            print("\nRemote status:", json.dumps(rem, indent=2))
        except Exception as exc:
            print(f"\nRemote status check failed: {exc}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    state = load_state()
    if not state:
        print("ERROR: No active runtime state found.", file=sys.stderr)
        return 1
    client = ColabClient()
    alias = state.get("model_alias", "colab-model")
    print(f"Running in-VM prefill & decode benchmark against '{alias}'...", flush=True)
    res = exec_json(client, state["session_name"], stage_benchmark(state["api_key"], alias), timeout=300)
    print(json.dumps(res, indent=2))

    pf = res["prefill"].get("timings") or {}
    dc = res["decode"].get("timings") or {}
    print(
        f"\nSummary:\n"
        f"  Prefill: {pf.get('prompt_per_second', 0):.1f} t/s "
        f"({pf.get('prompt_n', '?')} tokens in {pf.get('prompt_ms', '?')} ms)\n"
        f"  Decode:  {dc.get('predicted_per_second', 0):.1f} t/s "
        f"({dc.get('predicted_n', '?')} tokens in {dc.get('predicted_ms', '?')} ms)"
    )
    if dc.get("draft_n") is not None:
        print(f"  Spec draft: {dc.get('draft_n_accepted', 0)}/{dc.get('draft_n', 0)} accepted")

    if args.remote and state.get("endpoint_base"):
        base = state["endpoint_base"]
        api_key = state["api_key"]
        print(f"\nTesting remote endpoint: {base}", flush=True)
        try:
            urllib.request.urlopen(f"{base}/v1/models", timeout=30).read()
            print("  WARNING: Unauthenticated /v1/models succeeded! Check --api-key!")
        except urllib.error.HTTPError as exc:
            print(f"  Auth check OK: unauthenticated /v1/models rejected with HTTP {exc.code}")

        req = urllib.request.Request(f"{base}/v1/models", headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            models = json.loads(r.read().decode("utf-8"))
        print("  /v1/models:", json.dumps(models))

        payload = json.dumps(
            {
                "model": alias,
                "messages": [{"role": "user", "content": "Reply with 'Colab LLM online' and nothing else."}],
                "max_tokens": 16,
                "temperature": 0.0,
            }
        ).encode("utf-8")
        t0 = time.perf_counter()
        req2 = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=payload,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=60) as r:
            resp = json.loads(r.read().decode("utf-8"))
        dt = time.perf_counter() - t0
        msg = resp["choices"][0]["message"]["content"]
        print(f"  Remote chat OK ({dt:.2f}s): {msg!r}")
    return 0


def cmd_proxy(args: argparse.Namespace) -> int:
    """Zero-Tailscale local proxy forwarding http://127.0.0.1:<port> via Colab's runtime proxy token."""
    state = load_state()
    if not state:
        print("ERROR: No active runtime state found.", file=sys.stderr)
        return 1
    runtime_name = state["runtime_name"]
    client = ColabClient()
    lock = threading.Lock()
    conn_cache: dict[str, Any] = {"url": "", "token": "", "expires": 0.0}

    def get_conn() -> tuple[str, str]:
        with lock:
            if time.time() > conn_cache["expires"] - 120:
                rt = client.get_runtime(runtime_name)
                ci = rt.get("connectionInfo") or {}
                conn_cache["url"] = (ci.get("url") or "").rstrip("/")
                conn_cache["token"] = ci.get("token") or ""
                conn_cache["expires"] = time.time() + 1800
            return conn_cache["url"], conn_cache["token"]

    class ProxyHandler(http.server.BaseHTTPRequestHandler):
        def _forward(self) -> None:
            base_url, proxy_token = get_conn()
            target = f"{base_url}/proxy/{INTERNAL_PORT}{self.path}"
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else None
            headers = {
                k: v for k, v in self.headers.items() if k.lower() not in ("host", "connection", "content-length")
            }
            headers["X-Colab-Runtime-Proxy-Token"] = proxy_token
            req = urllib.request.Request(target, data=body, headers=headers, method=self.command)
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    self.send_response(r.status)
                    for hk, hv in r.headers.items():
                        if hk.lower() not in ("transfer-encoding", "connection"):
                            self.send_header(hk, hv)
                    self.end_headers()
                    while True:
                        chunk = r.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
            except urllib.error.HTTPError as exc:
                self.send_response(exc.code)
                self.end_headers()
                self.wfile.write(exc.read())

        do_GET = _forward  # noqa: N815
        do_POST = _forward  # noqa: N815
        do_OPTIONS = _forward  # noqa: N815

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", args.port), ProxyHandler) as httpd:
        print(
            f"Colab proxy listening on http://127.0.0.1:{args.port}/v1 -> {runtime_name}:{INTERNAL_PORT} (Ctrl+C to stop)"
        )
        httpd.serve_forever()
    return 0


def cmd_watch(_args: argparse.Namespace) -> int:
    """Background local watcher: refreshes ephemeral teardown token and enforces idle shutdown."""
    state = load_state()
    if not state:
        return 0
    runtime_name = state["runtime_name"]
    session_name = state.get("session_name")
    idle_limit_s = int(state.get("idle_minutes", 30)) * 60
    if idle_limit_s <= 0:
        return 0
    auth = ColabAuth()
    client = ColabClient(auth)
    last_refresh = 0.0

    while True:
        cur = load_state()
        if not cur or cur.get("runtime_name") != runtime_name:
            return 0
        try:
            if session_name and time.time() - last_refresh > 1500:
                tok, _ = auth.get_access_token_and_project()
                info = exec_json(client, session_name, stage_refresh_token(tok), timeout=45)
                last_refresh = time.time()
                wd = info.get("watchdog") or {}
                if wd.get("idle_s", 0) >= idle_limit_s:
                    print(f"[{time.strftime('%X')}] Idle limit reached; tearing down {runtime_name}", flush=True)
                    client.delete_runtime(runtime_name)
                    clear_state()
                    return 0
        except Exception as exc:
            print(f"[{time.strftime('%X')}] Watcher error: {exc}", flush=True)
        time.sleep(60)


def cmd_tailscale(args: argparse.Namespace) -> int:
    state = load_state()
    if not state or not state.get("session_name") or not state.get("workdir"):
        print("ERROR: No active runtime state found.", file=sys.stderr)
        return 1
    client = ColabClient()
    print(f"Waiting for Tailscale login and enabling serve (timeout={args.timeout}s)...", flush=True)
    ts_info = exec_json(
        client,
        state["session_name"],
        stage_wait_tailscale(state["workdir"], args.timeout),
        timeout=args.timeout + 30,
    )
    endpoint_base = ts_info.get("serve_url") or (f"http://{ts_info['ip']}:{INTERNAL_PORT}" if ts_info.get("ip") else "")
    state["tailscale"] = ts_info
    state["endpoint_base"] = endpoint_base
    state["endpoint_v1"] = f"{endpoint_base}/v1" if endpoint_base else ""
    write_secret_json(state_file(), state)
    print(json.dumps(ts_info, indent=2))
    print(f"Endpoint: {state['endpoint_v1']}")
    return 0 if endpoint_base else 1


def cmd_down(args: argparse.Namespace) -> int:
    kill_pid_file(watcher_pid_file())
    client = ColabClient()
    state = load_state()
    targets: list[str] = []
    if args.all:
        targets = [rt["name"] for rt in client.list_runtimes() if rt.get("name")]
    elif state and state.get("runtime_name"):
        targets = [state["runtime_name"]]
    else:
        rts = client.list_runtimes()
        if len(rts) == 1 and rts[0].get("name"):
            targets = [rts[0]["name"]]
        elif rts:
            print("Multiple active runtimes found; re-run with --all to delete all:")
            print(json.dumps(rts, indent=2))
            return 1

    if not targets:
        print("No active Colab runtimes to delete.")
        clear_state()
        return 0

    for name in targets:
        print(f"Deleting runtime {name}...", flush=True)
        client.delete_runtime(name)

    remaining = client.list_runtimes()
    print(f"Active runtimes remaining: {len(remaining)}")
    if not remaining:
        clear_state()
    return 0 if not remaining else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="colab-llm",
        description=f"Headless on-demand llama.cpp LLM server on Google Colab GPUs (config dir: {get_config_dir()})",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    pa = sub.add_parser("auth", help="Authorize Google Colab OAuth 2.0 and list eligible GPUs")
    pa.add_argument("--client-secrets", help="Path to Desktop App OAuth client_secret_*.json")
    pa.add_argument("--project", help="GCP project ID with colaboratory.googleapis.com enabled")
    pa.add_argument("--check", action="store_true", help="Only verify existing credentials")
    pa.add_argument("--no-browser", action="store_true", help="Print OAuth URL instead of opening a browser")
    pa.set_defaults(func=cmd_auth)

    pp = sub.add_parser("presets", help="List built-in and custom model presets")
    pp.add_argument("--preset-file", help="Optional extra JSON presets file to inspect")
    pp.set_defaults(func=cmd_presets)

    pm = sub.add_parser("mcp-tools", help="List live tools from https://colaboratory.googleapis.com/mcp")
    pm.set_defaults(func=cmd_mcp_tools)

    pu = sub.add_parser("up", help="Provision a Colab GPU runtime and serve any Hugging Face GGUF model")
    # Model selection
    model_grp = pu.add_argument_group("model selection")
    model_grp.add_argument("--preset", help="Named model preset (see `colab-llm presets`)")
    model_grp.add_argument("--preset-file", help="Path to custom presets JSON file")
    model_grp.add_argument("--repo", help="Hugging Face GGUF repo (e.g. Qwen/Qwen3-32B-GGUF or org/model-GGUF:Q4_K_M)")
    model_grp.add_argument("--revision", help="HF git branch, tag, or commit SHA (default: main)")
    model_grp.add_argument("--quant", help="Quantization tag to match (e.g. Q8_0, Q6_K, Q5_K_M, Q4_K_M)")
    model_grp.add_argument("--file", action="append", help="Exact GGUF filename(s) in repo (auto-expands shards)")
    model_grp.add_argument("--lora", help="Optional LoRA GGUF filename in repo (or 'none')")
    model_grp.add_argument("--mmproj", help="Optional vision mmproj GGUF filename, 'auto', or 'none'")
    model_grp.add_argument("--alias", help="OpenAI-compatible model ID served by /v1/models")
    model_grp.add_argument("--hf-token", default="", help="Hugging Face token for gated repos (or set HF_TOKEN)")

    # GPU & runtime
    gpu_grp = pu.add_argument_group("GPU & runtime")
    gpu_grp.add_argument("--gpu", choices=["G4", "A100", "L4", "T4"], default="G4", help="Primary GPU (default: G4)")
    gpu_grp.add_argument(
        "--fallback-gpu",
        choices=["none", "", "A100", "L4", "T4"],
        default="A100",
        help="Fallback GPU if primary returns NO_RUNTIMES (default: A100; pass 'none' to disable)",
    )
    gpu_grp.add_argument("--shape", choices=["auto", "SHAPE_STANDARD", "SHAPE_HIGHMEM"], default="auto")
    gpu_grp.add_argument("--retries", type=int, default=1, help="Retries on primary GPU before fallback (default: 1)")
    gpu_grp.add_argument("--retry-delay", type=int, default=20, help="Seconds between NO_RUNTIMES retries")
    gpu_grp.add_argument("--reuse", action="store_true", help="Reuse an already running matching Colab GPU runtime")
    gpu_grp.add_argument("--keep-on-error", action="store_true", help="Do not auto-delete runtime if bootstrap fails")
    gpu_grp.add_argument("--idle-minutes", type=int, default=30, help="Auto-teardown after N idle minutes (0 disables)")

    # Inference tuning
    inf_grp = pu.add_argument_group("llama-server tuning")
    inf_grp.add_argument("--ctx", type=int, default=None, help="Context size (-c)")
    inf_grp.add_argument("--slots", type=int, default=None, help="Parallel slots (-np)")
    inf_grp.add_argument("--kv-cache-type", choices=["f16", "q8_0", "q4_0"], default=None, help="KV cache quantization")
    inf_grp.add_argument("--ngl", type=int, default=None, help="GPU layers (-ngl, default: 99)")
    inf_grp.add_argument("--cache-reuse", type=int, default=None, help="KV prefix cache reuse chunk size")
    inf_grp.add_argument("--temp", type=float, default=None)
    inf_grp.add_argument("--top-k", type=int, default=None)
    inf_grp.add_argument("--top-p", type=float, default=None)
    inf_grp.add_argument("--min-p", type=float, default=None)
    inf_grp.add_argument("--repeat-penalty", type=float, default=None)
    inf_grp.add_argument("--spec-type", default=None, help="Speculative decoding type (e.g. draft-mtp, or 'none')")
    inf_grp.add_argument("--spec-draft-n-max", type=int, default=None, help="Max speculative draft tokens")
    inf_grp.add_argument("--extra-args", default="", help="Extra llama-server flags as a quoted shell string")
    inf_grp.add_argument("--extra-arg", action="append", help="Single extra llama-server arg (repeatable)")

    # Networking & client integration
    net_grp = pu.add_argument_group("networking & client sync")
    net_grp.add_argument("--tunnel", choices=["tailscale", "proxy", "none"], default="tailscale", help="Exposure mode (default: tailscale)")
    net_grp.add_argument("--hostname", default="colab-llm", help="Tailscale MagicDNS hostname (default: colab-llm)")
    net_grp.add_argument("--ts-authkey", default="", help="Tailscale ephemeral auth key (or set TS_AUTHKEY)")
    net_grp.add_argument("--api-key", default="", help="Bearer API key (auto-generated and saved if omitted)")
    net_grp.add_argument("--no-browser", action="store_true", help="Print Tailscale login URL instead of opening browser")
    net_grp.add_argument("--sync-opencode", action="store_true", help="Create/update ~/.config/opencode/opencode.jsonc")
    net_grp.add_argument("--no-opencode-sync", action="store_true", help="Skip updating ~/.config/opencode/opencode.jsonc")
    net_grp.add_argument("--opencode-provider", default="colab-llm", help="Provider key in opencode.jsonc (default: colab-llm)")
    pu.set_defaults(func=cmd_up)

    ps = sub.add_parser("status", help="Show active Colab runtimes, GPU VRAM, and idle timer")
    ps.set_defaults(func=cmd_status)

    pb = sub.add_parser("bench", help="Benchmark prefill/decode t/s and optional remote endpoint auth")
    pb.add_argument("--remote", action="store_true", help="Also verify remote endpoint auth & chat completion locally")
    pb.set_defaults(func=cmd_bench)

    px = sub.add_parser("proxy", help="Local HTTP proxy using Colab's X-Colab-Runtime-Proxy-Token (no Tailscale needed)")
    px.add_argument("--port", type=int, default=8080)
    px.set_defaults(func=cmd_proxy)

    pw = sub.add_parser("_watch", help=argparse.SUPPRESS)
    pw.set_defaults(func=cmd_watch)

    pt = sub.add_parser("tailscale", help="Finalize Tailscale login & tailscale serve on active runtime")
    pt.add_argument("--timeout", type=int, default=180)
    pt.set_defaults(func=cmd_tailscale)

    pd = sub.add_parser("down", help="Delete active Colab runtime and stop Compute Unit burn")
    pd.add_argument("--all", action="store_true", help="Delete all active Colab runtimes")
    pd.set_defaults(func=cmd_down)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
