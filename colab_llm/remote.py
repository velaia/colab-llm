#!/usr/bin/env python3
"""Remote Python payload generators executed inside Google Colab GPU runtimes via execute_code."""

from __future__ import annotations

import json
from typing import Any, Optional

MARKER = "===JSON_RESULT==="
INTERNAL_PORT = 18080


def stage_check_env() -> str:
    return f"""
import json, os, re, shutil, subprocess

smi_csv = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version,compute_cap", "--format=csv,noheader"],
    capture_output=True, text=True, check=False
)
smi_num = subprocess.run(
    ["nvidia-smi", "--query-gpu=memory.total,compute_cap", "--format=csv,noheader,nounits"],
    capture_output=True, text=True, check=False
)
vram_total_mib = 0
compute_cap = ""
if (smi_num.stdout or "").strip():
    parts = [p.strip() for p in smi_num.stdout.strip().splitlines()[0].split(",")]
    if parts and parts[0].isdigit():
        vram_total_mib = int(parts[0])
    if len(parts) >= 2:
        compute_cap = parts[1]
smi_full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False)
cuda_match = re.search(r"CUDA Version:\\s*(\\d+\\.\\d+)", smi_full.stdout or "")
cuda_version = cuda_match.group(1) if cuda_match else ""

candidates = ["/content", "/tmp", "/root", "/dev/shm"]
disk_info = {{}}
best_dir = "/content"
best_free = -1
for path in candidates:
    if os.path.isdir(path):
        st = shutil.disk_usage(path)
        disk_info[path] = {{
            "total_gb": round(st.total / (1024**3), 2),
            "free_gb": round(st.free / (1024**3), 2),
        }}
        if path != "/dev/shm" and st.free > best_free:
            best_free = st.free
            best_dir = path
shm_free = disk_info.get("/dev/shm", {{}}).get("free_gb", 0)
if best_free / (1024**3) < 70 and shm_free > best_free / (1024**3):
    best_dir = "/dev/shm"

workdir = os.path.join(best_dir, "colab-llm")
os.makedirs(workdir, exist_ok=True)
mem_total_gb = 0.0
mem_avail_gb = 0.0
if os.path.exists("/proc/meminfo"):
    for line in open("/proc/meminfo"):
        if line.startswith("MemTotal:"):
            mem_total_gb = round(int(line.split()[1]) / (1024**2), 1)
        elif line.startswith("MemAvailable:"):
            mem_avail_gb = round(int(line.split()[1]) / (1024**2), 1)

result = {{
    "gpu_csv": (smi_csv.stdout or "").strip(),
    "vram_total_mib": vram_total_mib,
    "compute_cap": compute_cap,
    "nvidia_smi": (smi_full.stdout or "").strip(),
    "cuda_version": cuda_version,
    "disks": disk_info,
    "workdir": workdir,
    "workdir_free_gb": disk_info.get(best_dir, {{}}).get("free_gb", 0),
    "cpu_count": os.cpu_count(),
    "ram_total_gb": mem_total_gb,
    "ram_avail_gb": mem_avail_gb,
}}
print("{MARKER}")
print(json.dumps(result))
"""


def stage_install_tools(workdir: str, *, install_tailscale: bool = True) -> str:
    cfg = json.dumps({"workdir": workdir, "install_tailscale": install_tailscale})
    return f"""
import json, os, re, shutil, subprocess, sys, tarfile, urllib.request

CFG = json.loads({cfg!r})
WORKDIR = CFG["workdir"]
LLAMA_DIR = os.path.join(WORKDIR, "llama")
TS_DIR = os.path.join(WORKDIR, "tailscale")
os.makedirs(LLAMA_DIR, exist_ok=True)
os.makedirs(TS_DIR, exist_ok=True)

def run(cmd, env=None, check=True):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check, capture_output=True, text=True)

def find_llama_server():
    for root, _, files in os.walk(LLAMA_DIR):
        if "llama-server" in files:
            path = os.path.join(root, "llama-server")
            os.chmod(path, 0o755)
            return path
    return None

def build_ld_path():
    dirs = set()
    for root, _, files in os.walk(LLAMA_DIR):
        if any(".so" in f for f in files):
            dirs.add(root)
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    parts = sorted(dirs) + ([cur] if cur else [])
    return ":".join(parts)

def verify_llama(bin_path):
    if not bin_path or not os.path.exists(bin_path):
        return False, ""
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = build_ld_path()
    p = subprocess.run([bin_path, "--list-devices"], env=env, capture_output=True, text=True, check=False)
    out = (p.stdout or "") + "\\n" + (p.stderr or "")
    has_cuda = ("CUDA" in out) and any(k in out for k in ("Blackwell", "RTX", "PRO 6000", "A100", "L4", "T4", "NVIDIA", "CUDA0"))
    return (p.returncode == 0 and has_cuda), out.strip()

# 1) Fast HF download tools
run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub[hf_transfer]", "hf_xet"], check=False)

# 2) Detect driver CUDA version
smi_full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False).stdout or ""
m = re.search(r"CUDA Version:\\s*(\\d+)\\.(\\d+)", smi_full)
driver_cuda = (int(m.group(1)), int(m.group(2))) if m else (12, 8)

llama_bin = find_llama_server()
llama_source = "existing"
ok, dev_out = verify_llama(llama_bin)

def download_file(url, dest):
    req = urllib.request.Request(url, headers={{"User-Agent": "colab-llm/0.1"}})
    with urllib.request.urlopen(req, timeout=180) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)

if not ok:
    # Try newest official ggml-org/llama.cpp release with Ubuntu CUDA tarballs
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=15",
            headers={{"User-Agent": "colab-llm/0.1"}},
        )
        releases = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        chosen_rel = None
        for cand_rel in releases:
            c_assets = cand_rel.get("assets", [])
            cuda_assets = []
            for a in c_assets:
                name = a.get("name", "")
                mm = re.match(r"llama-.*-bin-ubuntu-cuda-(\\d+\\.\\d+)-x64\\.tar\\.gz$", name)
                if mm:
                    ver_t = tuple(int(x) for x in mm.group(1).split("."))
                    cuda_assets.append((ver_t, mm.group(1), a))
            if cuda_assets:
                chosen_rel = (cand_rel.get("tag_name", ""), c_assets, cuda_assets)
                break
        if chosen_rel:
            tag, assets, cuda_assets = chosen_rel
            compat = [x for x in cuda_assets if x[0] <= driver_cuda]
            _, cuda_str, main_asset = (sorted(compat, key=lambda x: x[0], reverse=True) or sorted(cuda_assets, key=lambda x: x[0], reverse=True))[0]
            print(f"Downloading official llama.cpp {{tag}} CUDA {{cuda_str}}: {{main_asset['name']}}", flush=True)
            shutil.rmtree(LLAMA_DIR, ignore_errors=True)
            os.makedirs(LLAMA_DIR, exist_ok=True)
            main_tgz = os.path.join(WORKDIR, main_asset["name"])
            download_file(main_asset["browser_download_url"], main_tgz)
            with tarfile.open(main_tgz, "r:*") as tf:
                tf.extractall(LLAMA_DIR)
            os.remove(main_tgz)
            for a in assets:
                if a.get("name", "").startswith("cudart-llama-") and f"ubuntu-cuda-{{cuda_str}}-x64.tar.gz" in a.get("name", ""):
                    print(f"Downloading runtime libs: {{a['name']}}", flush=True)
                    rt_tgz = os.path.join(WORKDIR, a["name"])
                    download_file(a["browser_download_url"], rt_tgz)
                    with tarfile.open(rt_tgz, "r:*") as tf:
                        tf.extractall(LLAMA_DIR)
                    os.remove(rt_tgz)
                    break
            llama_bin = find_llama_server()
            ok, dev_out = verify_llama(llama_bin)
            if ok:
                llama_source = f"official:{{tag}}:cuda-{{cuda_str}}"
            else:
                print(f"Official binary check failed: {{dev_out}}", flush=True)
    except Exception as exc:
        print(f"Official release fetch failed: {{exc}}", flush=True)

if not ok:
    # Fallback A: gbuzhf/llamacpp-prebuilt (universal sm_61..sm_120)
    try:
        shutil.rmtree(LLAMA_DIR, ignore_errors=True)
        os.makedirs(LLAMA_DIR, exist_ok=True)
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        files = api.list_repo_files("gbuzhf/llamacpp-prebuilt")
        zsts = [f for f in files if "cuda" in f and "sm61to120" in f and "x86_64" in f and f.endswith(".tar.zst")]
        if not zsts:
            zsts = [f for f in files if "cuda" in f and "x86_64" in f and f.endswith((".tar.zst", ".tar.gz"))]
        if zsts:
            target = sorted(zsts)[-1]
            print(f"Downloading prebuilt fallback gbuzhf/llamacpp-prebuilt/{{target}}", flush=True)
            arc = hf_hub_download("gbuzhf/llamacpp-prebuilt", target, local_dir=WORKDIR)
            if not shutil.which("zstd"):
                subprocess.run(["apt-get", "update", "-qq"], check=False)
                subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], check=False)
            run(["tar", "-C", LLAMA_DIR, "-xf", arc])
            llama_bin = find_llama_server()
            ok, dev_out = verify_llama(llama_bin)
            if ok:
                llama_source = f"gbuzhf:{{target}}"
            else:
                print(f"Fallback A verify failed: {{dev_out}}", flush=True)
    except Exception as exc:
        print(f"Fallback A failed: {{exc}}", flush=True)

if not ok:
    # Fallback B: Target-arch-only compile from source
    cap_p = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True, check=False)
    cap_raw = (cap_p.stdout or "").strip().splitlines()[0].replace(".", "") if (cap_p.stdout or "").strip() else "120"
    arch_num = cap_raw if cap_raw.isdigit() else "120"
    src_dir = os.path.join(WORKDIR, "llama-src")
    if not os.path.exists(src_dir):
        run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", src_dir])
    build_dir = os.path.join(src_dir, "build")
    run([
        "cmake", "-S", src_dir, "-B", build_dir,
        "-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={{arch_num}}",
        "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_CURL=OFF",
    ])
    run(["cmake", "--build", build_dir, "--config", "Release", f"-j{{os.cpu_count() or 8}}", "--target", "llama-server"])
    shutil.copytree(os.path.join(build_dir, "bin"), os.path.join(LLAMA_DIR, "bin"), dirs_exist_ok=True)
    llama_bin = os.path.join(LLAMA_DIR, "bin", "llama-server")
    ok, dev_out = verify_llama(llama_bin)
    llama_source = f"source_sm{{arch_num}}"

# 3) Static Tailscale binary (optional)
ts_bin = os.path.join(TS_DIR, "tailscale")
tsd_bin = os.path.join(TS_DIR, "tailscaled")
if CFG["install_tailscale"] and not (os.path.exists(ts_bin) and os.path.exists(tsd_bin)):
    meta = json.loads(urllib.request.urlopen("https://pkgs.tailscale.com/stable/?mode=json", timeout=30).read().decode("utf-8"))
    tb = meta["Tarballs"]["amd64"]
    tb_path = os.path.join(WORKDIR, tb)
    download_file(f"https://pkgs.tailscale.com/stable/{{tb}}", tb_path)
    with tarfile.open(tb_path, "r:gz") as tf:
        for member in tf.getmembers():
            base = os.path.basename(member.name)
            if base in ("tailscale", "tailscaled"):
                src = tf.extractfile(member)
                if src:
                    out_p = os.path.join(TS_DIR, base)
                    with open(out_p, "wb") as out_f:
                        shutil.copyfileobj(src, out_f)
                    os.chmod(out_p, 0o755)
    os.remove(tb_path)

env = os.environ.copy()
env["LD_LIBRARY_PATH"] = build_ld_path()
help_proc = subprocess.run([llama_bin, "--help"], env=env, capture_output=True, text=True, check=False)
help_text = (help_proc.stdout or "") + "\\n" + (help_proc.stderr or "")
open("/tmp/llama_help.txt", "w").write(help_text)

result = {{
    "llama_ok": ok,
    "llama_source": llama_source,
    "llama_bin": llama_bin,
    "ld_library_path": build_ld_path(),
    "devices": dev_out,
    "tailscale_bin": ts_bin if os.path.exists(ts_bin) else "",
    "tailscaled_bin": tsd_bin if os.path.exists(tsd_bin) else "",
    "has_lazy_mode": "--lazy-mode" in help_text,
    "has_load_mode": "--load-mode" in help_text,
    "has_spec_draft_n_max": "--spec-draft-n-max" in help_text,
    "has_spec_type": "--spec-type" in help_text,
    "has_flash_attn": "--flash-attn" in help_text,
    "has_cache_reuse": "--cache-reuse" in help_text,
    "has_metrics": "--metrics" in help_text,
    "has_slots": "--slots" in help_text,
    "has_no_mmap": "--no-mmap" in help_text,
    "has_ot": "-ot" in help_text or "--override-tensor" in help_text,
}}
print("{MARKER}")
print(json.dumps(result))
"""


def stage_list_repo_files(repo: str, revision: str = "main", hf_token: str = "") -> str:
    cfg = json.dumps({"repo": repo, "revision": revision, "hf_token": hf_token})
    return f"""
import json
from huggingface_hub import HfApi

CFG = json.loads({cfg!r})
api = HfApi(token=CFG["hf_token"] or None)
entries = []
for item in api.list_repo_tree(CFG["repo"], revision=CFG["revision"], recursive=True):
    path = getattr(item, "path", None)
    size = getattr(item, "size", None)
    if path and path.lower().endswith(".gguf"):
        entries.append({{"path": path, "size": int(size or 0)}})
print("{MARKER}")
print(json.dumps({{"repo": CFG["repo"], "revision": CFG["revision"], "files": entries}}))
"""


def stage_start_download(
    *,
    workdir: str,
    repo: str,
    revision: str,
    files: list[str],
    expected_bytes: int,
    hf_token: str = "",
) -> str:
    cfg = json.dumps(
        {
            "workdir": workdir,
            "repo": repo,
            "revision": revision,
            "files": files,
            "total_expected": expected_bytes,
            "hf_token": hf_token,
        }
    )
    return f"""
import json, os, subprocess, sys, time

CFG = json.loads({cfg!r})
MODEL_DIR = os.path.join(CFG["workdir"], "models")
os.makedirs(MODEL_DIR, exist_ok=True)
STATUS_FILE = "/tmp/dl_status.json"
TOKEN_PATH = "/tmp/.hf_token"

if CFG.get("hf_token"):
    with open(TOKEN_PATH, "w") as f:
        f.write(CFG["hf_token"])
    os.chmod(TOKEN_PATH, 0o600)
elif os.path.exists(TOKEN_PATH):
    os.remove(TOKEN_PATH)

worker_cfg = {{k: v for k, v in CFG.items() if k != "hf_token"}}

worker_code = r'''
import json, os, sys, time, traceback
from huggingface_hub import hf_hub_download

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"

cfg = json.loads(sys.argv[1])
model_dir = cfg["workdir"] + "/models"
status_file = "/tmp/dl_status.json"
token_path = "/tmp/.hf_token"
hf_token = open(token_path).read().strip() if os.path.exists(token_path) else None
t0 = time.time()
done_files = []

def write_status(state, current="", error=""):
    total_bytes = 0
    for root, _, fnames in os.walk(model_dir):
        for fn in fnames:
            p = os.path.join(root, fn)
            try:
                total_bytes += os.path.getsize(p)
            except OSError:
                pass
    elapsed = max(time.time() - t0, 0.1)
    data = {{
        "state": state,
        "current": current,
        "done_files": done_files,
        "total_files": len(cfg["files"]),
        "bytes": total_bytes,
        "expected_bytes": cfg["total_expected"],
        "started_at": t0,
        "elapsed_s": round(elapsed, 1),
        "mb_per_s": round((total_bytes / (1024**2)) / elapsed, 1),
        "error": error,
    }}
    with open(status_file + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(status_file + ".tmp", status_file)

try:
    for fn in cfg["files"]:
        write_status("downloading", current=fn)
        hf_hub_download(
            repo_id=cfg["repo"],
            filename=fn,
            revision=cfg["revision"],
            local_dir=model_dir,
            token=hf_token,
        )
        done_files.append(fn)
    write_status("done")
except Exception as exc:
    write_status("error", error=f"{{exc}}\\n{{traceback.format_exc()[-1000:]}}")
finally:
    if os.path.exists(token_path):
        try:
            os.remove(token_path)
        except OSError:
            pass
'''

with open("/tmp/dl_worker.py", "w") as f:
    f.write(worker_code)

now = time.time()
with open(STATUS_FILE, "w") as f:
    json.dump({{
        "state": "starting",
        "current": CFG["files"][0] if CFG["files"] else "",
        "done_files": [],
        "total_files": len(CFG["files"]),
        "bytes": 0,
        "expected_bytes": CFG["total_expected"],
        "started_at": now,
        "mb_per_s": 0.0,
        "elapsed_s": 0.0,
        "error": "",
    }}, f)

proc = subprocess.Popen(
    [sys.executable, "/tmp/dl_worker.py", json.dumps(worker_cfg)],
    stdout=open("/tmp/dl_worker.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
    close_fds=True,
)
time.sleep(1.0)
print("{MARKER}")
print(json.dumps({{"pid": proc.pid, "model_dir": MODEL_DIR, "files": CFG["files"]}}))
"""


def stage_poll_download(workdir: str) -> str:
    return f"""
import json, os, time

status_file = "/tmp/dl_status.json"
model_dir = {workdir!r} + "/models"
data = json.load(open(status_file)) if os.path.exists(status_file) else {{"state": "missing"}}
total_bytes = 0
if os.path.isdir(model_dir):
    for root, _, fnames in os.walk(model_dir):
        for fn in fnames:
            try:
                total_bytes += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
data["bytes"] = max(data.get("bytes", 0), total_bytes)
started_at = float(data.get("started_at") or 0)
if started_at > 0 and data.get("state") not in ("done", "error"):
    elapsed = max(time.time() - started_at, 0.1)
    data["elapsed_s"] = round(elapsed, 1)
    data["mb_per_s"] = round((data["bytes"] / (1024**2)) / elapsed, 1)
data["gb"] = round(data["bytes"] / (1024**3), 2)
data["expected_gb"] = round(data.get("expected_bytes", 0) / (1024**3), 2)
print("{MARKER}")
print(json.dumps(data))
"""


def stage_launch_services(
    *,
    workdir: str,
    model_file: str,
    alias: str,
    ctx_size: int,
    parallel_slots: int,
    kv_cache_type: str,
    n_gpu_layers: int,
    cache_reuse: int,
    api_key: str,
    tunnel: str,
    ts_authkey: str,
    ts_hostname: str,
    idle_minutes: int,
    runtime_name: str,
    teardown_token: str,
    project_id: str,
    lora_file: str = "",
    mmproj_file: str = "",
    temp: Optional[float] = None,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    min_p: Optional[float] = None,
    repeat_penalty: Optional[float] = None,
    spec_type: str = "",
    spec_draft_n_max: Optional[int] = None,
    ple_tensor: str = "",
    ple_device: str = "CUDA0",
    extra_args: Optional[list[str]] = None,
) -> str:
    cfg = json.dumps(
        {
            "workdir": workdir,
            "model_file": model_file,
            "lora_file": lora_file,
            "mmproj_file": mmproj_file,
            "alias": alias,
            "port": INTERNAL_PORT,
            "ctx_size": ctx_size,
            "parallel_slots": parallel_slots,
            "kv_cache_type": kv_cache_type,
            "n_gpu_layers": n_gpu_layers,
            "cache_reuse": cache_reuse,
            "api_key": api_key,
            "tunnel": tunnel,
            "ts_authkey": ts_authkey,
            "ts_hostname": ts_hostname,
            "idle_minutes": idle_minutes,
            "runtime_name": runtime_name,
            "teardown_token": teardown_token,
            "project_id": project_id,
            "temp": temp,
            "top_k": top_k,
            "top_p": top_p,
            "min_p": min_p,
            "repeat_penalty": repeat_penalty,
            "spec_type": spec_type,
            "spec_draft_n_max": spec_draft_n_max,
            "ple_tensor": ple_tensor,
            "ple_device": ple_device,
            "extra_args": list(extra_args or []),
        }
    )
    return f"""
import json, os, re, subprocess, sys, time, urllib.request

CFG = json.loads({cfg!r})
WORKDIR = CFG["workdir"]
MODEL_DIR = os.path.join(WORKDIR, "models")
LLAMA_DIR = os.path.join(WORKDIR, "llama")
TS_DIR = os.path.join(WORKDIR, "tailscale")
TS_STATE = os.path.join(WORKDIR, "ts-state")
TS_SOCK = "/tmp/tailscaled.sock"
PORT = int(CFG["port"])
os.makedirs(TS_STATE, exist_ok=True)

# Write ephemeral teardown token (short-lived access token only, NEVER refresh token)
with open("/tmp/.teardown_token", "w") as f:
    f.write(CFG["teardown_token"] or "")
os.chmod("/tmp/.teardown_token", 0o600)

# Stop any prior llama-server / watchdog
subprocess.run(["pkill", "-f", f"llama-server.*--port {{PORT}}"], check=False)
subprocess.run(["pkill", "-f", "/tmp/idle_watchdog.py"], check=False)
time.sleep(1.0)

def find_llama_server():
    for root, _, files in os.walk(LLAMA_DIR):
        if "llama-server" in files:
            p = os.path.join(root, "llama-server")
            os.chmod(p, 0o755)
            return p
    raise RuntimeError("llama-server binary not found under " + LLAMA_DIR)

def build_ld_path():
    dirs = set()
    for root, _, files in os.walk(LLAMA_DIR):
        if any(".so" in f for f in files):
            dirs.add(root)
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    return ":".join(sorted(dirs) + ([cur] if cur else []))

llama_bin = find_llama_server()
ld_path = build_ld_path()
env = os.environ.copy()
env["LD_LIBRARY_PATH"] = ld_path

help_text = open("/tmp/llama_help.txt").read() if os.path.exists("/tmp/llama_help.txt") else subprocess.run([llama_bin, "--help"], env=env, capture_output=True, text=True).stdout

cmd = [
    llama_bin,
    "-m", os.path.join(MODEL_DIR, CFG["model_file"]),
    "--alias", CFG["alias"],
    "--host", "127.0.0.1",
    "--port", str(PORT),
    "--api-key", CFG["api_key"],
    "-ngl", str(CFG["n_gpu_layers"]),
    "-c", str(CFG["ctx_size"]),
    "-np", str(CFG["parallel_slots"]),
    "-ctk", str(CFG["kv_cache_type"]),
    "-ctv", str(CFG["kv_cache_type"]),
    "--jinja",
]

if CFG.get("lora_file"):
    cmd += ["--lora", os.path.join(MODEL_DIR, CFG["lora_file"])]
if CFG.get("mmproj_file"):
    cmd += ["--mmproj", os.path.join(MODEL_DIR, CFG["mmproj_file"])]

if CFG.get("temp") is not None:
    cmd += ["--temp", str(CFG["temp"])]
if CFG.get("top_k") is not None:
    cmd += ["--top-k", str(CFG["top_k"])]
if CFG.get("top_p") is not None:
    cmd += ["--top-p", str(CFG["top_p"])]
if CFG.get("min_p") is not None:
    cmd += ["--min-p", str(CFG["min_p"])]
if CFG.get("repeat_penalty") is not None:
    cmd += ["--repeat-penalty", str(CFG["repeat_penalty"])]

if "--load-mode" in help_text:
    cmd += ["--load-mode", "none"]
elif "--no-mmap" in help_text:
    cmd.append("--no-mmap")
if "--lazy-mode" in help_text:
    cmd += ["--lazy-mode", "off"]
if CFG.get("ple_tensor") and ("--override-tensor" in help_text or " -ot " in help_text):
    cmd += ["-ot", f"{{CFG['ple_tensor']}}={{CFG['ple_device']}}"]
if "--flash-attn" in help_text:
    if re.search(r"--flash-attn.*\\bon\\b", help_text):
        cmd += ["--flash-attn", "on"]
    else:
        cmd.append("--flash-attn")
if CFG.get("cache_reuse") and "--cache-reuse" in help_text:
    cmd += ["--cache-reuse", str(CFG["cache_reuse"])]
if CFG.get("spec_type") and "--spec-type" in help_text:
    cmd += ["--spec-type", str(CFG["spec_type"])]
if CFG.get("spec_draft_n_max") is not None:
    if "--spec-draft-n-max" in help_text:
        cmd += ["--spec-draft-n-max", str(CFG["spec_draft_n_max"])]
    elif "--draft-max" in help_text:
        cmd += ["--draft-max", str(CFG["spec_draft_n_max"])]
if "--metrics" in help_text:
    cmd.append("--metrics")
if "--slots" in help_text:
    cmd.append("--slots")
if CFG.get("extra_args"):
    cmd += [str(x) for x in CFG["extra_args"]]

print("Launching:", " ".join(x if x != CFG["api_key"] else "***" for x in cmd), flush=True)
log_f = open("/tmp/llama-server.log", "w")
srv_proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)

healthy = False
health_body = ""
t0 = time.time()
while time.time() - t0 < 240:
    if srv_proc.poll() is not None:
        break
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{{PORT}}/health",
            headers={{"Authorization": f"Bearer {{CFG['api_key']}}"}},
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            health_body = r.read().decode("utf-8", errors="replace")
            if r.status == 200 and '"ok"' in health_body:
                healthy = True
                break
    except Exception:
        pass
    time.sleep(2.0)

log_text = open("/tmp/llama-server.log", errors="replace").read() if os.path.exists("/tmp/llama-server.log") else ""
key_lines = [
    ln for ln in log_text.splitlines()
    if any(k in ln.lower() for k in ("cuda0", "per_layer_token_embd", "offloaded", "model buffer", "kv buffer", "mtp", "draft", "spec", "lazy", "flash", "error", "failed", "assert", "n_ctx"))
]
smi_after = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=False).stdout.strip()
smi_mem = subprocess.run(
    ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
    capture_output=True, text=True, check=False
).stdout.strip()

# Optional Tailscale userspace networking
ts_bin = os.path.join(TS_DIR, "tailscale")
tsd_bin = os.path.join(TS_DIR, "tailscaled")
ts_info = {{"status": "skipped", "auth_url": "", "ip": "", "dns_name": "", "serve_url": "", "serve_note": ""}}

if CFG["tunnel"] == "tailscale" and os.path.exists(ts_bin) and os.path.exists(tsd_bin):
    chk = subprocess.run([ts_bin, f"--socket={{TS_SOCK}}", "status", "--json"], capture_output=True, text=True, check=False)
    if chk.returncode != 0:
        subprocess.run(["pkill", "-f", "tailscaled.*userspace-networking"], check=False)
        time.sleep(0.5)
        tsd_log = open("/tmp/tailscaled.log", "w")
        subprocess.Popen(
            [tsd_bin, "--tun=userspace-networking", f"--statedir={{TS_STATE}}", f"--socket={{TS_SOCK}}"],
            stdout=tsd_log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True
        )
        time.sleep(2.0)

    hostname = CFG["ts_hostname"] or "colab-llm"
    if CFG["ts_authkey"]:
        up_p = subprocess.run(
            [ts_bin, f"--socket={{TS_SOCK}}", "up", f"--auth-key={{CFG['ts_authkey']}}", f"--hostname={{hostname}}", "--accept-dns=false", "--reset"],
            capture_output=True, text=True, timeout=60, check=False
        )
        ts_info["up_out"] = ((up_p.stdout or "") + "\\n" + (up_p.stderr or "")).strip()
    else:
        st_p = subprocess.run([ts_bin, f"--socket={{TS_SOCK}}", "status", "--json"], capture_output=True, text=True, check=False)
        backend_state = ""
        if st_p.returncode == 0:
            try:
                backend_state = json.loads(st_p.stdout).get("BackendState", "")
            except Exception:
                pass
        if backend_state != "Running":
            up_log_path = "/tmp/tailscale_up.log"
            up_log = open(up_log_path, "w")
            subprocess.Popen(
                [ts_bin, f"--socket={{TS_SOCK}}", "up", f"--hostname={{hostname}}", "--accept-dns=false"],
                stdout=up_log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True
            )
            for _ in range(15):
                time.sleep(1.0)
                txt = open(up_log_path, errors="replace").read()
                um = re.search(r"https://login\\.tailscale\\.com/a/\\S+", txt)
                if um:
                    ts_info["auth_url"] = um.group(0)
                    ts_info["status"] = "needs_login"
                    break

    st_p = subprocess.run([ts_bin, f"--socket={{TS_SOCK}}", "status", "--json"], capture_output=True, text=True, check=False)
    if st_p.returncode == 0:
        try:
            st_json = json.loads(st_p.stdout)
            ts_info["backend_state"] = st_json.get("BackendState", "")
            if st_json.get("BackendState") == "Running":
                self_node = st_json.get("Self") or {{}}
                ips = self_node.get("TailscaleIPs") or []
                ts_info["ip"] = ips[0] if ips else ""
                ts_info["dns_name"] = (self_node.get("DNSName") or "").rstrip(".")
                ts_info["status"] = "running"
                sv = subprocess.run(
                    [ts_bin, f"--socket={{TS_SOCK}}", "serve", "--bg", str(PORT)],
                    capture_output=True, text=True, timeout=20, check=False
                )
                sv_out = ((sv.stdout or "") + "\\n" + (sv.stderr or "")).strip()
                ts_info["serve_note"] = sv_out[:500]
                if sv.returncode == 0 and ts_info["dns_name"]:
                    ts_info["serve_url"] = f"https://{{ts_info['dns_name']}}"
        except Exception as exc:
            ts_info["status_err"] = str(exc)

# In-VM idle watchdog
wd_pid = None
if int(CFG["idle_minutes"]) > 0:
    watchdog_code = r'''
import json, os, sys, time, urllib.request

API_KEY = sys.argv[1]
IDLE_SECONDS = int(sys.argv[2]) * 60
RUNTIME_NAME = sys.argv[3]
PROJECT_ID = sys.argv[4]
PORT = int(sys.argv[5])
TOKEN_FILE = "/tmp/.teardown_token"
STATUS_FILE = "/tmp/watchdog_status.json"

last_activity = time.time()
last_counter = None

def fetch(path):
    req = urllib.request.Request(
        f"http://127.0.0.1:{{PORT}}{{path}}",
        headers={{"Authorization": f"Bearer {{API_KEY}}"}},
    )
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.read().decode("utf-8", errors="replace")

def read_metrics_counter():
    total = 0.0
    txt = fetch("/metrics")
    for line in txt.splitlines():
        if line.startswith("#"):
            continue
        if any(k in line for k in ("prompt_tokens_total", "tokens_predicted_total", "requests_deferred", "requests_processing")):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    total += float(parts[-1])
                except ValueError:
                    pass
    return total

def any_slot_busy():
    try:
        slots = json.loads(fetch("/slots"))
        if isinstance(slots, list):
            return any(bool(s.get("is_processing") or s.get("state", 0) not in (0, "idle")) for s in slots)
    except Exception:
        pass
    return False

def teardown_self():
    token = open(TOKEN_FILE).read().strip() if os.path.exists(TOKEN_FILE) else ""
    if token and RUNTIME_NAME:
        headers = {{"Authorization": f"Bearer {{token}}"}}
        if PROJECT_ID:
            headers["x-goog-user-project"] = PROJECT_ID
        url = f"https://colaboratory.googleapis.com/v1beta/{{RUNTIME_NAME.lstrip('/')}}"
        try:
            req = urllib.request.Request(url, headers=headers, method="DELETE")
            urllib.request.urlopen(req, timeout=30).read()
            print("Self-teardown REST DELETE succeeded", flush=True)
            return
        except Exception as exc:
            print(f"REST DELETE failed: {{exc}}", flush=True)
    try:
        from google.colab import runtime
        runtime.unassign()
    except Exception:
        pass

while True:
    busy = False
    try:
        cnt = read_metrics_counter()
        if last_counter is None:
            last_counter = cnt
        elif cnt != last_counter:
            last_counter = cnt
            busy = True
    except Exception:
        pass
    if any_slot_busy():
        busy = True
    if busy:
        last_activity = time.time()
    idle_s = time.time() - last_activity
    remaining_s = max(0, IDLE_SECONDS - idle_s)
    with open(STATUS_FILE, "w") as f:
        json.dump({{"idle_s": round(idle_s), "remaining_s": round(remaining_s), "busy": busy, "ts": time.time()}}, f)
    if idle_s >= IDLE_SECONDS:
        print(f"Idle limit {{IDLE_SECONDS}}s reached; triggering teardown.", flush=True)
        teardown_self()
        break
    time.sleep(20)
'''
    with open("/tmp/idle_watchdog.py", "w") as f:
        f.write(watchdog_code)
    wd_proc = subprocess.Popen(
        [sys.executable, "/tmp/idle_watchdog.py", CFG["api_key"], str(CFG["idle_minutes"]), CFG["runtime_name"], CFG["project_id"], str(PORT)],
        stdout=open("/tmp/watchdog.log", "w"),
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
    wd_pid = wd_proc.pid

result = {{
    "healthy": healthy,
    "llama_pid": srv_proc.pid,
    "llama_exit": srv_proc.poll(),
    "health_body": health_body,
    "vram_csv": smi_mem,
    "nvidia_smi": smi_after,
    "key_log_lines": key_lines[-100:],
    "tail_log": log_text.splitlines()[-40:],
    "tailscale": ts_info,
    "watchdog_pid": wd_pid,
    "cmd": [x if x != CFG["api_key"] else "***" for x in cmd],
}}
print("{MARKER}")
print(json.dumps(result))
"""


def stage_wait_tailscale(workdir: str, timeout_s: int = 240) -> str:
    cfg = json.dumps({"workdir": workdir, "timeout_s": timeout_s, "port": INTERNAL_PORT})
    return f"""
import json, os, subprocess, time
CFG = json.loads({cfg!r})
ts_bin = os.path.join(CFG["workdir"], "tailscale", "tailscale")
TS_SOCK = "/tmp/tailscaled.sock"
info = {{"status": "timeout", "ip": "", "dns_name": "", "serve_url": "", "serve_note": ""}}
t0 = time.time()
while time.time() - t0 < CFG["timeout_s"]:
    p = subprocess.run([ts_bin, f"--socket={{TS_SOCK}}", "status", "--json"], capture_output=True, text=True, check=False)
    if p.returncode == 0:
        try:
            st = json.loads(p.stdout)
            if st.get("BackendState") == "Running":
                self_node = st.get("Self") or {{}}
                ips = self_node.get("TailscaleIPs") or []
                info["ip"] = ips[0] if ips else ""
                info["dns_name"] = (self_node.get("DNSName") or "").rstrip(".")
                info["status"] = "running"
                sv = subprocess.run([ts_bin, f"--socket={{TS_SOCK}}", "serve", "--bg", str(CFG["port"])], capture_output=True, text=True, timeout=20, check=False)
                info["serve_note"] = ((sv.stdout or "") + "\\n" + (sv.stderr or "")).strip()[:500]
                if sv.returncode == 0 and info["dns_name"]:
                    info["serve_url"] = f"https://{{info['dns_name']}}"
                break
        except Exception:
            pass
    time.sleep(2.0)
print("{MARKER}")
print(json.dumps(info))
"""


def stage_refresh_token(teardown_token: str) -> str:
    return f"""
import json, os
with open("/tmp/.teardown_token", "w") as f:
    f.write({teardown_token!r})
os.chmod("/tmp/.teardown_token", 0o600)
wd = json.load(open("/tmp/watchdog_status.json")) if os.path.exists("/tmp/watchdog_status.json") else {{}}
print("{MARKER}")
print(json.dumps({{"ok": True, "watchdog": wd}}))
"""


def stage_status() -> str:
    return f"""
import json, os, subprocess
smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.strip()
wd = json.load(open("/tmp/watchdog_status.json")) if os.path.exists("/tmp/watchdog_status.json") else {{}}
llama_alive = subprocess.run(["pgrep", "-f", "llama-server.*--port {INTERNAL_PORT}"], capture_output=True).returncode == 0
print("{MARKER}")
print(json.dumps({{"gpu": smi, "llama_alive": llama_alive, "watchdog": wd}}))
"""


def stage_benchmark(api_key: str, model_alias: str) -> str:
    cfg = json.dumps({"api_key": api_key, "model": model_alias, "port": INTERNAL_PORT})
    return f"""
import json, os, time, urllib.request

CFG = json.loads({cfg!r})

def chat(messages, max_tokens, cache_prompt=False):
    payload = {{
        "model": CFG["model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "cache_prompt": cache_prompt,
        "stream": False,
    }}
    req = urllib.request.Request(
        f"http://127.0.0.1:{{CFG['port']}}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={{
            "Authorization": f"Bearer {{CFG['api_key']}}",
            "Content-Type": "application/json",
        }},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    return data, elapsed

# Warmup
chat([{{"role": "user", "content": "Reply with OK."}}], max_tokens=8, cache_prompt=False)

# 1) Prefill benchmark (~2,500 tokens unique technical block)
para = (
    "Modern GPU architectures pair high-bandwidth memory with specialized tensor cores for matrix multiplication. "
    "Key-value caching and flash attention keep long-context prompt evaluation fast while quantized weights reduce "
    "memory traffic during autoregressive token generation across long coding and reasoning sessions. "
)
long_context = "\\n".join(f"[Section {{i:03d}}] {{para}}" for i in range(1, 40))
prefill_data, prefill_wall = chat(
    [{{"role": "user", "content": f"Summarize the key architectural concepts below in 3 short bullets:\\n\\n{{long_context}}"}}],
    max_tokens=96,
    cache_prompt=False,
)

# 2) Sustained Decode benchmark
decode_data, decode_wall = chat(
    [{{"role": "user", "content": "Write a complete, well-typed Python asyncio token bucket rate limiter class with burst support and pytest unit tests."}}],
    max_tokens=320,
    cache_prompt=False,
)

log_tail = ""
if os.path.exists("/tmp/llama-server.log"):
    lines = open("/tmp/llama-server.log", errors="replace").read().splitlines()
    log_tail = "\\n".join(ln for ln in lines[-80:] if any(k in ln.lower() for k in ("prompt eval", "eval time", "draft", "mtp", "accept", "slot")))

result = {{
    "prefill": {{
        "wall_s": round(prefill_wall, 3),
        "usage": prefill_data.get("usage", {{}}),
        "timings": prefill_data.get("timings", {{}}),
    }},
    "decode": {{
        "wall_s": round(decode_wall, 3),
        "usage": decode_data.get("usage", {{}}),
        "timings": decode_data.get("timings", {{}}),
    }},
    "log_stats": log_tail,
}}
print("{MARKER}")
print(json.dumps(result))
"""
