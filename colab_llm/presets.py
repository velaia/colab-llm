#!/usr/bin/env python3
"""Model presets, custom Hugging Face GGUF spec resolution, and VRAM-aware defaults."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from .client import config_path

# Preferred quantization fallback ladder when auto-selecting for VRAM/disk
DEFAULT_QUANT_LADDER = [
    "Q8_0",
    "UD-Q8_K_XL",
    "Q6_K_L",
    "Q6_K",
    "AD-Q6_K",
    "UD-Q6_K_XL",
    "Q5_K_M",
    "AD-Q5_K_M",
    "UD-Q5_K_XL",
    "Q4_K_M",
    "UD-Q4_K_XL",
    "IQ4_XS",
    "Q4_0",
]


@dataclass
class ModelSpec:
    """Complete model + inference specification for llama-server on Colab."""

    repo: str
    alias: str = ""
    description: str = ""
    revision: str = "main"
    quant: str = ""
    quant_fallbacks: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    lora: str = ""
    mmproj: str = "none"  # "none", "auto", or exact repo filename
    ctx_size: int = 65536
    parallel_slots: int = 2
    kv_cache_type: str = "q8_0"
    n_gpu_layers: int = 99
    cache_reuse: int = 256
    temp: Optional[float] = None
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    min_p: Optional[float] = None
    repeat_penalty: Optional[float] = None
    spec_type: str = ""
    spec_draft_n_max: Optional[int] = None
    ple_tensor: str = ""  # Optional tensor override (e.g. "per_layer_token_embd")
    extra_args: list[str] = field(default_factory=list)
    reasoning: bool = False
    tool_call: bool = True

    def resolved_alias(self) -> str:
        if self.alias:
            return self.alias
        base = self.repo.rstrip("/").split("/")[-1]
        base = re.sub(r"-gguf$", "", base, flags=re.IGNORECASE)
        slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", base).strip("-").lower()
        return slug or "colab-model"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BUILTIN_PRESETS: dict[str, ModelSpec] = {
    "qwen4-35b-a3b-uncensored": ModelSpec(
        repo="AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        alias="qwen4-35b-a3b-uncensored",
        description="Qwen4-35B-A3B Uncensored (v6) with Repair-LoRA, vision mmproj, 131k ctx & draft-mtp",
        revision="dbc6fe05b1d4f517c2a7f166f092b7ff91c844fd",
        quant="Q8_0",
        quant_fallbacks=["AD-Q6_K", "AD-Q5_K_M"],
        lora="Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf",
        mmproj="mmproj-Qwen4-35B-A3B-F16.gguf",
        ctx_size=131072,
        parallel_slots=2,
        kv_cache_type="q8_0",
        temp=0.7,
        top_k=20,
        top_p=0.9,
        min_p=0.0,
        repeat_penalty=1.0,
        spec_type="draft-mtp",
        spec_draft_n_max=3,
        ple_tensor="per_layer_token_embd",
        reasoning=True,
        tool_call=True,
    ),
    "qwen3-32b": ModelSpec(
        repo="Qwen/Qwen3-32B-GGUF",
        alias="qwen3-32b",
        description="Qwen3-32B dense reasoning/coding model (Q8_0 on 80-96GB, Q4_K_M on L4)",
        quant="Q8_0",
        quant_fallbacks=["Q6_K", "Q5_K_M", "Q4_K_M"],
        ctx_size=65536,
        parallel_slots=2,
        kv_cache_type="q8_0",
        temp=0.6,
        top_k=20,
        top_p=0.95,
        min_p=0.0,
        reasoning=True,
        tool_call=True,
    ),
    "qwen3-30b-a3b": ModelSpec(
        repo="Qwen/Qwen3-30B-A3B-GGUF",
        alias="qwen3-30b-a3b",
        description="Qwen3-30B-A3B fast MoE model (fits L4, A100, and G4)",
        quant="Q8_0",
        quant_fallbacks=["Q6_K", "Q5_K_M", "Q4_K_M"],
        ctx_size=65536,
        parallel_slots=2,
        kv_cache_type="q8_0",
        temp=0.6,
        top_k=20,
        top_p=0.95,
        min_p=0.0,
        reasoning=True,
        tool_call=True,
    ),
    "gemma3-27b": ModelSpec(
        repo="unsloth/gemma-3-27b-it-GGUF",
        alias="gemma3-27b",
        description="Gemma 3 27B Instruct multimodal (vision + text)",
        quant="Q8_0",
        quant_fallbacks=["Q6_K", "Q5_K_M", "Q4_K_M"],
        mmproj="auto",
        ctx_size=65536,
        parallel_slots=2,
        kv_cache_type="q8_0",
        temp=1.0,
        top_k=64,
        top_p=0.95,
        min_p=0.0,
        reasoning=False,
        tool_call=True,
    ),
    "llama3.3-70b": ModelSpec(
        repo="bartowski/Llama-3.3-70B-Instruct-GGUF",
        alias="llama3.3-70b",
        description="Llama 3.3 70B Instruct (best on A100-80GB or G4-96GB)",
        quant="Q6_K_L",
        quant_fallbacks=["Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS"],
        ctx_size=65536,
        parallel_slots=1,
        kv_cache_type="q8_0",
        temp=0.6,
        top_p=0.9,
        reasoning=False,
        tool_call=True,
    ),
}


def load_user_presets(extra_file: Optional[Path] = None) -> dict[str, ModelSpec]:
    """Load custom user presets from ~/.config/colab-llm/presets.json (and optional --preset-file)."""
    presets: dict[str, ModelSpec] = {}
    paths: list[Path] = [config_path("presets.json")]
    if extra_file:
        paths.append(Path(extra_file).expanduser())

    valid_fields = set(ModelSpec.__dataclass_fields__.keys())
    for path in paths:
        if not path.exists():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Preset file {path} must be a JSON object mapping preset names to model configs.")
        for name, entry in raw.items():
            if not isinstance(entry, dict) or not entry.get("repo"):
                raise ValueError(f"Preset '{name}' in {path} must be an object with at least a 'repo' field.")
            filtered = {k: v for k, v in entry.items() if k in valid_fields}
            filtered.setdefault("alias", name)
            presets[name] = ModelSpec(**filtered)
    return presets


def all_presets(extra_file: Optional[Path] = None) -> dict[str, ModelSpec]:
    combined = dict(BUILTIN_PRESETS)
    combined.update(load_user_presets(extra_file))
    return combined


def parse_repo_and_quant(repo_arg: str, quant_arg: str = "") -> tuple[str, str]:
    """Support both `--repo org/model-GGUF --quant Q4_K_M` and shorthand `--repo org/model-GGUF:Q4_K_M`."""
    repo = repo_arg.strip()
    quant = quant_arg.strip()
    if ":" in repo and not repo.startswith(("http://", "https://")):
        left, right = repo.rsplit(":", 1)
        if "/" in left and right:
            repo = left
            if not quant:
                quant = right
    return repo, quant


def match_gguf_files(
    repo_files: list[dict[str, Any]],
    *,
    quant: str = "",
    explicit_files: Optional[list[str]] = None,
    quant_fallbacks: Optional[list[str]] = None,
    max_bytes: Optional[int] = None,
) -> tuple[list[dict[str, Any]], str]:
    """Select main GGUF weight file(s) (handling single or sharded GGUFs) from HF repo tree entries.

    Each entry in `repo_files` is `{"path": str, "size": int}`.
    Returns `(selected_entries_sorted, matched_quant_label)`.
    """
    by_path = {e["path"]: e for e in repo_files if e.get("path")}
    by_base: dict[str, list[dict[str, Any]]] = {}
    for e in repo_files:
        p = e.get("path", "")
        if p:
            base = p.rsplit("/", 1)[-1]
            by_base.setdefault(base, []).append(e)

    shard_re = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)

    def expand_shards(entry: dict[str, Any]) -> list[dict[str, Any]]:
        path = entry["path"]
        m = shard_re.match(path)
        if not m:
            return [entry]
        prefix, _, total = m.group(1), m.group(2), m.group(3)
        matched = [
            e
            for e in repo_files
            if re.match(
                rf"^{re.escape(prefix)}-\d{{5}}-of-{re.escape(total)}\.gguf$",
                e.get("path", ""),
                re.IGNORECASE,
            )
        ]
        matched.sort(key=lambda x: x["path"].lower())
        return matched or [entry]

    # 1) Explicit files provided
    if explicit_files:
        selected: dict[str, dict[str, Any]] = {}
        for req in explicit_files:
            req_clean = req.strip()
            if not req_clean:
                continue
            hit = by_path.get(req_clean)
            if not hit and req_clean in by_base:
                hit = by_base[req_clean][0]
            if not hit:
                # Substring/basename fallback
                cands = [e for e in repo_files if e.get("path", "").endswith("/" + req_clean) or e.get("path") == req_clean]
                if cands:
                    hit = cands[0]
            if not hit:
                raise ValueError(f"Requested GGUF file '{req_clean}' not found in repository.")
            for sh in expand_shards(hit):
                selected[sh["path"]] = sh
        ordered = sorted(selected.values(), key=lambda x: x["path"].lower())
        return ordered, quant or "custom"

    # Filter candidate model weight GGUFs (exclude mmproj and lora)
    weight_entries = [
        e
        for e in repo_files
        if e.get("path", "").lower().endswith(".gguf")
        and "mmproj" not in e["path"].lower()
        and "lora" not in e["path"].lower()
    ]
    if not weight_entries:
        raise ValueError("No GGUF model weight files found in repository.")

    # Group shards into logical model candidates
    groups: dict[str, list[dict[str, Any]]] = {}
    for e in weight_entries:
        p = e["path"]
        m = shard_re.match(p)
        key = m.group(1) if m else p[:-5]
        groups.setdefault(key, []).append(e)
    for k in groups:
        groups[k].sort(key=lambda x: x["path"].lower())

    def match_quant_in_groups(q: str) -> Optional[list[dict[str, Any]]]:
        q_norm = q.strip()
        if not q_norm:
            return None
        # Match token boundary around quant name (e.g. -Q8_0, /Q8_0/, _Q8_0, .Q8_0)
        pat = re.compile(rf"(?:^|[/\-_.]){re.escape(q_norm)}(?:$|[/\-_.])", re.IGNORECASE)
        hits = [entries for key, entries in groups.items() if pat.search(key) or any(pat.search(e["path"]) for e in entries)]
        if not hits:
            return None
        # Prefer exact suffix match (shortest key) so Q6_K doesn't accidentally beat Q6_K_L unless asked
        hits.sort(key=lambda grp: (len(grp[0]["path"]), sum(int(x.get("size") or 0) for x in grp)))
        return hits[0]

    # Build ordered list of quants to try
    candidates_to_try: list[str] = []
    if quant:
        candidates_to_try.append(quant)
    for fb in quant_fallbacks or []:
        if fb and fb not in candidates_to_try:
            candidates_to_try.append(fb)
    if not candidates_to_try:
        candidates_to_try = list(DEFAULT_QUANT_LADDER)

    first_valid: Optional[tuple[list[dict[str, Any]], str]] = None
    for q in candidates_to_try:
        grp = match_quant_in_groups(q)
        if not grp:
            continue
        total_size = sum(int(x.get("size") or 0) for x in grp)
        if first_valid is None:
            first_valid = (grp, q)
        if max_bytes is None or total_size == 0 or total_size <= max_bytes:
            return grp, q

    if first_valid is not None:
        return first_valid

    # If user didn't specify a quant and none of the standard ladder matched, pick the largest group fitting max_bytes
    if not quant:
        ordered_groups = sorted(
            groups.values(),
            key=lambda grp: sum(int(x.get("size") or 0) for x in grp),
            reverse=True,
        )
        for grp in ordered_groups:
            total_size = sum(int(x.get("size") or 0) for x in grp)
            if max_bytes is None or total_size <= max_bytes:
                return grp, "auto"
        return ordered_groups[-1], "auto"

    avail = sorted(groups.keys())[:15]
    raise ValueError(
        f"Quant '{quant}' not found in repository. Available GGUF groups (first 15): {avail}"
    )


def match_auxiliary_file(
    repo_files: list[dict[str, Any]],
    requested: str,
    *,
    kind: str,
) -> Optional[dict[str, Any]]:
    """Resolve optional mmproj or LoRA GGUF file in repo."""
    req = (requested or "").strip()
    if not req or req.lower() == "none":
        return None
    if req.lower() == "auto":
        cands = [
            e
            for e in repo_files
            if e.get("path", "").lower().endswith(".gguf") and kind.lower() in e["path"].lower()
        ]
        if not cands:
            return None
        # Prefer F16/BF16 mmproj, then largest
        cands.sort(
            key=lambda e: (
                "f16" in e["path"].lower() or "bf16" in e["path"].lower(),
                int(e.get("size") or 0),
            ),
            reverse=True,
        )
        return cands[0]

    for e in repo_files:
        p = e.get("path", "")
        if p == req or p.rsplit("/", 1)[-1] == req:
            return e
    raise ValueError(f"Requested {kind} file '{req}' not found in repository.")
