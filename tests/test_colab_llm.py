#!/usr/bin/env python3
"""Unit tests for colab-llm (stdlib unittest only, no network required)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from colab_llm import cli, client, presets, remote


class TestPresetsAndMatching(unittest.TestCase):
    def test_parse_repo_and_quant_shorthand(self) -> None:
        self.assertEqual(
            presets.parse_repo_and_quant("Qwen/Qwen3-32B-GGUF:Q8_0"),
            ("Qwen/Qwen3-32B-GGUF", "Q8_0"),
        )
        self.assertEqual(
            presets.parse_repo_and_quant("Qwen/Qwen3-32B-GGUF", "Q4_K_M"),
            ("Qwen/Qwen3-32B-GGUF", "Q4_K_M"),
        )
        # Explicit --quant wins over shorthand suffix
        self.assertEqual(
            presets.parse_repo_and_quant("Qwen/Qwen3-32B-GGUF:Q8_0", "Q6_K"),
            ("Qwen/Qwen3-32B-GGUF", "Q6_K"),
        )

    def test_match_sharded_gguf_and_exclude_aux(self) -> None:
        tree = [
            {"path": "Model-Q8_0-00002-of-00002.gguf", "size": 25_000_000_000},
            {"path": "Model-Q8_0-00001-of-00002.gguf", "size": 35_000_000_000},
            {"path": "Model-AD-Q5_K_M-00001-of-00002.gguf", "size": 20_000_000_000},
            {"path": "Model-AD-Q5_K_M-00002-of-00002.gguf", "size": 24_000_000_000},
            {"path": "Model-Repair-LoRA.gguf", "size": 4_000_000},
            {"path": "mmproj-Model-F16.gguf", "size": 900_000_000},
        ]
        # Fits Q8_0 on 96GB GPU
        files, q = presets.match_gguf_files(
            tree, quant="Q8_0", quant_fallbacks=["AD-Q5_K_M"], max_bytes=75_000_000_000
        )
        self.assertEqual(q, "Q8_0")
        self.assertEqual(
            [f["path"] for f in files],
            ["Model-Q8_0-00001-of-00002.gguf", "Model-Q8_0-00002-of-00002.gguf"],
        )

        # Steps down to AD-Q5_K_M when max_bytes is 50GB
        files2, q2 = presets.match_gguf_files(
            tree, quant="Q8_0", quant_fallbacks=["AD-Q5_K_M"], max_bytes=50_000_000_000
        )
        self.assertEqual(q2, "AD-Q5_K_M")
        self.assertEqual(len(files2), 2)
        self.assertTrue(files2[0]["path"].endswith("00001-of-00002.gguf"))

        # Auxiliary auto-detection
        mm = presets.match_auxiliary_file(tree, "auto", kind="mmproj")
        self.assertIsNotNone(mm)
        self.assertEqual(mm["path"], "mmproj-Model-F16.gguf")
        lora = presets.match_auxiliary_file(tree, "Model-Repair-LoRA.gguf", kind="lora")
        self.assertIsNotNone(lora)
        self.assertEqual(lora["path"], "Model-Repair-LoRA.gguf")
        self.assertIsNone(presets.match_auxiliary_file(tree, "none", kind="mmproj"))

    def test_explicit_shard_expands_all_shards(self) -> None:
        tree = [
            {"path": "Q8_0/foo-Q8_0-00001-of-00003.gguf", "size": 10},
            {"path": "Q8_0/foo-Q8_0-00002-of-00003.gguf", "size": 10},
            {"path": "Q8_0/foo-Q8_0-00003-of-00003.gguf", "size": 10},
        ]
        files, _ = presets.match_gguf_files(tree, explicit_files=["foo-Q8_0-00001-of-00003.gguf"])
        self.assertEqual(len(files), 3)
        self.assertEqual(files[0]["path"], "Q8_0/foo-Q8_0-00001-of-00003.gguf")

    def test_load_custom_presets_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "presets.json"
            p.write_text(
                json.dumps(
                    {
                        "custom-test": {
                            "repo": "org/TestModel-GGUF",
                            "quant": "Q4_K_M",
                            "ctx_size": 32768,
                        }
                    }
                ),
                encoding="utf-8",
            )
            loaded = presets.all_presets(extra_file=p)
            self.assertIn("custom-test", loaded)
            self.assertEqual(loaded["custom-test"].repo, "org/TestModel-GGUF")
            self.assertEqual(loaded["custom-test"].resolved_alias(), "custom-test")


class TestCLIAndHardwareAdaptation(unittest.TestCase):
    def test_resolve_model_spec_from_repo_and_overrides(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(
            [
                "up",
                "--repo",
                "unsloth/Qwen3-32B-GGUF:Q6_K",
                "--ctx",
                "32768",
                "--temp",
                "0.5",
                "--mmproj",
                "auto",
                "--extra-args",
                "--reasoning-format deepseek",
            ]
        )
        spec = cli.resolve_model_spec(args, {})
        self.assertEqual(spec.repo, "unsloth/Qwen3-32B-GGUF")
        self.assertEqual(spec.quant, "Q6_K")
        self.assertEqual(spec.alias, "qwen3-32b")
        self.assertEqual(spec.ctx_size, 32768)
        self.assertEqual(spec.temp, 0.5)
        self.assertEqual(spec.mmproj, "auto")
        self.assertEqual(spec.extra_args, ["--reasoning-format", "deepseek"])

    def test_resolve_model_spec_default_env_preset(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["up"])
        spec = cli.resolve_model_spec(args, {"COLAB_LLM_DEFAULT_PRESET": "qwen3-32b"})
        self.assertEqual(spec.repo, "Qwen/Qwen3-32B-GGUF")
        self.assertEqual(spec.alias, "qwen3-32b")

    def test_resolve_model_spec_requires_repo_or_preset(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["up"])
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COLAB_LLM_DEFAULT_PRESET", None)
            os.environ.pop("COLAB_LLM_DEFAULT_REPO", None)
            with self.assertRaises(ValueError):
                cli.resolve_model_spec(args, {})

    def test_hardware_adaptation_vram_tiers(self) -> None:
        spec = presets.BUILTIN_PRESETS["qwen4-35b-a3b-uncensored"]
        hw_96 = cli.adapt_for_hardware(spec, vram_mib=97887, disk_free_gb=220)
        self.assertEqual(hw_96["parallel_slots"], 2)
        self.assertEqual(hw_96["ple_device"], "CUDA0")
        self.assertEqual(hw_96["ctx_size"], 131072)

        hw_80 = cli.adapt_for_hardware(spec, vram_mib=81920, disk_free_gb=220)
        self.assertEqual(hw_80["parallel_slots"], 1)
        self.assertEqual(hw_80["ple_device"], "CUDA0")

        hw_40 = cli.adapt_for_hardware(spec, vram_mib=40960, disk_free_gb=220)
        self.assertEqual(hw_40["ple_device"], "CPU")
        self.assertEqual(hw_40["ctx_size"], 65536)

    def test_defaults_and_config_dir(self) -> None:
        parser = cli.build_parser()
        args = parser.parse_args(["up", "--preset", "qwen3-32b"])
        self.assertEqual(args.gpu, "G4")
        self.assertEqual(args.fallback_gpu, "A100")
        self.assertEqual(args.retries, 1)
        self.assertEqual(args.tunnel, "tailscale")
        self.assertEqual(args.hostname, "colab-llm")

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"COLAB_LLM_HOME": tmp}):
                self.assertEqual(client.get_config_dir(), Path(tmp))


class TestClientHelpersAndPayloads(unittest.TestCase):
    def test_parse_sse_and_json(self) -> None:
        sse = 'event: message\ndata: {"jsonrpc": "2.0", "id": 7, "result": {"ok": true}}\n\n'
        parsed = client.parse_sse_or_json("text/event-stream", sse, expected_id=7)
        self.assertEqual(parsed["id"], 7)
        self.assertTrue(parsed["result"]["ok"])

        raw = '{"jsonrpc": "2.0", "id": 3, "result": {"hello": "world"}}'
        self.assertEqual(client.parse_sse_or_json("application/json", raw)["id"], 3)

    def test_parse_marker_json(self) -> None:
        out = 'noisy logs\n===JSON_RESULT===\n{"gpu": "RTX PRO 6000", "ok": true}\n'
        self.assertEqual(client.parse_marker_json(out)["gpu"], "RTX PRO 6000")

    def test_find_gpu_spec_prefers_eligible_highmem(self) -> None:
        specs = [
            {"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}, "eligible": True},
            {"key": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}, "eligible": True},
            {"key": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}, "eligible": True},
        ]
        a100 = client.ColabClient.find_gpu_spec(specs, accelerator="A100", shape="auto")
        self.assertEqual(a100["key"]["shape"], "SHAPE_HIGHMEM")
        g4 = client.ColabClient.find_gpu_spec(specs, accelerator="G4", shape="auto")
        self.assertEqual(g4["key"]["accelerator"], "G4")

    def test_remote_payloads_compile_cleanly(self) -> None:
        payloads = [
            remote.stage_check_env(),
            remote.stage_install_tools("/content/colab-llm", install_tailscale=True),
            remote.stage_list_repo_files("Qwen/Qwen3-32B-GGUF", "main", ""),
            remote.stage_start_download(
                workdir="/content/colab-llm",
                repo="Qwen/Qwen3-32B-GGUF",
                revision="main",
                files=["qwen3-32b-q8_0.gguf"],
                expected_bytes=34_000_000_000,
            ),
            remote.stage_poll_download("/content/colab-llm"),
            remote.stage_launch_services(
                workdir="/content/colab-llm",
                model_file="qwen3-32b-q8_0.gguf",
                alias="qwen3-32b",
                ctx_size=65536,
                parallel_slots=2,
                kv_cache_type="q8_0",
                n_gpu_layers=99,
                cache_reuse=256,
                api_key="sk-test-key",
                tunnel="tailscale",
                ts_authkey="",
                ts_hostname="colab-llm",
                idle_minutes=30,
                runtime_name="runtimes/r-test",
                teardown_token="tok",
                project_id="proj",
            ),
            remote.stage_wait_tailscale("/content/colab-llm"),
            remote.stage_refresh_token("tok"),
            remote.stage_status(),
            remote.stage_benchmark("sk-test-key", "qwen3-32b"),
        ]
        for idx, code in enumerate(payloads):
            compile(code, f"<remote_payload_{idx}>", "exec")


if __name__ == "__main__":
    unittest.main()
