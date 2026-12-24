#!/usr/bin/env python3
"""Render the qwen4 (myllmbox v1.4) recipe for one four-node TP4 group.

Pure projection: reads common/target fields from config.yaml and the upstream
recipe.yaml from spark/qwen4; never starts, stops, or reconfigures any host.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SPARK = Path(__file__).resolve().parents[1]
OWNER = Path(__file__).resolve().parent
CONFIG_DIR = OWNER / "config"
PATCH_DIR = OWNER / "patch"
UPSTREAM_RECIPE = SPARK / "qwen4" / "recipe.yaml"

sys.path.insert(0, str(SPARK))
from ring_mesh_adapter import configured_runtime_rank_order, load_ring_topology  # noqa: E402


class RecipeError(SystemExit):
    pass


def yaml_load(path: Path) -> dict:
    import yaml
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise RecipeError(f"configuration must be a mapping: {path}")
    return data


def write_atomic(path: Path, text: str) -> None:
    import os
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(prefix=".qwen4-", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _flag(name: str, value) -> list[str]:
    if value is True:
        return [f"--{name}"]
    if value is False or value is None:
        return []
    if isinstance(value, (dict, list)):
        return [f"--{name}", json.dumps(value, separators=(",", ":"))]
    return [f"--{name}", str(value)]


def _int_field(value, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RecipeError(f"{name} must be an integer: {value!r}")
    if value < minimum:
        raise RecipeError(f"{name} must be >= {minimum}: {value}")
    return value


def _validate_recipe_manual_kv(recipe: dict) -> None:
    vllm = recipe.get("vllm") or {}
    if "kv_cache_memory_bytes" in vllm or "kv-cache-memory-bytes" in vllm:
        raise RecipeError("upstream recipe must not hardcode kv_cache_memory_bytes")


def _kv_bytes(q4: dict, geometry: dict, upstream_block: int) -> tuple[int, dict]:
    block_tokens = _int_field(
        geometry.get("block_tokens", upstream_block),
        "kv_geometry.block_tokens",
        minimum=1,
    )
    align = _int_field(
        geometry.get("align_bytes", 4096), "kv_geometry.align_bytes", minimum=1
    )
    null_tokens = _int_field(
        geometry.get("null_slot_tokens", block_tokens),
        "kv_geometry.null_slot_tokens",
        minimum=0,
    )
    raw_reqs = _int_field(q4.get("max_request"), "engines.qwen4.max_request", minimum=1)
    raw_tok = _int_field(q4.get("max_token"), "engines.qwen4.max_token", minimum=1)
    if raw_reqs < 1 or raw_tok < 1:
        raise RecipeError("engines.qwen4.max_request/max_token must be positive integers")
    if raw_reqs > 16:
        raise RecipeError("engines.qwen4.max_request must be <= 16")
    per_slot_blocks = -(-raw_tok // block_tokens)
    null_blocks = -(-null_tokens // block_tokens) if null_tokens else 0
    total_blocks = raw_reqs * per_slot_blocks + null_blocks
    measured_bytes = geometry.get("measured_pool_bytes")
    measured_tokens = geometry.get("measured_pool_tokens")
    calibration_boot = geometry.get("calibration_boot", False)
    if not isinstance(calibration_boot, bool):
        raise RecipeError("kv_geometry.calibration_boot must be boolean")
    if (measured_bytes is None) != (measured_tokens is None):
        raise RecipeError(
            "kv_geometry measured_pool_bytes and measured_pool_tokens must be set together"
        )
    if measured_bytes is not None:
        measured_bytes = _int_field(
            measured_bytes, "kv_geometry.measured_pool_bytes", minimum=1
        )
        measured_tokens = _int_field(
            measured_tokens, "kv_geometry.measured_pool_tokens", minimum=1
        )
        usable_blocks = measured_tokens // block_tokens
        if usable_blocks < 1:
            raise RecipeError("kv_geometry measured_pool_tokens too small")
        per_pool_block = -(-measured_bytes // usable_blocks)
        margin_raw = q4.get(
            "kv_pool_margin_bytes", geometry.get("kv_pool_margin_bytes", 0)
        )
        margin = _int_field(
            0 if margin_raw is None else margin_raw,
            "kv_pool_margin_bytes",
            minimum=0,
        )
        kv_bytes = per_pool_block * total_blocks + margin
        source = "calibrated"
        usable_measured = usable_blocks
    else:
        if not calibration_boot:
            raise RecipeError(
                "kv_geometry is not calibrated; set calibration_boot: true only "
                "for one c1/256K calibration boot"
            )
        if raw_reqs != 1 or raw_tok != 262144:
            raise RecipeError("calibration_boot requires max_request=1 and max_token=262144")
        kv_bytes = _int_field(
            geometry.get("bootstrap_kv_bytes"),
            "kv_geometry.bootstrap_kv_bytes",
            minimum=1,
        )
        source = "bootstrap"
        per_pool_block = None
        usable_measured = None
    kv_bytes = -(-kv_bytes // align) * align
    cap_raw = q4.get("kv_pool_cap_bytes", geometry.get("kv_pool_cap_bytes"))
    if cap_raw is not None:
        cap = _int_field(cap_raw, "kv_pool_cap_bytes", minimum=1)
        if kv_bytes > cap:
            raise RecipeError(
                f"qwen4 KV pool {kv_bytes} exceeds configured cap {cap}"
            )
    sizing = {
        "max_request": raw_reqs,
        "max_token": raw_tok,
        "kv_block_tokens": block_tokens,
        "per_slot_blocks": per_slot_blocks,
        "total_blocks": total_blocks,
        "KV_bytes": kv_bytes,
        "source": source,
        "per_pool_block": per_pool_block,
        "usable_blocks_measured": usable_measured,
        "kv_tokens_model": raw_reqs * per_slot_blocks * block_tokens,
        "measured": geometry,
    }
    return kv_bytes, sizing


def render_all(config_path: Path) -> list[dict]:
    site = yaml_load(config_path)
    common, q4 = site["common"], site["engines"]["qwen4"]
    recipe = yaml_load(UPSTREAM_RECIPE)
    _validate_recipe_manual_kv(recipe)
    platform = json.loads((CONFIG_DIR / "tp4-ring.json").read_text(encoding="utf-8"))
    prof = platform["platform"]
    if (q4.get("engine_dir"), q4.get("nnodes"), q4.get("tensor_parallel_size")) != ("qwen4", 4, 4):
        raise RecipeError("qwen4 requires engine_dir=qwen4 and one TP4 group")
    model_root = str(common["model_path"]).rstrip("/")
    assets = str(common["runtime_assets_root"]).rstrip("/") + "/qwen4"
    if model_root != "/opt/models" or assets != "/opt/runtime_assets/qwen4":
        raise RecipeError("unexpected common model or runtime asset path")
    runtime_patch_dir = assets + "/patch"
    model_id = q4["models"][0]["id"]
    if model_id != platform["models"]["target"]:
        raise RecipeError(f"qwen4 must serve {platform['models']['target']}")
    if not q4.get("api_key"):
        raise RecipeError("engines.qwen4.api_key is required in config.yaml")
    if q4.get("allow_head_node_override") is not True or q4.get("head_node") != "spark-d":
        raise RecipeError("engines.qwen4 must declare allow_head_node_override: true and head_node: spark-d")
    topology = load_ring_topology(config_path)
    head = "spark-d"
    ordered = configured_runtime_rank_order(q4, "qwen4", topology, 4, head)
    if ordered != ["spark-d", "spark-a", "spark-b", "spark-c"]:
        raise RecipeError("qwen4 runtime order must derive spark-d→spark-a→spark-b→spark-c from common.ring")
    rank_by_node = {node: rank for rank, node in enumerate(ordered)}
    ring = common["ring"]["nodes"]
    master_addr = str(ring[head]["lan_ip"])
    api_port = int(str(q4["api_url"]).rsplit(":", 1)[1].split("/")[0])
    master_port = int(q4.get("master_port", 0))
    if api_port != 8889 or master_port != 25001:
        raise RecipeError("qwen4 must own API 8889 and rendezvous 25001")
    served_name = str(q4.get("served_model_name", "")).strip()
    if not served_name:
        raise RecipeError("engines.qwen4.served_model_name is required")
    ngram = str(q4.get("ngram", "direct")).strip()
    if ngram not in {"direct", "ram"}:
        raise RecipeError("engines.qwen4.ngram must be direct or ram")
    engram_config = {"disk_offload": True} if ngram == "direct" else {"cpu_offload": False}
    raw_max_tokens = int(q4.get("max_tokens", 0))
    if not 1 <= raw_max_tokens <= int(q4.get("max_token", 0)):
        raise RecipeError("engines.qwen4.max_tokens must be 1..max_token")
    kv_bytes, sizing = _kv_bytes(q4, prof.get("kv_geometry") or {}, int(recipe["vllm"]["block-size"]))
    spec = recipe["vllm"].get("speculative-config")
    if isinstance(spec, str):
        spec = json.loads(spec)
    draft_dir = model_root + "/" + platform["models"]["draft"]
    draft_container = "/models/" + platform["models"]["draft"].split("/")[-1]
    if isinstance(spec, dict):
        spec = dict(spec, model=draft_container)
    ple_model = str(q4.get("ple_model", "")).strip()
    ple_dir = assets + "/ngram"
    ple_container = "/models/" + ple_model.split("/")[-1] if ple_model else ""
    if ple_model and not ngram == "direct":
        raise RecipeError("engines.qwen4.ple_model requires ngram: direct (bf16 table is disk-backed)")
    if not (PATCH_DIR / "sitecustomize.py").is_file() or not (
        PATCH_DIR / "disk_offload_patch.py"
    ).is_file():
        raise RecipeError("qwen4 runtime disk-offload patch is missing")
    vllm_opts = dict(recipe["vllm"])
    vllm_opts.update({
        "served-model-name": served_name,
        "max-model-len": int(q4["max_token"]),
        "max-num-seqs": int(q4.get("max_request", 1)),
        "kv-cache-memory-bytes": kv_bytes,
        "gpu-memory-utilization": prof["gpu_memory_utilization"],
        "engram-config": engram_config,
        "speculative-config": spec,
    })
    result = []
    for node, rank in sorted(rank_by_node.items(), key=lambda item: item[1]):
        node_ring = topology[node]
        hcas = node_ring["hca_all"]
        argv = ["/models/" + model_id.split("/")[-1],
                "--host", "0.0.0.0", "--port", str(api_port),
                "--nnodes", "4", "--node-rank", str(rank),
                "--master-addr", master_addr, "--master-port", str(master_port),
                "--tensor-parallel-size", "4"]
        if rank:
            argv.append("--headless")
        for key, value in vllm_opts.items():
            argv += _flag(key, value)
        argv += ["--override-generation-config", json.dumps({"max_new_tokens": raw_max_tokens}, separators=(",", ":"))]
        env = {}
        for key, value in (recipe.get("env") or {}).items():
            env[key] = str(value)
        ple_model = str(q4.get("ple_model", "")).strip()
        if ple_model:
            env["MBX_PLE_BF16"] = ple_container
        else:
            env.pop("MBX_PLE_BF16", None)
        roce_allreduce = str(prof.get("vllm_enable_roce_allreduce", "0")).strip()
        if roce_allreduce not in {"0", "1"}:
            raise RecipeError("platform.vllm_enable_roce_allreduce must be 0 or 1")
        env["VLLM_ENABLE_ROCE_ALLREDUCE"] = roce_allreduce
        if roce_allreduce == "1":
            env["B12X_ROCE_CACHE_DIR"] = "/cache/b12x-roce"
        else:
            env.pop("B12X_ROCE_CACHE_DIR", None)
        # Site-controlled difference from the upstream recipe (which sets
        # VLLM_USE_RUST_FRONTEND=1): the Rust frontend rejects Responses API
        # input items `custom_tool_call` / `custom_tool_call_output` and
        # `custom` tools, so Codex auto-compaction/apply_patch history fails
        # with HTTP 400. The Python frontend supports them.
        rust_frontend = str(prof.get("vllm_use_rust_frontend", "0")).strip()
        if rust_frontend not in {"0", "1"}:
            raise RecipeError("platform.vllm_use_rust_frontend must be 0 or 1")
        env["VLLM_USE_RUST_FRONTEND"] = rust_frontend
        env["NCCL_IB_HCA"] = hcas
        env["NCCL_IB_GID_INDEX"] = str(common["ring"]["roce_gid_index"])
        env["NCCL_IB_DISABLE"] = str(prof["nccl_ib_disable"])
        env["NCCL_NET"] = str(prof["nccl_net"])
        env["NCCL_IB_TC"] = str(prof["nccl_ib_tc"])
        env["NCCL_IB_MTU"] = str(common["ring"]["roce_mtu"])
        env["NCCL_SOCKET_IFNAME"] = prof["management_ifname"]
        env["GLOO_SOCKET_IFNAME"] = prof["management_ifname"]
        env["VLLM_HOST_IP"] = str(ring[node]["lan_ip"])
        env.update(prof.get("nccl_transport_env") or {})
        env.update({
            "NCCL_DEBUG": prof["nccl_debug"], "NCCL_DEBUG_SUBSYS": prof["nccl_debug_subsys"],
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "VLLM_CACHE_ROOT": "/cache/vllm", "TRITON_CACHE_DIR": "/cache/triton",
            "FLASHINFER_WORKSPACE_BASE": "/cache/flashinfer", "HF_HOME": "/cache/hf",
            "PYTHONPATH": "/opt/qwen4_runtime",
            "RANK": str(rank),
        })
        if rank == 0:
            env["VLLM_API_KEY"] = str(q4["api_key"])
        result.append({
            "node": node, "rank": rank, "name": f"qwen4-r{rank}",
            "lan_ip": str(ring[node]["lan_ip"]), "api_host": str(ring[head]["lan_ip"]),
            "image": q4["image"], "image_id": q4["image_id"],
            "argv": argv, "env": env,
            "mounts": {
                "model": model_root + "/" + model_id, "model_container": "/models/" + model_id.split("/")[-1],
                "draft": draft_dir, "draft_container": draft_container,
                "cache": assets + "/cache", "cache_container": "/cache",
                # Host bind source must live under common.runtime_assets_root/<target>/,
                # never the source tree: remote.py stages PATCH_DIR into this dir.
                "runtime_patch": runtime_patch_dir, "runtime_patch_container": "/opt/qwen4_runtime",
                "runtime_patch_source": str(PATCH_DIR),
                **({"ngram": ple_dir, "ngram_container": ple_container} if ple_model else {}),
            },
            "sizing": sizing,
            "resources": {
                "gpu_memory_utilization": prof["gpu_memory_utilization"],
                "kv_cache_memory_bytes": kv_bytes,
                "max_num_seqs": int(q4.get("max_request", 1)),
                "mem_min_required_gib": int(q4.get("mem_min_required", 18)),
                "ngram": ngram, "cpuset": prof.get("cpuset", ""),
                "ple_model": ple_model,
                "engram_config": engram_config,
                "ple_table_source": "bf16" if ple_model else "checkpoint",
            },
            "platform": prof,
        })
    return result


def gate(path: Path) -> list[str]:
    site = yaml_load(path)
    q4 = site["engines"]["qwen4"]
    issues = []
    ident = str(q4.get("image_id", ""))
    if not (ident.startswith("sha256:") and len(ident) == 71 and ident != "sha256:" + "0" * 64):
        issues.append("qwen4 image_id is not locked")
    if q4.get("allow_unverified_image") is not False:
        issues.append("qwen4 must verify its image against image_id")
    if not q4.get("enabled", False):
        issues.append(str(q4.get("unavailable_reason") or "qwen4 is not enabled"))
    if not (PATCH_DIR / "sitecustomize.py").is_file() or not (
        PATCH_DIR / "disk_offload_patch.py"
    ).is_file():
        issues.append("qwen4 runtime disk-offload patch is missing")
    try:
        recipe = yaml_load(UPSTREAM_RECIPE)
        _validate_recipe_manual_kv(recipe)
        platform = json.loads((CONFIG_DIR / "tp4-ring.json").read_text(encoding="utf-8"))
        geometry = (platform.get("platform") or {}).get("kv_geometry") or {}
        _kv_bytes(q4, geometry, int(recipe["vllm"]["block-size"]))
    except (RecipeError, OSError, ValueError, KeyError) as error:
        issues.append(str(error))
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=["gate", "render"], default="gate")
    args = parser.parse_args()
    try:
        issues = gate(args.config)
        if issues:
            raise RecipeError("; ".join(issues))
        units = render_all(args.config)
        if args.mode == "render":
            if args.output is None:
                raise RecipeError("--output is required for render mode")
            for unit in units:
                write_atomic(args.output / (unit["name"] + ".json"), json.dumps(unit, indent=2) + "\n")
        print(json.dumps({"image": units[0]["image"], "image_id": units[0]["image_id"],
                          "ranks": len(units), "mode": args.mode,
                          "head": units[0]["node"], "kv_bytes": units[0]["sizing"]["KV_bytes"],
                          "sizing_source": units[0]["sizing"]["source"],
                          "ngram": units[0]["resources"]["ngram"]}, sort_keys=True))
        return 0
    except (RecipeError, OSError, ValueError, KeyError) as error:
        print(f"qwen4 render: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
