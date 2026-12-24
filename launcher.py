#!/usr/bin/env python3
"""Start exactly one qwen4 TP4 group after read-only validation; never touches ring or christop."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from render import RecipeError, gate, render_all, write_atomic, yaml_load

HERE = Path(__file__).resolve().parent


def managed_env(path: Path) -> dict[str, str]:
    import shlex
    result: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        words = shlex.split(raw, comments=True)
        if len(words) != 1 or "=" not in words[0]:
            continue
        key, value = words[0].split("=", 1)
        result[key] = value
    return result


def call_node(unit: dict, access: str, action: str, *, spark: Path, user: str) -> subprocess.CompletedProcess[str]:
    remote = spark / "qwen4" / "remote.py"
    argv = [sys.executable, str(HERE / "remote.py"), access, action]
    if access == "worker":
        argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", f"{user}@{unit['lan_ip']}",
                "/usr/bin/python3", str(remote), "worker", action]
    child_env = os.environ.copy()
    if access == "head" and unit.get("env", {}).get("VLLM_API_KEY"):
        child_env["VLLM_API_KEY"] = unit["env"]["VLLM_API_KEY"]
    return subprocess.run(argv, input=json.dumps(unit), text=True, capture_output=True, timeout=120, env=child_env)


def get_models(url: str, key: str) -> list[str]:
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=3) as response:
        if response.status != 200:
            raise ValueError("unexpected HTTP status")
        body = json.load(response)
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise ValueError("invalid models payload")
    return [str(item.get("id")) for item in body["data"] if isinstance(item, dict)]


def check_managed_env(env: dict[str, str], units: list[dict], q4: dict, declared_head: str) -> None:
    head = units[0]
    argv = head["argv"]
    override = json.loads(argv[argv.index("--override-generation-config") + 1])
    expected = {
        "TARGET_ENGINE_ID": "qwen4",
        "TARGET_CONTAINER_PREFIX": "qwen4",
        "RUNTIME_ASSETS": "/opt/runtime_assets/qwen4",
        "MODEL_DIR": head["mounts"]["model"],
        "IMAGE_ID": head["image_id"],
        "API_KEY": str(q4.get("api_key", "")).strip(),
        "PORT": argv[argv.index("--port") + 1],
        "HEAD_NODE": declared_head,
        "RUNTIME_RANK_ORDER": " ".join(unit["node"] for unit in units),
        "WORKER_RANKS": " ".join(str(unit["rank"]) for unit in units[1:]),
        "NNODES": str(len(units)),
        "TP_SIZE": str(len(units)),
        "MASTER_PORT": argv[argv.index("--master-port") + 1],
        "SERVED_MODEL_NAME": argv[argv.index("--served-model-name") + 1],
        "MAX_REQUEST": str(head["resources"]["max_num_seqs"]),
        "MAX_TOKEN": argv[argv.index("--max-model-len") + 1],
        "MAX_TOKENS": str(int(override["max_new_tokens"])),
        "MEM_MIN_REQUIRED_GIB": str(head["resources"]["mem_min_required_gib"]),
        "QWEN4_NGRAM_MODE": head["resources"]["ngram"],
        "QWEN4_PLE_MODEL": str(head["resources"].get("ple_model", "")),
    }
    mismatches = {
        key: (env.get(key), want)
        for key, want in expected.items()
        if env.get(key) != want
    }
    if mismatches:
        detail = ", ".join(
            f"{key}: env={got!r} expected={want!r}"
            for key, (got, want) in sorted(mismatches.items())
        )
        raise RecipeError(f"qwen4 managed env drifted from config.yaml: {detail}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spark", type=Path, required=True)
    parser.add_argument("--env-file", type=Path, required=True)
    parser.add_argument("action", choices=["serve"])
    args = parser.parse_args()
    if args.action != "serve":
        raise RecipeError("only serve is supported")
    launched: list[tuple[dict, str]] = []
    try:
        env = managed_env(args.env_file)
        if env.get("TARGET_ENGINE_ID") != "qwen4" or env.get("RUNTIME_ASSETS") != "/opt/runtime_assets/qwen4":
            raise RecipeError("qwen4 managed env identity mismatch")
        config_path = args.spark / "config.yaml"
        site = yaml_load(config_path)
        q4 = site["engines"]["qwen4"]
        declared_head = str(q4.get("head_node", ""))
        if os.uname().machine != "aarch64" or declared_head != "spark-d" or os.uname().nodename != declared_head:
            raise RecipeError("qwen4 launch must run on ARM64 declared head spark-d")
        issues = gate(config_path)
        if issues:
            raise RecipeError("; ".join(issues))
        units = render_all(config_path)
        user = str(site["common"]["user"])
        head = units[0]
        check_managed_env(env, units, q4, declared_head)
        for unit in units:
            access = "head" if unit["rank"] == 0 else "worker"
            result = call_node(unit, access, "validate", spark=args.spark, user=user)
            if result.returncode != 0:
                raise RecipeError((result.stderr or result.stdout).strip() or f"{unit['name']} validation failed")
            if result.stdout.strip():
                print(result.stdout.strip(), flush=True)
        asset_dir = Path(env["RUNTIME_ASSETS"])
        token = env.get("API_KEY", "")
        if not token or token != str(head["env"].get("VLLM_API_KEY", "")):
            raise RecipeError("managed API_KEY must match engines.qwen4.api_key")
        live = asset_dir / "live"
        for unit in units:
            write_atomic(live / (unit["name"] + ".json"), json.dumps(unit, indent=2) + "\n")
        for unit in reversed(units):
            if unit["rank"] == 0:
                continue
            result = call_node(unit, "worker", "launch", spark=args.spark, user=user)
            if result.returncode == 0:
                launched.append((unit, "worker"))
            if result.returncode != 0:
                raise RecipeError(f"{unit['name']} launch failed: {(result.stderr or result.stdout).strip()}")
            print(result.stdout.strip(), flush=True)
        result = call_node(head, "head", "launch", spark=args.spark, user=user)
        if result.returncode == 0:
            launched.append((head, "head"))
        if result.returncode != 0:
            raise RecipeError("head launch failed: " + (result.stderr or result.stdout).strip())
        print(result.stdout.strip(), flush=True)
        deadline = time.monotonic() + int(q4.get("ready_timeout_seconds", 3600))
        last_states: dict[str, str] = {}
        served = str(q4.get("served_model_name", "Qwen4-35B-A3B"))
        while time.monotonic() < deadline:
            for unit, access in launched:
                state = call_node(unit, access, "status", spark=args.spark, user=user)
                last_states[unit["name"]] = (state.stdout or state.stderr).strip() or "status unavailable"
            bad = {k: v for k, v in last_states.items() if v != "running"}
            if bad:
                evidence = []
                for unit, access in launched:
                    captured = call_node(unit, access, "logs", spark=args.spark, user=user)
                    evidence.append(f"===== {unit['name']} logs =====\n{captured.stdout}\n{captured.stderr}")
                log_dir = asset_dir / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                atomic = log_dir / f"failed-{int(time.time())}.log"
                atomic.write_text("\n".join(evidence))
                useful = [line for line in "\n".join(evidence).splitlines()
                          if any(key in line for key in ("Error", "Exception", "Traceback", "failed", "OOM", "Free memory"))]
                raise RecipeError(f"qwen4 rank exited before ready: {bad}; evidence {atomic}; " + " | ".join(useful[-6:]))
            try:
                models = get_models(f"http://{head['api_host']}:8889/v1/models", token)
                if models == [served]:
                    break
            except (urllib.error.URLError, ValueError, OSError):
                pass
            time.sleep(3)
        else:
            raise RecipeError(f"qwen4 not ready within deadline: {last_states}")
        check = subprocess.run([sys.executable, str(HERE / "api_check.py"), "--url", f"http://{head['api_host']}:8889/v1",
                                "--api-key", token, "--model", served],
                               env={**os.environ, "QWEN4_API_KEY": token}, text=True, capture_output=True, timeout=240)
        if check.returncode != 0:
            raise RecipeError("qwen4 API verification failed: " + (check.stderr or check.stdout).strip())
        print(check.stdout.strip(), flush=True)
        print(
            f"qwen4 ready: head {declared_head}; image {head['image_id']}; "
            f"ranks 0..3 running; ngram={head['resources']['ngram']}; "
            f"kv_bytes={head['sizing']['KV_bytes']} ({head['sizing']['source']}); "
            f"API {head['api_host']}:8889 authenticated",
            flush=True,
        )
        return 0
    except (RecipeError, OSError, ValueError, KeyError, subprocess.TimeoutExpired) as error:
        print(f"qwen4 start: {error}", file=sys.stderr)
        if launched:
            print("qwen4 start: readiness failed; rolling back only qwen4-r0..3", file=sys.stderr)
            for unit, access in reversed(launched):
                stopped = call_node(unit, access, "stop", spark=args.spark, user=user)
                if stopped.returncode:
                    print((stopped.stderr or stopped.stdout).strip(), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
