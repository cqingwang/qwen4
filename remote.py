#!/usr/bin/env python3
"""Node-local qwen4 actions, invoked on workers through management SSH only."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def run(argv: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, text=True, capture_output=True, **kwargs)


def checked(argv: list[str]) -> str:
    result = run(argv)
    if result.returncode:
        raise RuntimeError(f"{argv[0]} failed ({result.returncode}): {(result.stderr or result.stdout).strip()[-600:]}")
    return result.stdout.strip()


RUNTIME_PATCH_FILES = ("sitecustomize.py", "disk_offload_patch.py")
RUNTIME_ASSETS_ROOT = "/opt/runtime_assets/qwen4"


def stage_runtime_patch(unit: dict) -> Path:
    """Copy the tracked patch from the source mirror into the target's runtime assets.

    The container bind source must stay under ``/opt/runtime_assets/qwen4/``
    (config.yaml common.runtime_assets_root convention), so the source tree is
    only the staging input, never the mount source itself.
    """
    target = Path(unit["mounts"]["runtime_patch"])
    source = Path(unit["mounts"].get("runtime_patch_source") or "")
    if not str(target).startswith(RUNTIME_ASSETS_ROOT.rstrip("/") + "/"):
        raise RuntimeError(
            f"runtime patch mount must live under {RUNTIME_ASSETS_ROOT}/: {target}"
        )
    if not str(source):
        raise RuntimeError("qwen4 runtime patch source directory is missing")
    target.mkdir(parents=True, exist_ok=True, mode=0o755)
    for filename in RUNTIME_PATCH_FILES:
        src = source / filename
        if not src.is_file():
            raise RuntimeError(f"qwen4 runtime patch source missing {filename} in {source}")
        payload = src.read_bytes()
        dst = target / filename
        if dst.is_file() and dst.read_bytes() == payload:
            continue
        tmp = target / (filename + ".tmp")
        tmp.write_bytes(payload)
        tmp.chmod(0o644)
        os.replace(tmp, dst)
    return target


def validate(unit: dict, *, access: str) -> None:
    name = unit["name"]
    if name != f"qwen4-r{unit['rank']}":
        raise RuntimeError("invalid qwen4 container ownership")
    if os.uname().machine != "aarch64":
        raise RuntimeError("qwen4 requires ARM64 DGX OS")
    expected_access = "head" if unit["rank"] == 0 else "worker"
    if access != expected_access:
        raise RuntimeError(f"{name}: rank/access mismatch ({access} != {expected_access})")
    if os.uname().nodename != unit["node"]:
        raise RuntimeError(f"{name}: hostname {os.uname().nodename} != managed node {unit['node']}")
    actual = checked(["docker", "image", "inspect", "--format", "{{.Id}}", unit["image_id"]])
    if actual != unit["image_id"]:
        raise RuntimeError(f"{name}: image {unit['image_id']} is not installed")
    model_dir = Path(unit["mounts"]["model"])
    draft_dir = Path(unit["mounts"]["draft"])
    for key, directory, marker in (("model", model_dir, "model.safetensors.index.json"),
                                   ("draft", draft_dir, "model.safetensors")):
        if not directory.is_dir():
            raise RuntimeError(f"{name}: missing {key} directory {directory}")
        if any(directory.rglob("*.incomplete")):
            raise RuntimeError(f"{name}: {key} download is incomplete")
        payload = directory / marker
        if not payload.is_file() or payload.stat().st_size == 0:
            raise RuntimeError(f"{name}: {key} checkpoint incomplete ({marker} absent)")
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    shards = sorted(set(index["weight_map"].values()))
    if len(shards) != 9 or any(not (model_dir / shard).is_file() for shard in shards):
        raise RuntimeError(f"{name}: FP4-Local shards incomplete ({len(shards)} declared)")
    if json.loads((model_dir / "config.json").read_text()).get("architectures") != ["Qwen4MoeForConditionalGeneration"]:
        raise RuntimeError(f"{name}: unexpected model architecture")
    ngram_dir = unit["mounts"].get("ngram")
    if ngram_dir:
        ngram = Path(ngram_dir)
        for marker in ("model.safetensors.index.json", "config.json"):
            if not (ngram / marker).is_file():
                raise RuntimeError(f"{name}: ngram table incomplete ({marker} absent in {ngram})")
        index_p = json.loads((ngram / "model.safetensors.index.json").read_text())
        ple_shards = sorted({f for k, f in index_p["weight_map"].items()
                             if "ngram_embedding." in k and ".shard_" in k})
        if len(ple_shards) != 11 or any(not (ngram / f).is_file() for f in ple_shards):
            raise RuntimeError(f"{name}: ngram table shards incomplete ({len(ple_shards)} declared)")
    patch_dir = stage_runtime_patch(unit)
    for filename in RUNTIME_PATCH_FILES:
        if not (patch_dir / filename).is_file():
            raise RuntimeError(f"{name}: qwen4 runtime patch missing {filename} in {patch_dir}")
    meminfo = Path("/proc/meminfo").read_text()
    available = next(int(line.split()[1]) for line in meminfo.splitlines() if line.startswith("MemAvailable:")) // 1048576
    minimum = int(unit["resources"]["mem_min_required_gib"])
    if available < minimum:
        raise RuntimeError(f"{name}: MemAvailable {available} GiB < own memory gate {minimum} GiB")
    cache = Path(unit["mounts"]["cache"])
    for path in (cache, *(cache / s for s in ("triton", "flashinfer", "vllm", "cuda", "hf", "b12x-roce"))):
        try:
            path.mkdir(parents=True, exist_ok=True, mode=0o755)
        except PermissionError:
            raise RuntimeError(f"{name}: cannot create cache directory {path}")
    print(f"{name}: image, inputs and own memory gate OK ({available} GiB available)", flush=True)


def docker_args(unit: dict) -> list[str]:
    name = unit["name"]
    argv = ["docker", "run", "-d", "--name", name, "--restart", "no", "--gpus", "all",
            "--ipc", "host", "--network", "host", "--cap-add", "SYS_PTRACE",
            "--device", "/dev/infiniband:/dev/infiniband:rwm", "--cap-add", "IPC_LOCK",
            "--ulimit", "memlock=-1:-1", "--ulimit", "stack=67108864:67108864",
            "--security-opt", "label=disable"]
    cpuset = str((unit.get("resources") or {}).get("cpuset", "")).strip()
    if cpuset:
        argv += ["--cpuset-cpus", cpuset]
    argv += [
        "-v", unit["mounts"]["model"] + ":" + unit["mounts"]["model_container"] + ":ro",
        "-v", unit["mounts"]["draft"] + ":" + unit["mounts"]["draft_container"] + ":ro",
        "-v", unit["mounts"]["cache"] + ":" + unit["mounts"]["cache_container"] + ":rw",
        "-v", unit["mounts"]["runtime_patch"] + ":" + unit["mounts"]["runtime_patch_container"] + ":ro",
    ]
    if unit["mounts"].get("ngram"):
        argv += ["-v", unit["mounts"]["ngram"] + ":" + unit["mounts"]["ngram_container"] + ":ro"]
    for key, value in unit["env"].items():
        if key == "VLLM_API_KEY":
            argv += ["-e", key]
        else:
            argv += ["-e", f"{key}={value}"]
    return argv + [unit["image_id"], *unit["argv"]]


def launch(unit: dict) -> None:
    stale = run(["docker", "container", "inspect", unit["name"]])
    if stale.returncode == 0:
        raise RuntimeError(f"{unit['name']} already exists; deploy stop owns cleanup")
    checked(docker_args(unit))
    print(f"{unit['name']}: container created", flush=True)


def status(unit: dict) -> str:
    info = checked(["docker", "container", "inspect", "--format",
                    "{{.State.Status}} {{.State.Running}} {{.State.ExitCode}}", unit["name"]])
    parts = info.split()
    if len(parts) < 3 or parts[0] != "running" or parts[1] != "true" or parts[2] != "0":
        return f"not-running: {info}"
    return "running"


def stop(unit: dict) -> None:
    name = f"qwen4-r{unit['rank']}"
    if run(["docker", "container", "inspect", name]).returncode == 0:
        run(["docker", "rm", "-f", name])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("access", choices=["head", "worker"])
    parser.add_argument("action", choices=["validate", "launch", "status", "stop", "logs"])
    args = parser.parse_args()
    try:
        units = json.load(sys.stdin)
        for unit in units if isinstance(units, list) else [units]:
            if args.action == "validate":
                validate(unit, access=args.access)
            elif args.action == "launch":
                validate(unit, access=args.access)
                launch(unit)
            elif args.action == "status":
                print(status(unit), flush=True)
            elif args.action == "stop":
                stop(unit)
            elif args.action == "logs":
                result = run(["docker", "logs", "--tail", "220", unit["name"]])
                sys.stdout.write((result.stdout + result.stderr)[-50000:])
        return 0
    except (RuntimeError, OSError, ValueError, KeyError) as error:
        print(f"qwen4 remote: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
