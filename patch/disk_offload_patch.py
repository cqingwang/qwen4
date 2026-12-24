"""Resolve Qwen4 PLE disk-offload shards when the MBX loader stages tensors.

The upstream ``Qwen4ExpPLEDiskOffloadEmbedding`` keeps PLE rows in the
checkpoint files and reads them with ``preadv``. Its loader hook finds each
shard's file and offset through ``/proc/self/maps`` on the tensor yielded by
the model loader. The image's ``load-format: mbx`` special-cases PLE and yields
pinned staging tensors backed by ``/dev/zero (deleted)`` instead of mmap views,
so that lookup fails even though the safetensors files are mounted read-only.

This module keeps the upstream reader intact and only replaces the shard
binding step: if the yielded tensor is not file-backed, resolve the exact
checkpoint file and byte offset from ``model.safetensors.index.json`` plus the
safetensors header. The staged tensor is validated and released immediately;
no PLE table copy is retained.
"""
from __future__ import annotations

import json
import os
import re
import struct
import threading
from pathlib import Path
from typing import Any

_WEIGHT_MAP_CACHE: dict[str, dict[str, str]] = {}
_HEADER_CACHE: dict[str, tuple[dict[str, Any], int]] = {}
_CACHE_LOCK = threading.Lock()
_LAYER_SUFFIX_RE = re.compile(
    r"(layers\.\d+\.ple\.ple_embedding\.ngram_embedding)$"
)


def _cache_get(cache: dict[str, Any], key: str) -> Any | None:
    with _CACHE_LOCK:
        return cache.get(key)


def _cache_put(cache: dict[str, Any], key: str, value: Any) -> Any:
    with _CACHE_LOCK:
        cache[key] = value
    return value


def _safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    key = str(path)
    cached = _cache_get(_HEADER_CACHE, key)
    if cached is not None:
        return cached
    with path.open("rb") as stream:
        raw_length = stream.read(8)
        if len(raw_length) != 8:
            raise ValueError(f"safetensors header truncated: {path}")
        header_length = struct.unpack("<Q", raw_length)[0]
        if header_length == 0 or header_length > 64 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header length {header_length}: {path}")
        raw_header = stream.read(header_length)
    if len(raw_header) != header_length:
        raise ValueError(f"safetensors header truncated: {path}")
    header = json.loads(raw_header)
    if not isinstance(header, dict):
        raise ValueError(f"safetensors header is not a mapping: {path}")
    return _cache_put(_HEADER_CACHE, key, (header, header_length))


def _load_weight_map(root: Path) -> dict[str, str]:
    cache_key = str(root.resolve())
    cached = _cache_get(_WEIGHT_MAP_CACHE, cache_key)
    if cached is not None:
        return cached
    if root.is_file():
        if root.suffix != ".safetensors":
            raise ValueError(f"model path is not a safetensors file: {root}")
        header, _ = _safetensors_header(root)
        weight_map = {
            name: root.name
            for name, entry in header.items()
            if name != "__metadata__" and isinstance(entry, dict)
        }
        return _cache_put(_WEIGHT_MAP_CACHE, cache_key, weight_map)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        document = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = document.get("weight_map") if isinstance(document, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"model.safetensors.index.json has no weight_map: {index_path}")
        clean = {str(name): str(filename) for name, filename in weight_map.items()}
        return _cache_put(_WEIGHT_MAP_CACHE, cache_key, clean)
    files = sorted(root.glob("*.safetensors"))
    if len(files) != 1:
        raise ValueError(f"cannot resolve safetensors weight map from {root}")
    header, _ = _safetensors_header(files[0])
    weight_map = {
        name: files[0].name
        for name, entry in header.items()
        if name != "__metadata__" and isinstance(entry, dict)
    }
    return _cache_put(_WEIGHT_MAP_CACHE, cache_key, weight_map)


def _select_weight_key(
    weight_map: dict[str, str], prefix: str, shard_index: int, plane: str
) -> str:
    prefix = str(prefix or "").rstrip(".")
    match = _LAYER_SUFFIX_RE.search(prefix)
    if match:
        suffix = f"{match.group(1)}.shard_{shard_index}.{plane}"
        candidates = [
            key for key in weight_map if key == suffix or key.endswith("." + suffix)
        ]
    else:
        probe = f".shard_{shard_index}.{plane}"
        candidates = [
            key
            for key in weight_map
            if key.endswith(probe) and (not prefix or prefix in key)
        ]
    if len(candidates) != 1:
        raise ValueError(
            "PLE checkpoint key lookup must resolve exactly one shard: "
            f"prefix={prefix!r} shard={shard_index} plane={plane!r} matches={candidates[:5]}"
        )
    return candidates[0]


def resolve_checkpoint_offset(
    model_root: Path | str,
    prefix: str,
    shard_index: int,
    plane: str,
    expected_nbytes: int | None = None,
) -> tuple[str, int]:
    """Return the checkpoint file and exact file offset for one PLE shard."""
    model_root = Path(model_root)
    weight_map = _load_weight_map(model_root)
    key = _select_weight_key(weight_map, prefix, shard_index, plane)
    path = (
        model_root
        if model_root.is_file()
        else (model_root / weight_map[key])
    ).resolve()
    header, header_length = _safetensors_header(path)
    entry = header.get(key)
    if not isinstance(entry, dict) or "data_offsets" not in entry:
        raise ValueError(f"safetensors header has no data_offsets for {key}: {path}")
    offsets = entry["data_offsets"]
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise ValueError(f"invalid safetensors data_offsets for {key}: {offsets!r}")
    begin, end = int(offsets[0]), int(offsets[1])
    if begin < 0 or end < begin:
        raise ValueError(f"invalid safetensors byte range for {key}: {offsets!r}")
    nbytes = end - begin
    if expected_nbytes is not None and nbytes != int(expected_nbytes):
        raise ValueError(
            f"PLE shard byte size mismatch for {key}: checkpoint={nbytes} staged={expected_nbytes}"
        )
    file_offset = 8 + header_length + begin
    if file_offset + nbytes > path.stat().st_size:
        raise ValueError(f"PLE shard range exceeds checkpoint file size: {path}")
    return str(path), file_offset


def _model_root() -> Path:
    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config()
    model = str(getattr(config.model_config, "model", "") or "").strip()
    if not model or not os.path.isabs(model):
        raise RuntimeError(f"qwen4 disk-offload model path must be absolute: {model!r}")
    return Path(model)


def install(module: Any) -> None:
    """Install the MBX-aware PLE disk-offload binding on an imported vLLM module."""
    if getattr(module, "_QWEN4_DISK_OFFLOAD_PATCHED", False):
        return
    cls = module.Qwen4ExpPLEDiskOffloadEmbedding
    torch = module.torch
    logger = getattr(module, "logger", None)

    def accept_checkpoint_shard(
        self: Any,
        shard_index: int,
        loaded_weight: Any,
        shard_size: int,
        name: str,
    ) -> None:
        if getattr(self, "_bound", False):
            raise RuntimeError("PLE disk offload does not support weight reload")
        parameter = getattr(self, name)
        if loaded_weight.dtype != parameter.dtype:
            raise ValueError(
                f"PLE shard {name} dtype {loaded_weight.dtype} must match the "
                f"embedding dtype {parameter.dtype}; disk offload serves rows as stored"
            )
        specs = getattr(self, "_disk_specs", None)
        rows = getattr(self, "_disk_rows", None)
        if specs is None or rows is None:
            specs = {plane: {} for plane in self._planes}
            rows = {plane: {} for plane in self._planes}
            self._disk_specs = specs
            self._disk_rows = rows
        if shard_index in specs[name]:
            raise ValueError(f"Duplicate PLE embedding shard {shard_index} {name}")
        expected_nbytes = int(loaded_weight.numel() * loaded_weight.element_size())
        path, offset = module._maps_entry(loaded_weight.data_ptr())
        if not path or not os.path.isfile(path):
            path, offset = resolve_checkpoint_offset(
                _model_root(), str(self.prefix), shard_index, name, expected_nbytes
            )
        elif int(offset) + expected_nbytes > os.path.getsize(path):
            raise ValueError(f"PLE file-backed range exceeds checkpoint file size: {path}")
        specs[name][shard_index] = (path, int(offset))
        rows[name][shard_index] = int(loaded_weight.shape[0])
        self._shard_size = int(shard_size)

    def bind_file_shards(self: Any) -> None:
        if getattr(self, "_bound", False) or getattr(self, "_dummy", False):
            self._bound = True
            return
        specs = getattr(self, "_disk_specs", None)
        rows = getattr(self, "_disk_rows", None)
        if specs is None or rows is None:
            raise ValueError("PLE disk offload has no checkpoint shard bindings")
        for name, (_, _) in self._planes.items():
            per_shard = specs.get(name) or {}
            row_counts = rows.get(name) or {}
            if not per_shard:
                raise ValueError(f"PLE disk offload has no shards for {name}")
            total_rows = sum(int(count) for count in row_counts.values())
            if total_rows != self.org_vocab_size:
                raise ValueError(
                    f"PLE {name} shards cover {total_rows} of {self.org_vocab_size} rows"
                )
            indices = sorted(per_shard)
            if indices != list(range(len(indices))):
                raise ValueError(f"PLE {name} shard indices are not contiguous: {indices}")
            fds = torch.zeros(len(indices), dtype=torch.long)
            bases = torch.zeros(len(indices), dtype=torch.long)
            files: set[str] = set()
            for index in indices:
                path, offset = per_shard[index]
                files.add(path)
                if path not in self._fds:
                    self._fds[path] = os.open(path, os.O_RDONLY)
                fds[index] = self._fds[path]
                bases[index] = offset
            self._sources[name] = (fds, bases)
            if logger is not None:
                logger.info(
                    "qwen4 MBX disk-offload bound PLE %s: shards=%d rows=%d files=%d",
                    name,
                    len(indices),
                    total_rows,
                    len(files),
                )
        self._shards.clear()
        self._bound = True

    cls.accept_checkpoint_shard = accept_checkpoint_shard
    cls.bind_file_shards = bind_file_shards
    module._QWEN4_DISK_OFFLOAD_PATCHED = True
