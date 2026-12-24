"""Apply the qwen4 MBX disk-offload binding patch inside the target container."""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys

_TARGET = "vllm.models.qwen4_exp.nvidia.ngram_embedding"


class _PatchLoader(importlib.abc.Loader):
    def __init__(self, wrapped):
        self._wrapped = wrapped

    def create_module(self, spec):
        return self._wrapped.create_module(spec)

    def exec_module(self, module):
        self._wrapped.exec_module(module)
        from disk_offload_patch import install

        install(module)


class _PatchFinder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._done = False

    def find_spec(self, fullname, path, target=None):
        if self._done or fullname != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return None
        self._done = True
        spec.loader = _PatchLoader(spec.loader)
        return spec


if _TARGET in sys.modules:
    from disk_offload_patch import install

    install(sys.modules[_TARGET])
else:
    sys.meta_path.insert(0, _PatchFinder())
