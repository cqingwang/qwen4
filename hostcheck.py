"""qwen4-owned host memory helpers; independent of any other target."""
from __future__ import annotations


class RecipeError(SystemExit):
    pass


def parse_meminfo(text: str) -> int:
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1048576
    raise RecipeError("MemAvailable missing")


def memory_ok(node: str, available_gib: int, minimum_gib: int) -> bool:
    return available_gib >= minimum_gib
