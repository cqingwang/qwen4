#!/usr/bin/env python3
"""Single-stream benchmarks for a running qwen4 TP4 server at max_token=256K."""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

TP2_PREFILL_REFERENCE = {
    "1k": 6204.0,
    "2k": 6583.0,
    "4k": 6841.0,
    "8k": 7091.0,
    "16k": 6535.0,
    "32k": 6547.0,
    "64k": 6513.0,
    "128k": 6358.0,
    "192k": 6168.0,
    "256k": 5981.0,
}
TP2_PROSE_DECODE_REFERENCE = {
    "c1": 121.0,
    "c2": 190.0,
    "c4": 307.0,
}
TP2_DECODE_REFERENCE = {
    "prose": {1: 121.0, 2: 190.0, 4: 307.0},
    "code": {1: 265.0, 2: 397.0, 4: 612.0},
}
PREFILL_TARGETS = (
    ("1k", 1024),
    ("2k", 2048),
    ("4k", 4000),
    ("8k", 8192),
    ("16k", 16000),
    ("32k", 32768),
    ("64k", 65536),
    ("128k", 128000),
    ("192k", 196608),
    ("256k", 260000),
)
DECODE_PROMPT = (
    "Write a long, coherent prose essay about a fishing village at dawn, "
    "including the boats, people, weather, and sounds. Continue for many "
    "paragraphs. Do not use lists or headings and do not stop early."
)
SUSTAINED_PROMPTS = {
    "prose": (
        "Write an original, continuously unfolding work of literary prose about "
        "a fishing village at dawn. Develop scene, characters, weather, and "
        "sensory detail over many paragraphs. Do not use lists, headings, or "
        "summaries, and do not conclude."
    ),
    "code": (
        "Write a comprehensive, production-quality TypeScript module implementing "
        "an in-memory task scheduler with strict types, generics, interfaces, "
        "error classes, dependency handling, events, retries, and cancellation. "
        "Continue adding well-structured implementations and tests for many "
        "functions and classes. Output only TypeScript code without Markdown "
        "fences, explanations, or conclusions."
    ),
}


class BenchError(SystemExit):
    pass


def _json_request(url: str, key: str, payload: dict, timeout: float = 120.0) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:1000]
        raise BenchError(f"HTTP {error.code} for {url}: {detail}") from error
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
        raise BenchError(f"request failed for {url}: {error}") from error
    if not isinstance(body, dict):
        raise BenchError(f"unexpected JSON response from {url}")
    return body


def token_count(base_url: str, key: str, model: str, text: str) -> int:
    root = _metrics_root(base_url)
    body = _json_request(
        root + "/tokenize",
        key,
        {"model": model, "prompt": text},
        timeout=180.0,
    )
    count = body.get("count")
    if not isinstance(count, int) or count < 0:
        raise BenchError(f"invalid /tokenize count: {count!r}")
    return count


def build_long_prompt(
    base_url: str,
    key: str,
    model: str,
    target_tokens: int,
    salt: str,
) -> tuple[str, int]:
    if target_tokens < 100:
        raise BenchError("target_tokens must be >= 100")
    intro = f"Reference marker {salt}. "
    filler = (
        f"Paragraph {salt}: The harbor bell rings before sunrise while boats drift "
        "past the stone pier and gulls circle over the cold water. "
    )
    instruction = (
        "\n\nAfter reading the reference material, write one concise sentence "
        "about the scene. Do not repeat the text."
    )

    def sample(repeats: int) -> tuple[str, int]:
        text = intro + filler * repeats + instruction
        return text, token_count(base_url, key, model, text)

    _, count_one = sample(1)
    _, count_two = sample(2)
    marginal = max(1, count_two - count_one)
    initial = max(1, 1 + (target_tokens - count_one) // marginal)
    text, count = sample(initial)
    low, high = 1, initial
    if count <= target_tokens:
        low = initial
        high = initial + max(2, (target_tokens - count) // marginal + 4)
        while True:
            _, high_count = sample(high)
            if high_count > target_tokens or high > initial + 1_000_000:
                break
            high = initial + max(2, (high - initial) * 2)
    else:
        high = initial - 1 if initial > 1 else 1
    while low < high:
        mid = (low + high + 1) // 2
        _, mid_count = sample(mid)
        if mid_count <= target_tokens:
            low = mid
        else:
            high = mid - 1
    return sample(low)


def _stream_chat(
    base_url: str,
    key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    *,
    temperature: float = 0.0,
    timeout: float = 1800.0,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": "off"},
    }
    request = urllib.request.Request(
        base_url + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.perf_counter()
    first_token: float | None = None
    last_token: float | None = None
    content: list[str] = []
    finish_reason: str | None = None
    usage: dict | None = None
    chunks = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                chunks += 1
                if isinstance(chunk.get("usage"), dict):
                    usage = chunk["usage"]
                for choice in chunk.get("choices") or []:
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or delta.get("reasoning_content") or ""
                    if text:
                        now = time.perf_counter()
                        if first_token is None:
                            first_token = now
                        last_token = now
                        content.append(text)
                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:1000]
        raise BenchError(f"HTTP {error.code} for chat completion: {detail}") from error
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as error:
        raise BenchError(f"chat completion failed: {error}") from error
    ended = time.perf_counter()
    if not isinstance(usage, dict):
        raise BenchError("chat completion did not return usage")
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    if prompt_tokens < 1 or completion_tokens < 1 or first_token is None:
        raise BenchError(
            f"incomplete benchmark response: prompt={prompt_tokens} "
            f"completion={completion_tokens} first_token={first_token is not None}"
        )
    ttft = first_token - started
    decode_span = (last_token - first_token) if last_token is not None else 0.0
    decode_tok_s = (
        (completion_tokens - 1) / decode_span
        if completion_tokens > 1 and decode_span > 0
        else None
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": int(
            (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
        ),
        "cached_prompt_tokens": int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        ),
        "ttft_s": round(ttft, 6),
        "total_s": round(ended - started, 6),
        "prefill_tok_s": round(prompt_tokens / ttft, 3) if ttft > 0 else None,
        "decode_tok_s": round(decode_tok_s, 3) if decode_tok_s is not None else None,
        "e2e_tok_s": round(completion_tokens / (ended - started), 3),
        "finish_reason": finish_reason,
        "stream_chunks": chunks,
        "text_sample": "".join(content)[:160],
    }


def run_benchmark(base_url: str, key: str, model: str, run_salt: str) -> dict:
    cases: dict[str, dict] = {}
    cases["warmup"] = _stream_chat(
        base_url, key, model, "Reply with OK.", 8, timeout=300.0
    )
    cases["short_c1_decode"] = _stream_chat(
        base_url,
        key,
        model,
        f"[{run_salt}] Write six short paragraphs of vivid prose about a fishing "
        "village at dawn. Do not use lists or headings.",
        256,
    )
    warm_prompt_4k, _ = build_long_prompt(
        base_url, key, model, 3500, f"{run_salt}-WARM-4K"
    )
    cases["prefill_4k_warm"] = _stream_chat(
        base_url, key, model, warm_prompt_4k, 8
    )
    prompt_4k, tokens_4k = build_long_prompt(
        base_url, key, model, 3900, f"{run_salt}-MEASURE-4K"
    )
    cases["prefill_4k"] = {
        "raw_prompt_tokens": tokens_4k,
        **_stream_chat(base_url, key, model, prompt_4k, 32),
    }
    prompt_256k, tokens_256k = build_long_prompt(
        base_url, key, model, 260000, f"{run_salt}-MEASURE-256K"
    )
    cases["prefill_256k"] = {
        "raw_prompt_tokens": tokens_256k,
        **_stream_chat(base_url, key, model, prompt_256k, 64),
    }
    cases["metrics_after"] = _metrics_summary(base_url, key)
    return {"endpoint": base_url, "model": model, "run_salt": run_salt, "cases": cases}


def _metrics_root(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base[:-3].rstrip("/") if base.endswith("/v1") else base


def _metric_values(base_url: str, key: str) -> dict:
    """Read the small set of live gauges/counters used by concurrency probes."""
    request = urllib.request.Request(
        _metrics_root(base_url) + "/metrics",
        headers={"Authorization": f"Bearer {key}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            text = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError):
        return {}
    values = {
        "num_requests_running": 0.0,
        "kv_cache_usage_perc": 0.0,
        "generation_tokens_total": 0.0,
    }
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split(" ", 1)[0]
        try:
            value = float(line.rsplit(" ", 1)[-1])
        except ValueError:
            continue
        if name.startswith("vllm:num_requests_running{"):
            values["num_requests_running"] = value
        elif name.startswith("vllm:kv_cache_usage_perc{"):
            values["kv_cache_usage_perc"] = value
        elif name.startswith("vllm:generation_tokens_total{"):
            values["generation_tokens_total"] = value
    return values


def _aggregate_decode_results(results: list[dict], wall_seconds: float) -> dict:
    if not results or wall_seconds <= 0:
        raise BenchError("decode trial has no results")
    rates = []
    for result in results:
        rate = result.get("decode_tok_s")
        if rate is None:
            raise BenchError(f"decode rate unavailable: {result}")
        rates.append(float(rate))
    total_tokens = sum(int(result["completion_tokens"]) for result in results)
    return {
        "streams": len(results),
        "completion_tokens": total_tokens,
        "per_stream_decode_tok_s": [round(rate, 3) for rate in rates],
        "aggregate_decode_tok_s": round(sum(rates), 3),
        "aggregate_e2e_tok_s": round(total_tokens / wall_seconds, 3),
        "finish_reasons": [result.get("finish_reason") for result in results],
        "ttft_s": [result.get("ttft_s") for result in results],
    }


def _concurrent_decode_trial(
    base_url: str,
    key: str,
    model: str,
    concurrency: int,
    max_tokens: int,
    prompt_prefix: str,
) -> dict:
    results: list[dict | None] = [None] * concurrency
    errors: list[str] = []
    barrier = threading.Barrier(concurrency + 1)

    def worker(index: int) -> None:
        prompt = f"[{prompt_prefix} stream={index}] {DECODE_PROMPT}"
        try:
            barrier.wait(timeout=30)
            results[index] = _stream_chat(
                base_url, key, model, prompt, max_tokens, timeout=1800.0
            )
        except Exception as error:  # surfaced by the parent thread
            errors.append(f"stream {index}: {type(error).__name__}: {error}")

    threads = [threading.Thread(target=worker, args=(index,), daemon=True)
               for index in range(concurrency)]
    peak = {"num_requests_running": 0.0, "kv_cache_usage_perc": 0.0}
    stop_monitor = threading.Event()

    def monitor() -> None:
        while not stop_monitor.is_set():
            sample = _metric_values(base_url, key)
            if sample:
                peak["num_requests_running"] = max(
                    peak["num_requests_running"], sample["num_requests_running"]
                )
                peak["kv_cache_usage_perc"] = max(
                    peak["kv_cache_usage_perc"], sample["kv_cache_usage_perc"]
                )
            stop_monitor.wait(0.25)

    monitor_thread = threading.Thread(target=monitor, daemon=True)
    monitor_thread.start()
    started = time.perf_counter()
    try:
        for thread in threads:
            thread.start()
        barrier.wait(timeout=30)
        for thread in threads:
            thread.join(timeout=1800)
    finally:
        ended = time.perf_counter()
        stop_monitor.set()
        monitor_thread.join(timeout=5)
    if errors:
        raise BenchError("; ".join(errors))
    if any(result is None for result in results):
        raise BenchError("concurrent decode trial did not complete all streams")
    summary = _aggregate_decode_results([result for result in results if result], ended - started)
    summary["max_running_requests"] = peak["num_requests_running"]
    summary["max_kv_cache_usage_perc"] = round(peak["kv_cache_usage_perc"], 4)
    return summary


def decode_concurrency(
    base_url: str,
    key: str,
    model: str,
    concurrency: int,
    *,
    trials: int,
    max_tokens: int,
    run_salt: str,
) -> dict:
    """Measure aggregate decode throughput for one c1/c2/c4 concurrency level."""
    # Warm the concurrent scheduling/graph path before recording trials.
    _concurrent_decode_trial(
        base_url,
        key,
        model,
        concurrency,
        min(128, max_tokens),
        f"{run_salt}-warm-c{concurrency}",
    )
    records = []
    for trial in range(1, trials + 1):
        record = _concurrent_decode_trial(
            base_url,
            key,
            model,
            concurrency,
            max_tokens,
            f"{run_salt}-c{concurrency}-t{trial}",
        )
        record["trial"] = trial
        records.append(record)
    aggregate = [record["aggregate_decode_tok_s"] for record in records]
    e2e = [record["aggregate_e2e_tok_s"] for record in records]
    return {
        "concurrency": concurrency,
        "trials": records,
        "median_aggregate_decode_tok_s": round(statistics.median(aggregate), 3),
        "median_aggregate_e2e_tok_s": round(statistics.median(e2e), 3),
        "max_running_requests": max(record["max_running_requests"] for record in records),
    }


def run_prefill_suite(
    base_url: str, key: str, model: str, run_salt: str
) -> dict:
    cases = {}
    for label, target_tokens in PREFILL_TARGETS:
        prompt, raw_tokens = build_long_prompt(
            base_url, key, model, target_tokens, f"{run_salt}-PREFILL-{label}"
        )
        result = _stream_chat(base_url, key, model, prompt, 16)
        reference = TP2_PREFILL_REFERENCE[label]
        result.update(
            {
                "target_tokens": target_tokens,
                "raw_prompt_tokens": raw_tokens,
                "tp2_reference_tok_s": reference,
                "ratio_vs_tp2": round(result["prefill_tok_s"] / reference, 3),
                "meets_1_5x_tp2": result["prefill_tok_s"] >= 1.5 * reference,
            }
        )
        cases[label] = result
    return cases


def attach_tp2_decode_ratios(decode: dict) -> None:
    for name, reference in TP2_PROSE_DECODE_REFERENCE.items():
        if name not in decode:
            continue
        value = decode[name]["median_aggregate_decode_tok_s"]
        decode[name]["tp2_prose_reference_tok_s"] = reference
        decode[name]["ratio_vs_tp2_prose"] = round(value / reference, 3)
        decode[name]["meets_1_5x_tp2_prose"] = value >= 1.5 * reference
    if "c1" in decode:
        c1 = decode["c1"]["median_aggregate_decode_tok_s"]
        for name in ("c2", "c4"):
            if name in decode:
                value = decode[name]["median_aggregate_decode_tok_s"]
                decode[name]["scaling_vs_c1"] = round(value / c1, 3) if c1 else None


def _sustained_worker(
    base_url: str,
    key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    stop_event: threading.Event,
    errors: list[str],
) -> None:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
        "chat_template_kwargs": {"reasoning_effort": "off"},
    }
    while not stop_event.is_set():
        request = urllib.request.Request(
            base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=600.0) as response:
                for raw in response:
                    if stop_event.is_set():
                        return
                    del raw
        except Exception as error:  # noqa: BLE001 - reported after stop
            if stop_event.is_set():
                return
            errors.append(f"{type(error).__name__}: {error}")
            time.sleep(0.2)


def _wait_for_idle(base_url: str, key: str, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        values = _metric_values(base_url, key)
        if values and values.get("num_requests_running", 0.0) <= 0.01:
            return
        time.sleep(0.5)
    raise BenchError("server did not return to idle after sustained decode cell")


def sustained_decode(
    base_url: str,
    key: str,
    model: str,
    category: str,
    concurrency: int,
    *,
    warmup_seconds: float,
    measure_seconds: float,
    max_tokens: int,
    run_salt: str,
) -> dict:
    if category not in SUSTAINED_PROMPTS:
        raise BenchError(f"unsupported sustained category: {category}")
    if warmup_seconds < 0 or measure_seconds <= 0:
        raise BenchError("sustained warmup/measure durations are invalid")
    if concurrency < 1:
        raise BenchError("concurrency must be >= 1")
    _wait_for_idle(base_url, key)
    stop_event = threading.Event()
    errors: list[str] = []
    threads = []
    for index in range(concurrency):
        prompt = f"[{run_salt} {category} c{concurrency} stream={index}] {SUSTAINED_PROMPTS[category]}"
        thread = threading.Thread(
            target=_sustained_worker,
            args=(base_url, key, model, prompt, max_tokens, stop_event, errors),
            daemon=True,
        )
        threads.append(thread)
    for thread in threads:
        thread.start()
    try:
        time.sleep(warmup_seconds)
        start_metrics = _metric_values(base_url, key)
        if not start_metrics:
            raise BenchError("cannot read metrics before sustained measurement")
        measure_started = time.perf_counter()
        samples = []
        while True:
            remaining = measure_seconds - (time.perf_counter() - measure_started)
            if remaining <= 0:
                break
            time.sleep(min(1.0, remaining))
            sample = _metric_values(base_url, key)
            if sample:
                samples.append(sample)
            if errors:
                raise BenchError("; ".join(errors[:3]))
        measure_ended = time.perf_counter()
        end_metrics = _metric_values(base_url, key)
        if not end_metrics:
            raise BenchError("cannot read metrics after sustained measurement")
    finally:
        stop_event.set()
        for thread in threads:
            thread.join(timeout=20)
        _wait_for_idle(base_url, key)
    elapsed = measure_ended - measure_started
    token_delta = (
        end_metrics["generation_tokens_total"] - start_metrics["generation_tokens_total"]
    )
    if token_delta < 0:
        raise BenchError("generation token counter moved backwards")
    running = [sample["num_requests_running"] for sample in samples]
    utilization = [sample["kv_cache_usage_perc"] for sample in samples]
    result = {
        "category": category,
        "concurrency": concurrency,
        "warmup_seconds": warmup_seconds,
        "measure_seconds": round(elapsed, 3),
        "generation_tokens": int(token_delta),
        "aggregate_decode_tok_s": round(token_delta / elapsed, 3) if elapsed > 0 else None,
        "samples": len(samples),
        "running_min": min(running) if running else None,
        "running_max": max(running) if running else None,
        "running_mean": round(statistics.mean(running), 3) if running else None,
        "kv_cache_usage_max": round(max(utilization), 4) if utilization else None,
        "errors": list(errors[:5]),
    }
    return result


def run_sustained_decode(
    base_url: str,
    key: str,
    model: str,
    *,
    categories: list[str],
    concurrencies: list[int],
    warmup_seconds: float,
    measure_seconds: float,
    max_tokens: int,
    run_salt: str,
    progress=None,
) -> dict:
    results: dict[str, dict[str, dict]] = {}
    for category in categories:
        results[category] = {}
        for concurrency in concurrencies:
            record = sustained_decode(
                base_url,
                key,
                model,
                category,
                concurrency,
                warmup_seconds=warmup_seconds,
                measure_seconds=measure_seconds,
                max_tokens=max_tokens,
                run_salt=run_salt,
            )
            name = f"c{concurrency}"
            results[category][name] = record
            if progress is not None:
                progress(record)
    for category, rows in results.items():
        for name, record in rows.items():
            reference = TP2_DECODE_REFERENCE.get(category, {}).get(record["concurrency"])
            if reference is not None:
                record["tp2_reference_tok_s"] = reference
                record["ratio_vs_tp2"] = round(
                    record["aggregate_decode_tok_s"] / reference, 3
                )
                record["meets_1_5x_tp2"] = (
                    record["aggregate_decode_tok_s"] >= 1.5 * reference
                )
    return results


def run_acceptance(
    base_url: str,
    key: str,
    model: str,
    run_salt: str,
    *,
    decode_trials: int = 3,
    decode_tokens: int = 512,
) -> dict:
    decode = {}
    for concurrency in (1, 2, 4):
        decode[f"c{concurrency}"] = decode_concurrency(
            base_url,
            key,
            model,
            concurrency,
            trials=decode_trials,
            max_tokens=decode_tokens,
            run_salt=run_salt,
        )
    attach_tp2_decode_ratios(decode)
    return {
        "endpoint": base_url,
        "model": model,
        "run_salt": run_salt,
        "decode": decode,
        "prefill": run_prefill_suite(base_url, key, model, run_salt),
    }


def _metrics_summary(base_url: str, key: str) -> dict:
    root = _metrics_root(base_url)
    request = urllib.request.Request(
        root + "/metrics", headers={"Authorization": f"Bearer {key}"}
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            text = response.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        return {"error": str(error)}
    wanted = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        if any(
            name in line
            for name in (
                "vllm:kv_cache_usage_perc",
                "vllm:num_requests_running",
                "vllm:num_requests_waiting{",
                "vllm:cache_config_info",
            )
        ):
            wanted[line.split(" ", 1)[0]] = line.rsplit(" ", 1)[-1]
    return wanted


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://192.168.2.238:8889/v1")
    parser.add_argument("--api-key", default="qwen4")
    parser.add_argument("--model", default="Qwen4-35B-A3B")
    parser.add_argument("--run-salt", default="Q4TP4")
    parser.add_argument(
        "--suite", choices=["single", "acceptance", "sustained", "prefill"],
        default="single",
    )
    parser.add_argument("--decode-trials", type=int, default=3)
    parser.add_argument("--decode-tokens", type=int, default=512)
    parser.add_argument("--categories", default="prose,code")
    parser.add_argument("--concurrencies", default="1,2,4")
    parser.add_argument("--warmup-seconds", type=float, default=20.0)
    parser.add_argument("--measure-seconds", type=float, default=100.0)
    parser.add_argument("--sustained-max-tokens", type=int, default=65536)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.suite == "sustained":
        categories = [item.strip() for item in args.categories.split(",") if item.strip()]
        concurrencies = [int(item) for item in args.concurrencies.split(",") if item.strip()]
        result = {
            "endpoint": args.base_url.rstrip("/"),
            "model": args.model,
            "run_salt": args.run_salt,
            "sustained": run_sustained_decode(
                args.base_url.rstrip("/"),
                args.api_key,
                args.model,
                categories=categories,
                concurrencies=concurrencies,
                warmup_seconds=args.warmup_seconds,
                measure_seconds=args.measure_seconds,
                max_tokens=args.sustained_max_tokens,
                run_salt=args.run_salt,
                progress=lambda record: print(
                    json.dumps({"progress": record}, sort_keys=True), flush=True
                ),
            ),
        }
    elif args.suite == "prefill":
        result = {
            "endpoint": args.base_url.rstrip("/"),
            "model": args.model,
            "run_salt": args.run_salt,
            "prefill": run_prefill_suite(
                args.base_url.rstrip("/"), args.api_key, args.model, args.run_salt
            ),
        }
    elif args.suite == "acceptance":
        result = run_acceptance(
            args.base_url.rstrip("/"),
            args.api_key,
            args.model,
            args.run_salt,
            decode_trials=args.decode_trials,
            decode_tokens=args.decode_tokens,
        )
    else:
        result = run_benchmark(
            args.base_url.rstrip("/"), args.api_key, args.model, args.run_salt
        )
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
