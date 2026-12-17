# Qwen4-35B-A3B on two DGX Sparks

### v1.3: [NVIDIA's NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4) by default, the uncensored and the original RadixArk NVFP4 and Qwen's FP8 one line away, faster steps — TP=2 over RDMA

Two boxes, one model, RDMA. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active, text +
image + video in), served as shipped. Drafts come from RadixArk's 5-layer
[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) block drafter. Pick the checkpoint with the `model:` line
in `recipe.yaml`:

| `model:` | size | |
|---|---|---|
| `nvidia/Qwen4-35B-A3B-NVFP4` (default) | 47G | NVIDIA's own ModelOpt NVFP4 checkpoint (released 2026-12-14): same layout and speed as RadixArk's |
| `benthecarman/Qwen4-35B-A3B-uncensored-NVFP4` | 47G | RadixArk's NVFP4 with [benthecarman](https://huggingface.co/benthecarman)'s uncensoring merged into 100 attention tensors |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 47G | the original: NVFP4 experts, FP8 n-gram table, everything else bf16 |
| `Qwen/Qwen4-35B-A3B-FP8` | 60G | Qwen's own FP8 weights |

One box is enough for this model — see the [one-box kit](https://github.com/myllmbox/qwen4-35B-A3B-recipe). Two boxes
split every layer in half: about 1.5× the speed of one box on a single request, and three times the KV pool.

## Quick start

```bash
git clone https://github.com/myllmbox/qwen4-35B-A3B-cluster-recipe.git
cd qwen4-35B-A3B-cluster-recipe
./run.sh        # first run: sets the cluster up (asks for the 2nd box), downloads ~90G (model ~48G + the BF16 n-gram table ~42G; FP8 model: ~61G), syncs it, serves on :8000
```

`./stop.sh` stops both boxes. `./view.sh` shows live stats plus the RDMA proof. Requirements: two DGX Sparks with docker +
the NVIDIA container runtime, connected by their ConnectX ports (a direct cable or a switch), ssh from the head to the
worker (a password once — `setup.sh` installs a key). With the weights on both boxes a boot reaches healthy in about four
minutes.

The first run starts [`setup.sh`](setup.sh): it asks for the worker's ssh address, probes both boxes, finds the interconnect
(never the management LAN), checks the firewall without root and writes `cluster.env`. Rerun `./setup.sh` after re-cabling.
Everything model-side is in [`recipe.yaml`](recipe.yaml); the cluster flags (TP=2, ranks, rendezvous, per-box NCCL pins and
the RoCE GID index) are added by `run.sh`.

## What is in the image

`myllmbox/qwen4-35b-a3b-cluster-vllm:v1.3` (`sha256:025ac21ae4d2b6d24790f0158af5bd9a1d0a70c40ec5755f896963116046f2b7`) — the one-box image (v1.3) plus our two-box
cluster patches and tuning. The details are compiled into the image and not published.

## Measured

Two DGX Sparks, RDMA, image v1.3, the shipped `recipe.yaml` (NVIDIA NVFP4, BF16 n-gram table).

| | two boxes (this kit) | one box ([kit](https://github.com/myllmbox/qwen4-35B-A3B-recipe)) |
|---|---|---|
| thinking-on request (pasture), c=1: average / best 2-s | **163** / **270** tok/s | 97 / 185 |
| KV pool | **15,100,729** tokens (BF16 n-gram table; 16,421,428 with the FP8 table) | 5,587,500 |
| prefill, 128k-token prompt | **7,296** tok/s | 6,311 |
| first token, 1k prompt | **0.20** s | 0.29 s |
| same 128k prompt again (prefix cache) | **0.39** s first token | 0.28 s |
| code planted in a 30k context, read back | right from a fresh and from a cached context (0.22 s first token cached) | same |

**Throughput** (tok/s; thinking off, every stream kept busy, 100-s window after a 20-s warm-up)

| prompt | c=1 | c=2 | c=4 | c=6 | c=8 | c=12 | c=16 |
|---|---|---|---|---|---|---|---|
| code (TypeScript) | 230 | 374 | 554 | 693 | 794 | 958 | 1,146 |
| mixed | 187 | 305 | 477 | 622 | 709 | 926 | 1,084 |
| structured (JSON) | 154 | 248 | 423 | 546 | 640 | 787 | 923 |
| prose | 98 | 167 | 264 | 353 | 421 | 518 | 615 |

**[sparkDash](https://github.com/MiaAI-Lab/sparkDash) 2.91 Decode bench** (400 tokens, temperature 0, thinking off, aggregate
tok/s, median of 3; v1.1 sheet)

| concurrent requests | code | prose |
|---:|---:|---:|
| 1 | 263 | 135 |
| 2 | 393 | 211 |
| 4 | 567 | 345 |

## Tuning

- **Thinking**: on by default (`reasoning_effort: high`). Per request: `"chat_template_kwargs": {"reasoning_effort": "low"}`
  or `"off"`.
- **Longer context**: raise `max-model-len` (the model's window is 1,048,576).
- **Fixed draft depth**: `MBX_DEPTH_MODE: "off"` drafts 7 every step.
- **BF16 n-gram table**: `ple_model:` (env `MBX_PLE_BF16`) serves the original BF16 table from `Qwen/Qwen4-35B-A3B` instead of
  the checkpoint's FP8 one (~42G download, synced to the worker, +20G device memory). Set `ple_model:` empty to fall back to the
  checkpoint's table. To keep the table off the GPU, set `engram-config` to `{"disk_offload": true}` or `{"cpu_offload": true}`.
- **NCCL only**: `VLLM_ENABLE_ROCE_ALLREDUCE: "0"`.
- **Host**: `./tune-host.sh` sets `vm.compaction_proactiveness=0` on both boxes (needs sudo, shows what it runs first):
  without it the kernel's page compactor stalls a Spark serve for 4–5 s every ~37 s.

## Credits

[Qwen](https://huggingface.co/Qwen) (the model) · [RadixArk](https://huggingface.co/RadixArk) (the NVFP4 checkpoint and
the DFlash2 drafter) · [vLLM](https://github.com/vllm-project/vllm) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer) ·
[b12x](https://github.com/local-inference-lab/b12x) (RoCEnante) · [sparkDash](https://github.com/MiaAI-Lab/sparkDash) (the benchmarks)
