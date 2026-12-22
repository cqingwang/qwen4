# Qwen4-35B-A3B on two DGX Sparks

### v1.4: [NVIDIA's FP4-Local](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local) by default with the original BF16 n-gram table, the other checkpoints one line away — TP=2 over RDMA

Two boxes, one model, RDMA. [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (35B MoE, 3B active, text +
image + video in), served as shipped. Drafts come from RadixArk's 5-layer
[DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) block drafter. Pick the checkpoint with the `model:` line
in `recipe.yaml`:

| `model:` | size | |
|---|---|---|
| `nvidia/Qwen4-35B-A3B-FP4-Local` (default) | 33G | NVIDIA ModelOpt mixed precision: MXFP8 attention/shared/lm_head/vision + NVFP4 experts (the original BF16 n-gram table below replaces its NVFP4 one) |
| `nvidia/Qwen4-35B-A3B-NVFP4` | 47G | NVIDIA's ModelOpt NVFP4 checkpoint (2026-12-14): same layout and speed as RadixArk's |
| `benthecarman/Qwen4-35B-A3B-uncensored-NVFP4` | 47G | RadixArk's NVFP4 with [benthecarman](https://huggingface.co/benthecarman)'s uncensoring merged into 100 attention tensors |
| `RadixArk/Qwen4-35B-A3B-NVFP4` | 47G | the original: NVFP4 experts, FP8 n-gram table, everything else bf16 |
| `Qwen/Qwen4-35B-A3B-FP8` | 60G | Qwen's own FP8 weights |

One box is enough for this model — see the [one-box kit](https://github.com/myllmbox/qwen4-35B-A3B-recipe). Two boxes
split every layer in half: about 1.4–1.7× the speed of one box on a single request, higher aggregate throughput, and
~5× the KV pool.

## Quick start

```bash
git clone https://github.com/myllmbox/qwen4-35B-A3B-cluster-recipe.git
cd qwen4-35B-A3B-cluster-recipe
./run.sh        # first run: sets the cluster up (asks for the 2nd box), downloads ~76G (FP4-Local ~33G + the BF16 n-gram table ~42G + 0.8G drafter), syncs it, serves on :8000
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

`myllmbox/qwen4-35b-a3b-cluster-vllm:v1.4` (`sha256:dc9056a94b1902f7fe1e030758cf8cdc8a7910fa8d642ff7ac4bc7006563149c`) —
the one-box FP4-Local v1.4 image (`myllmbox/qwen4-35b-a3b-vllm:v1.4`) plus our two-box cluster patches and tuning
(RoCEnante one-shot RDMA all-reduce, TP=2). The details are compiled into the image and not published.

## Measured

Two DGX Sparks, RDMA, image v1.4, the shipped `recipe.yaml` (NVIDIA FP4-Local + original BF16 n-gram table, MXFP8 on b12x):

| | two boxes (this kit) | one box ([v1.4](https://github.com/myllmbox/qwen4-35B-A3B-recipe)) |
|---|---|---|
| thinking-on request (pasture + fish), c=1: average / best 2-s | **183** / **314** tok/s | 126 / 206 |
| max context per request | 300,000 tokens (model: 1,048,576) | same |
| KV pool | **14,658,394** tokens (48.9× 300k requests) | 2,820,000 |
| prefill, 128k-token prompt | **6,358** tok/s (20.6 s) | 5,330 |
| first token, 1k prompt | **0.20** s | 0.25 s |
| same long prompt again (prefix cache) | **0.40** s first token at 128k · 0.35 s at 256k | 0.48 / 0.43 |
| code planted in a 30k context, read back | right from a fresh and a cached context (4.65 s cold / 0.21 s warm; 29,568 tokens cached) | same |

**Throughput** (tok/s; thinking off, every stream kept busy, 100-s window after a 20-s warm-up)

| prompt | c=1 | c=2 | c=4 | c=6 | c=8 | c=12 | c=16 |
|---|---|---|---|---|---|---|---|
| code (TypeScript) | 265 | 397 | 612 | 768 | 858 | 1,081 | 1,212 |
| mixed | 191 | 298 | 545 | 686 | 802 | 1,016 | 1,182 |
| structured (JSON) | 177 | 301 | 476 | 606 | 725 | 877 | 1,011 |
| prose | 121 | 190 | 307 | 413 | 489 | 602 | 689 |

(v1.3 NVFP4 layout for reference: code 230→1,146 c=1→16, mixed 187→1,084, structured 154→923, prose 98→615; prefill 128k
7,296 tok/s, KV 15.1M. FP4-Local trades ~3 % KV and ~13 % cluster prefill for +15 % c=1 code and up to +12 % at c=16;
b12x keeps MXFP8 activations quantized while the Marlin MXFP8 alternative was 14–22 % slower prefill.)

Prefill, cold prompt (`--prefill`): 1k 6,204 · 2k 6,583 · 4k 6,841 · 8k 7,091 · 16k 6,535 · 32k 6,547 · 64k 6,513 ·
128k 6,358 · 192k 6,168 · 256k 5,981 tok/s. Decode at 256k context: 135 tok/s.

## Tuning

- **Thinking**: on by default (`reasoning_effort: high`). Per request: `"chat_template_kwargs": {"reasoning_effort": "low"}`
  or `"off"`.
- **Longer context**: raise `max-model-len` (the model's window is 1,048,576).
- **Fixed draft depth**: `MBX_DEPTH_MODE: "off"` drafts 7 every step.
- **BF16 n-gram table**: `ple_model:` (env `MBX_PLE_BF16`) serves the original BF16 table from `Qwen/Qwen4-35B-A3B` instead of
  the checkpoint's one (FP4-Local ships NVFP4, RadixArk FP8; ~42G download, synced to the worker). Set `ple_model:` empty to
  fall back to the checkpoint's table. To keep the table off the GPU, set `engram-config` to `{"disk_offload": true}` or
  `{"cpu_offload": true}`.
- **FP4-Local specifics**: `kernel-config` puts MXFP8 linears on b12x (native MXFP8 activations; prefill +14–22 % vs Marlin,
  decode ~same); `MBX_MARLIN_CSF: "1"` keeps the experts' compressed scales; `MBX_CSF_VISUAL_BF16: "0"` keeps the vision
  tower as shipped; `MBX_DFLASH_DRAFT_HEAD: "off"` (the target lm_head is already MXFP8; set `nvfp4` for the NVFP4
  checkpoints); `mm-encoder-tp-mode: data` replicates the vision tower per rank (its MXFP8 fc2 shards 4304/2 = 2152, not a
  multiple of 16, so it cannot weight-shard across TP=2); `expandable_segments` is off (torch 2.14 GB10 vision-profile OOM).
- **NCCL only**: `VLLM_ENABLE_ROCE_ALLREDUCE: "0"`.
- **Host**: `./tune-host.sh` sets `vm.compaction_proactiveness=0` on both boxes (needs sudo, shows what it runs first):
  without it the kernel's page compactor stalls a Spark serve for 4–5 s every ~37 s.

## Credits

[Qwen](https://huggingface.co/Qwen) (the model) · [NVIDIA](https://huggingface.co/nvidia) (FP4-Local checkpoint) ·
[RadixArk](https://huggingface.co/RadixArk) (the DFlash2 drafter) · [vLLM](https://github.com/vllm-project/vllm) ·
[FlashInfer](https://github.com/flashinfer-ai/flashinfer) · [b12x](https://github.com/local-inference-lab/b12x) (RoCEnante)
