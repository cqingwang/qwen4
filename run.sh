#!/usr/bin/env bash
# Qwen4-35B-A3B (NVIDIA FP4-Local + original BF16 n-gram table + the DFlash2 drafter, vLLM main) on TWO DGX Sparks: TP=2 over the ConnectX link (RDMA).
# First run: no cluster.env → ./setup.sh (finds the second box, the interconnect, opens the firewall). Then:
# pull the image on both boxes, download the model + drafter (once) and sync them to the worker, start the worker
# (--headless) and the head, wait healthy. Everything model-side is recipe.yaml; the boxes are cluster.env.
# OpenAI API on the head at :$PORT. ./stop.sh stops both, ./view.sh shows live stats + the RDMA proof.
set -euo pipefail
cd "$(dirname "$0")"
# shellcheck source=lib.sh
source lib.sh
command -v docker >/dev/null || { echo "docker is required"; exit 1; }

# 0. boxes — none configured yet? set the cluster up first.
if ! have_cluster; then
  echo "· no cluster.env — running ./setup.sh first"
  ./setup.sh
fi
load_cluster
ssh_w true 2>/dev/null || { echo "✗ cannot reach the worker $WORKER — rerun ./setup.sh"; exit 1; }

IMAGE="$(rkey server image)";   PORT="$(rkey server port)";   HOST="$(rkey server host)";  HOST="${HOST:-0.0.0.0}"
HF_REPO="$(rkey server model)"; MPORT="$(rkey server master_port)"; MPORT="${MPORT:-25000}"
MODELS_DIR="$(rkey server models_dir)"; CACHE_DIR="$(rkey server cache_dir)"; CPUSET="$(rkey server cpuset)"
mkdir -p "$MODELS_DIR" "$CACHE_DIR"
MODELS_ABS="$(cd "$MODELS_DIR" && pwd)"; CACHE_ABS="$(cd "$CACHE_DIR" && pwd)"
LOCAL_NAME="$(basename "$HF_REPO")"; MODEL_DIR="$MODELS_ABS/$LOCAL_NAME"
DRAFT_REPO="$(rkey server drafter)"; DRAFT_NAME="$(basename "$DRAFT_REPO")"; DRAFT_DIR="$MODELS_ABS/$DRAFT_NAME"
PLE_REPO="$(rkey server ple_model)"
PLE_NAME="$(basename "${PLE_REPO:-}")"; PLE_DIR="${PLE_REPO:+$MODELS_ABS/$PLE_NAME}"
ssh_w "mkdir -p '$MODELS_ABS' '$CACHE_ABS'"

# 1. image on BOTH boxes (a public tag — each box pulls; no-op when present)
echo "· image $IMAGE — head"; docker pull -q "$IMAGE" >/dev/null || docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "✗ cannot pull $IMAGE"; exit 1; }
echo "· image $IMAGE — worker"; ssh_w "docker pull -q '$IMAGE' >/dev/null || docker image inspect '$IMAGE' >/dev/null 2>&1" || { echo "✗ worker cannot pull $IMAGE"; exit 1; }

# 2. weights: the model (~33G) and the drafter (~0.8G), resumable — download on the head, then sync to the worker at the
# SAME path. "complete" = the marker file is there AND no partial blob is left behind by an interrupted download
# (huggingface_hub keeps them under .cache/huggingface/download/*.incomplete and resumes them).
fetch() {  # fetch <hf-repo> <dir> <marker>
  local repo=$1 dir=$2 marker=$3 name; name="$(basename "$dir")"
  if [ ! -f "$dir/$marker" ] || [ -n "$(find "$dir/.cache" -name '*.incomplete' -print -quit 2>/dev/null)" ]; then
    hf_access "$repo" || exit 1
    echo "· downloading $repo -> $dir"
    if command -v hf >/dev/null; then
      hf download "$repo" --local-dir "$dir"
    else
      TTY=""; [ -t 1 ] && TTY="-t"
      # the container runs as root — hand the files back to the host user afterwards (a root-owned .cache/ with 0600
      # files breaks the rsync to the worker)
      docker run --rm $TTY -e HF_TOKEN -v "$MODELS_ABS:/dl" --entrypoint python3 "$IMAGE" \
        -c "from huggingface_hub import snapshot_download; import subprocess; snapshot_download('$repo', local_dir='/dl/$name'); subprocess.run(['chown', '-R', '$(id -u):$(id -g)', '/dl/$name'], check=False)"
    fi
  fi
  if ! ssh_w "[ -f '$dir/$marker' ]"; then
    echo "· syncing $name to the worker (one-time, over ssh — resumable, rerun if interrupted)"
    # .cache/ = huggingface_hub's download bookkeeping; the worker never reads it
    rsync -a --size-only --info=progress2 --exclude '.cache/' -e "ssh -o BatchMode=yes" "$dir/" "$WORKER:$dir/"
  fi
}
fetch "$HF_REPO" "$MODEL_DIR" model.safetensors.index.json
fetch "$DRAFT_REPO" "$DRAFT_DIR" model.safetensors

# the BF16 n-gram (PLE) table source: only the files that hold its 128 shards (~42G), not the whole 113G model; the mbx
# loader takes the ngram_embedding shards from here instead of the checkpoint's FP8 table (MBX_PLE_BF16)
fetch_files() {  # fetch_files <hf-repo> <dir> <file>...
  local repo=$1 dir=$2; shift 2; local f files=("$@") name miss=0; name="$(basename "$dir")"
  for f in "${files[@]}"; do [ -f "$dir/$f" ] || miss=1; done
  if [ "$miss" = 1 ] || [ -n "$(find "$dir/.cache" -name '*.incomplete' -print -quit 2>/dev/null)" ]; then
    hf_access "$repo" || exit 1
    echo "· downloading $repo: ${#files[@]} file(s) -> $dir"
    if command -v hf >/dev/null; then
      hf download "$repo" "${files[@]}" --local-dir "$dir"
    else
      local pat; pat=$(printf "'%s'," "${files[@]}"); pat="[${pat%,}]"
      TTY=""; [ -t 1 ] && TTY="-t"
      docker run --rm $TTY -e HF_TOKEN -v "$MODELS_ABS:/dl" --entrypoint python3 "$IMAGE" \
        -c "from huggingface_hub import snapshot_download; import subprocess; snapshot_download('$repo', local_dir='/dl/$name', allow_patterns=$pat); subprocess.run(['chown', '-R', '$(id -u):$(id -g)', '/dl/$name'], check=False)"
    fi
  fi
  if ! ssh_w "[ -f '$dir/model.safetensors.index.json' ]"; then
    echo "· syncing $name to the worker (one-time, over ssh — resumable, rerun if interrupted)"
    rsync -a --size-only --info=progress2 --exclude '.cache/' -e "ssh -o BatchMode=yes" "$dir/" "$WORKER:$dir/"
  fi
}
if [ -n "$PLE_REPO" ]; then
  mkdir -p "$PLE_DIR"
  fetch_files "$PLE_REPO" "$PLE_DIR" model.safetensors.index.json config.json
  mapfile -t PLE_FILES < <(python3 - "$PLE_DIR/model.safetensors.index.json" <<'PY'
import json, sys
wm = json.load(open(sys.argv[1]))["weight_map"]
print("\n".join(sorted({f for k, f in wm.items() if ".ple_embedding.ngram_embedding." in k and ".shard_" in k})))
PY
)
  [ "${#PLE_FILES[@]}" -gt 0 ] || { echo "✗ $PLE_REPO: no ngram_embedding shards in its index"; exit 1; }
  fetch_files "$PLE_REPO" "$PLE_DIR" "${PLE_FILES[@]}"
fi
echo "✓ model + drafter on both boxes: $MODELS_ABS"
# The container mounts the kit's models/ folder at /models, nothing else — a symlink for models/<name> would dangle
# inside the container (its target is outside the mount) and vLLM would mistake the path for a Hugging Face repo id.
# So models/<name> must be a REAL directory: a download, or a hardlink copy (`cp -al /path/to/checkpoint models/<name>`,
# instant, zero extra space, same filesystem) — never a symlink.
DIRS=("$MODEL_DIR" "$DRAFT_DIR"); [ -n "$PLE_REPO" ] && DIRS+=("$PLE_DIR")
for d in "${DIRS[@]}"; do for side in head worker; do
  if [ "$side" = head ]; then islink=$([ -L "$d" ] && echo yes || echo no); else islink=$(ssh_w "[ -L '$d' ] && echo yes || echo no"); fi
  if [ "$islink" = yes ]; then
    echo "✗ $side: $d is a symlink — the container cannot follow it. Replace it with a real directory:"
    echo "    rm $d && cp -al /path/to/$(basename "$d") $d     # hardlink copy, instant"
    exit 1
  fi
done; done


# 4. compose the docker run for a rank. Host networking + the three RDMA flags (without them NCCL silently
#    falls back to TCP over the same cable — half the speed, no error). Per-box pins: NCCL/gloo on the
#    interconnect iface, VLLM_HOST_IP = that box's interconnect IP (the LAN must never carry cluster traffic).
ENVS=(); while IFS=$'\t' read -r k v; do [ -n "$k" ] || continue; [ "$k" = MBX_PLE_BF16 ] && [ -z "$PLE_REPO" ] && continue; ENVS+=(-e "$k=$v"); done < <(rsection env)
[ -n "$PLE_REPO" ] && ENVS+=(-e "MBX_PLE_BF16=/models/$PLE_NAME")
FLAGS=(); while IFS=$'\t' read -r k v; do
  case "$v" in true) FLAGS+=("--$k");; false|null|"") ;; *) FLAGS+=("--$k" "$v");; esac
done < <(rsection vllm)

compose() {  # compose <rank> <iface> <ic-ip> <hca> <has-rdma yes|no> <gid-index|"">  → prints the docker run command (quoted)
  local rank=$1 iface=$2 ic=$3 hca=$4 rdma=$5 gid=$6 a=()
  a=(docker run -d --name "$NAME" --gpus all --ipc=host --network host --cap-add SYS_PTRACE)
  [ "$rdma" = yes ] && a+=(--device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1:-1)
  [ -n "$CPUSET" ] && a+=(--cpuset-cpus "$CPUSET")
  a+=(-v "$MODELS_ABS:/models" -v "$CACHE_ABS:/cache" "${PMOUNTS[@]}"
      -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1
      -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer-workspace -e VLLM_CACHE_ROOT=/cache/vllm-cache
      -e "NCCL_SOCKET_IFNAME=$iface" -e "GLOO_SOCKET_IFNAME=$iface" -e "VLLM_HOST_IP=$ic" -e NCCL_IB_DISABLE=0)
  [ -n "$hca" ] && a+=(-e "NCCL_IB_HCA=$hca")
  a+=("${ENVS[@]}")
  [ -n "$gid" ] && a+=(-e "NCCL_IB_GID_INDEX=$gid")    # probed, AFTER recipe.yaml's env → docker keeps the last -e
  a+=(--entrypoint vllm "$IMAGE" serve "/models/$LOCAL_NAME" --host "$HOST" --port "$PORT"
      --nnodes 2 --node-rank "$rank" --master-addr "$HEAD_IC" --master-port "$MPORT" --tensor-parallel-size 2)
  [ "$rank" != 0 ] && a+=(--headless)
  a+=("${FLAGS[@]}")
  printf '%q ' "${a[@]}"
}
HEAD_RDMA=$([ -d /dev/infiniband ] && echo yes || echo no)
WORKER_RDMA=$(ssh_w "[ -d /dev/infiniband ] && echo yes || echo no")
[ "$HEAD_RDMA$WORKER_RDMA" = yesyes ] || echo "  ⚠ RDMA not available on both boxes (head $HEAD_RDMA, worker $WORKER_RDMA) — running NCCL over TCP"
# ib_links: 2 → add the second PCIe half of the ConnectX-7 (an ACTIVE RDMA device other than the first, whose interface has an
# IPv4 — RoCE v2 needs one). Missing on either box → both stay on one device (a one-sided list hangs NCCL init).
SIB_PROBE='for d in /sys/class/infiniband/*; do n=${d##*/}; [ "$n" = "$1" ] && continue
  grep -q ACTIVE "$d/ports/1/state" 2>/dev/null || continue
  for nd in "$d"/device/net/*; do ip -4 -o addr show dev "${nd##*/}" 2>/dev/null | grep -q inet && { echo "$n"; exit 0; }; done; done'
if [ "$(rkey server ib_links)" = 2 ] && [ "$HEAD_RDMA$WORKER_RDMA" = yesyes ] && [ -n "$HEAD_HCA" ] && [ -n "$WORKER_HCA" ]; then
  HS="$(bash -c "$SIB_PROBE" _ "$HEAD_HCA")"; WS="$(ssh_w "bash -c $(printf '%q' "$SIB_PROBE") _ $(printf '%q' "$WORKER_HCA")")"
  if [ -n "$HS" ] && [ -n "$WS" ]; then HEAD_HCA="$HEAD_HCA,$HS"; WORKER_HCA="$WORKER_HCA,$WS"; echo "· dual rail: head $HEAD_HCA · worker $WORKER_HCA"
  else echo "  ⚠ ib_links: 2 but no second active RDMA device with an IPv4 (head '${HS:-none}', worker '${WS:-none}') — staying on one"; fi
fi
# NCCL_IB_GID_INDEX per box from the live GID table (it moves on a link flap / reboot); recipe.yaml's value is the fallback
PIN_GID="$(rkey env NCCL_IB_GID_INDEX)"; HEAD_GID=""; WORKER_GID=""
[ "$HEAD_RDMA" = yes ] && [ -n "$HEAD_HCA" ] && HEAD_GID="$(gid_index "$HEAD_HCA" "$HEAD_IFACE")"
[ "$WORKER_RDMA" = yes ] && [ -n "$WORKER_HCA" ] && WORKER_GID="$(gid_index_w "$WORKER_HCA" "$WORKER_IFACE")"
for side in head worker; do
  g=$([ $side = head ] && echo "$HEAD_GID" || echo "$WORKER_GID")
  if [ -z "$g" ]; then echo "  ⚠ $side: no RoCE v2 IPv4 GID found — using recipe.yaml's NCCL_IB_GID_INDEX=${PIN_GID:-unset}"
  elif [ -n "$PIN_GID" ] && [ "$g" != "$PIN_GID" ]; then echo "· $side: RoCE v2 GID index is $g (recipe.yaml pins $PIN_GID) — using $g"
  else echo "· $side: NCCL_IB_GID_INDEX=$g (probed)"; fi
done
compaction_check

PMOUNTS=()

# 5. launch: clear old containers, then GATE on memory (unified memory needs ~30-60 s after a container dies;
#    launching earlier = a phantom CUDA OOM), then HEAD first (the rendezvous master), then the worker — the order
#    every successful TP=2 boot of this model used; the worker retries the connect until the head listens.
docker rm -f "$NAME" >/dev/null 2>&1 || true
ssh_w "docker rm -f '$NAME' >/dev/null 2>&1 || true"
# FlashInfer's autotune cache is written by one rank only; a box holding a cache its peer lacks deadlocks the warm-up → clear both
for side in head worker; do
  c="docker run --rm --entrypoint rm -v '$CACHE_ABS:/c' '$IMAGE' -rf /c/vllm-cache/flashinfer_autotune_cache"
  if [ $side = head ]; then sh -c "$c"; else ssh_w "$c"; fi
done
[ "$(rkey env MBX_DEPTH_MODE)" = dynamic ] && echo "· draft depth: dynamic, ceiling $(rkey env MBX_DEPTH_CEIL) (recipe.yaml env)"
wait_mem 100 120 || exit 1
evict_cache "$MODELS_ABS"
echo "· starting head (rank 0) — API on $HOST:$PORT once healthy (~3-4 min with the weights present, longer on the first boot)"
eval "$(compose 0 "$HEAD_IFACE" "$HEAD_IC" "$HEAD_HCA" "$HEAD_RDMA" "$HEAD_GID")" >/dev/null
sleep 2
echo "· starting worker ($WORKER_HOST, rank 1, --headless)"
ssh_w "$(compose 1 "$WORKER_IFACE" "$WORKER_IC" "$WORKER_HCA" "$WORKER_RDMA" "$WORKER_GID") >/dev/null"

# 6. stream the head's logs until healthy; fail fast if either container dies
echo "· streaming engine logs until healthy (Ctrl-C detaches; the cluster keeps booting)"
docker logs -f "$NAME" 2>&1 &
LOGS=$!
trap 'kill "$LOGS" 2>/dev/null || true' EXIT INT TERM
WMODEL="$(rkey vllm served-model-name)"; WHOST="$HOST"; [ "$WHOST" = 0.0.0.0 ] && WHOST=127.0.0.1
for i in $(seq 1 480); do
  # keep the checkpoints out of the page cache while booting: the load reads ~47G of shards into it and the KV cache is
  # allocated AFTER the load — on a Spark the GPU driver needs FREE pages, and a full page cache there fails the
  # allocation silently and hangs the first request. No root: POSIX_FADV_DONTNEED via dd, on both boxes.
  [ $((i % 3)) = 1 ] && evict_cache "$MODELS_ABS" >/dev/null
  if curl -sf -m 3 "http://$WHOST:$PORT/health" >/dev/null 2>&1; then
    kill "$LOGS" 2>/dev/null || true; wait "$LOGS" 2>/dev/null || true
    # warm-up + self-check: one short thinking-on request. The first real request then hits a warm engine, and the
    # answer (OAK, middle letter A) shows thinking and output both work.
    python3 - "$WHOST" "$PORT" "$WMODEL" <<'WARMUP' || echo "· warm-up skipped"
import json, re, sys, time, urllib.request
host, port, model = sys.argv[1], sys.argv[2], sys.argv[3]
q = "What is the word starting with O ending with K and that word has less then 4 letters. And what is his middle letter?"
body = {"model": model, "max_tokens": 8000, "messages": [{"role": "user", "content": q}]}
t0 = time.time()
req = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
m = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["message"]
ans = " ".join((m.get("content") or "").split())
ok = bool(re.search(r"\b(OAK|OK)\b", ans.upper()))   # OAK (middle A) or OK (no middle letter)
print(f"{'✓' if ok else '⚠'} warm-up: {time.time() - t0:.1f} s · {ans[:90]}")
WARMUP
    echo
    echo "──────────────────────────────────────────────────────────"
    echo "✓ cluster serving — OpenAI-compatible API is live on the head"
    echo "    endpoint : http://$HOST:$PORT/v1"
    echo "    monitor  : ./view.sh          (throughput, acceptance, RDMA proof)"
    echo "    logs     : docker logs -f $NAME      · worker: ssh $WORKER docker logs -f $NAME"
    echo "    stop     : ./stop.sh          (both boxes)"
    echo "──────────────────────────────────────────────────────────"
    exit 0
  fi
  if ! docker ps -q --filter "name=^$NAME\$" | grep -q .; then
    kill "$LOGS" 2>/dev/null || true; wait "$LOGS" 2>/dev/null || true
    echo "✗ head container exited — see above. Worker's last lines:"; ssh_w "docker logs --tail 20 '$NAME'" 2>&1 | tail -20; exit 1
  fi
  if ! ssh_w "docker ps -q --filter 'name=^$NAME\$' | grep -q ." 2>/dev/null; then
    kill "$LOGS" 2>/dev/null || true; wait "$LOGS" 2>/dev/null || true
    echo "✗ worker container exited:"; ssh_w "docker logs --tail 40 '$NAME'" 2>&1 | tail -40
    docker rm -f "$NAME" >/dev/null 2>&1; exit 1
  fi
  sleep 5
done
echo "✗ not healthy after 40 min — still booting? watch: docker logs -f $NAME"; exit 1
