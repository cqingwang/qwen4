# 2026-12-24 qwen4 Responses API custom_tool_call fix (VLLM_USE_RUST_FRONTEND=0)

- Local change: `spark/qwen4/config/tp4-ring.json` platform.vllm_use_rust_frontend="0";
  `spark/qwen4/render.py` emits env VLLM_USE_RUST_FRONTEND (0|1, default 0) overriding upstream recipe (1).
  sha256 tp4-ring.json 422b777f27e418376ab35a430d6426bd2408625b573f0737df955eeec71dcd6d
  sha256 render.py     794d94536d74040378448228b7d8309cef037314bf34887468a84893dcff5922
- Pre-restart (before fix, direct 8889): POST /v1/responses with custom_tool_call input -> 400
  "Failed to deserialize the JSON body into the target type: input[1]: unknown variant `custom_tool_call`..."
  (owned_by vllm-frontend-rs; Python frontend not used).
- After `sync_to.sh` + spark-d `deploy.sh start --target=qwen4`:
  qwen4-r0..r3 StartedAt 2026-12-24T03:51:39-41Z, running restart=0 oom=false, env VLLM_USE_RUST_FRONTEND=0
  /v1/models owned_by "vllm" (Python APIServer/EngineCore in logs), only Qwen4-35B-A3B, max_model_len 262144
  /metrics kv_cache_memory_bytes=3884277760 kv_cache_size_tokens=1056768 kv_cache_max_concurrency=4.03125 num_gpu_blocks=903
  /health 200; /v1/chat/completions 200
  /v1/responses custom_tool_call + custom_tool_call_output history -> 200 (direct 8889 and via magpie q4/rocm)
  captured Codex request (with custom apply_patch tool) + custom_tool_call history via magpie -> 200
  streaming /v1/responses with custom tool: response.custom_tool_call_input.delta + custom_tool_call output item,
  non-streaming: custom_tool_call input '*** Begin Patch\n*** Add File: /tmp/x.txt\n+hi\n*** End Patch'
- christop untouched: christop-r0..r3 StartedAt 2026-12-23T10:37:57-59Z, running restart=0, docker active,
  8888 /v1/models 200, tiny generation OK. MemAvailable 10.3/10.3/10.6/12.0 GiB.
- Tests: spark/tests 97 passed; tests/test_memory_prompt_contract.py OK.
