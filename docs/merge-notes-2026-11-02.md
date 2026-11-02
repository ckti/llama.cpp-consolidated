# Consolidated upstream rebuild: 2026-11-02

This rebuild uses the latest fetched upstream sources, with newer ggml-org and ML-Eng implementations taking precedence where older fork implementations overlap. The previous consolidated tree is superseded; its history remains reachable.

## Sources

| Workspace repository | Selected upstream branch | Commit |
| --- | --- | --- |
| consolidated | upstream/master (ggml-org) | 4e910a86e8e8818e3619738ae372563a4e0cb42b |
| llama.cpp.ML-Eng | upstream/prism | 5628c7338963b00a598f2a588fd09a79af6d70db |
| llama-cpp-turboquant | upstream/feature/turboquant-kv-cache | 643956891dfdf51aecdbd05ca508dd21e21e8195 |
| Mintplex-Prism-Orig | upstream/prism | 520d93d8a8fd0ac84c0fa92d4568a68b14d495f0 |

The original consolidated tip, 71e5da7409, is retained at `backup/consolidated-pre-sync-20261102`. It is also an ancestor through a merge that keeps the rebuilt tree. Mintplex's older shared quantization implementation is superseded by the newer Prism implementation; its SimpleChat assets are imported from its selected upstream tip.

The ML-Eng checkout's 2268 existing changed/deleted entries and Mintplex's three edited SimpleChat files are preserved. Their working trees were not pulled over those edits. Upstream refs were fetched instead. Divergent local feature branches were preserved. The clean TurboQuant checkout was moved to its latest upstream feature tip. No remote branches were pushed.

## Compatibility and integration choices

- Current model architectures, conversion mappings, speculative decoding, recurrent state replay, checkpoint persistence, and shared backends take precedence over older overlapping implementations. The Fish/Drama3 Qwen35MoE RoPE selection is retained. Legacy TurboQuant speculative flags and separate checkpoint sidecars are superseded by the current interfaces.
- The rebuild retains CPU and CUDA TurboQuant formats, CUDA KV streaming integration, and the CUDA MoE provider. The current native MoE cache and the provider are mutually exclusive. Scheduler recreation preserves the current copy and allocation callbacks and provider configuration.
- GDN raw-gate and ingredient-output settings use separate operation parameter slots. RPC protocol patch version is 4; rebuild both RPC peers together.
- CUDA TurboQuant attention uses the vector path. The older fused TurboQuant MMA path and streamed MMA prefill path are disabled. Native upstream attention kernels remain current. This can reduce performance compared with the TurboQuant fork on supported modern GPUs.
- Metal, Vulkan, and SYCL retain their current upstream implementations and reject the imported TurboQuant-specific formats. Keep TurboQuant KV storage on the CPU with `--no-kv-offload` on those backends. Their older fork-specific MoE providers are not imported. These backends and HIP were not built or run during validation.

### Quantization identifiers

The upstream FP8 tensor type keeps ID 43. Runtime-only TURBO2_0 uses 144; TURBO3_0, TURBO4_0, TURBO5_0, and TURBO6_0 use 44, 47, 51, and 52. Latest TurboQuant weight tensor IDs are TQ3_1S=45 and TQ4_1S=46. Prism PQ2_0=142 and PTQ1_0=143 remain unchanged. Q8_CR file-type IDs use 130 to avoid FP8 collisions. Python and C++ share the same exported weight and file-type IDs; the Python Prism file-type IDs are corrected to PQ2_0=141 and PTQ1_0=143.

Old consolidated TQ3_1S/TQ4_1S GGUF files used different tensor IDs (46/47), and old Q8_CR file-type metadata also differs. Re-export or explicitly migrate those artifacts before using this rebuild. No automatic legacy-ID remapping is provided. Old runtime KV snapshots are not portable across these layouts.

## Validation

- Full Release CPU build, including tools, examples, and tests, with static libraries and embedded UI assets disabled.
- Selected CTest suite: 40 passed; one MoE provider test skipped because the CPU build has no GPU provider. Includes argument parsing, GDN ingredients, native FP8 conversion/requantization, quantization functions, KV mean centering, streaming plans/configuration/softmax, MoE fit planning, speculative controller, chat/parser/Jinja, GGUF, and Fish/Drama3 RoPE checks.
- CPU backend operation checks: 111/111 WHT and TurboQuant row-write cases passed.
- Synthetic Llama model conversion to TQ3_1S and TQ4_1S passed, and both generated GGUF files were read by the Python reader. Shared C++/Python IDs matched for 43 tensor types and 45 file types.
- Eight CPU prompt-processing and generation smoke cases passed: F32/F16 baseline, TQ3_1S and TQ4_1S weights, and q8_0 K with each turbo2/3/4/5/6 V cache.
- Prism codec and row-shape tests passed. Synthetic model conversion to PQ2_0/PTQ1_0 correctly requires a prepared input carrying `prism.hadamard.*` metadata; that end-to-end conversion was not validated with an unprepared fixture.
- CUDA backend compiled and linked with CUDA 13.3 for sm_80. GPU numerical tests, KV streaming on GPU, provider execution, and K80 runtime support were not validated. The installed GPUs are Tesla K80s, so the sm_80 build is a compile/link check only.
- Python GGUF import and conversion syntax checks passed; imported SimpleChat JavaScript passed Node syntax checks.

Build directories are `build-sync-20261102-cpu` and `build-sync-20261102-cuda13`. Detailed build/test logs are kept locally under `.git/sync-20261102-*`.
