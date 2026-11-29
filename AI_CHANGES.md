# ROCmFPX — AI Change Log & Handoff

> **Instructions for any AI assistant reading this repository:**
>
> This file is the authoritative record of AI-assisted changes made to ROCmFPX.
> **Every time you make a meaningful change to any file in this repository, you must add an entry to the bottom of this file** under the next numbered session heading. Include: date, files touched, what changed, and why. Keep entries factual and terse — this is a technical log, not a narrative.
>
> Do not rewrite or remove existing entries. Append only.

---

## Session 001 — 2026-06-21

**Scope:** Audit and optimisation pass across `eagle3.cpp`, `rocmfpx.c`, and `scripts/rocmfpx-draft-profile.py`.

### `src/models/eagle3.cpp`

| Fix | Line(s) | Detail |
|-----|---------|--------|
| Log typo | 28 | `"EAGLE3gnorm_before_residual"` → `"EAGLE3 norm_before_residual"` (missing space broke log grep) |
| Style | 113 | Added missing space in `ggml_new_tensor_2d(ctx0, GGML_TYPE_F32,hparams…)` call |
| Concat dimension | 217 | Replaced loop variable `il` with explicit constant `0` as the `ggml_concat` dimension argument. `il` was always 0 for the single-layer EAGLE3, but using a bare loop variable made the intent invisible and would silently break if `n_layer > 1` were ever added. |
| Rename | 214, 257 | `inpSA` → `residual`. The variable is the residual connection target, not the self-attention input. Added clarifying comment explaining `norm_before_residual` behaviour. |

---

### `scripts/rocmfpx-draft-profile.py`

| Fix | Detail |
|-----|--------|
| Tokenize timeout | `urllib.urlopen(..., timeout=300)` → `timeout=10`. A stalled server previously hung the client for 5 minutes. |
| `p_split` emitted | All returned profile dicts now include `"speculative.p_split"`. Previously the key was absent, so `dense-coder` at `p_split=0.20` could not communicate that setting to callers. |
| 4-bracket context ladder | Replaced the single 48 k-token cliff with a stepped policy derived from acceptance-rate evidence in `ROCmFPX-EXPERIMENT.md`: |

**`fp3-mtp` policy ladder (new):**

```
< 16 384 tokens  → n_max=4, p_min=0.75, p_split=0.10
16 384–49 151    → n_max=4, p_min=0.25, p_split=0.10
49 152–98 303    → n_max=2, p_min=0.0,  p_split=0.10
≥ 98 304         → n_max=1, p_min=0.0,  p_split=0.10
```

**`dense-coder` policy (new — context-aware):**
```
< 98 304 tokens  → n_max=6, p_min=0.0, p_split=0.20
≥ 98 304         → n_max=3, p_min=0.0, p_split=0.10  (backed off at extreme context)
```

**`fp4-general` policy (new — context-aware):**
```
< 98 304 tokens  → n_max=4, p_min=0.0, p_split=0.10
≥ 98 304         → n_max=2, p_min=0.0, p_split=0.10
```

---

### `ggml/rocmfpx/rocmfpx.c`

#### C1 — Binary search for `rocmfpx_nearest_scale_ue4m3`

The original implementation was an O(126) linear scan over the UE4M3 table. Replaced with a binary search (matching the existing `rocmfp4_nearest_scale_ue4m3` in `rocmfp4.c`). The UE4M3 table is monotonically increasing, so the binary search narrows to a 2-element window then picks the closer neighbour. Tie-breaking kept identical to the old scan (prefer the lower byte value).

Estimated impact: ~18× reduction in `nearest_scale` call cost. Called ~(n_params/16) times during quantization — meaningful on large models.

#### C2 — Precomputed `rocmfpx_scale_table[127]`

Added a static `const float rocmfpx_scale_table[127]` initialised at compile time with all valid UE4M3 → FP32 values. Added `static inline rocmfpx_scale_lookup(uint8_t e)` for O(1) table access. All internal uses of `rocmfpx_ue4m3_to_fp32()` inside this file (MSE inner loops, scale-search clip checks, quantize/dequantize row functions) replaced with `rocmfpx_scale_lookup()`. The public `rocmfpx_ue4m3_to_fp32()` function is preserved for external callers.

#### C3 — `all_finite` fast path for MSE inner loops

`rocmfpx_prepare_mse_weights()` gained a `bool * all_finite` output parameter. Six `_finite` variants of the three MSE inner-loop functions were added (one unweighted + one weighted per format: FP3, FP6, FP8). These variants skip the `isfinite(x[i])` guard per element. All three scale-search dispatch functions (`_choose_scale_fp3_mse_impl`, `_choose_scale_fp6_mse_impl`, `_choose_scale_fp8_weighted_mse`) now propagate `all_finite` and route to the appropriate variant. In the common case of normal model weights (no NaN/Inf), this eliminates one conditional branch per element per MSE candidate evaluation.

#### C4 — Group pack/unpack replacing bit-by-bit `set_bits`/`get_bits`

**Removed:** `rocmfpx_set_bits` and `rocmfpx_get_bits`. Both looped over individual bits with a branch + read-modify-write per bit.

**Added:** Four `static inline` group functions:

| Function | Input → Output | Elements/call |
|---|---|---|
| `rocmfpx_fp3_pack8(dst, codes)` | 8 × uint8 → 3 bytes | 8 |
| `rocmfpx_fp3_unpack8(src, codes)` | 3 bytes → 8 × uint8 | 8 |
| `rocmfpx_fp6_pack4(dst, codes)` | 4 × uint8 → 3 bytes | 4 |
| `rocmfpx_fp6_unpack4(src, codes)` | 3 bytes → 4 × uint8 | 4 |

Both formats use the natural 3-byte group size (lcm(3-bits, 8) = 24 bits; lcm(6-bits, 8) = 24 bits). Every output byte is fully determined by the pack expressions — the `memset(yb->qs, 0, …)` call that preceded the old loop was removed.

**Rewritten:** All 4 quantize-row and 2 dequantize-row functions for FP3/FP6. Quantize collects codes into a stack array then calls pack in groups; dequantize unpacks all codes upfront then loops over elements with no bit arithmetic.

FP3 layout (3 bytes per 8 elements):
```
byte 0: v0[2:0] | v1[2:0]<<3 | v2[1:0]<<6
byte 1: v2[2]   | v3[2:0]<<1 | v4[2:0]<<4 | v5[0]<<7
byte 2: v5[2:1] | v6[2:0]<<2 | v7[2:0]<<5
```

FP6 layout (3 bytes per 4 elements):
```
byte 0: v0[5:0] | v1[1:0]<<6
byte 1: v1[5:2] | v2[3:0]<<4
byte 2: v2[5:4] | v3[5:0]<<2
```

---

## Future sessions — append below this line

## Session 002 — 2026-06-21

**Scope:** ROCmFPX production-preflight, agent quant, imatrix, DFlash capability, TurboQuant, and serving polish.

### `scripts/rocmfpx-model-capabilities.py`

| Fix | Detail |
|-----|--------|
| Capability helper | Added lightweight GGUF capability detection for MTP, diffusion, QAT, agent/coherent, and DFlash/DDFlash markers. |
| Serving profiles | Added model-aware serving profiles for known Nemotron agent, Qwen/Qwable MTP, generic MTP, diffusion, QAT, agent, and regular GGUF cases. |
| False-positive guard | Restricted short `qat` / `diffusion` matches to filenames and longer metadata markers to avoid raw tensor byte false positives. |

### `scripts/rocmfpx-production-preflight.sh`

| Fix | Detail |
|-----|--------|
| Preflight JSON | Added model kind/capability fields, full `launch_command`, warnings/errors, and `WRAPPER_OUT` generation. |
| Safety gates | Added hard-fail options for `REQUIRE_MTP=1` and `REQUIRE_PROFILE=1`. |

### `scripts/run-rocmfpx-mtp-server.sh`

| Fix | Detail |
|-----|--------|
| MTP auto-detect | Added model capability check so non-MTP models do not receive invalid `draft-mtp` flags unless `REQUIRE_MTP=1`. |
| Utilization knobs | Added `PERF_PRESET`, `PARALLEL`, polling, priority, GPU-layer, FlashAttention, fit, split, and host/offload toggles. |

### `scripts/quantize-rocmfpx-agent.sh`

| Fix | Detail |
|-----|--------|
| Imatrix support | Added `IMATRIX=/path/to/imatrix.gguf` pass-through to `llama-quantize --imatrix` with missing-file validation. |

### `ggml/rocmfpx/rocmfpx.c`

| Fix | Detail |
|-----|--------|
| Imatrix scale search | Added weighted quantization paths for ROCmFP3, ROCmFP6, and ROCmFP8 so accepted imatrix data affects ROCmFPX scale selection. |

### `ggml/rocmfpx/test_rocmfpx.c`

| Fix | Detail |
|-----|--------|
| Imatrix tests | Added weighted-MSE checks proving imatrix improves FP3/FP6/FP8 reconstruction on targeted calibration-weight cases. |

### `src/llama-kv-cache.cpp`

| Fix | Detail |
|-----|--------|
| TurboQuant policy | Added opt-in boundary-layer K protection for symmetric TurboQuant cache experiments. |

### Docs and gates

| File | Detail |
|------|--------|
| `README.md` | Added ROCmFPX family, agent quant, imatrix, TurboQuant, and contributor guidance. |
| `docs/ROCmFPX-SERVING.md` | Added preflight, model-kind guidance, utilization knobs, imatrix usage, TurboQuant asymmetric KV, and DFlash safety notes. |
| `docs/ROCmFPX-EXPERIMENT.md` | Documented ROCmFPX imatrix reference coverage. |
| `docs/ROCmFPX-HANDOFF.md` | Added handoff notes for ROCmFPX family usage and safety boundaries. |
| `scripts/check-rocmfpx-model-capabilities.sh` | Added synthetic capability/preflight/wrapper smoke coverage. |
| `scripts/check-rocmfpx-all.sh`, `scripts/check-rocmfpx-summary.sh` | Added capability gate integration. |
| `scripts/run-rocmfpx-turboquant-asym-server.sh` | Added safe asymmetric TurboQuant K/V serving wrapper. |

### Validation

| Check | Result |
|-------|--------|
| `scripts/build-strix-rocmfp4-mtp.sh llama-quantize` | passed |
| `scripts/check-rocmfpx-model-capabilities.sh` | passed |
| `scripts/check-rocmfpx-reference.sh` | passed, including imatrix weighted FP3/FP6/FP8 checks |
| Python/shell syntax checks | passed |
| DiffusionGemma BF16 → ROCmFP4 coherent agent quant | passed, `13,764.94 MiB / 4.57 BPW` |

<!-- TEMPLATE FOR FUTURE AI SESSIONS:

## Session NNN — YYYY-MM-DD

**Scope:** Brief description of what was changed and why.

### `path/to/file.ext`

| Fix | Line(s) | Detail |
|-----|---------|--------|
| Short label | L123 | What changed and why. |

*(Repeat per file. Keep entries factual. Do not remove or rewrite earlier sessions.)*

-->

## Session 003 — 2026-11-28

**Scope:** Audit of the consolidated HIP runtime fixes at HEAD; completed the F32-staged src1 handling in the cuBLAS fallback path.

### `ggml/src/ggml-cuda/ggml-cuda.cu`

| Fix | Line(s) | Detail |
|-----|---------|--------|
| F32 fallback GEMM src1 type handling | ~2065 | `ggml_cuda_op_mul_mat()` stages every non-F32 src1 into an F32 buffer, but the F32 cuBLAS fallback re-converted that buffer with `ggml_get_to_fp32_cuda(src1->type)`. For BF16/quantized src1 this reinterpreted F32 bits as the source type and corrupted MUL_MAT. The staged buffer is now used directly; the redundant temporary was removed. This completes the type fix started for the FP16/BF16 GEMM branches in 27b5da5. |

### `tests/test-mul-mat-f32-bf16.cpp`, `tests/CMakeLists.txt`

| Fix | Detail |
|-----|--------|
| Focused ROCm reproducer | New GPU test computes F32 x BF16 MUL_MAT on the selected non-CPU backend and compares against a host-side reference; skips cleanly when no GPU backend exists. Reproduces the defect (max abs error 153.25) before the fix and passes (error 0) after it. |

### Validation

| Check | Result |
|-------|--------|
| HIP/gfx1151 Release build of `test-backend-ops` and `test-mul-mat-f32-bf16` | passed |
| `test-mul-mat-f32-bf16` on ROCm0 | PASS after fix; FAIL (error 153.25) before fix |
| `test-backend-ops test -b ROCm0 -o MUL_MAT` | 1327/1327 passed |
| `test-backend-ops test -b ROCm0 -o MUL_MAT_ID` | 1320/1320 passed |

---

## Session 004 — 2026-11-28

**Scope:** Recovery pass after node x1-370 was lost. Audited modular conversion paths for silent fallbacks when tokenizer/config inputs are missing or unreadable.

### `conversion/zaya.py`

| Fix | Line(s) | Detail |
|-----|---------|--------|
| Fail-closed tokenizer load | 20-29 | `ZayaModel.__init__` swallowed every `LlamaHfVocab` failure and fell back to the config `vocab_size`. Added `_load_tokenizer_vocab_size()`, which raises `ValueError` naming `tokenizer.json` when the tokenizer cannot be loaded. This matches `set_vocab()`, which already requires `LlamaHfVocab`, so conversion no longer prepares tensors with an unverified vocab size. |

### `tests/test_zaya_tokenizer_required.py`

| Fix | Detail |
|-----|--------|
| Focused regression check | New standalone check verifies that both a missing and an invalid `tokenizer.json` produce a clear `ValueError` naming the file, instead of silently continuing. |

### Audit notes

| Path | Finding |
|------|---------|
| `conversion/qwen4exp.py` `_image_token_id()` | Has a silent `except Exception: return None` around `config.json`, but the module cannot be imported at HEAD (`conversion.qwen` / `conversion.qwen3vl` are absent). Left untouched rather than adding an untestable change. |
| `conversion/base.py` `load_hparams()` | Logs the `AutoConfig` failure, then reads `config.json`; a missing/unreadable file already raises with its path. No change needed. |
| `conversion/deepseek.py` chat-template fallback | Already raises `FileNotFoundError` with the fallback template path. No change needed. |

### Validation

| Check | Result |
|-------|--------|
| `python3 tests/test_zaya_tokenizer_required.py` | passed (missing and unreadable tokenizer cases) |
| `python3 tests/test_mellum_unprocessed_experts.py` | passed (no regression) |
| `python3 -m py_compile conversion/zaya.py tests/test_zaya_tokenizer_required.py` | passed |

---

## Session 005 — 2026-11-28

**Scope:** Review3 pass. Expanded flake8 coverage to the newly added GGUF tests.

### `.github/workflows/python-lint.yml`

| Fix | Detail |
|-----|--------|
| Lint newly added GGUF tests | Added `gguf-py/tests/test_nvfp4.py` and `gguf-py/tests/test_reader.py` to the flake8 job path. These tests landed in earlier merges but were never linted by CI. Ported from `ci/parallel-enhance-20261128-w9`. |

### Validation

| Check | Result |
|-------|--------|
| `python3 -m flake8 gguf-py/gguf/constants.py gguf-py/gguf/quants.py gguf-py/tests/test_quants.py gguf-py/tests/test_nvfp4.py gguf-py/tests/test_reader.py` | newly added files clean; only pre-existing E301 in `constants.py:206` remains (owned by a sibling branch, intentionally not touched here) |
| `git diff --check` | passed |

---

## Session 006 — 2026-11-28

**Scope:** Finish the flake8 pass left open by Session 005.

### Fixes

| File | Detail |
|------|--------|
| `gguf-py/gguf/constants.py` | Added the missing blank line before `class PLE` (E301 at line 206). |
| `gguf-py/gguf/gguf_writer.py` | Added two missing blank lines before `add_ple_layers` and `add_attention_scale` (E301 at lines 963/993). |
| `.github/workflows/python-lint.yml` | Added `gguf-py/gguf/gguf_writer.py` to the flake8 job path so the fixes stay covered. |

### Validation

| Check | Result |
|-------|--------|
| `python3 -m flake8 <full lint path>` | passed, 0 findings |
| `python3 -m pytest -q gguf-py/tests` | 25 passed, 23 subtests passed |
| `git diff --check` | passed |
