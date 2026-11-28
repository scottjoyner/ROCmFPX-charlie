// Lightweight reproducer for missing bad_padding_clear guard in ggml_cuda_mul_mat_id.
//
// Bug: ggml_cuda_mul_mat_id dispatched directly to mmvq/mmq for quantized src0
// without checking bad_padding_clear. When src0 is a view into a compute buffer
// whose allocated size includes padding that cannot be safely cleared, mmvq/mmq
// may read uninitialized padding bytes, producing incorrect results.
//
// ggml_cuda_mul_mat already guards this case and falls back to cuBLAS; the
// MUL_MAT_ID fast path must apply the same guard.
//
// Reproduction outline (requires CUDA backend):
// 1. Allocate a quantized src0 weight tensor as a view inside a compute buffer
//    such that ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(buffer, src0)
//    and src0->view_src != NULL.
// 2. Build a MUL_MAT_ID graph with src1/dst F32 and small ne2 so the mmvq/mmq
//    fast path would be selected.
// 3. Compare output against CPU/reference implementation.
// Expected before fix: possible mismatch/corruption from reading padding.
// Expected after fix: matches reference (falls back through safe path).
