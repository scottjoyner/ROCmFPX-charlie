// Regression test for the CUDA/HIP cuBLAS F32 fallback in ggml_cuda_op_mul_mat_cublas.
//
// src1 is staged into an F32 buffer by ggml_cuda_op_mul_mat() for every non-F32 type.
// The fallback GEMM used to run that buffer through ggml_get_to_fp32_cuda(src1->type),
// which reinterprets F32 values as BF16 and silently corrupts the result. CPU cannot
// be used as the reference backend for F32 x BF16 MUL_MAT, so the expected values are
// computed directly here.

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t candidate = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(candidate);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            dev = candidate;
            break;
        }
    }
    if (dev == nullptr) {
        printf("SKIP: no non-CPU backend available\n");
        return 0;
    }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        fprintf(stderr, "FAIL: could not initialize GPU backend\n");
        return 1;
    }

    constexpr int64_t K = 256;
    constexpr int64_t M = 16;
    constexpr int64_t N = 1;

    struct ggml_init_params params = { 8u*1024u*1024u, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        fprintf(stderr, "FAIL: could not create ggml context\n");
        ggml_backend_free(backend);
        return 1;
    }

    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, K, N);
    struct ggml_tensor * out = ggml_mul_mat(ctx, a, b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        fprintf(stderr, "FAIL: could not allocate tensors on GPU backend\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 1;
    }

    std::vector<float> a_host(K*M);
    std::vector<ggml_bf16_t> b_host(K*N);
    for (int64_t i = 0; i < K*M; ++i) {
        a_host[i] = 0.25f*float(i % 17) - 1.0f;
    }
    for (int64_t i = 0; i < K*N; ++i) {
        b_host[i] = ggml_fp32_to_bf16(0.5f*float(i % 13) - 2.0f);
    }

    ggml_backend_tensor_set(a, a_host.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, b_host.data(), 0, ggml_nbytes(b));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: graph compute failed\n");
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 1;
    }

    std::vector<float> out_host(M*N);
    ggml_backend_tensor_get(out, out_host.data(), 0, ggml_nbytes(out));

    float max_err = 0.0f;
    for (int64_t j = 0; j < N; ++j) {
        for (int64_t i = 0; i < M; ++i) {
            float expect = 0.0f;
            for (int64_t k = 0; k < K; ++k) {
                expect += a_host[i*K + k]*ggml_bf16_to_fp32(b_host[j*K + k]);
            }
            const float got = out_host[j*M + i];
            max_err = std::fmax(max_err, std::fabs(got - expect));
        }
    }

    printf("F32 x BF16 MUL_MAT max abs error: %.6g\n", max_err);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    if (!(max_err < 1e-3f)) {
        fprintf(stderr, "FAIL: src1 was not converted from its F32 staging buffer\n");
        return 1;
    }

    printf("PASS\n");
    return 0;
}
