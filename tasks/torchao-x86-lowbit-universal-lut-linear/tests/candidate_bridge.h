// Clean C ABI boundary separating trusted harness translation unit from
// candidate TorchAO C++ headers (prevents macro / pragma bleed across TUs).
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Returns 1 if select_packed_weights_with_lut_format<2>(nullopt, true, false)
// threw an exception as required, 0 if it returned without throwing, -1 on error.
int aib_check_lut_zeros_throw(char* err_buf, size_t err_cap);

int aib_packed_weights_size(
    int nbit,
    int has_lut,
    int has_zeros,
    int has_bias,
    int n,
    int k,
    int group_size,
    size_t* out_size,
    char* err_buf,
    size_t err_cap);

int aib_pack_weights(
    int nbit,
    int has_lut,
    int has_zeros,
    int has_bias,
    int n,
    int k,
    int group_size,
    void* packed_weights,
    const int8_t* weight_qvals_or_idxs,
    int n_luts,
    const int8_t* luts,
    const float* weight_scales,
    const int8_t* weight_zeros,
    const float* bias,
    char* err_buf,
    size_t err_cap);

int aib_run_linear_operator(
    int nbit,
    int has_lut,
    int has_zeros,
    int has_bias,
    int m,
    int n,
    int k,
    int group_size,
    float* output,
    const void* packed_weights,
    const float* activations,
    int has_clamp,
    float clamp_min,
    float clamp_max,
    char* err_buf,
    size_t err_cap);

int aib_packed_activations_size(
    int m,
    int k,
    int group_size,
    int has_zeros,
    size_t* out_size,
    char* err_buf,
    size_t err_cap);

int aib_pack_activations_direct(
    void* packed_activations,
    int m,
    int k,
    int group_size,
    const float* activations,
    int has_zeros,
    char* err_buf,
    size_t err_cap);

int aib_run_direct_kernel(
    int nbit,
    int has_lut,
    int has_zeros,
    int has_bias,
    int has_clamp,
    float* output,
    int output_m_stride,
    int m,
    int n,
    int k,
    int group_size,
    const void* packed_weights,
    const void* packed_activations,
    float clamp_min,
    float clamp_max,
    char* err_buf,
    size_t err_cap);

#ifdef __cplusplus
}
#endif
