// Isolated adapter translation unit bridging candidate TorchAO C++ headers to
// the trusted harness via the clean extern "C" ABI in candidate_bridge.h.

#include "candidate_bridge.h"

#include <cstdio>
#include <cstring>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

#include <torchao/csrc/cpu/shared_kernels/linear_8bit_act_xbit_weight/kernel_selector.h>
#include <torchao/csrc/cpu/shared_kernels/linear_8bit_act_xbit_weight/linear_8bit_act_xbit_weight.h>
#include <torchao/csrc/cpu/torch_free_kernels/fallback/linear/channelwise_8bit_activation_groupwise_lowbit_weight.h>

namespace {

using namespace torchao::ops::linear_8bit_act_xbit_weight;
namespace fb = torchao::kernels::cpu::fallback::linear::
    channelwise_8bit_activation_groupwise_lowbit_weight;

void write_err(char* buf, size_t cap, const char* msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg ? msg : "unknown error");
}

template <int nbit>
UKernelConfig select_uk_t(bool has_lut, bool has_zeros, bool has_bias) {
  if (has_lut) {
    if constexpr (nbit >= 1 && nbit <= 4) {
      auto fmt = select_packed_weights_with_lut_format<nbit>(
          std::nullopt, has_zeros, has_bias);
      return select_ukernel_config<nbit>(fmt);
    } else {
      throw std::runtime_error("LUT only supports 1..4 bits");
    }
  } else {
    auto fmt = select_packed_weights_format<nbit>(
        std::nullopt, has_zeros, has_bias);
    return select_ukernel_config<nbit>(fmt);
  }
}

UKernelConfig select_uk_dyn(int nbit, bool has_lut, bool has_zeros, bool has_bias) {
  switch (nbit) {
    case 1: return select_uk_t<1>(has_lut, has_zeros, has_bias);
    case 2: return select_uk_t<2>(has_lut, has_zeros, has_bias);
    case 3: return select_uk_t<3>(has_lut, has_zeros, has_bias);
    case 4: return select_uk_t<4>(has_lut, has_zeros, has_bias);
    case 5: return select_uk_t<5>(has_lut, has_zeros, has_bias);
    case 6: return select_uk_t<6>(has_lut, has_zeros, has_bias);
    case 7: return select_uk_t<7>(has_lut, has_zeros, has_bias);
    case 8: return select_uk_t<8>(has_lut, has_zeros, has_bias);
    default: throw std::runtime_error("unsupported weight_nbit");
  }
}

template <int nbit>
void direct_kernel_nbit(
    bool has_lut,
    bool has_zeros,
    bool has_bias,
    bool has_clamp,
    float* output,
    int output_m_stride,
    int m,
    int n,
    int k,
    int group_size,
    const void* packed_weights,
    const void* packed_activations,
    float clamp_min,
    float clamp_max) {
  if (has_lut) {
    if constexpr (nbit >= 1 && nbit <= 4) {
      if (has_zeros) {
        fb::kernel_1x8x16_f32_fallback<nbit, true, true>(
            output, output_m_stride, m, n, k, group_size,
            packed_weights, packed_activations,
            clamp_min, clamp_max, true, has_bias, has_clamp);
      } else {
        fb::kernel_1x8x16_f32_fallback<nbit, false, true>(
            output, output_m_stride, m, n, k, group_size,
            packed_weights, packed_activations,
            clamp_min, clamp_max, false, has_bias, has_clamp);
      }
    } else {
      throw std::runtime_error("LUT only supports 1..4 bits");
    }
  } else {
    if (has_zeros) {
      fb::kernel_1x8x16_f32_fallback<nbit, true, false>(
          output, output_m_stride, m, n, k, group_size,
          packed_weights, packed_activations,
          clamp_min, clamp_max, true, has_bias, has_clamp);
    } else {
      fb::kernel_1x8x16_f32_fallback<nbit, false, false>(
          output, output_m_stride, m, n, k, group_size,
          packed_weights, packed_activations,
          clamp_min, clamp_max, false, has_bias, has_clamp);
    }
  }
}

} // namespace

extern "C" {

int aib_check_lut_zeros_throw(char* err_buf, size_t err_cap) {
  try {
    (void)select_packed_weights_with_lut_format<2>(std::nullopt, true, false);
    return 0;
  } catch (const std::exception&) {
    return 1;
  } catch (...) {
    write_err(err_buf, err_cap, "non-std exception");
    return 1;
  }
}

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
    size_t err_cap) {
  try {
    auto uk = select_uk_dyn(nbit, has_lut != 0, has_zeros != 0, has_bias != 0);
    *out_size = uk.packed_weights_size(
        n, k, group_size, nbit, has_zeros != 0, has_bias != 0, uk.nr, uk.kr, uk.sr);
    return 0;
  } catch (const std::exception& ex) {
    write_err(err_buf, err_cap, ex.what());
    return -1;
  }
}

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
    size_t err_cap) {
  try {
    auto uk = select_uk_dyn(nbit, has_lut != 0, has_zeros != 0, has_bias != 0);
    if (has_lut != 0) {
      if (n_luts == 1) {
        pack_weights_with_lut_operator(
            uk,
            packed_weights,
            n,
            k,
            group_size,
            weight_qvals_or_idxs,
            n_luts,
            luts,
            weight_scales,
            has_zeros ? weight_zeros : nullptr,
            has_bias ? bias : nullptr);
      } else {
        uk.pack_weights_with_lut(
            packed_weights,
            n,
            k,
            group_size,
            weight_qvals_or_idxs,
            n_luts,
            luts,
            weight_scales,
            has_zeros ? weight_zeros : nullptr,
            has_bias ? bias : nullptr,
            uk.nr,
            uk.kr,
            uk.sr);
      }
    } else {
      pack_weights_operator(
          uk,
          packed_weights,
          n,
          k,
          group_size,
          weight_qvals_or_idxs,
          weight_scales,
          has_zeros ? weight_zeros : nullptr,
          has_bias ? bias : nullptr);
    }
    return 0;
  } catch (const std::exception& ex) {
    write_err(err_buf, err_cap, ex.what());
    return -1;
  }
}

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
    size_t err_cap) {
  try {
    auto uk = select_uk_dyn(nbit, has_lut != 0, has_zeros != 0, has_bias != 0);
    linear_operator(
        uk,
        std::nullopt,
        output,
        m,
        n,
        k,
        group_size,
        packed_weights,
        activations,
        has_clamp != 0,
        clamp_min,
        clamp_max);
    return 0;
  } catch (const std::exception& ex) {
    write_err(err_buf, err_cap, ex.what());
    return -1;
  }
}

int aib_packed_activations_size(
    int m,
    int k,
    int group_size,
    int has_zeros,
    size_t* out_size,
    char* err_buf,
    size_t err_cap) {
  try {
    *out_size = fb::packed_activations_size(m, k, group_size, has_zeros != 0, 1, 16, 2);
    return 0;
  } catch (const std::exception& ex) {
    write_err(err_buf, err_cap, ex.what());
    return -1;
  }
}

int aib_pack_activations_direct(
    void* packed_activations,
    int m,
    int k,
    int group_size,
    const float* activations,
    int has_zeros,
    char* err_buf,
    size_t err_cap) {
  try {
    fb::pack_activations<1, 16, 2>(
        packed_activations, m, k, group_size, activations, has_zeros != 0, 1, 16, 2);
    return 0;
  } catch (const std::exception& ex) {
    write_err(err_buf, err_cap, ex.what());
    return -1;
  }
}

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
    size_t err_cap) {
  try {
    switch (nbit) {
      case 1: direct_kernel_nbit<1>(has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0, output, output_m_stride, m, n, k, group_size, packed_weights, packed_activations, clamp_min, clamp_max); break;
      case 2: direct_kernel_nbit<2>(has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0, output, output_m_stride, m, n, k, group_size, packed_weights, packed_activations, clamp_min, clamp_max); break;
      case 3: direct_kernel_nbit<3>(has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0, output, output_m_stride, m, n, k, group_size, packed_weights, packed_activations, clamp_min, clamp_max); break;
      case 4: direct_kernel_nbit<4>(has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0, output, output_m_stride, m, n, k, group_size, packed_weights, packed_activations, clamp_min, clamp_max); break;
      case 5: direct_kernel_nbit<5>(has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0, output, output_m_stride, m, n, k, group_size, packed_weights, packed_activations, clamp_min, clamp_max); break;
      case 6: direct_kernel_nbit<6>(has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0, output, output_m_stride, m, n, k, group_size, packed_weights, packed_activations, clamp_min, clamp_max); break;
      case 7: direct_kernel_nbit<7>(has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0, output, output_m_stride, m, n, k, group_size, packed_weights, packed_activations, clamp_min, clamp_max); break;
      case 8: direct_kernel_nbit<8>(has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0, output, output_m_stride, m, n, k, group_size, packed_weights, packed_activations, clamp_min, clamp_max); break;
      default: throw std::runtime_error("unsupported nbit");
    }
    return 0;
  } catch (const std::exception& ex) {
    write_err(err_buf, err_cap, ex.what());
    return -1;
  }
}

} // extern "C"
