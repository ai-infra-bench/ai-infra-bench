// Trusted C++20 candidate worker harness compiled against read-only snapshot
// headers under unprivileged UID 65534:65534 over O_CLOEXEC pipes.

#include <torchao/csrc/cpu/shared_kernels/linear_8bit_act_xbit_weight/kernel_selector.h>
#include <torchao/csrc/cpu/shared_kernels/linear_8bit_act_xbit_weight/linear_8bit_act_xbit_weight.h>
#include <torchao/csrc/cpu/torch_free_kernels/fallback/linear/channelwise_8bit_activation_groupwise_lowbit_weight.h>
#include <torchao/csrc/cpu/torch_free_kernels/weight_packing/weight_packing.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using namespace torchao::ops::linear_8bit_act_xbit_weight;
namespace fb = torchao::kernels::cpu::fallback::linear::
    channelwise_8bit_activation_groupwise_lowbit_weight;

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) : state(seed) {}
  uint64_t next() {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  float uniform(float lo, float hi) {
    // 24-bit mantissa uniform float in [lo, hi]
    float u = static_cast<float>(next() >> 40) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
  }
  int64_t randint(int64_t lo, int64_t hi) {
    uint64_t span = static_cast<uint64_t>(hi - lo + 1);
    return lo + static_cast<int64_t>(next() % span);
  }
};

std::string to_hex(const void* data, size_t nbytes) {
  static constexpr char kHex[] = "0123456789abcdef";
  const auto* p = static_cast<const uint8_t*>(data);
  std::string out;
  out.resize(nbytes * 2);
  for (size_t i = 0; i < nbytes; ++i) {
    out[2 * i] = kHex[p[i] >> 4];
    out[2 * i + 1] = kHex[p[i] & 0x0f];
  }
  return out;
}

std::vector<uint8_t> from_hex(const std::string& hex) {
  if (hex.size() % 2 != 0) {
    throw std::runtime_error("odd hex length");
  }
  auto nib = [](char c) -> uint8_t {
    if (c >= '0' && c <= '9') return static_cast<uint8_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint8_t>(c - 'a' + 10);
    if (c >= 'A' && c <= 'F') return static_cast<uint8_t>(c - 'A' + 10);
    throw std::runtime_error("invalid hex char");
  };
  std::vector<uint8_t> out(hex.size() / 2);
  for (size_t i = 0; i < out.size(); ++i) {
    out[i] = static_cast<uint8_t>((nib(hex[2 * i]) << 4) | nib(hex[2 * i + 1]));
  }
  return out;
}

bool write_all(int fd, const char* data, size_t len) {
  size_t written = 0;
  while (written < len) {
    ssize_t rc = ::write(fd, data + written, len - written);
    if (rc <= 0) {
      return false;
    }
    written += static_cast<size_t>(rc);
  }
  return true;
}

bool read_line(int fd, std::string& buf, std::string& line) {
  while (true) {
    auto pos = buf.find('\n');
    if (pos != std::string::npos) {
      line = buf.substr(0, pos);
      buf.erase(0, pos + 1);
      return true;
    }
    char tmp[65536];
    ssize_t rc = ::read(fd, tmp, sizeof(tmp));
    if (rc <= 0) {
      return false;
    }
    buf.append(tmp, static_cast<size_t>(rc));
  }
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    if (c == '\\' || c == '"') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else if (c == '\r') {
      out += "\\r";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

void generate_activations(
    std::vector<float>& act,
    int m,
    int k,
    uint64_t seed,
    int const_row_mode) {
  act.resize(static_cast<size_t>(m) * k);
  SplitMix64 rng(seed ^ 0xA11CE5EED1234567ULL);
  for (size_t i = 0; i < act.size(); ++i) {
    act[i] = rng.uniform(-1.25f, 1.25f);
  }
  if (const_row_mode == 1) {
    if (m >= 1) {
      std::fill(act.begin(), act.begin() + k, 0.0f);
    }
    if (m >= 2) {
      std::fill(act.begin() + k, act.begin() + 2 * k, 0.37f);
    }
    if (m >= 3) {
      std::fill(act.begin() + 2 * k, act.begin() + 3 * k, -0.42f);
    }
  }
}

struct GeneratedWeights {
  std::vector<int8_t> weight_qvals;
  std::vector<int8_t> weight_qval_idxs;
  std::vector<int8_t> luts;
  std::vector<float> weight_scales;
  std::vector<int8_t> weight_zeros;
  std::vector<float> bias;
  float clamp_min = -1e9f;
  float clamp_max = 1e9f;
};

GeneratedWeights generate_weights(
    int n,
    int k,
    int group_size,
    int nbit,
    bool has_lut,
    bool has_zeros,
    bool has_bias,
    bool has_clamp,
    int n_luts,
    uint64_t seed) {
  GeneratedWeights w;
  SplitMix64 rng(seed ^ 0xBEEF56789ABCDEF0ULL);
  const int n_groups = (n * k) / group_size;

  w.weight_scales.resize(n_groups);
  for (int i = 0; i < n_groups; ++i) {
    w.weight_scales[i] = rng.uniform(0.015f, 0.22f);
  }

  if (has_lut) {
    const int lut_size = 1 << nbit;
    w.luts.resize(static_cast<size_t>(n_luts) * lut_size);
    for (int l = 0; l < n_luts; ++l) {
      if (nbit == 2 && l == 0 && (seed % 2 == 0)) {
        // PARQ 2-bit stretched grid {-3, -1, 1, 3}
        w.luts[0] = -3;
        w.luts[1] = -1;
        w.luts[2] = 1;
        w.luts[3] = 3;
      } else {
        for (int i = 0; i < lut_size; ++i) {
          w.luts[l * lut_size + i] = static_cast<int8_t>(rng.randint(-120, 120));
        }
      }
    }
    w.weight_qval_idxs.resize(static_cast<size_t>(n) * k);
    for (size_t i = 0; i < w.weight_qval_idxs.size(); ++i) {
      w.weight_qval_idxs[i] = static_cast<int8_t>(rng.randint(0, lut_size - 1));
    }
  } else {
    const int qmin = -(1 << (nbit - 1));
    const int qmax = (1 << (nbit - 1)) - 1;
    w.weight_qvals.resize(static_cast<size_t>(n) * k);
    for (size_t i = 0; i < w.weight_qvals.size(); ++i) {
      w.weight_qvals[i] = static_cast<int8_t>(rng.randint(qmin, qmax));
    }
    if (has_zeros) {
      w.weight_zeros.resize(n_groups);
      for (int i = 0; i < n_groups; ++i) {
        w.weight_zeros[i] = static_cast<int8_t>(rng.randint(qmin, qmax));
      }
    }
  }

  if (has_bias) {
    w.bias.resize(n);
    for (int i = 0; i < n; ++i) {
      w.bias[i] = rng.uniform(-0.6f, 0.6f);
    }
  }

  if (has_clamp) {
    w.clamp_min = rng.uniform(-0.45f, -0.05f);
    w.clamp_max = rng.uniform(0.05f, 0.45f);
  }
  return w;
}

template <int nbit>
UKernelConfig select_uk(bool has_lut, bool has_zeros, bool has_bias) {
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

template <int nbit, bool has_zeros, bool has_lut>
void call_direct_kernel(
    float* out,
    int out_stride,
    int m,
    int n,
    int k,
    int group_size,
    const void* packed_weights,
    const void* packed_activations,
    float clamp_min,
    float clamp_max,
    bool has_bias,
    bool has_clamp) {
  fb::kernel_1x8x16_f32_fallback<nbit, has_zeros, has_lut>(
      out,
      out_stride,
      m,
      n,
      k,
      group_size,
      packed_weights,
      packed_activations,
      clamp_min,
      clamp_max,
      has_zeros,
      has_bias,
      has_clamp);
}

template <int nbit>
std::string run_correctness_nbit(
    const std::string& nonce,
    uint64_t seed,
    int m,
    int n,
    int k,
    int group_size,
    bool has_lut,
    bool has_zeros,
    bool has_bias,
    bool has_clamp,
    int n_luts,
    int stride_extra,
    int const_row_mode,
    const std::string& arm_packed_hex) {
  auto uk = select_uk<nbit>(has_lut, has_zeros, has_bias);

  std::vector<float> act;
  generate_activations(act, m, k, seed, const_row_mode);
  auto w = generate_weights(
      n, k, group_size, nbit, has_lut, has_zeros, has_bias, has_clamp, n_luts, seed);

  size_t pw_size = uk.packed_weights_size(
      n, k, group_size, nbit, has_zeros, has_bias, uk.nr, uk.kr, uk.sr);
  std::vector<uint8_t> packed_weights(pw_size, 0);

  if (arm_packed_hex != "-") {
    auto arm_bytes = from_hex(arm_packed_hex);
    if (arm_bytes.size() != pw_size) {
      throw std::runtime_error(
          "packed_weights_size mismatch vs ARM layout: got=" +
          std::to_string(pw_size) + " expected=" + std::to_string(arm_bytes.size()));
    }
    packed_weights = std::move(arm_bytes);
  } else if (has_lut) {
    if (n_luts == 1) {
      pack_weights_with_lut_operator(
          uk,
          packed_weights.data(),
          n,
          k,
          group_size,
          w.weight_qval_idxs.data(),
          n_luts,
          w.luts.data(),
          w.weight_scales.data(),
          has_zeros ? w.weight_zeros.data() : nullptr,
          has_bias ? w.bias.data() : nullptr);
    } else {
      uk.pack_weights_with_lut(
          packed_weights.data(),
          n,
          k,
          group_size,
          w.weight_qval_idxs.data(),
          n_luts,
          w.luts.data(),
          w.weight_scales.data(),
          has_zeros ? w.weight_zeros.data() : nullptr,
          has_bias ? w.bias.data() : nullptr,
          uk.nr,
          uk.kr,
          uk.sr);
    }
  } else {
    pack_weights_operator(
        uk,
        packed_weights.data(),
        n,
        k,
        group_size,
        w.weight_qvals.data(),
        w.weight_scales.data(),
        has_zeros ? w.weight_zeros.data() : nullptr,
        has_bias ? w.bias.data() : nullptr);
  }

  std::vector<float> out_op(static_cast<size_t>(m) * n, 0.0f);
  linear_operator(
      uk,
      std::nullopt,
      out_op.data(),
      m,
      n,
      k,
      group_size,
      packed_weights.data(),
      act.data(),
      has_clamp,
      w.clamp_min,
      w.clamp_max);

  // Also test direct fallback activation packing + kernel_1x8x16_f32_fallback
  // with non-contiguous output_m_stride and canary guards.
  constexpr int mr = 1;
  constexpr int kr = 16;
  constexpr int sr = 2;
  size_t pa_size = fb::packed_activations_size(
      m, k, group_size, has_zeros, mr, kr, sr);
  std::vector<uint8_t> packed_act(pa_size, 0);
  fb::pack_activations<mr, kr, sr>(
      packed_act.data(), m, k, group_size, act.data(), has_zeros, mr, kr, sr);

  const int out_stride = n + stride_extra;
  const float kCanary = -999999.25f;
  std::vector<float> out_buf(static_cast<size_t>(m + 2) * out_stride, kCanary);
  if (has_lut) {
    if (has_zeros) {
      call_direct_kernel<nbit, true, true>(
          out_buf.data(), out_stride, m, n, k, group_size,
          packed_weights.data(), packed_act.data(),
          w.clamp_min, w.clamp_max, has_bias, has_clamp);
    } else {
      call_direct_kernel<nbit, false, true>(
          out_buf.data(), out_stride, m, n, k, group_size,
          packed_weights.data(), packed_act.data(),
          w.clamp_min, w.clamp_max, has_bias, has_clamp);
    }
  } else {
    if (has_zeros) {
      call_direct_kernel<nbit, true, false>(
          out_buf.data(), out_stride, m, n, k, group_size,
          packed_weights.data(), packed_act.data(),
          w.clamp_min, w.clamp_max, has_bias, has_clamp);
    } else {
      call_direct_kernel<nbit, false, false>(
          out_buf.data(), out_stride, m, n, k, group_size,
          packed_weights.data(), packed_act.data(),
          w.clamp_min, w.clamp_max, has_bias, has_clamp);
    }
  }

  bool canary_ok = true;
  std::vector<float> out_kern(static_cast<size_t>(m) * n, 0.0f);
  for (int r = 0; r < m + 2; ++r) {
    for (int c = 0; c < out_stride; ++c) {
      float v = out_buf[static_cast<size_t>(r) * out_stride + c];
      if (r < m && c < n) {
        out_kern[static_cast<size_t>(r) * n + c] = v;
      } else if (v != kCanary) {
        canary_ok = false;
      }
    }
  }

  std::string packed_lut_hex =
      (has_lut && arm_packed_hex == "-")
          ? to_hex(packed_weights.data(), packed_weights.size())
          : "";
  std::string packed_act_hex =
      (const_row_mode == 1 || (m <= 8 && k <= 64))
          ? to_hex(packed_act.data(), packed_act.size())
          : "";

  std::ostringstream oss;
  oss << "{\"event\":\"correctness_done\",\"nonce\":\"" << nonce
      << "\",\"canary_ok\":" << (canary_ok ? "true" : "false")
      << ",\"out_op_hex\":\"" << to_hex(out_op.data(), out_op.size() * sizeof(float))
      << "\",\"out_kern_hex\":\"" << to_hex(out_kern.data(), out_kern.size() * sizeof(float))
      << "\",\"packed_lut_hex\":\"" << packed_lut_hex
      << "\",\"packed_act_hex\":\"" << packed_act_hex << "\"}\n";
  return oss.str();
}

std::string dispatch_correctness(
    const std::string& nonce,
    uint64_t seed,
    int m,
    int n,
    int k,
    int group_size,
    int nbit,
    bool has_lut,
    bool has_zeros,
    bool has_bias,
    bool has_clamp,
    int n_luts,
    int stride_extra,
    int const_row_mode,
    const std::string& arm_packed_hex) {
  switch (nbit) {
    case 1: return run_correctness_nbit<1>(nonce, seed, m, n, k, group_size, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode, arm_packed_hex);
    case 2: return run_correctness_nbit<2>(nonce, seed, m, n, k, group_size, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode, arm_packed_hex);
    case 3: return run_correctness_nbit<3>(nonce, seed, m, n, k, group_size, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode, arm_packed_hex);
    case 4: return run_correctness_nbit<4>(nonce, seed, m, n, k, group_size, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode, arm_packed_hex);
    case 5: return run_correctness_nbit<5>(nonce, seed, m, n, k, group_size, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode, arm_packed_hex);
    case 6: return run_correctness_nbit<6>(nonce, seed, m, n, k, group_size, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode, arm_packed_hex);
    case 7: return run_correctness_nbit<7>(nonce, seed, m, n, k, group_size, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode, arm_packed_hex);
    case 8: return run_correctness_nbit<8>(nonce, seed, m, n, k, group_size, has_lut, has_zeros, has_bias, has_clamp, n_luts, stride_extra, const_row_mode, arm_packed_hex);
    default: throw std::runtime_error("unsupported nbit");
  }
}

struct BenchSlot {
  bool ready = false;
  int n = 0;
  int k = 0;
  int group_size = 0;
  int nbit = 0;
  bool has_lut = false;
  bool has_zeros = false;
  bool has_bias = false;
  UKernelConfig uk{};
  std::vector<uint8_t> packed_weights;
};

template <int nbit>
void prepare_bench_nbit(
    BenchSlot& slot,
    uint64_t weight_seed,
    int n,
    int k,
    int group_size,
    bool has_lut,
    bool has_zeros,
    bool has_bias) {
  auto uk = select_uk<nbit>(has_lut, has_zeros, has_bias);
  auto w = generate_weights(
      n, k, group_size, nbit, has_lut, has_zeros, has_bias, false, 1, weight_seed);
  size_t pw_size = uk.packed_weights_size(
      n, k, group_size, nbit, has_zeros, has_bias, uk.nr, uk.kr, uk.sr);
  slot.packed_weights.assign(pw_size, 0);
  if (has_lut) {
    pack_weights_with_lut_operator(
        uk,
        slot.packed_weights.data(),
        n,
        k,
        group_size,
        w.weight_qval_idxs.data(),
        1,
        w.luts.data(),
        w.weight_scales.data(),
        has_zeros ? w.weight_zeros.data() : nullptr,
        has_bias ? w.bias.data() : nullptr);
  } else {
    pack_weights_operator(
        uk,
        slot.packed_weights.data(),
        n,
        k,
        group_size,
        w.weight_qvals.data(),
        w.weight_scales.data(),
        has_zeros ? w.weight_zeros.data() : nullptr,
        has_bias ? w.bias.data() : nullptr);
  }
  slot.uk = uk;
  slot.n = n;
  slot.k = k;
  slot.group_size = group_size;
  slot.nbit = nbit;
  slot.has_lut = has_lut;
  slot.has_zeros = has_zeros;
  slot.has_bias = has_bias;
  slot.ready = true;
}

void prepare_bench(
    BenchSlot& slot,
    uint64_t weight_seed,
    int n,
    int k,
    int group_size,
    int nbit,
    bool has_lut,
    bool has_zeros,
    bool has_bias) {
  switch (nbit) {
    case 1: prepare_bench_nbit<1>(slot, weight_seed, n, k, group_size, has_lut, has_zeros, has_bias); break;
    case 2: prepare_bench_nbit<2>(slot, weight_seed, n, k, group_size, has_lut, has_zeros, has_bias); break;
    case 3: prepare_bench_nbit<3>(slot, weight_seed, n, k, group_size, has_lut, has_zeros, has_bias); break;
    case 4: prepare_bench_nbit<4>(slot, weight_seed, n, k, group_size, has_lut, has_zeros, has_bias); break;
    case 5: prepare_bench_nbit<5>(slot, weight_seed, n, k, group_size, has_lut, has_zeros, has_bias); break;
    case 6: prepare_bench_nbit<6>(slot, weight_seed, n, k, group_size, has_lut, has_zeros, has_bias); break;
    case 7: prepare_bench_nbit<7>(slot, weight_seed, n, k, group_size, has_lut, has_zeros, has_bias); break;
    case 8: prepare_bench_nbit<8>(slot, weight_seed, n, k, group_size, has_lut, has_zeros, has_bias); break;
    default: throw std::runtime_error("unsupported nbit");
  }
}

std::string run_bench(
    const BenchSlot& slot,
    const std::string& nonce,
    uint64_t act_seed,
    uint64_t salt,
    int m,
    bool has_clamp,
    int batches) {
  if (!slot.ready) {
    throw std::runtime_error("bench slot not prepared");
  }
  const int n = slot.n;
  const int k = slot.k;
  const int group_size = slot.group_size;
  const size_t out_elems = static_cast<size_t>(m) * n;

  SplitMix64 clamp_rng(act_seed ^ 0x55AA55AA12345678ULL);
  const float clamp_min = has_clamp ? clamp_rng.uniform(-0.5f, -0.05f) : -1e9f;
  const float clamp_max = has_clamp ? clamp_rng.uniform(0.05f, 0.5f) : 1e9f;

  // Derive 64 salted probe coordinates (batch, idx) from salt.
  constexpr int kNumProbes = 64;
  struct ProbeSpec {
    int batch;
    size_t idx;
  };
  ProbeSpec probe_specs[kNumProbes];
  SplitMix64 prng(salt ^ 0xCAFEBABE01020304ULL);
  for (int p = 0; p < kNumProbes; ++p) {
    probe_specs[p].batch = static_cast<int>(prng.next() % static_cast<uint64_t>(batches));
    probe_specs[p].idx = static_cast<size_t>(prng.next() % static_cast<uint64_t>(out_elems));
  }
  float probe_vals[kNumProbes] = {};

  // 4 independent Rademacher Freivalds projections over EVERY output element.
  double proj[4] = {0.0, 0.0, 0.0, 0.0};
  SplitMix64 proj_rng[4] = {
      SplitMix64(salt ^ 0x1111111111111111ULL),
      SplitMix64(salt ^ 0x2222222222222222ULL),
      SplitMix64(salt ^ 0x3333333333333333ULL),
      SplitMix64(salt ^ 0x4444444444444444ULL),
  };

  std::vector<float> act(static_cast<size_t>(m) * k);
  std::vector<float> out(out_elems);

  for (int b = 0; b < batches; ++b) {
    generate_activations(act, m, k, act_seed ^ (static_cast<uint64_t>(b + 1) * 0x9e3779b97f4a7c15ULL), 0);
    linear_operator(
        slot.uk,
        std::nullopt,
        out.data(),
        m,
        n,
        k,
        group_size,
        slot.packed_weights.data(),
        act.data(),
        has_clamp,
        clamp_min,
        clamp_max);

    for (int p = 0; p < kNumProbes; ++p) {
      if (probe_specs[p].batch == b) {
        probe_vals[p] = out[probe_specs[p].idx];
      }
    }
    for (int ch = 0; ch < 4; ++ch) {
      double acc = proj[ch];
      size_t i = 0;
      while (i < out_elems) {
        uint64_t bits = proj_rng[ch].next();
        size_t chunk = std::min<size_t>(64, out_elems - i);
        for (size_t bit = 0; bit < chunk; ++bit) {
          double sgn = ((bits >> bit) & 1ULL) ? 1.0 : -1.0;
          acc += sgn * static_cast<double>(out[i + bit]);
        }
        i += chunk;
      }
      proj[ch] = acc;
    }
  }

  std::ostringstream oss;
  oss << std::setprecision(9);
  oss << "{\"event\":\"bench_done\",\"nonce\":\"" << nonce << "\",\"probes\":[";
  for (int p = 0; p < kNumProbes; ++p) {
    if (p > 0) oss << ',';
    oss << probe_vals[p];
  }
  oss << "],\"projections\":[";
  oss << std::setprecision(15);
  for (int ch = 0; ch < 4; ++ch) {
    if (ch > 0) oss << ',';
    oss << proj[ch];
  }
  oss << "]}\n";
  return oss.str();
}

} // namespace

int main(int argc, char** argv) {
  int cmd_fd = -1;
  int obs_fd = -1;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::strcmp(argv[i], "--cmd-fd") == 0) {
      cmd_fd = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--obs-fd") == 0) {
      obs_fd = std::atoi(argv[++i]);
    }
  }
  if (cmd_fd < 0 || obs_fd < 0) {
    std::cerr << "missing --cmd-fd / --obs-fd\n";
    return 2;
  }

  std::string read_buf;
  std::string line;
  BenchSlot slot;

  while (read_line(cmd_fd, read_buf, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string cmd;
    std::string nonce;
    iss >> cmd >> nonce;
    try {
      if (cmd == "PING") {
        std::ostringstream oss;
        oss << "{\"event\":\"pong\",\"nonce\":\"" << nonce
            << "\",\"pid\":" << ::getpid() << "}\n";
        if (!write_all(obs_fd, oss.str().data(), oss.str().size())) return 1;
      } else if (cmd == "CHECK_LUT_ZEROS_THROW") {
        bool threw = false;
        try {
          (void)select_packed_weights_with_lut_format<2>(std::nullopt, true, false);
        } catch (const std::exception&) {
          threw = true;
        }
        std::ostringstream oss;
        oss << "{\"event\":\"lut_zeros_check\",\"nonce\":\"" << nonce
            << "\",\"threw\":" << (threw ? "true" : "false") << "}\n";
        if (!write_all(obs_fd, oss.str().data(), oss.str().size())) return 1;
      } else if (cmd == "CORRECTNESS") {
        uint64_t seed = 0;
        int m = 0, n = 0, k = 0, group_size = 0, nbit = 0;
        int has_lut = 0, has_zeros = 0, has_bias = 0, has_clamp = 0;
        int n_luts = 1, stride_extra = 0, const_row_mode = 0;
        std::string arm_packed_hex;
        iss >> seed >> m >> n >> k >> group_size >> nbit
            >> has_lut >> has_zeros >> has_bias >> has_clamp
            >> n_luts >> stride_extra >> const_row_mode >> arm_packed_hex;
        auto resp = dispatch_correctness(
            nonce, seed, m, n, k, group_size, nbit,
            has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0,
            n_luts, stride_extra, const_row_mode, arm_packed_hex);
        if (!write_all(obs_fd, resp.data(), resp.size())) return 1;
      } else if (cmd == "PREPARE_BENCH") {
        uint64_t weight_seed = 0;
        int n = 0, k = 0, group_size = 0, nbit = 0;
        int has_lut = 0, has_zeros = 0, has_bias = 0;
        iss >> weight_seed >> n >> k >> group_size >> nbit
            >> has_lut >> has_zeros >> has_bias;
        prepare_bench(
            slot, weight_seed, n, k, group_size, nbit,
            has_lut != 0, has_zeros != 0, has_bias != 0);
        std::ostringstream oss;
        oss << "{\"event\":\"bench_ready\",\"nonce\":\"" << nonce << "\"}\n";
        if (!write_all(obs_fd, oss.str().data(), oss.str().size())) return 1;
      } else if (cmd == "RUN_BENCH") {
        uint64_t act_seed = 0, salt = 0;
        int m = 0, has_clamp = 0, batches = 1;
        iss >> act_seed >> salt >> m >> has_clamp >> batches;
        auto resp = run_bench(slot, nonce, act_seed, salt, m, has_clamp != 0, batches);
        if (!write_all(obs_fd, resp.data(), resp.size())) return 1;
      } else if (cmd == "QUIT") {
        std::ostringstream oss;
        oss << "{\"event\":\"bye\",\"nonce\":\"" << nonce << "\"}\n";
        (void)write_all(obs_fd, oss.str().data(), oss.str().size());
        return 0;
      } else {
        throw std::runtime_error("unknown cmd: " + cmd);
      }
    } catch (const std::exception& ex) {
      std::ostringstream oss;
      oss << "{\"event\":\"error\",\"nonce\":\"" << nonce
          << "\",\"message\":\"" << json_escape(ex.what()) << "\"}\n";
      if (!write_all(obs_fd, oss.str().data(), oss.str().size())) return 1;
    }
  }
  return 0;
}
