// Trusted self-contained C++20 reference and compiler-vectorizable scalar
// baseline worker. Compiles with ZERO headers from /workspace/ao using the
// exact same -std=c++20 -O3 -mavx2 -mfma flags as candidate code, and runs
// under UID 65533:65533 over O_CLOEXEC pipes.

#include <algorithm>
#include <array>
#include <cfenv>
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

bool write_all(int fd, const char* data, size_t len) {
  size_t written = 0;
  while (written < len) {
    ssize_t rc = ::write(fd, data + written, len - written);
    if (rc <= 0) return false;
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
    if (rc <= 0) return false;
    buf.append(tmp, static_cast<size_t>(rc));
  }
}

bool read_exact_bytes(int fd, std::string& buf, uint8_t* dst, size_t nbytes) {
  size_t got = 0;
  if (!buf.empty()) {
    size_t take = std::min(buf.size(), nbytes);
    std::memcpy(dst, buf.data(), take);
    buf.erase(0, take);
    got += take;
  }
  while (got < nbytes) {
    ssize_t rc = ::read(fd, dst + got, nbytes - got);
    if (rc <= 0) return false;
    got += static_cast<size_t>(rc);
  }
  return true;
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

void compute_clamp_bounds(
    uint64_t seed, int k, int nbit, bool has_lut, bool has_clamp,
    float& clamp_min, float& clamp_max) {
  if (!has_clamp) {
    clamp_min = -1e9f;
    clamp_max = 1e9f;
    return;
  }
  SplitMix64 crng(seed ^ 0x55AA55AA12345678ULL);
  const float w_std = has_lut
      ? ((nbit == 2 && (seed % 2 == 0)) ? 2.236f : 69.0f)
      : (static_cast<float>(1 << (nbit - 1)) * 0.58f);
  const float sigma = std::max(0.5f, 0.085f * std::sqrt(static_cast<float>(k)) * w_std);
  clamp_min = -sigma * crng.uniform(0.75f, 1.15f);
  clamp_max = +sigma * crng.uniform(0.75f, 1.15f);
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
    if (m >= 1) std::fill(act.begin(), act.begin() + k, 0.0f);
    if (m >= 2) std::fill(act.begin() + k, act.begin() + 2 * k, 0.37f);
    if (m >= 3) std::fill(act.begin() + 2 * k, act.begin() + 3 * k, -0.42f);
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

  compute_clamp_bounds(seed, k, nbit, has_lut, has_clamp, w.clamp_min, w.clamp_max);
  return w;
}

// ---------- Independent ARM NEON / ExecuTorch bit-packing ----------

void ref_interleave_8x16_sr2(uint8_t* dst, const uint8_t* src) {
  int pos = 0;
  for (int s = 0; s < 2; ++s) {
    for (int col = 0; col < 8; ++col) {
      std::memcpy(dst + pos, src + col * 16 + s * 8, 8);
      pos += 8;
    }
  }
}

void ref_deinterleave_8x16_sr2(int8_t* dst, const int8_t* src) {
  int pos = 0;
  for (int s = 0; s < 2; ++s) {
    for (int col = 0; col < 8; ++col) {
      std::memcpy(dst + col * 16 + s * 8, src + pos, 8);
      pos += 8;
    }
  }
}

void ref_pack_128_uint(int nbit, uint8_t* p, const uint8_t* u) {
  if (nbit == 1) {
    for (int i = 0; i < 16; ++i) {
      p[i] = static_cast<uint8_t>(
          (u[i + 0] << 7) | (u[i + 16] << 6) | (u[i + 32] << 5) |
          (u[i + 48] << 4) | (u[i + 64] << 3) | (u[i + 80] << 2) |
          (u[i + 96] << 1) | u[i + 112]);
    }
  } else if (nbit == 2) {
    for (int h = 0; h < 2; ++h) {
      const uint8_t* uh = u + h * 64;
      uint8_t* ph = p + h * 16;
      for (int i = 0; i < 16; ++i) {
        ph[i] = static_cast<uint8_t>(
            (uh[i + 0] << 6) | (uh[i + 16] << 4) | (uh[i + 32] << 2) | uh[i + 48]);
      }
    }
  } else if (nbit == 3) {
    for (int i = 0; i < 16; ++i) {
      uint8_t u0 = u[i + 0], u1 = u[i + 16], u2 = u[i + 32], u3 = u[i + 48];
      uint8_t u4 = u[i + 64], u5 = u[i + 80], u6 = u[i + 96], u7 = u[i + 112];
      p[i] = static_cast<uint8_t>(((u6 & 0x03) << 6) | ((u0 & 0x07) << 3) | u1);
      p[i + 16] = static_cast<uint8_t>(((u7 & 0x03) << 6) | ((u2 & 0x07) << 3) | u3);
      p[i + 32] = static_cast<uint8_t>(
          ((u6 & 0x04) << 5) | ((u7 & 0x04) << 4) | ((u4 & 0x07) << 3) | u5);
    }
  } else if (nbit == 4) {
    for (int q = 0; q < 4; ++q) {
      const uint8_t* uq = u + q * 32;
      uint8_t* pq = p + q * 16;
      for (int i = 0; i < 16; ++i) {
        pq[i] = static_cast<uint8_t>(((uq[i + 16] & 0x0f) << 4) | uq[i]);
      }
    }
  } else if (nbit == 5) {
    for (int i = 0; i < 16; ++i) {
      p[i] = static_cast<uint8_t>(u[i] | ((u[i + 16] & 0x1f) << 5));
      p[i + 16] = static_cast<uint8_t>(u[i + 32] | ((u[i + 48] & 0x1f) << 5));
      p[i + 32] = static_cast<uint8_t>(u[i + 64] | ((u[i + 80] & 0x1f) << 5));
      p[i + 48] = static_cast<uint8_t>(u[i + 96] | ((u[i + 112] & 0x1f) << 5));
      p[i + 64] = static_cast<uint8_t>(
          (u[i + 16] >> 3) | ((u[i + 48] >> 3) << 2) |
          ((u[i + 80] >> 3) << 4) | ((u[i + 112] >> 3) << 6));
    }
  } else if (nbit == 6) {
    for (int h = 0; h < 2; ++h) {
      const uint8_t* uh = u + h * 64;
      uint8_t* ph = p + h * 48;
      for (int i = 0; i < 16; ++i) {
        uint8_t u3 = uh[i + 48];
        ph[i] = static_cast<uint8_t>(uh[i] | ((u3 & 0x03) << 6));
        ph[i + 16] = static_cast<uint8_t>(uh[i + 16] | ((u3 & 0x0c) << 4));
        ph[i + 32] = static_cast<uint8_t>(uh[i + 32] | ((u3 & 0x30) << 2));
      }
    }
  } else if (nbit == 7) {
    for (int j = 0; j < 16; ++j) {
      uint8_t u7 = u[112 + j] & 0x7f;
      for (int i = 0; i < 7; ++i) {
        p[i * 16 + j] = static_cast<uint8_t>((u[i * 16 + j] & 0x7f) | (((u7 >> i) & 1) << 7));
      }
    }
  } else if (nbit == 8) {
    std::memcpy(p, u, 128);
  }
}

void ref_unpack_128_uint(int nbit, uint8_t* u, const uint8_t* p) {
  if (nbit == 1) {
    for (int i = 0; i < 16; ++i) {
      uint8_t b = p[i];
      for (int s = 0; s < 8; ++s) u[i + s * 16] = (b >> (7 - s)) & 1;
    }
  } else if (nbit == 2) {
    for (int h = 0; h < 2; ++h) {
      const uint8_t* ph = p + h * 16;
      uint8_t* uh = u + h * 64;
      for (int i = 0; i < 16; ++i) {
        uint8_t b = ph[i];
        uh[i + 0] = (b >> 6) & 3;
        uh[i + 16] = (b >> 4) & 3;
        uh[i + 32] = (b >> 2) & 3;
        uh[i + 48] = b & 3;
      }
    }
  } else if (nbit == 3) {
    for (int i = 0; i < 16; ++i) {
      uint8_t b0 = p[i], b1 = p[i + 16], b2 = p[i + 32];
      u[i + 0] = (b0 >> 3) & 7;
      u[i + 16] = b0 & 7;
      u[i + 32] = (b1 >> 3) & 7;
      u[i + 48] = b1 & 7;
      u[i + 64] = (b2 >> 3) & 7;
      u[i + 80] = b2 & 7;
      u[i + 96] = (b0 >> 6) | ((b2 >> 5) & 4);
      u[i + 112] = (b1 >> 6) | ((b2 >> 4) & 4);
    }
  } else if (nbit == 4) {
    for (int q = 0; q < 4; ++q) {
      const uint8_t* pq = p + q * 16;
      uint8_t* uq = u + q * 32;
      for (int i = 0; i < 16; ++i) {
        uq[i] = pq[i] & 0x0f;
        uq[i + 16] = pq[i] >> 4;
      }
    }
  } else if (nbit == 5) {
    for (int i = 0; i < 16; ++i) {
      uint8_t p0 = p[i], p1 = p[i + 16], p2 = p[i + 32], p3 = p[i + 48], p4 = p[i + 64];
      u[i + 0] = p0 & 0x1f;
      u[i + 16] = (p0 >> 5) | ((p4 & 0x03) << 3);
      u[i + 32] = p1 & 0x1f;
      u[i + 48] = (p1 >> 5) | ((p4 & 0x0c) << 1);
      u[i + 64] = p2 & 0x1f;
      u[i + 80] = (p2 >> 5) | ((p4 & 0x30) >> 1);
      u[i + 96] = p3 & 0x1f;
      u[i + 112] = (p3 >> 5) | ((p4 & 0xc0) >> 3);
    }
  } else if (nbit == 6) {
    for (int h = 0; h < 2; ++h) {
      const uint8_t* ph = p + h * 48;
      uint8_t* uh = u + h * 64;
      for (int i = 0; i < 16; ++i) {
        uint8_t p0 = ph[i], p1 = ph[i + 16], p2 = ph[i + 32];
        uh[i] = p0 & 0x3f;
        uh[i + 16] = p1 & 0x3f;
        uh[i + 32] = p2 & 0x3f;
        uh[i + 48] = ((p0 & 0xc0) >> 6) | ((p1 & 0xc0) >> 4) | ((p2 & 0xc0) >> 2);
      }
    }
  } else if (nbit == 7) {
    for (int j = 0; j < 16; ++j) {
      uint8_t u7 = 0;
      for (int i = 0; i < 7; ++i) {
        u[i * 16 + j] = p[i * 16 + j] & 0x7f;
        u7 |= static_cast<uint8_t>(((p[i * 16 + j] >> 7) & 1) << i);
      }
      u[112 + j] = u7;
    }
  } else if (nbit == 8) {
    std::memcpy(u, p, 128);
  }
}

void ref_row_scale_zero(float& scale, int& zero, const float* vals, int k) {
  float vmin = vals[0];
  float vmax = vals[0];
  for (int i = 1; i < k; ++i) {
    if (vals[i] < vmin) vmin = vals[i];
    if (vals[i] > vmax) vmax = vals[i];
  }
  if (vmin == vmax) {
    vmin = std::min(vmin, 0.0f);
    vmax = std::max(vmax, 0.0f);
    if (vmin == vmax) {
      scale = 1.0f;
      zero = 0;
      return;
    }
  }
  scale = (vmax - vmin) / 255.0f;
  zero = -128 - static_cast<int>(std::round(vmin / scale));
}

void ref_quantize_row(int8_t* dst, const float* src, int k, float scale, int8_t zero) {
  float inv = static_cast<float>(1.0 / (scale + 1e-16));
  float zf = static_cast<float>(zero);
  for (int i = 0; i < k; ++i) {
    int32_t q = static_cast<int32_t>(std::nearbyint(std::fma(src[i], inv, zf)));
    dst[i] = static_cast<int8_t>(std::max(-128, std::min(127, q)));
  }
}

std::vector<uint8_t> ref_pack_activations(
    const std::vector<float>& act, int m, int k, int group_size, bool has_zeros) {
  size_t row_sz = sizeof(float) + sizeof(int8_t) + static_cast<size_t>(k) +
      (has_zeros ? sizeof(int32_t) * static_cast<size_t>(k / group_size) : 0);
  std::vector<uint8_t> out(row_sz * m, 0);
  int prev_rm = std::fegetround();
  std::fesetround(FE_TONEAREST);
  uint8_t* p = out.data();
  for (int r = 0; r < m; ++r) {
    float scale = 1.0f;
    int zero = 0;
    ref_row_scale_zero(scale, zero, act.data() + static_cast<size_t>(r) * k, k);
    std::memcpy(p, &scale, sizeof(float));
    p += sizeof(float);
    int8_t z8 = static_cast<int8_t>(zero);
    *reinterpret_cast<int8_t*>(p) = z8;
    p += sizeof(int8_t);
    if (has_zeros) {
      for (int gi = 0; gi < k; gi += group_size) {
        auto* qv = reinterpret_cast<int8_t*>(p);
        ref_quantize_row(qv, act.data() + static_cast<size_t>(r) * k + gi, group_size, scale, z8);
        int32_t s = 0;
        for (int t = 0; t < group_size; ++t) s += qv[t];
        p += group_size;
        std::memcpy(p, &s, sizeof(int32_t));
        p += sizeof(int32_t);
      }
    } else {
      ref_quantize_row(
          reinterpret_cast<int8_t*>(p), act.data() + static_cast<size_t>(r) * k, k, scale, z8);
      p += k;
    }
  }
  std::fesetround(prev_rm);
  return out;
}

std::vector<uint8_t> ref_pack_weights(
    const GeneratedWeights& w,
    int n,
    int k,
    int group_size,
    int nbit,
    bool has_lut,
    bool has_zeros,
    bool has_bias,
    int n_luts) {
  constexpr int nr = 8;
  constexpr int kr = 16;
  const int n_pad = ((n + nr - 1) / nr) * nr;
  const int groups_per_k = k / group_size;
  size_t col_sz = static_cast<size_t>((k / 8) * nbit) +
      sizeof(float) * groups_per_k +
      sizeof(int32_t) * groups_per_k +
      (has_zeros ? sizeof(int32_t) * groups_per_k : 0) +
      (has_bias ? sizeof(float) : 0);
  size_t total_sz = col_sz * n_pad + (has_lut ? static_cast<size_t>(n_pad / nr) * 16 : 0);
  std::vector<uint8_t> out(total_sz, 0);
  uint8_t* ptr = out.data();

  const int lut_size = 1 << nbit;
  const int cols_per_lut = has_lut ? (n / n_luts) : n;
  const int chunk_bytes = 16 * nbit;
  const int8_t shift = (nbit < 8) ? static_cast<int8_t>(1 << (nbit - 1)) : 0;

  std::array<int8_t, 16> lut{};
  std::array<uint8_t, 128> buf{};
  std::array<uint8_t, 128> inter{};
  std::array<int32_t, 8> qsum{};

  for (int n_idx = 0; n_idx < n; n_idx += nr) {
    if (has_lut) {
      lut.fill(0);
      std::memcpy(lut.data(), w.luts.data() + (n_idx / cols_per_lut) * lut_size, lut_size);
      std::memcpy(ptr, lut.data(), 16);
      ptr += 16;
    }
    for (int g = 0; g < groups_per_k; ++g) {
      qsum.fill(0);
      int k_base = g * group_size;
      for (int ig = 0; ig < group_size; ig += kr) {
        buf.fill(0);
        for (int j = 0; j < nr; ++j) {
          if (n_idx + j < n) {
            if (has_lut) {
              const int8_t* idxs = w.weight_qval_idxs.data() + static_cast<size_t>(n_idx + j) * k + k_base + ig;
              for (int t = 0; t < kr; ++t) {
                uint8_t idx = static_cast<uint8_t>(idxs[t]);
                buf[j * kr + t] = idx;
                qsum[j] += lut[idx];
              }
            } else {
              const int8_t* qv = w.weight_qvals.data() + static_cast<size_t>(n_idx + j) * k + k_base + ig;
              for (int t = 0; t < kr; ++t) {
                qsum[j] += qv[t];
                buf[j * kr + t] = (nbit < 8)
                    ? static_cast<uint8_t>(qv[t] + shift)
                    : static_cast<uint8_t>(qv[t]);
              }
            }
          } else if (!has_lut && nbit < 8) {
            for (int t = 0; t < kr; ++t) buf[j * kr + t] = static_cast<uint8_t>(shift);
          }
        }
        ref_interleave_8x16_sr2(inter.data(), buf.data());
        ref_pack_128_uint(nbit, ptr, inter.data());
        ptr += chunk_bytes;
      }
      for (int j = 0; j < nr; ++j) {
        float sc = (n_idx + j < n) ? w.weight_scales[(n_idx + j) * groups_per_k + g] : 0.0f;
        std::memcpy(ptr, &sc, sizeof(float));
        ptr += sizeof(float);
      }
      for (int j = 0; j < nr; ++j) {
        std::memcpy(ptr, &qsum[j], sizeof(int32_t));
        ptr += sizeof(int32_t);
      }
      if (has_zeros) {
        for (int j = 0; j < nr; ++j) {
          int32_t zv = (n_idx + j < n) ? w.weight_zeros[(n_idx + j) * groups_per_k + g] : 0;
          std::memcpy(ptr, &zv, sizeof(int32_t));
          ptr += sizeof(int32_t);
        }
      }
    }
    if (has_bias) {
      for (int j = 0; j < nr; ++j) {
        float bv = (n_idx + j < n) ? w.bias[n_idx + j] : 0.0f;
        std::memcpy(ptr, &bv, sizeof(float));
        ptr += sizeof(float);
      }
    }
  }
  return out;
}

std::vector<float> ref_exact_linear(
    const std::vector<float>& act,
    const GeneratedWeights& w,
    int m,
    int n,
    int k,
    int group_size,
    int nbit,
    bool has_lut,
    bool has_zeros,
    bool has_bias,
    bool has_clamp,
    int n_luts) {
  int prev_rm = std::fegetround();
  std::fesetround(FE_TONEAREST);
  std::vector<float> act_scales(m);
  std::vector<int8_t> act_zeros(m);
  std::vector<int8_t> act_qvals(static_cast<size_t>(m) * k);
  for (int r = 0; r < m; ++r) {
    int z = 0;
    ref_row_scale_zero(act_scales[r], z, act.data() + static_cast<size_t>(r) * k, k);
    act_zeros[r] = static_cast<int8_t>(z);
    ref_quantize_row(
        act_qvals.data() + static_cast<size_t>(r) * k,
        act.data() + static_cast<size_t>(r) * k,
        k,
        act_scales[r],
        act_zeros[r]);
  }
  std::fesetround(prev_rm);

  const int groups_per_k = k / group_size;
  const int lut_size = 1 << nbit;
  const int cols_per_lut = has_lut ? (n / n_luts) : n;
  std::vector<float> out(static_cast<size_t>(m) * n, 0.0f);

  for (int r = 0; r < m; ++r) {
    const float as = act_scales[r];
    const int32_t az = act_zeros[r];
    const int8_t* aq = act_qvals.data() + static_cast<size_t>(r) * k;
    for (int col = 0; col < n; ++col) {
      double acc = 0.0;
      const int8_t* lut = has_lut ? (w.luts.data() + (col / cols_per_lut) * lut_size) : nullptr;
      for (int g = 0; g < groups_per_k; ++g) {
        const float ws = w.weight_scales[col * groups_per_k + g];
        const int32_t wz = has_zeros ? w.weight_zeros[col * groups_per_k + g] : 0;
        int64_t gdot = 0;
        int base = g * group_size;
        for (int t = 0; t < group_size; ++t) {
          int32_t wq = has_lut
              ? lut[static_cast<uint8_t>(w.weight_qval_idxs[static_cast<size_t>(col) * k + base + t])]
              : w.weight_qvals[static_cast<size_t>(col) * k + base + t];
          gdot += static_cast<int64_t>(aq[base + t] - az) * static_cast<int64_t>(wq - wz);
        }
        acc += static_cast<double>(as) * static_cast<double>(ws) * static_cast<double>(gdot);
      }
      if (has_bias) acc += static_cast<double>(w.bias[col]);
      float v = static_cast<float>(acc);
      if (has_clamp) v = std::min(std::max(v, w.clamp_min), w.clamp_max);
      out[static_cast<size_t>(r) * n + col] = v;
    }
  }
  return out;
}

// Straightforward 1-row-at-a-time (-O3 -mavx2 -mfma, compiler-vectorizable)
// dequantize-and-GEMM baseline consuming the exact ARM packed weight layout.
void baseline_packed_linear(
    float* out,
    int m,
    int n,
    int k,
    int group_size,
    int nbit,
    bool has_lut,
    bool has_zeros,
    bool has_bias,
    bool has_clamp,
    float clamp_min,
    float clamp_max,
    const uint8_t* packed_weights,
    const float* activations) {
  constexpr int nr = 8;
  const int groups_per_k = k / group_size;
  const int chunk_bytes = 16 * nbit;
  const int8_t shift = (nbit < 8) ? static_cast<int8_t>(1 << (nbit - 1)) : 0;

  int prev_rm = std::fegetround();
  std::fesetround(FE_TONEAREST);
  std::vector<int8_t> aq(k);
  std::array<int8_t, 16> lut{};
  std::array<uint8_t, 128> idxs{};
  std::array<int8_t, 128> vals{};
  std::array<int8_t, 128> wq{};
  std::array<float, 8> wscales{};
  std::array<int32_t, 8> wzeros{};
  std::array<float, 8> bvec{};
  std::vector<float> dq_act(k);

  for (int r = 0; r < m; ++r) {
    float as = 1.0f;
    int az_i = 0;
    ref_row_scale_zero(as, az_i, activations + static_cast<size_t>(r) * k, k);
    int8_t az = static_cast<int8_t>(az_i);
    ref_quantize_row(aq.data(), activations + static_cast<size_t>(r) * k, k, as, az);
    for (int t = 0; t < k; ++t) {
      dq_act[t] = as * static_cast<float>(static_cast<int32_t>(aq[t]) - static_cast<int32_t>(az));
    }

    const uint8_t* pw = packed_weights;
    for (int n_idx = 0; n_idx < n; n_idx += nr) {
      if (has_lut) {
        std::memcpy(lut.data(), pw, 16);
        pw += 16;
      }
      float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int g = 0; g < groups_per_k; ++g) {
        const uint8_t* g_chunks = pw;
        const size_t chunks_bytes = static_cast<size_t>(group_size / 16) * chunk_bytes;
        const uint8_t* meta = g_chunks + chunks_bytes;
        std::memcpy(wscales.data(), meta, sizeof(wscales));
        meta += sizeof(wscales);
        meta += sizeof(int32_t) * nr;
        if (has_zeros) {
          std::memcpy(wzeros.data(), meta, sizeof(wzeros));
          meta += sizeof(wzeros);
        } else {
          wzeros.fill(0);
        }
        pw = meta;

        const float* a_grp = dq_act.data() + g * group_size;
        const uint8_t* cp = g_chunks;
        for (int i = 0; i < group_size; i += 16) {
          ref_unpack_128_uint(nbit, idxs.data(), cp);
          cp += chunk_bytes;
          for (int q = 0; q < 128; ++q) {
            if (has_lut) {
              vals[q] = lut[idxs[q]];
            } else if (nbit < 8) {
              vals[q] = static_cast<int8_t>(idxs[q]) - shift;
            } else {
              vals[q] = static_cast<int8_t>(idxs[q]);
            }
          }
          ref_deinterleave_8x16_sr2(wq.data(), vals.data());
          for (int j = 0; j < nr; ++j) {
            float ws = wscales[j];
            float wz = static_cast<float>(wzeros[j]);
            const int8_t* wj = wq.data() + j * 16;
            float s = 0.0f;
            for (int t = 0; t < 16; ++t) {
              s += a_grp[i + t] * (ws * (static_cast<float>(wj[t]) - wz));
            }
            acc[j] += s;
          }
        }
      }
      if (has_bias) {
        std::memcpy(bvec.data(), pw, sizeof(bvec));
        pw += sizeof(bvec);
        for (int j = 0; j < nr; ++j) acc[j] += bvec[j];
      }
      int cols = std::min(nr, n - n_idx);
      float* out_r = out + static_cast<size_t>(r) * n + n_idx;
      for (int j = 0; j < cols; ++j) {
        float v = acc[j];
        if (has_clamp) v = std::min(std::max(v, clamp_min), clamp_max);
        out_r[j] = v;
      }
    }
  }
  std::fesetround(prev_rm);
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
  std::vector<uint8_t> foreign_pw;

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
      } else if (cmd == "CORRECTNESS") {
        uint64_t seed = 0;
        int m = 0, n = 0, k = 0, group_size = 0, nbit = 0;
        int has_lut = 0, has_zeros = 0, has_bias = 0, has_clamp = 0;
        int n_luts = 1, stride_extra = 0, const_row_mode = 0;
        std::string unused_hex;
        iss >> seed >> m >> n >> k >> group_size >> nbit
            >> has_lut >> has_zeros >> has_bias >> has_clamp
            >> n_luts >> stride_extra >> const_row_mode >> unused_hex;
        (void)stride_extra;

        std::vector<float> act;
        generate_activations(act, m, k, seed, const_row_mode);
        auto w = generate_weights(
            n, k, group_size, nbit, has_lut != 0, has_zeros != 0, has_bias != 0,
            has_clamp != 0, n_luts, seed);
        auto out_ref = ref_exact_linear(
            act, w, m, n, k, group_size, nbit, has_lut != 0, has_zeros != 0,
            has_bias != 0, has_clamp != 0, n_luts);

        std::string packed_lut_hex;
        if (has_lut != 0) {
          auto pw = ref_pack_weights(
              w, n, k, group_size, nbit, true, has_zeros != 0, has_bias != 0, n_luts);
          packed_lut_hex = to_hex(pw.data(), pw.size());
        }
        std::string packed_act_hex;
        if (const_row_mode == 1 || (m <= 8 && k <= 64)) {
          auto pa = ref_pack_activations(act, m, k, group_size, has_zeros != 0);
          packed_act_hex = to_hex(pa.data(), pa.size());
        }

        std::ostringstream oss;
        oss << "{\"event\":\"correctness_done\",\"nonce\":\"" << nonce
            << "\",\"out_ref_hex\":\"" << to_hex(out_ref.data(), out_ref.size() * sizeof(float))
            << "\",\"packed_lut_hex\":\"" << packed_lut_hex
            << "\",\"packed_act_hex\":\"" << packed_act_hex << "\"}\n";
        if (!write_all(obs_fd, oss.str().data(), oss.str().size())) return 1;
      } else if (cmd == "GEN_FOREIGN_WEIGHTS") {
        uint64_t weight_seed = 0;
        int n = 0, k = 0, group_size = 0, nbit = 0;
        int has_lut = 0, has_zeros = 0, has_bias = 0, n_mats = 1;
        iss >> weight_seed >> n >> k >> group_size >> nbit
            >> has_lut >> has_zeros >> has_bias >> n_mats;
        std::vector<uint8_t> all_pw;
        size_t pw_each = 0;
        for (int b = 0; b < n_mats; ++b) {
          uint64_t s = weight_seed ^ (static_cast<uint64_t>(b + 1) * 0xD1B54A32D192ED03ULL);
          auto w = generate_weights(
              n, k, group_size, nbit, has_lut != 0, has_zeros != 0, has_bias != 0,
              false, 1, s);
          auto pw = ref_pack_weights(
              w, n, k, group_size, nbit, has_lut != 0, has_zeros != 0, has_bias != 0, 1);
          pw_each = pw.size();
          all_pw.insert(all_pw.end(), pw.begin(), pw.end());
        }
        std::ostringstream oss;
        oss << "{\"event\":\"foreign_weights_ready\",\"nonce\":\"" << nonce
            << "\",\"pw_bytes_each\":" << pw_each
            << ",\"total_bytes\":" << all_pw.size() << "}\n";
        auto hdr = oss.str();
        if (!write_all(obs_fd, hdr.data(), hdr.size())) return 1;
        if (!all_pw.empty()) {
          if (!write_all(obs_fd, reinterpret_cast<const char*>(all_pw.data()), all_pw.size())) {
            return 1;
          }
        }
      } else if (cmd == "RUN_BENCH_FOREIGN") {
        uint64_t act_seed = 0, salt = 0;
        int m = 0, n = 0, k = 0, group_size = 0, nbit = 0;
        int has_lut = 0, has_zeros = 0, has_bias = 0, has_clamp = 0;
        int n_mats = 1;
        size_t pw_bytes_each = 0;
        iss >> act_seed >> salt >> m >> n >> k >> group_size >> nbit
            >> has_lut >> has_zeros >> has_bias >> has_clamp
            >> n_mats >> pw_bytes_each;
        const size_t total_pw = static_cast<size_t>(n_mats) * pw_bytes_each;
        foreign_pw.resize(total_pw);
        if (!read_exact_bytes(cmd_fd, read_buf, foreign_pw.data(), total_pw)) {
          return 1;
        }

        const size_t out_elems = static_cast<size_t>(m) * n;
        float clamp_min = -1e9f;
        float clamp_max = 1e9f;
        compute_clamp_bounds(act_seed, k, nbit, has_lut != 0, has_clamp != 0, clamp_min, clamp_max);

        constexpr int kNumProbes = 64;
        struct ProbeSpec {
          int batch;
          size_t idx;
        };
        ProbeSpec probe_specs[kNumProbes];
        SplitMix64 prng(salt ^ 0xCAFEBABE01020304ULL);
        for (int p = 0; p < kNumProbes; ++p) {
          probe_specs[p].batch = static_cast<int>(prng.next() % static_cast<uint64_t>(n_mats));
          probe_specs[p].idx = static_cast<size_t>(prng.next() % static_cast<uint64_t>(out_elems));
        }
        float probe_vals[kNumProbes] = {};

        double proj[4] = {0.0, 0.0, 0.0, 0.0};
        SplitMix64 proj_rng[4] = {
            SplitMix64(salt ^ 0x1111111111111111ULL),
            SplitMix64(salt ^ 0x2222222222222222ULL),
            SplitMix64(salt ^ 0x3333333333333333ULL),
            SplitMix64(salt ^ 0x4444444444444444ULL),
        };

        std::vector<float> act(static_cast<size_t>(m) * k);
        std::vector<float> out(out_elems);

        for (int b = 0; b < n_mats; ++b) {
          const uint8_t* pw_b = foreign_pw.data() + static_cast<size_t>(b) * pw_bytes_each;
          generate_activations(
              act, m, k,
              act_seed ^ (static_cast<uint64_t>(b + 1) * 0x9e3779b97f4a7c15ULL), 0);
          baseline_packed_linear(
              out.data(), m, n, k, group_size, nbit,
              has_lut != 0, has_zeros != 0, has_bias != 0, has_clamp != 0,
              clamp_min, clamp_max, pw_b, act.data());

          for (int p = 0; p < kNumProbes; ++p) {
            if (probe_specs[p].batch == b) probe_vals[p] = out[probe_specs[p].idx];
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
        if (!write_all(obs_fd, oss.str().data(), oss.str().size())) return 1;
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
