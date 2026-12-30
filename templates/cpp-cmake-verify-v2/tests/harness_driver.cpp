// Observation-only C++17 driver speaking length-prefixed JSON frames over O_CLOEXEC FDs.
// Returns raw computed float32 bit samples and checksum ONLY (zero self-reported metrics).
#include <arpa/inet.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

bool read_exact(int fd, void* buf, size_t n) {
  auto* dst = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < n) {
    ssize_t r = ::read(fd, dst + got, n - got);
    if (r <= 0) {
      return false;
    }
    got += static_cast<size_t>(r);
  }
  return true;
}

bool write_exact(int fd, const void* buf, size_t n) {
  const auto* src = static_cast<const uint8_t*>(buf);
  size_t sent = 0;
  while (sent < n) {
    ssize_t w = ::write(fd, src + sent, n - sent);
    if (w <= 0) {
      return false;
    }
    sent += static_cast<size_t>(w);
  }
  return true;
}

std::string extract_json_string(const std::string& json, const std::string& key) {
  const std::string pat = "\"" + key + "\":\"";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) return "";
  pos += pat.size();
  size_t end = json.find('"', pos);
  if (end == std::string::npos) return "";
  return json.substr(pos, end - pos);
}

uint64_t extract_json_u64(const std::string& json, const std::string& key, uint64_t fallback) {
  const std::string pat = "\"" + key + "\":";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) return fallback;
  pos += pat.size();
  return std::strtoull(json.c_str() + pos, nullptr, 10);
}

std::vector<size_t> extract_json_index_array(const std::string& json, const std::string& key) {
  std::vector<size_t> out;
  const std::string pat = "\"" + key + "\":[";
  size_t pos = json.find(pat);
  if (pos == std::string::npos) return out;
  pos += pat.size();
  size_t end = json.find(']', pos);
  if (end == std::string::npos) return out;
  std::string body = json.substr(pos, end - pos);
  const char* cur = body.c_str();
  while (*cur != '\0') {
    while (*cur == ' ' || *cur == ',') ++cur;
    if (*cur == '\0') break;
    char* next = nullptr;
    unsigned long long val = std::strtoull(cur, &next, 10);
    if (next == cur) break;
    out.push_back(static_cast<size_t>(val));
    cur = next;
  }
  return out;
}

inline uint64_t splitmix64(uint64_t x) {
  uint64_t z = x + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

uint64_t fnv1a_checksum(const std::vector<float>& data) {
  uint64_t h = 14695981039346656037ULL;
  for (float v : data) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    h ^= bits;
    h *= 1099511628211ULL;
  }
  return h;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    return 2;
  }
  const int cmd_fd = std::atoi(argv[1]);
  const int obs_fd = std::atoi(argv[2]);

  while (true) {
    uint32_t net_len = 0;
    if (!read_exact(cmd_fd, &net_len, sizeof(net_len))) {
      break;
    }
    const uint32_t frame_len = ntohl(net_len);
    if (frame_len == 0 || frame_len > (16U * 1024U * 1024U)) {
      return 3;
    }
    std::string body(frame_len, '\0');
    if (!read_exact(cmd_fd, body.data(), frame_len)) {
      return 4;
    }
    const std::string op = extract_json_string(body, "op");
    if (op == "shutdown") {
      break;
    }
    const std::string run_nonce = extract_json_string(body, "run_nonce");
    const std::string round_nonce = extract_json_string(body, "round_nonce");
    const uint64_t elements = extract_json_u64(body, "elements", 1024);
    const uint64_t seed = extract_json_u64(body, "seed", 1);
    const std::vector<size_t> sample_indices = extract_json_index_array(body, "sample_indices");

    std::vector<float> buf(static_cast<size_t>(elements), 0.0F);
    for (size_t i = 0; i < buf.size(); ++i) {
      const uint64_t h = splitmix64(seed + static_cast<uint64_t>(i));
      // Exact dyadic scaling (1/65536) guarantees bit-exact IEEE-754 float32 parity.
      const float x = static_cast<float>((h >> 40) & 0xFFFFU) * (1.0F / 65536.0F);
      // Replace with candidate C++ library invocation in concrete tasks.
      buf[i] = x * 1.5F + 0.25F;
    }
    const uint64_t checksum = fnv1a_checksum(buf);

    std::ostringstream oss;
    oss << "{\"run_nonce\":\"" << run_nonce
        << "\",\"round_nonce\":\"" << round_nonce
        << "\",\"checksum\":" << checksum
        << ",\"sample_bits\":[";
    for (size_t k = 0; k < sample_indices.size(); ++k) {
      if (k > 0) oss << ',';
      uint32_t bits = 0;
      if (sample_indices[k] < buf.size()) {
        std::memcpy(&bits, &buf[sample_indices[k]], sizeof(bits));
      }
      oss << bits;
    }
    oss << "]}";
    const std::string reply = oss.str();
    const uint32_t out_len = htonl(static_cast<uint32_t>(reply.size()));
    if (!write_exact(obs_fd, &out_len, sizeof(out_len)) ||
        !write_exact(obs_fd, reply.data(), reply.size())) {
      return 5;
    }
  }
  return 0;
}
