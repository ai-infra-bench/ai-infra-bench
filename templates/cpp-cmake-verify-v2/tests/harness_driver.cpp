// Observation-only C++17 driver speaking length-prefixed JSON frames over O_CLOEXEC FDs.
#include <arpa/inet.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/resource.h>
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

    std::vector<float> buf(static_cast<size_t>(elements), 0.0F);
    uint64_t state = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (size_t i = 0; i < buf.size(); ++i) {
      state = state * 6364136223846793005ULL + 1442695040888963407ULL;
      buf[i] = static_cast<float>((state >> 40) & 0xFFFFU) * 1e-4F;
    }
    // Replace with candidate C++ library invocation in concrete tasks.
    const uint64_t checksum = fnv1a_checksum(buf);

    struct rusage ru {};
    ::getrusage(RUSAGE_SELF, &ru);
    const uint64_t peak_rss_bytes = static_cast<uint64_t>(ru.ru_maxrss) * 1024ULL;

    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"run_nonce\":\"" << run_nonce
        << "\",\"round_nonce\":\"" << round_nonce
        << "\",\"checksum\":" << checksum
        << ",\"peak_rss_bytes\":" << peak_rss_bytes << "}";
    const std::string reply = oss.str();
    const uint32_t out_len = htonl(static_cast<uint32_t>(reply.size()));
    if (!write_exact(obs_fd, &out_len, sizeof(out_len)) ||
        !write_exact(obs_fd, reply.data(), reply.size())) {
      return 5;
    }
  }
  return 0;
}
