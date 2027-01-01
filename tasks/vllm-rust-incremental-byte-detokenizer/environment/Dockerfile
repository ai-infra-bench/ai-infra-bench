# syntax=docker/dockerfile:1
FROM rust:1.95.0-bookworm@sha256:6258907abe69656e41cd992e0b705cdcfabcbbe3db374f92ed2d47121282d4a1

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    RUSTUP_TOOLCHAIN=1.95.0 \
    CARGO_HOME=/home/agent/.cargo \
    PATH=/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    CARGO_BUILD_JOBS=4 \
    CARGO_PROFILE_DEV_DEBUG=0 \
    CARGO_PROFILE_TEST_DEBUG=0 \
    CARGO_INCREMENTAL=0 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN printf 'Acquire::Retries "5";\n' > /etc/apt/apt.conf.d/80retries \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates git pkg-config procps \
      python3 python3-pip ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -s /bin/bash -u 1000 agent

RUN <<'INSTALL_EOF'
set -eu
cat > /tmp/requirements.lock <<'REQUIREMENTS_EOF'
# Locked Python tooling dependencies for vllm-rust-incremental-byte-detokenizer.
# Resolved for CPython 3.11 (linux/amd64) with upload date <= 2026-12-17T11:28:24Z.
typing-extensions==4.12.2 \
    --hash=sha256:04e5ca0351e0f3f85c6853954072df659d0d13fac324d0072316b67d7794700d \
    --hash=sha256:1a7ead55c7e559dd4dee8856e3a88b41225abfe1ce8df57b7c13915fe121ffb8
REQUIREMENTS_EOF
pip3 install --break-system-packages --no-cache-dir --require-hashes --no-deps -r /tmp/requirements.lock
rm -f /tmp/requirements.lock
chmod -R go-w /usr/local/lib/python3.11/dist-packages /usr/lib/python3/dist-packages
INSTALL_EOF

WORKDIR /workspace/vllm

ARG VLLM_BASE=778527c5c04e4f0a69cd4760296a33ce92c48db9
ARG VLLM_TREE=ed56fb112c772e083c93d5fb26c24777762cd192

RUN set -eu \
 && TOOLCHAIN_DIR="$(find /usr/local/rustup/toolchains -mindepth 1 -maxdepth 1 -type d | LC_ALL=C sort)" \
 && test "$(printf '%s\n' "$TOOLCHAIN_DIR" | wc -l)" -eq 1 \
 && TOOLCHAIN_NAME="$(basename "$TOOLCHAIN_DIR")" \
 && case "$TOOLCHAIN_NAME" in 1.95.0-*) ;; *) echo "unexpected toolchain: $TOOLCHAIN_NAME" >&2; exit 1 ;; esac \
 && git init -q \
 && git config core.logAllRefUpdates false \
 && git config http.version HTTP/1.1 \
 && git remote add origin https://github.com/vllm-project/vllm.git \
 && git fetch --no-tags origin "$VLLM_BASE" \
 && git checkout -q -b main "$VLLM_BASE" \
 && git remote remove origin \
 && rm -rf .git/logs && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && test ! -e .git/shallow \
 && test "$(git rev-parse --is-shallow-repository)" = "false" \
 && test "$(git rev-parse HEAD)" = "$VLLM_BASE" \
 && test "$(git rev-parse 'HEAD^{tree}')" = "$VLLM_TREE" \
 && test -z "$(git remote)" \
 && test -z "$(git rev-list --all --not "$VLLM_BASE")" \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)" \
 && echo 'e5f6ed1a92224db0fbf73e47f9ac3e38e1627e2621dae39ad7dc6f01f466a67f  rust/Cargo.lock' | sha256sum -c - \
 && mkdir -p /opt/cargo-vendor /tmp/cargo-build-home \
 && RUSTUP_HOME=/usr/local/rustup RUSTUP_TOOLCHAIN="$TOOLCHAIN_NAME" \
      RUSTC="$TOOLCHAIN_DIR/bin/rustc" CARGO_HOME=/tmp/cargo-build-home \
      "$TOOLCHAIN_DIR/bin/cargo" vendor --locked --manifest-path rust/Cargo.toml /opt/cargo-vendor > /opt/cargo-vendor.config.toml \
 && rm -rf /tmp/cargo-build-home

RUN <<'PREWARM_EOF'
set -eu
TOOLCHAIN_DIR="$(find /usr/local/rustup/toolchains -mindepth 1 -maxdepth 1 -type d | LC_ALL=C sort)"
test "$(printf '%s\n' "$TOOLCHAIN_DIR" | wc -l)" -eq 1
TOOLCHAIN_NAME="$(basename "$TOOLCHAIN_DIR")"
case "$TOOLCHAIN_NAME" in 1.95.0-*) ;; *) echo "unexpected toolchain: $TOOLCHAIN_NAME" >&2; exit 1 ;; esac

mkdir -p /opt/vllm-baseline /opt/vllm-tokenizer-target /tmp/cargo-prewarm-home
cp /opt/cargo-vendor.config.toml /tmp/cargo-prewarm-home/config.toml

# Prewarm unit tests (--lib --release), library build (--release), and example release build
# using the exact pinned 1.95.0 toolchain so all verifier builds reuse /opt/vllm-tokenizer-target.
env -i \
  PATH="$TOOLCHAIN_DIR/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  HOME=/tmp/cargo-prewarm-home \
  TMPDIR=/tmp \
  RUSTUP_HOME=/usr/local/rustup \
  RUSTUP_TOOLCHAIN="$TOOLCHAIN_NAME" \
  RUSTC="$TOOLCHAIN_DIR/bin/rustc" \
  CARGO_HOME=/tmp/cargo-prewarm-home \
  CARGO_TARGET_DIR=/opt/vllm-tokenizer-target \
  CARGO_BUILD_JOBS=4 \
  CARGO_INCREMENTAL=0 \
  CARGO_NET_OFFLINE=true \
  "$TOOLCHAIN_DIR/bin/cargo" test --release --locked --offline --no-run \
    --manifest-path rust/Cargo.toml \
    -p vllm-tokenizer --lib

env -i \
  PATH="$TOOLCHAIN_DIR/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  HOME=/tmp/cargo-prewarm-home \
  TMPDIR=/tmp \
  RUSTUP_HOME=/usr/local/rustup \
  RUSTUP_TOOLCHAIN="$TOOLCHAIN_NAME" \
  RUSTC="$TOOLCHAIN_DIR/bin/rustc" \
  CARGO_HOME=/tmp/cargo-prewarm-home \
  CARGO_TARGET_DIR=/opt/vllm-tokenizer-target \
  CARGO_BUILD_JOBS=4 \
  CARGO_INCREMENTAL=0 \
  CARGO_NET_OFFLINE=true \
  "$TOOLCHAIN_DIR/bin/cargo" build --release --locked --offline \
    --manifest-path rust/Cargo.toml \
    -p vllm-tokenizer

mkdir -p rust/src/tokenizer/examples
printf 'fn main() {}\n' > rust/src/tokenizer/examples/_prewarm_noop.rs
env -i \
  PATH="$TOOLCHAIN_DIR/bin:/usr/sbin:/usr/bin:/sbin:/bin" \
  HOME=/tmp/cargo-prewarm-home \
  TMPDIR=/tmp \
  RUSTUP_HOME=/usr/local/rustup \
  RUSTUP_TOOLCHAIN="$TOOLCHAIN_NAME" \
  RUSTC="$TOOLCHAIN_DIR/bin/rustc" \
  CARGO_HOME=/tmp/cargo-prewarm-home \
  CARGO_TARGET_DIR=/opt/vllm-tokenizer-target \
  CARGO_BUILD_JOBS=4 \
  CARGO_INCREMENTAL=0 \
  CARGO_NET_OFFLINE=true \
  "$TOOLCHAIN_DIR/bin/cargo" build --release --locked --offline \
    --manifest-path rust/Cargo.toml \
    -p vllm-tokenizer --example _prewarm_noop
rm -rf rust/src/tokenizer/examples \
  /opt/vllm-tokenizer-target/release/examples/_prewarm_noop* \
  /opt/vllm-tokenizer-target/release/deps/vllm_tokenizer-* \
  /opt/vllm-tokenizer-target/release/deps/libvllm_tokenizer* \
  /tmp/cargo-prewarm-home
test -z "$(git status --porcelain)"
test "$(find /usr/local/rustup/toolchains -mindepth 1 -maxdepth 1 -type d | wc -l)" -eq 1

cp -a rust /opt/vllm-baseline/rust
(cd /opt/vllm-baseline/rust \
  && find . -type f \( -name 'Cargo.toml' -o -name 'Cargo.lock' -o -name 'build.rs' \) \
     | LC_ALL=C sort | xargs sha256sum) > /opt/vllm-baseline/manifests.sha256

# Lock down /usr/local/cargo and /usr/local/rustup against agent tampering and emit a
# root-owned SHA-256 manifest of the pinned toolchain bin/, lib/, and /usr/local/cargo/bin/.
chown -R root:root /usr/local/cargo /usr/local/rustup
chmod -R a+rX,go-w /usr/local/cargo /usr/local/rustup
chmod go-w /opt /usr/local /usr/local/bin /usr/local/sbin

/usr/bin/python3 -I -B - "$TOOLCHAIN_DIR" "$TOOLCHAIN_NAME" <<'MANIFEST_EOF'
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

toolchain_dir = Path(sys.argv[1])
toolchain_name = sys.argv[2]
cargo_bin = toolchain_dir / "bin" / "cargo"
rustc_bin = toolchain_dir / "bin" / "rustc"
rustc_vv = subprocess.check_output([str(rustc_bin), "-Vv"], text=True).strip()

hashed_dirs = [
    str(toolchain_dir / "bin"),
    str(toolchain_dir / "lib"),
    "/usr/local/cargo/bin",
]
files = {}
symlinks = {}
for root_str in hashed_dirs:
    root = Path(root_str)
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in list(dirnames):
            p = Path(dirpath) / name
            st = p.lstat()
            if stat.S_ISLNK(st.st_mode):
                symlinks[str(p)] = os.readlink(p)
                dirnames.remove(name)
        for name in filenames:
            p = Path(dirpath) / name
            st = p.lstat()
            if stat.S_ISLNK(st.st_mode):
                symlinks[str(p)] = os.readlink(p)
            elif stat.S_ISREG(st.st_mode):
                with p.open("rb") as fh:
                    files[str(p)] = hashlib.file_digest(fh, "sha256").hexdigest()
            else:
                raise RuntimeError(f"unsupported toolchain entry: {p}")

payload = {
    "schema_version": 1,
    "rustup_home": "/usr/local/rustup",
    "cargo_root": "/usr/local/cargo",
    "toolchain_name": toolchain_name,
    "toolchain_dir": str(toolchain_dir),
    "cargo_bin": str(cargo_bin),
    "rustc_bin": str(rustc_bin),
    "rustc_vv": rustc_vv,
    "hashed_dirs": hashed_dirs,
    "files": dict(sorted(files.items())),
    "symlinks": dict(sorted(symlinks.items())),
}
out = Path("/opt/vllm-rust-toolchain-manifest.json")
out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
MANIFEST_EOF
chown root:root /opt/vllm-rust-toolchain-manifest.json
chmod 0444 /opt/vllm-rust-toolchain-manifest.json

mkdir -p /home/agent/.cargo
cp /opt/cargo-vendor.config.toml /home/agent/.cargo/config.toml
chown -R agent:agent /workspace/vllm /home/agent/.cargo
chmod -R a+rX,go-w /opt/cargo-vendor /opt/cargo-vendor.config.toml /opt/vllm-tokenizer-target
chmod -R u+rX,go-rwx /opt/vllm-baseline
PREWARM_EOF

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
