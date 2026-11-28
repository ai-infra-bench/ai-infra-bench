# ARM64 CPU development environment. All source comes from the fixed Base.
FROM --platform=linux/arm64 python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d AS system
ENV DEBIAN_FRONTEND=noninteractive PIP_DISABLE_PIP_VERSION_CHECK=1
# Immutable snapshot pins transitive system/compiler dependencies as well.
RUN rm /etc/apt/sources.list.d/debian.sources \
 && printf '%s\n' \
      'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261128T000000Z bookworm main' \
      'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/20261128T000000Z bookworm-security main' \
      > /etc/apt/sources.list \
 && apt-get -o Acquire::Retries=3 update \
 && apt-get install -y --no-install-recommends \
      git=1:2.39.5-0+deb12u3 build-essential=12.9 ripgrep=13.0.0-4+b2 \
      ca-certificates=20250419~deb12u2 libgomp1=12.2.0-14+deb12u1 pkg-config=1.8.1-1 \
 && rm -rf /var/lib/apt/lists/*

FROM system AS source
# Fetch only the pinned commit and 63 generations of ancestors, never a branch
# tip or tags. Do not copy the curator's research clone into any image layer.
RUN mkdir -p /src/sglang \
 && git -C /src/sglang init -q \
 && git -C /src/sglang config core.logAllRefUpdates false \
 && git -C /src/sglang remote add origin https://github.com/sgl-project/sglang.git \
 && git -C /src/sglang fetch --depth=64 --no-tags origin 2800baa29705614c459de217df489b11d13da70b \
 && git -C /src/sglang checkout -q -b main 2800baa29705614c459de217df489b11d13da70b \
 && git -C /src/sglang remote remove origin \
 && rm -rf /src/sglang/.git/logs \
 && rm -f /src/sglang/.git/FETCH_HEAD /src/sglang/.git/ORIG_HEAD \
 && test "$(git -C /src/sglang rev-parse HEAD)" = 2800baa29705614c459de217df489b11d13da70b \
 && test "$(git -C /src/sglang rev-list --all --count)" -gt 1 \
 && test -z "$(git -C /src/sglang fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)" \
 && test -z "$(git -C /src/sglang status --porcelain)"

FROM system AS dependencies
COPY lock/requirements.txt /tmp/requirements.txt
# No unpinned build isolation: this environment installs hashed binary wheels.
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir --only-binary=:all: --require-hashes -r /tmp/requirements.txt \
 && /opt/venv/bin/pip check \
 && rm /tmp/requirements.txt

FROM system AS runtime
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/workspace/sglang/python \
    SGLANG_USE_CPU_ENGINE=0 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    PIP_NO_INDEX=1 UV_OFFLINE=1 \
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
    HOME=/home/agent
RUN groupadd --gid 1000 agent \
 && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash agent \
 && passwd -l root \
 && mkdir -p /workspace /logs/agent /logs/verifier /logs/artifacts \
 && chown agent:agent /workspace /logs/agent /logs/artifacts \
 && chmod 0755 /logs /logs/verifier \
 && test ! -e /usr/bin/sudo
COPY --from=dependencies /opt/venv /opt/venv
COPY --from=source --chown=agent:agent /src/sglang /workspace/sglang
# Immutable Base snapshot for the independent performance comparison. This
# contains only public Base source, never the task tests or reference solution.
RUN git -C /workspace/sglang -c safe.directory=/workspace/sglang archive \
      --format=tar --output=/opt/sglang-base.tar 2800baa29705614c459de217df489b11d13da70b \
 && chown root:root /opt/sglang-base.tar \
 && chmod 0444 /opt/sglang-base.tar \
 && chmod -R go-w /opt/venv \
 && git config --system --add safe.directory /workspace/sglang
WORKDIR /workspace/sglang
# Harbor explicitly runs the solver as agent and verifier as root. Root is the
# service default so its setup/upload lifecycle can create protected /tests.
USER root
ENTRYPOINT []
CMD ["sleep", "infinity"]
