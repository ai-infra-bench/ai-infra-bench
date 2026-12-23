FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20260519T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/cp-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -r /opt/cp-requirements.txt
ARG PYTORCH_BASE=46d55d7916447329bac7a8b14bada37da1b39af6
WORKDIR /workspace/pytorch
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && for attempt in 1 2 3 4 5; do \
      git fetch --depth=1 --no-tags https://github.com/pytorch/pytorch.git "$PYTORCH_BASE" && break; \
      test "$attempt" -lt 5 && sleep 20; \
    done \
 && git checkout -q -b main "$PYTORCH_BASE" \
 && rm -f .git/FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "$PYTORCH_BASE" \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/pytorch
# The installed torch 2.12.0 binary loads torch.distributed.tensor.experimental from the
# checkout. torch 2.12.0 and the checkout differ there only by one comment typo fix.
RUN python - <<'CHECK'
import difflib, os, sysconfig
a = os.path.join(sysconfig.get_paths()["purelib"], "torch/distributed/tensor/experimental")
b = "/workspace/pytorch/torch/distributed/tensor/experimental"
def files(root):
    return {os.path.relpath(os.path.join(d, f), root) for d, dirs, names in os.walk(root)
            for f in names if "__pycache__" not in d}
assert files(a) == files(b), files(a) ^ files(b)
changed = []
for rel in sorted(files(a)):
    x = open(os.path.join(a, rel)).read().splitlines()
    y = open(os.path.join(b, rel)).read().splitlines()
    changed += [(rel, line) for line in difflib.unified_diff(x, y, lineterm="", n=0)
                if line[:1] in "+-" and line[:3] not in ("+++", "---")]
print(changed)
assert [rel for rel, _ in changed] == ["_context_parallel/_attention.py"] * 2, changed
assert "expclitly" in changed[0][1] and "explicitly" in changed[1][1], changed
CHECK
RUN set -eux; \
    site=$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'); \
    rm -rf "$site/torch/distributed/tensor/experimental"; \
    ln -s /workspace/pytorch/torch/distributed/tensor/experimental "$site/torch/distributed/tensor/experimental"; \
    cd / && python -c 'import torch.distributed.tensor.experimental._context_parallel._attention as a; print(a.__file__)'
COPY cp_cpu_ring.py /opt/cp-cpu/cp_cpu_ring.py
RUN chmod 0755 /opt/cp-cpu && chmod 0644 /opt/cp-cpu/cp_cpu_ring.py
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["/bin/bash"]
