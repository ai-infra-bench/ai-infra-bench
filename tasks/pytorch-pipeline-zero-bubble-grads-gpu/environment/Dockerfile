FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
ARG PYTORCH_BASE=58a8f5918aba2d5aa23f24b3ae131b53e1357e50
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20260522T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/pipeline-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps \
      --extra-index-url https://download.pytorch.org/whl/cu126 \
      -r /opt/pipeline-requirements.txt
WORKDIR /workspace/pytorch
# The PyTorch checkout at the base commit (one commit, no remote). Its
# torch/distributed/pipelining package is what the installed torch imports.
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/pytorch/pytorch.git "$PYTORCH_BASE" \
 && git checkout -q -b main "$PYTORCH_BASE" \
 && rm -f .git/FETCH_HEAD .git/ORIG_HEAD \
 && rm -rf .git/logs \
 && test "$(git rev-parse HEAD)" = "$PYTORCH_BASE" \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test "$(git rev-list --all --count)" = 1 \
 && test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"
RUN set -eux; \
    sp="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    rm -rf "$sp/torch/distributed/pipelining"; \
    ln -s /workspace/pytorch/torch/distributed/pipelining "$sp/torch/distributed/pipelining"; \
    cd / && python -I -B -c 'import os, torch, torch.distributed.pipelining as p; assert os.path.realpath(p.__file__) == "/workspace/pytorch/torch/distributed/pipelining/__init__.py", p.__file__; assert torch.version.cuda and "sm_80" in torch._C._cuda_getArchFlags().split(), (torch.version.cuda, torch._C._cuda_getArchFlags()); assert torch.distributed.is_nccl_available()'; \
    cd /workspace/pytorch; \
    test -z "$(git status --porcelain --ignored -- torch/distributed/pipelining)"; \
    chown -R root:root "$sp"; \
    chmod -R go-w "$sp"; \
    useradd --create-home --shell /bin/bash agent; \
    chown -R agent:agent /workspace/pytorch
ENV PYTHONDONTWRITEBYTECODE=1
CMD ["/bin/bash"]
