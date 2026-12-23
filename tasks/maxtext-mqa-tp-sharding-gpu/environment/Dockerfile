FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261208T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/maxtext-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /opt/maxtext-requirements.txt \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages
WORKDIR /workspace/maxtext
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/AI-Hypercomputer/maxtext.git d1e8468d668491206a3ab43945f20c19bfe2258f \
 && git checkout -q -b main d1e8468d668491206a3ab43945f20c19bfe2258f \
 && rm -f .git/FETCH_HEAD \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/maxtext
ENV PYTHONPATH=/workspace/maxtext/src:/workspace/maxtext
ENV PYTHONDONTWRITEBYTECODE=1
ENV DECOUPLE_GCLOUD=TRUE
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
CMD ["/bin/bash"]
