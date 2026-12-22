FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20261112T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/tokamax-requirements.txt
RUN pip install --no-cache-dir --require-hashes --no-deps -r /opt/tokamax-requirements.txt \
 && chmod -R go-w /usr/local/lib/python3.12/site-packages
WORKDIR /workspace/tokamax
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/openxla/tokamax.git b248938b64e3b469595305b3b37812498d46621d \
 && git checkout -q -b main b248938b64e3b469595305b3b37812498d46621d \
 && rm -f .git/FETCH_HEAD \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/tokamax
ENV PYTHONPATH=/workspace/tokamax
ENV PYTHONDONTWRITEBYTECODE=1
ENV JAX_PLATFORMS=cpu
CMD ["/bin/bash"]
