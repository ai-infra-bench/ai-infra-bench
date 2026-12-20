FROM public.ecr.aws/docker/library/python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af
RUN rm -f /etc/apt/sources.list.d/debian.sources \
 && printf 'deb [check-valid-until=no] http://snapshot.debian.org/archive/debian/20260901T000000Z bookworm main\n' > /etc/apt/sources.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates git ripgrep procps util-linux \
 && rm -rf /var/lib/apt/lists/*
COPY lock/requirements.txt /opt/torchtitan-requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /opt/torchtitan-requirements.txt
WORKDIR /workspace/torchtitan
RUN git init -q \
 && git config core.logAllRefUpdates false \
 && git fetch --depth=1 --no-tags https://github.com/pytorch/torchtitan.git 7e6c10618f9698208eeec4841c0da64610b55094 \
 && git checkout -q -b main 7e6c10618f9698208eeec4841c0da64610b55094 \
 && rm -f .git/FETCH_HEAD \
 && test -z "$(git remote)" \
 && test -z "$(git status --porcelain)" \
 && test -z "$(git fsck --full --no-reflogs --unreachable 2>/dev/null)" \
 && test "$(git rev-list --all --count)" = 1 \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/torchtitan
ENV PYTHONPATH=/workspace/torchtitan
ENV PYTHONDONTWRITEBYTECODE=1
USER agent
CMD ["/bin/bash"]
