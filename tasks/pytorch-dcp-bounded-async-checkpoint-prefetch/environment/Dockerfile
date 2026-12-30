FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep libgomp1 util-linux && rm -rf /var/lib/apt/lists/* && useradd -m -s /bin/bash agent
COPY lock/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /opt/requirements.txt && pip check
WORKDIR /workspace/pytorch
RUN git init -q && git remote add origin https://github.com/pytorch/pytorch.git && \
    git sparse-checkout set --no-cone '/torch/distributed/checkpoint/' '/test/distributed/checkpoint/' '/.gitignore' '/LICENSE' '/CONTRIBUTING.md' && \
    git fetch --no-tags --depth=2 origin f9f211bf0b1b9c766c16a10b1997ff1435449221 && \
    git checkout --detach FETCH_HEAD && git remote remove origin && rm -rf .git/logs && \
    fsck_out="$(git fsck --full --no-reflogs --unreachable --no-progress 2>&1)" && \
    test -z "$fsck_out" && chown -R agent:agent . && \
    site=/usr/local/lib/python3.12/site-packages/torch/distributed/checkpoint && rm -rf "$site" && ln -s "$PWD/torch/distributed/checkpoint" "$site" && \
    python -c 'import torch.distributed.checkpoint as d; print(d.__file__)'
CMD ["/bin/bash"]
