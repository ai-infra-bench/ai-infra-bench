FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep g++ libgomp1 util-linux && rm -rf /var/lib/apt/lists/* && useradd -m -s /bin/bash agent
COPY lock/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /opt/requirements.txt && pip check && chmod -R go-w /usr/local/lib/python3.12/site-packages
WORKDIR /workspace/pytorch
RUN git init -q && git remote add origin https://github.com/pytorch/pytorch.git && \
    git sparse-checkout set --no-cone '/torch/_inductor/' '/torch/utils/_sympy/' '/test/inductor/' '/.gitignore' '/LICENSE' '/CONTRIBUTING.md' && \
    git fetch --no-tags --depth=1 origin e9a8da1f758e157bbbb32a5f474882819626a0c4 && \
    git checkout --detach FETCH_HEAD && git remote remove origin && rm -rf .git/logs .git/FETCH_HEAD && \
    chown -R agent:agent . && \
    site=/usr/local/lib/python3.12/site-packages/torch/_inductor && rm -rf "$site" && ln -s "$PWD/torch/_inductor" "$site" && \
    sympy_site=/usr/local/lib/python3.12/site-packages/torch/utils/_sympy && rm -rf "$sympy_site" && ln -s "$PWD/torch/utils/_sympy" "$sympy_site" && \
    TORCHINDUCTOR_CACHE_DIR=/tmp/inductor-smoke python -c 'import torch; import torch._inductor.graph, torch._inductor.lowering, torch._inductor.subgraph_lowering; f = torch.compile(lambda x: x + x.shape[0], dynamic=True, fullgraph=True); y = f(torch.ones(5)); assert torch.equal(y, torch.full((5,), 6.0)); print(torch._inductor.lowering.__file__)' && \
    rm -rf /tmp/inductor-smoke
USER agent
CMD ["sleep", "infinity"]
