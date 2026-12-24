FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get -o Acquire::Retries=5 update \
    && apt-get -o Acquire::Retries=5 install -y --no-install-recommends git ripgrep libgomp1 util-linux \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -s /bin/bash agent
COPY lock/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /opt/requirements.txt \
    && pip check \
    && chmod -R go-w /usr/local/lib/python3.12/site-packages
WORKDIR /workspace/pytorch
RUN git init -q && git remote add origin https://github.com/pytorch/pytorch.git && \
    git sparse-checkout set --no-cone '/torch/_inductor/' '/torch/utils/_sympy/' '/.gitignore' '/LICENSE' '/CONTRIBUTING.md' && \
    for i in 1 2 3 4 5; do git fetch --no-tags --depth=1 origin 9b4b6a2b4a95ae3340b80c8067aa55f3c6fc75a0 && break || { echo "git fetch attempt $i failed, retrying..."; sleep $((i * 5)); }; done && \
    git checkout --detach FETCH_HEAD && git remote remove origin && rm -rf .git/logs .git/FETCH_HEAD && \
    chown -R agent:agent . && \
    site=/usr/local/lib/python3.12/site-packages/torch/_inductor && rm -rf "$site" && ln -s "$PWD/torch/_inductor" "$site" && \
    sympy_site=/usr/local/lib/python3.12/site-packages/torch/utils/_sympy && rm -rf "$sympy_site" && ln -s "$PWD/torch/utils/_sympy" "$sympy_site" && \
    python -c 'import torch._inductor.config, torch._inductor.codegen.common, torch._inductor.codegen.simd, torch._inductor.codegen.triton, torch._inductor.dtype_propagation, torch._inductor.virtualized; print(torch._inductor.codegen.simd.__file__)'
USER agent
CMD ["sleep", "infinity"]
