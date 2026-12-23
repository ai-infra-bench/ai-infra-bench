FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends git ripgrep libgomp1 util-linux g++ && rm -rf /var/lib/apt/lists/* && useradd -m -s /bin/bash agent
COPY lock/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /opt/requirements.txt && pip check && chmod -R go-w /usr/local/lib/python3.12/site-packages
WORKDIR /workspace/pytorch
RUN git init -q && git remote add origin https://github.com/pytorch/pytorch.git && \
    git sparse-checkout set --no-cone '/torch/_inductor/' '/test/inductor/' '/.gitignore' '/LICENSE' '/CONTRIBUTING.md' && \
    fetched=0; for i in 1 2 3 4 5; do if git fetch --no-tags --depth=1 origin de46fbb8532d712ea79ad3826b19715e8e494892; then fetched=1; break; fi; sleep $((i * 15)); done && test "$fetched" -eq 1 && \
    git checkout --detach FETCH_HEAD && git remote remove origin && rm -rf .git/logs .git/FETCH_HEAD && \
    chown -R agent:agent . && \
    site=/usr/local/lib/python3.12/site-packages/torch/_inductor && rm -rf "$site" && ln -s "$PWD/torch/_inductor" "$site" && \
    python -c 'import torch._inductor.fx_passes.post_grad, torch._inductor.fx_passes.reinplace; print(torch._inductor.fx_passes.reinplace.__file__)'
USER agent
CMD ["sleep", "infinity"]
