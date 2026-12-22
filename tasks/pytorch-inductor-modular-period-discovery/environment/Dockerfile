FROM python:3.12.13-slim-bookworm@sha256:4766d8b510c428e595d74b9cc5bbb2fae8e26316fffb4adc89908d79aacd58a2
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep libgomp1 util-linux && rm -rf /var/lib/apt/lists/* && useradd -m -s /bin/bash agent
COPY lock/requirements.txt /opt/requirements.txt
RUN pip install --no-cache-dir --require-hashes -r /opt/requirements.txt && pip check && chmod -R go-w /usr/local/lib/python3.12/site-packages
WORKDIR /workspace/pytorch
RUN git init -q && git remote add origin https://github.com/pytorch/pytorch.git && \
    git sparse-checkout set --no-cone '/torch/_inductor/' '/torch/utils/' '/torch/_utils.py' '/test/inductor/' '/.gitignore' '/LICENSE' '/CONTRIBUTING.md' && \
    git fetch --no-tags --depth=1 origin a8c2571b657d2450e47c7292348ab579f1cbb5dc && \
    git checkout --detach FETCH_HEAD && git remote remove origin && rm -rf .git/logs .git/FETCH_HEAD && \
    chown -R agent:agent . && \
    site=/usr/local/lib/python3.12/site-packages/torch/_inductor && rm -rf "$site" && ln -s "$PWD/torch/_inductor" "$site" && \
    sympy_site=/usr/local/lib/python3.12/site-packages/torch/utils/_sympy && rm -rf "$sympy_site" && ln -s "$PWD/torch/utils/_sympy" "$sympy_site" && \
    ln -sf "$PWD/torch/_utils.py" /usr/local/lib/python3.12/site-packages/torch/_utils.py && \
    for f in "$PWD"/torch/utils/*.py; do ln -sf "$f" "/usr/local/lib/python3.12/site-packages/torch/utils/$(basename "$f")"; done && \
    python -c 'import torch._inductor.codegen.block_analysis as m; import torch._inductor.codegen.simd; import torch._inductor.codegen.triton; import torch._inductor.sizevars; from torch.utils._sympy.functions import _is_integer, safe_gcd; print(m.__file__)'
USER agent
CMD ["sleep", "infinity"]
