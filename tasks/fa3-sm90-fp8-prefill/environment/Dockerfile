FROM nvcr.io/nvidia/pytorch:26.03-py3@sha256:3c90e38f5ec51e51d1c73bd7eb3d83674a254f451147c5cadc4344314258a112
RUN useradd --create-home --shell /bin/bash agent && mkdir -p /opt/fa3 /workspace
WORKDIR /workspace/flash-attention
RUN git init . && git fetch --no-tags --depth=24 https://github.com/vllm-project/flash-attention.git f5bc33cfc02c744d24a2e9d50e6db656de40611c && \
    git checkout --detach FETCH_HEAD && rm -f .git/FETCH_HEAD && git reflog expire --expire=now --all && \
    git init csrc/cutlass && git -C csrc/cutlass fetch --depth=1 --no-tags https://github.com/NVIDIA/cutlass.git 62750a2b75c802660e4894434dc55e839f322277 && \
    git -C csrc/cutlass checkout --detach FETCH_HEAD && rm -f csrc/cutlass/.git/FETCH_HEAD && \
    git -C csrc/cutlass reflog expire --expire=now --all && \
    chown -R agent:agent /workspace/flash-attention
COPY build.py /opt/fa3/build.py
RUN python -I /opt/fa3/build.py . /tmp/fa3-build && \
    mkdir /opt/fa3/original && cp /tmp/fa3-build/flash_attn_3_cuda.so /opt/fa3/original/ && \
    rm -rf /tmp/fa3-build && chmod -R go-w /opt/fa3
RUN rm -rf .git/logs csrc/cutlass/.git/logs
ENV PYTHONUNBUFFERED=1
