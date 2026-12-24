FROM nvcr.io/nvidia/pytorch:26.03-py3@sha256:3c90e38f5ec51e51d1c73bd7eb3d83674a254f451147c5cadc4344314258a112
RUN useradd --create-home --shell /bin/bash agent
WORKDIR /workspace/Muon
RUN git init . && git fetch --no-tags --depth=24 https://github.com/KellerJordan/Muon.git f98f1cacc0263b04290753e32be8d498c1efc806 && \
    git checkout --detach FETCH_HEAD && rm -f .git/FETCH_HEAD && \
    git reflog expire --expire=now --all && chown -R agent:agent /workspace/Muon
RUN rm -rf .git/logs
ENV PYTHONPATH=/workspace/Muon PYTHONUNBUFFERED=1
