FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates python3 cmake ninja-build build-essential openssh-client && rm -rf /var/lib/apt/lists/*
RUN git init /workspace/llama.cpp \
    && git -C /workspace/llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git -C /workspace/llama.cpp fetch --depth=1 origin 26c4f74c721af944961d61e71f27a9ad41021027 \
    && git -C /workspace/llama.cpp checkout --detach FETCH_HEAD \
    && git -C /workspace/llama.cpp remote remove origin \
    && rm -rf /workspace/llama.cpp/.git/logs \
    && rm -f /workspace/llama.cpp/.git/FETCH_HEAD /workspace/llama.cpp/.git/ORIG_HEAD \
    && git -C /workspace/llama.cpp reflog expire --expire=now --all \
    && git -C /workspace/llama.cpp gc --prune=now
RUN useradd --create-home --uid 1000 agent && chown -R agent:agent /workspace
WORKDIR /workspace/llama.cpp
USER agent

CMD ["sleep", "infinity"]
