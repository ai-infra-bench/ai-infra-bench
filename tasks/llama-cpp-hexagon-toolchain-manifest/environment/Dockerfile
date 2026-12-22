FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates python3 cmake ninja-build build-essential openssh-client && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/ggml-org/llama.cpp.git /workspace/llama.cpp && cd /workspace/llama.cpp && git checkout 26c4f74c721af944961d61e71f27a9ad41021027 && git config --global --add safe.directory /workspace/llama.cpp
RUN useradd --create-home --uid 1000 agent && chown -R agent:agent /workspace
WORKDIR /workspace/llama.cpp
USER agent
