FROM nvcr.io/nvidia/pytorch:26.03-py3@sha256:3c90e38f5ec51e51d1c73bd7eb3d83674a254f451147c5cadc4344314258a112
COPY lock/requirements.txt /opt/fa4/requirements.txt
RUN python -m pip uninstall -y nvidia-cutlass-dsl && python -m pip install --no-cache-dir --no-deps --require-hashes -r /opt/fa4/requirements.txt
RUN useradd --create-home --shell /bin/bash agent && mkdir -p /workspace && chown agent:agent /workspace
WORKDIR /workspace/flash-attention
RUN git init . && git remote add origin https://github.com/Dao-AILab/flash-attention.git && \
    git fetch --no-tags --depth=32 origin 3a7694c04748e3ba1cd954eb5dfdfd4b6646a234 && git checkout --detach FETCH_HEAD && \
    git remote remove origin && chown -R agent:agent /workspace/flash-attention
ENV PYTHONPATH=/workspace/flash-attention
ENV PYTHONUNBUFFERED=1
