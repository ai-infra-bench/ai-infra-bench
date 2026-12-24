FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:2140e699b3beaf7f96a0081fd9c9406bc3832b435cdb60dfa2d261f7d2f34a1c
RUN python -m pip uninstall -y torchao && python -I -c "import importlib.util; assert importlib.util.find_spec('torchao') is None"
RUN useradd --create-home --shell /bin/bash agent
WORKDIR /workspace/ao
RUN git init . && git fetch --no-tags --depth=24 https://github.com/pytorch/ao.git 3e2683f61744f8de603b58414ce5ef837eb593d9 && \
    git checkout --detach FETCH_HEAD && rm -f .git/FETCH_HEAD && \
    git reflog expire --expire=now --all && chown -R agent:agent /workspace/ao
RUN rm -rf .git/logs
ENV PYTHONPATH=/workspace/ao PYTHONUNBUFFERED=1
