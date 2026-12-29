# syntax=docker/dockerfile:1

ARG TARGET_BASE_SHA=70c542a9002392a40add0e3f66c79f6991edfee4
ARG TARGET_DEPENDENCY_CUTOFF=2026-12-14T02:44:55Z
ARG TARGET_GIT_URL=https://github.com/volcengine/verl.git

######################### PINNED NON-SHALLOW SOURCE #########################
FROM alpine:3.20@sha256:d9e853e87e55526f6b2917df91a2115c36dd7c696a35be12163d44e6e2a4b6bc AS source
ARG TARGET_BASE_SHA
ARG TARGET_GIT_URL
RUN test -n "$TARGET_BASE_SHA" \
 && apk add --no-cache ca-certificates git \
 && mkdir -p /src/repo \
 && git -C /src/repo init -q \
 && git -C /src/repo config core.logAllRefUpdates false \
 && git -C /src/repo remote add origin "$TARGET_GIT_URL" \
 && git -C /src/repo fetch --no-tags origin "$TARGET_BASE_SHA" \
 && git -C /src/repo checkout -q -b main "$TARGET_BASE_SHA" \
 && test "$(git -C /src/repo rev-parse HEAD)" = "$TARGET_BASE_SHA" \
 && git -C /src/repo remote remove origin \
 && rm -rf /src/repo/.git/logs \
 && rm -f /src/repo/.git/FETCH_HEAD /src/repo/.git/ORIG_HEAD \
 && test "$(git -C /src/repo branch --show-current)" = main \
 && test "$(git -C /src/repo rev-list --all --count)" -gt 1 \
 && test ! -e /src/repo/.git/shallow \
 && test -z "$(git -C /src/repo remote)" \
 && test -z "$(git -C /src/repo for-each-ref --format='%(refname)' refs/remotes refs/tags)" \
 && test ! -e /src/repo/.git/logs \
 && test ! -e /src/repo/.git/FETCH_HEAD \
 && test ! -e /src/repo/.git/ORIG_HEAD \
 && fsck_out="$(git -C /src/repo fsck --full --no-reflogs --unreachable --no-progress 2>&1)" \
 && test -z "$fsck_out" \
 && test -z "$(git -C /src/repo status --porcelain)"

######################### NON-ROOT PYTHON ENVIRONMENT #########################
FROM python:3.12.13-slim-bookworm@sha256:6e13e65c55e33adf203d77ee371cf8bf5d81bd4902ef07565721f46bf44917af

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_LINK_MODE=copy \
    UV_HTTP_TIMEOUT=500

RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates curl git procps ripgrep util-linux \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv==0.13.10

# Exact task dependency lock (sha256:056ea94b74b8b176de3fec684d83b2c382c2c2a6e8baf396c948c4281d2231a9) is embedded inline so this
# Dockerfile builds deterministically with an empty build context.
RUN <<'PYTHON_INSTALL_EOF'
set -eu
cat > /tmp/python-requirements.lock <<'PYTHON_REQUIREMENTS_EOF'
# Generated with uv 0.13.10 for volcengine/verl (3.12 / x86_64-manylinux_2_28).
# Packages newer than 2026-12-08T04:49:46Z were excluded during resolution.
accelerate==1.16.0
    # via
    #   -r environment/lock/extras.in
    #   peft
aiohappyeyeballs==2.7.1
    # via aiohttp
aiohttp==3.14.5
    # via
    #   aiohttp-cors
    #   ray
aiohttp-cors==0.8.1
    # via ray
aiosignal==1.4.0
    # via aiohttp
annotated-doc==0.0.7
    # via
    #   fastapi
    #   typer
annotated-types==0.8.0
    # via pydantic
antlr4-python3-runtime==4.9.3
    # via
    #   hydra-core
    #   omegaconf
anyio==4.16.0
    # via
    #   fastapi
    #   httpx2
    #   starlette
attrs==26.1.0
    # via
    #   aiohttp
    #   jsonschema
    #   referencing
cachetools==8.0.5
    # via -r environment/lock/extras.in
certifi==2026.11.20
    # via requests
cffi==2.1.1
    # via cryptography
charset-normalizer==3.5.3
    # via requests
click==8.5.1
    # via
    #   huggingface-hub
    #   ray
    #   uvicorn
cloudpickle==3.1.3
    # via tensordict
codetiming==1.4.0
    # via -r environment/lock/extras.in
colorful==0.5.8
    # via ray
cryptography==51.0.1
    # via google-auth
datasets==5.2.0
    # via -r environment/lock/extras.in
dill==0.4.1
    # via
    #   -r environment/lock/extras.in
    #   datasets
    #   multiprocess
distlib==0.4.4
    # via virtualenv
einops==0.8.2
    # via -r environment/lock/extras.in
fastapi==0.165.2
    # via -r environment/lock/extras.in
filelock==4.3.3
    # via
    #   datasets
    #   huggingface-hub
    #   python-discovery
    #   ray
    #   torch
    #   virtualenv
frozenlist==1.8.0
    # via
    #   aiohttp
    #   aiosignal
fsspec==2026.9.0
    # via
    #   datasets
    #   huggingface-hub
    #   torch
google-api-core==2.46.0
    # via opencensus
google-auth==2.63.3
    # via google-api-core
googleapis-common-protos==1.76.0
    # via google-api-core
grpcio==1.86.0
    # via ray
h11==0.16.0
    # via
    #   httpcore2
    #   uvicorn
hf-xet==1.8.0
    # via huggingface-hub
httpcore2==2.18.1
    # via httpx2
httpx2==2.18.1
    # via huggingface-hub
huggingface-hub==2.6.0
    # via
    #   accelerate
    #   datasets
    #   peft
    #   tokenizers
    #   transformers
hydra-core==1.3.8
    # via -r environment/lock/extras.in
idna==3.21
    # via
    #   anyio
    #   httpx2
    #   requests
    #   yarl
importlib-metadata==10.2.0
    # via tensordict
iniconfig==2.3.1
    # via pytest
jinja2==3.1.6
    # via torch
jsonschema==4.26.0
    # via ray
jsonschema-specifications==2025.9.1
    # via jsonschema
lazy-importer==0.1.0
    # via importlib-metadata
markdown-it-py==4.3.0
    # via rich
markupsafe==3.0.4
    # via jinja2
mdurl==0.1.2
    # via markdown-it-py
mpmath==1.3.0
    # via sympy
msgpack==1.2.4
    # via ray
multidict==7.2.1
    # via
    #   aiohttp
    #   yarl
multiprocess==0.70.19
    # via datasets
networkx==3.7
    # via torch
numpy==2.5.5
    # via
    #   -r environment/lock/extras.in
    #   accelerate
    #   datasets
    #   pandas
    #   peft
    #   scipy
    #   tensordict
    #   transformers
omegaconf==2.3.1
    # via
    #   -r environment/lock/extras.in
    #   hydra-core
opencensus==0.11.4
    # via ray
opencensus-context==0.1.3
    # via opencensus
opentelemetry-api==1.46.1
    # via
    #   fastapi
    #   google-api-core
    #   opentelemetry-exporter-prometheus
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions
opentelemetry-exporter-prometheus==0.67b1
    # via ray
opentelemetry-proto==1.46.1
    # via ray
opentelemetry-sdk==1.46.1
    # via
    #   opentelemetry-exporter-prometheus
    #   ray
opentelemetry-semantic-conventions==0.67b1
    # via opentelemetry-sdk
orjson==3.13.0
    # via
    #   -r environment/lock/extras.in
    #   tensordict
packaging==26.4
    # via
    #   -r environment/lock/extras.in
    #   accelerate
    #   datasets
    #   huggingface-hub
    #   hydra-core
    #   peft
    #   pytest
    #   ray
    #   tensordict
    #   transformers
    #   virtualenv
    #   wheel
pandas==3.1.2
    # via
    #   -r environment/lock/extras.in
    #   datasets
peft==0.22.0
    # via -r environment/lock/extras.in
pillow==13.0.0
    # via -r environment/lock/extras.in
platformdirs==4.14.9
    # via virtualenv
pluggy==1.7.0
    # via pytest
prometheus-client==0.26.0
    # via
    #   opentelemetry-exporter-prometheus
    #   ray
propcache==0.5.4
    # via
    #   aiohttp
    #   yarl
proto-plus==1.29.0
    # via google-api-core
protobuf==7.36.2
    # via
    #   google-api-core
    #   googleapis-common-protos
    #   opentelemetry-proto
    #   proto-plus
    #   ray
psutil==7.2.2
    # via
    #   accelerate
    #   peft
py-spy==0.4.4
    # via ray
pyarrow==26.0.1
    # via
    #   -r environment/lock/extras.in
    #   datasets
pyasn1==0.6.5
    # via pyasn1-modules
pyasn1-modules==0.4.2
    # via google-auth
pycparser==3.12
    # via cffi
pydantic==2.14.4
    # via
    #   -r environment/lock/extras.in
    #   fastapi
    #   ray
    #   typer
pydantic-core==2.50.5
    # via pydantic
pygments==2.21.0
    # via
    #   pytest
    #   rich
pytest==9.2.0
    # via
    #   -r environment/lock/extras.in
    #   pytest-asyncio
pytest-asyncio==1.5.0
    # via -r environment/lock/extras.in
python-dateutil==4.0.0
    # via pandas
python-discovery==1.9.10
    # via virtualenv
pyvers==0.2.3
    # via tensordict
pyyaml==6.0.4
    # via
    #   accelerate
    #   datasets
    #   huggingface-hub
    #   omegaconf
    #   peft
    #   ray
    #   transformers
ray==2.61.0
    # via -r environment/lock/extras.in
referencing==0.37.0
    # via
    #   jsonschema
    #   jsonschema-specifications
regex==2026.12.6
    # via transformers
requests==2.34.2
    # via
    #   google-api-core
    #   ray
    #   torchdata
rich==15.0.0
    # via typer
rpds-py==2026.9.1
    # via
    #   jsonschema
    #   referencing
safetensors==0.8.0
    # via
    #   accelerate
    #   peft
    #   transformers
scipy==1.18.1
    # via -r environment/lock/extras.in
setuptools==84.2.1
    # via
    #   -r environment/lock/extras.in
    #   torch
shellingham==1.5.4
    # via typer
six==1.17.0
    # via opencensus
smart-open==10.0.3
    # via ray
starlette==1.10.0
    # via fastapi
sympy==1.14.0
    # via torch
tensordict==0.14.3
    # via -r environment/lock/extras.in
tokenizers==0.23.3
    # via transformers
torch==2.15.0+cpu
    # via
    #   -r environment/lock/extras.in
    #   accelerate
    #   peft
    #   tensordict
    #   torchdata
torchdata==0.11.0
    # via -r environment/lock/extras.in
tqdm==4.70.1
    # via
    #   datasets
    #   huggingface-hub
    #   peft
    #   transformers
transformers==5.18.0
    # via
    #   -r environment/lock/extras.in
    #   peft
truststore==0.10.5
    # via
    #   httpcore2
    #   httpx2
typer==0.29.3
    # via transformers
typing-extensions==4.16.0
    # via
    #   aiohttp
    #   aiosignal
    #   anyio
    #   fastapi
    #   grpcio
    #   httpx2
    #   huggingface-hub
    #   opentelemetry-api
    #   opentelemetry-sdk
    #   opentelemetry-semantic-conventions
    #   pydantic
    #   pydantic-core
    #   pytest-asyncio
    #   referencing
    #   starlette
    #   torch
    #   typing-inspection
typing-inspection==0.4.5
    # via
    #   fastapi
    #   pydantic
tzdata==2026.6
    # via python-dateutil
urllib3==2.8.0
    # via
    #   requests
    #   torchdata
uvicorn==0.56.0
    # via -r environment/lock/extras.in
virtualenv==21.16.0
    # via ray
wheel==0.48.0
    # via -r environment/lock/extras.in
wrapt==2.5.2
    # via smart-open
xxhash==4.1.0
    # via datasets
yarl==1.25.1
    # via aiohttp
zipp==4.1.2
    # via importlib-metadata
PYTHON_REQUIREMENTS_EOF
uv pip install --system --no-cache --no-deps --index-strategy first-index --index-url https://pypi.org/simple --torch-backend cpu -r /tmp/python-requirements.lock
rm -f /tmp/python-requirements.lock
PYTHON_INSTALL_EOF

COPY --from=source /src/repo/ /workspace/verl/
WORKDIR /workspace/verl

# Verify unmodified clean upstream checkout and preserve pristine root-only baseline snapshot.
RUN test -z "$(git status --porcelain)" \
 && install -d -o root -g root -m 700 /opt/verl-orig \
 && cp -a /workspace/verl/verl /opt/verl-orig/verl \
 && chown -R root:root /opt/verl-orig

# Lock down system site-packages as root-owned non-writable and hand only workdir to the non-root agent.
RUN test -z "$(find /usr/local/lib/python3.12/site-packages \( ! -user root -o ! -type l -perm /022 \) -print -quit)" \
 && useradd --create-home --shell /bin/bash agent \
 && chown -R agent:agent /workspace/verl

ENV PYTHONPATH=/workspace/verl \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1

LABEL ai.infra.bench.environment-template=python-harbor-nonroot \
      ai.infra.bench.repository=volcengine/verl \
      ai.infra.bench.base-commit=70c542a9002392a40add0e3f66c79f6991edfee4 \
      ai.infra.bench.dependency-cutoff=2026-12-14T02:44:55Z \
      ai.infra.bench.requirements-sha256=056ea94b74b8b176de3fec684d83b2c382c2c2a6e8baf396c948c4281d2231a9

USER agent
ENTRYPOINT []
CMD ["sleep", "infinity"]
