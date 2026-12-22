import json, os, subprocess, tempfile
from pathlib import Path
root = Path('/workspace/llama.cpp')
resolver = root/'ggml/src/ggml-hexagon/toolchain.py'
manifest = root/'ggml/src/ggml-hexagon/toolchain.json'
assert resolver.is_file() and os.access(resolver, os.X_OK)
data = json.loads(manifest.read_text())
assert data['schema_version'] == 1
for target in ('android','linux'):
    image = data['targets'][target]['image']
    assert '@sha256:' in image and len(image.rsplit('@sha256:',1)[1]) == 64
for target in ('android','linux'):
    out = subprocess.check_output(['python3', str(resolver), 'image', '--target', target], text=True).strip()
    assert '@sha256:' in out
bad = subprocess.run(['python3', str(resolver), 'image', '--target', 'windows'], text=True, capture_output=True)
assert bad.returncode != 0
print('manifest and resolver checks passed')
