"""Run only the exact inference script and inputs in a prepared token-cap bundle."""
import hashlib
import json
from pathlib import Path

root = Path('/content/icips-episodes')
request = json.loads((root/'request.json').read_text())
if request['role'] != 'source_token_cap_inference_request':
    raise ValueError('Wrong inference request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or hashlib.sha256((root/name).read_bytes()).hexdigest() != expected:
        raise ValueError('Frozen inference input changed: '+name)
exec(compile((root/'runner.py').read_bytes(), str(root/'runner.py'), 'exec'), globals())
