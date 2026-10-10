"""Execute only the exact trainer frozen in a validated source-study bundle."""
import hashlib
import json
from pathlib import Path

bundle = Path('/content/icips-sft')
request = json.loads((bundle/'request.json').read_text())
if request['role'] != 'source_training_request': raise ValueError('Wrong training request')
for name, expected in request['files_sha256'].items():
    if Path(name).name != name or hashlib.sha256((bundle/name).read_bytes()).hexdigest() != expected:
        raise ValueError('Training bundle changed: '+name)
exec(compile((bundle/'trainer.py').read_bytes(), str(bundle/'trainer.py'), 'exec'), globals())
