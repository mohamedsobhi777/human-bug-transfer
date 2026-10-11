"""Exercise prefix-preserving execution, failure behavior, and frozen numerics."""
import ast
import contextlib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).parents[1]
RUNNER = REPO/'scripts/colab/infer_semantic_cap_recovery_v3.py'
ORIGINAL = REPO.parent/'counterexample-search-rl/scripts/colab/infer_episode_round.py'
spec = importlib.util.spec_from_file_location('recovery', RUNNER)
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)


def write(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


def bundle(tmp_path):
    root = tmp_path/'input'
    root.mkdir()
    params = dict(model='fake', revision='fixed', enable_thinking=False, temperature=.7,
                  top_p=.8, top_k=20, max_new_tokens=4, max_context_tokens=10)
    requests = []
    for index in range(112):
        row = dict(id=f'p{index}', source_sha256='source', split='validation', attempt=0,
                   mode='feedback', max_new_tokens=4, messages=[])
        row['request_sha256'] = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
        requests.append(row)
    write(root/'requests.json', requests)
    (root/'runner.py').write_bytes(ORIGINAL.read_bytes())
    write(root/'protocol.json', dict(requests_sha256=recovery.digest(root/'requests.json'),
        generation_config=params, eligible=112, seed=42, inference_script_sha256=recovery.digest(root/'runner.py')))
    manifest = dict(role='validation_episode_round', source_condition='mutation-target',
        source_validation_protocol_sha256=recovery.digest(root/'protocol.json'),
        requests_sha256=recovery.digest(root/'requests.json'), generation_config=params,
        seed=42, round_index=0, active=112, adapter_sha256='adapter')
    write(root/'manifest.json', manifest)
    write(root/'run.json', dict(output_name='result', adapter_path='/content/source-semantic-cap-mutation-target/result/adapter'))
    prefix = []
    for request in requests[:71]:
        row = {k:request[k] for k in ('id','source_sha256','attempt','request_sha256')}
        row.update(seed=recovery.request_seed(manifest,request), prompt_tokens=3, generated_tokens=2,
                   seconds=1.0, status='generated', response='saved original', truncated=False)
        prefix.append(row)
    (root/'prefix.jsonl').write_bytes(b''.join((json.dumps(r)+'\n').encode() for r in prefix))
    write(root/'runtime-loss.json', {})
    write(root/'amendment.json', dict(role='corrected_source_token_cap_execution_recovery',
        parent_protocol_sha256=recovery.digest(root/'protocol.json'),
        runtime_loss_report_sha256=recovery.digest(root/'runtime-loss.json'),
        conditions={'mutation-target':dict(prefix_sha256=recovery.digest(root/'prefix.jsonl'))}))
    write(root/'request.json', dict(role='corrected_source_token_cap_inference_request',
        condition='mutation-target', validation_protocol_sha256=recovery.digest(root/'protocol.json'),
        files_sha256={n:recovery.digest(root/n) for n in ('manifest.json','run.json','requests.json','runner.py')}))
    (root/'recovery_runner.py').write_bytes(RUNNER.read_bytes())
    write(root/'recovery-request.json', dict(role='corrected_source_cap_recovery_request',
        condition='mutation-target', preserved_rows=71,
        files_sha256={p.name:recovery.digest(p) for p in root.iterdir()}))
    return root, recovery.digest(root/'recovery-request.json'), manifest, requests


def fake_gpu(monkeypatch, fail_after=None):
    seeds, calls = [], []

    class Batch(dict):
        def to(self, device):
            return self

    class Tokenizer:
        eos_token_id = 0
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Tokenizer()
        def apply_chat_template(self, *args, **kwargs):
            return 'prompt'
        def __call__(self, text, **kwargs):
            ids = SimpleNamespace(shape=(1,3)) if kwargs else [1,2,3]
            return Batch(input_ids=ids)
        def decode(self, ids, **kwargs):
            return 'new generated response'

    class Result:
        def __getitem__(self, key):
            assert key[0] == 0 and key[1].start == 3
            return [1,0]

    class Model:
        device = 'fake'
        @staticmethod
        def from_pretrained(*args, **kwargs):
            return Model()
        def eval(self):
            pass
        def generate(self, **kwargs):
            if fail_after is not None and len(calls) == fail_after:
                raise RuntimeError('Simulated inference failure')
            calls.append(kwargs)
            return Result()

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(__version__='2.11.0+cu130',
        bfloat16='bfloat16', cuda=SimpleNamespace(get_device_name=lambda:'NVIDIA A100-SXM4-40GB',
        synchronize=lambda:None), inference_mode=contextlib.nullcontext))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(__version__='4.57.1',
        AutoTokenizer=Tokenizer, AutoModelForCausalLM=Model, set_seed=seeds.append))
    monkeypatch.setitem(sys.modules, 'accelerate', SimpleNamespace(__version__='1.10.1'))
    monkeypatch.setitem(sys.modules, 'peft', SimpleNamespace(__version__='0.17.1',
        PeftModel=SimpleNamespace(from_pretrained=lambda model,path:model)))
    original_digest = recovery.digest
    monkeypatch.setattr(recovery, 'digest', lambda p:'adapter' if p.name=='adapter_model.safetensors' else original_digest(p))
    return seeds, calls


def test_recovery_generates_only_missing_rows_and_preserves_exact_bytes(tmp_path, monkeypatch):
    root, expected, manifest, requests = bundle(tmp_path)
    seeds, calls = fake_gpu(monkeypatch)
    recovery.infer(root, expected)
    result = root/'result'
    raw = (result/'predictions.jsonl').read_bytes()
    assert raw.startswith((root/'prefix.jsonl').read_bytes())
    assert len(raw.splitlines()) == 112 and len(calls) == 41
    assert seeds == [recovery.request_seed(manifest,r) for r in requests[71:]]
    assert json.loads((result/'complete.json').read_text())['predictions_sha256'] == recovery.digest(result/'predictions.jsonl')
    assert json.loads((result/'metadata.json').read_text())['execution_recovery']['preserved_rows'] == 71
    with pytest.raises(AssertionError, match='Existing output'):
        recovery.infer(root, expected)
    assert len(calls) == 41


def test_partial_failure_is_retained_and_cannot_be_replayed(tmp_path, monkeypatch):
    root, expected, _, _ = bundle(tmp_path)
    _, calls = fake_gpu(monkeypatch, fail_after=3)
    with pytest.raises(RuntimeError, match='Simulated'):
        recovery.infer(root, expected)
    assert len((root/'result/predictions.jsonl').read_bytes().splitlines()) == 74
    assert not (root/'result/complete.json').exists()
    with pytest.raises(AssertionError, match='Existing output'):
        recovery.infer(root, expected)
    assert len(calls) == 3


def test_changed_preserved_response_is_rejected_before_model_loading(tmp_path):
    root, expected, _, _ = bundle(tmp_path)
    (root/'prefix.jsonl').write_bytes((root/'prefix.jsonl').read_bytes().replace(b'saved original',b'changed output',1))
    with pytest.raises(AssertionError):
        recovery.check_inputs(root, expected)
    assert not (root/'result').exists()


def test_generation_and_model_loading_calls_match_frozen_original():
    def calls(path):
        tree = ast.parse(path.read_text())
        return {name:[ast.dump(n, include_attributes=False) for n in ast.walk(tree)
                if isinstance(n,ast.Call) and ast.unparse(n.func)==name]
                for name in ('model.generate','AutoModelForCausalLM.from_pretrained',
                             'AutoTokenizer.from_pretrained','PeftModel.from_pretrained')}
    assert calls(RUNNER) == calls(ORIGINAL)
