"""Independently bind recovered inference, retained responses, and extra costs."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def verify(condition, result, original_check):
    assert condition in ('mutation-target','human-full','mutation-full')
    base = Path('outputs/source-token-caps-semantic-v2')
    inputs = base/'recovery-v3'/condition
    protocol = Path('configs/source-token-cap-semantic-validation-v2.json')
    amendment_path = Path('configs/source-token-cap-semantic-recovery-v3.json')
    amendment = read(amendment_path)
    loss_path = Path('reports/source-token-caps-runtime-loss-v3.json')
    assert amendment['parent_protocol_sha256'] == digest(protocol)
    assert amendment['runtime_loss_report_sha256'] == digest(loss_path)
    prepared_path = Path('reports/source-token-caps-recovery-inputs-prepared-v3.json')
    prepared = read(prepared_path)
    assert prepared['role'] == 'corrected_source_cap_recovery_inputs_prepared'
    assert prepared['amendment_sha256'] == digest(amendment_path)
    request_path = inputs/'recovery-request.json'
    request = read(request_path)
    assert digest(request_path) == prepared['conditions'][condition]['request_sha256']
    assert request['role'] == 'corrected_source_cap_recovery_request' and request['condition'] == condition
    for name, expected in request['files_sha256'].items():
        assert Path(name).name == name and digest(inputs/name) == expected
    runner = Path('scripts/colab/infer_semantic_cap_recovery_v3.py')
    assert digest(runner) == digest(inputs/'recovery_runner.py') == prepared['runner_sha256']
    assert digest(inputs/'amendment.json') == digest(amendment_path)
    assert digest(inputs/'protocol.json') == digest(protocol)
    assert digest(inputs/'runtime-loss.json') == digest(loss_path)
    original = read(original_check)
    assert original['role'] == 'corrected_token_cap_validation_inference_verified'
    assert original['passed'] is True and original['condition'] == condition and original['examples'] == 112
    original_verifier = Path('scripts/verify_semantic_token_cap_inference.py').resolve()
    assert original['files_sha256'][str(original_verifier)] == digest(original_verifier)
    for path, expected in original['files_sha256'].items():
        assert digest(Path(path)) == expected
    for name in ('predictions.jsonl','metadata.json','complete.json'):
        assert original['files_sha256'][str(result/name)] == digest(result/name)
    metadata = read(result/'metadata.json')
    provenance = read(result/'recovery.json')
    complete = read(result/'complete.json')
    assert metadata['execution_recovery'] == provenance
    assert provenance['role'] == 'corrected_source_cap_inference_recovery' and provenance['condition'] == condition
    assert provenance['amendment_sha256'] == digest(amendment_path)
    assert provenance['original_request_sha256'] == digest(inputs/'request.json')
    assert provenance['recovery_request_sha256'] == digest(request_path)
    assert provenance['recovery_runner_sha256'] == digest(runner)
    assert provenance['lost_work'] == amendment['conditions'][condition]
    assert metadata['gpu'] == 'NVIDIA A100-SXM4-40GB' and metadata['torch'] == '2.11.0+cu130'
    assert metadata['packages'] == dict(transformers='4.57.1',accelerate='1.10.1',peft='0.17.1')
    prefix_raw = (inputs/'prefix.jsonl').read_bytes()
    assert (result/'prefix.jsonl').read_bytes() == prefix_raw
    assert not prefix_raw or prefix_raw.endswith(b'\n')
    raw = (result/'predictions.jsonl').read_bytes()
    assert raw.endswith(b'\n') and raw.startswith(prefix_raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    prefix = [json.loads(line) for line in prefix_raw.splitlines()]
    assert len(rows) == complete['examples'] == 112
    preserved = 71 if condition == 'mutation-target' else 0
    assert len(prefix) == provenance['preserved_rows'] == request['preserved_rows'] == preserved
    assert provenance['regenerated_rows'] == 112-preserved
    assert provenance['prefix_sha256'] == complete['prefix_sha256'] == digest(inputs/'prefix.jsonl')
    assert complete['recovery_sha256'] == digest(result/'recovery.json')
    assert complete['predictions_sha256'] == digest(result/'predictions.jsonl')
    if preserved:
        assert digest(inputs/'prefix.jsonl') == amendment['conditions'][condition]['prefix_sha256']
        assert sum(r['generated_tokens'] for r in prefix) == 2141
    else:
        assert prefix_raw == b''
    receipt_path = base/f'{condition}-recovery-v3-archive.json'
    receipt = read(receipt_path)
    archive_path = base/f'{condition}-recovery-v3.tar.gz'
    assert receipt['role'] == 'corrected_source_cap_recovery_archive' and receipt['condition'] == condition
    assert receipt['request_sha256'] == digest(request_path)
    assert archive_path.stat().st_size == receipt['bytes'] and digest(archive_path) == receipt['sha256']
    assert digest(result/'complete.json') == receipt['completion_sha256']
    # Bind every extracted byte to the archive, including provenance sidecars.
    import tarfile
    with tarfile.open(archive_path) as tar:
        members = tar.getmembers()
        names = {'result/'+n for n in ('predictions.jsonl','metadata.json','complete.json','prefix.jsonl','recovery.json')}
        assert len(members) == 5 and {m.name for m in members} == names
        for member in members:
            assert member.isfile()
            assert tar.extractfile(member).read() == (result/Path(member.name).name).read_bytes()
    lost_tokens = {'mutation-target':7461,'human-full':260,'mutation-full':0}[condition]
    costs = dict(preserved_response_rows=preserved, recovery_response_rows=112-preserved,
        retained_generated_tokens=sum(r['generated_tokens'] for r in rows),
        preserved_generated_tokens=sum(r['generated_tokens'] for r in prefix),
        recovery_generated_tokens=sum(r['generated_tokens'] for r in rows[preserved:]),
        retained_generation_seconds=sum(r['seconds'] for r in rows),
        recovery_generation_seconds=sum(r['seconds'] for r in rows[preserved:]),
        known_lost_generated_tokens_lower_bound=lost_tokens,
        total_expended_generated_tokens_lower_bound=sum(r['generated_tokens'] for r in rows)+lost_tokens,
        further_lost_token_work_unknown=condition != 'mutation-target', lost_generation_seconds_unknown=True,
        note='Retained response costs describe the compared artifact; expended lower bounds additionally charge known lost work. Unknown work and missing wall times are not estimated as zero.')
    files = [protocol, amendment_path, loss_path, prepared_path, request_path, original_check, runner,
             receipt_path, archive_path, Path(__file__).resolve(), *sorted(result.iterdir()),
             *[inputs/name for name in request['files_sha256']]]
    return dict(role='corrected_source_cap_recovery_inference_verified', condition=condition,
        passed=True, examples=112, preserved_prefix_byte_identical=True,
        original_inference_verification_sha256=digest(original_check), cost_accounting=costs,
        files_sha256={str(p):digest(p) for p in files},
        note='Original frozen inference verifier passed, and this independent check binds the recovery amendment, original-prefix bytes, exact archive contents and extra cost accounting. No correctness or source advantage claim; independent execution judging remains required.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--inference-verification', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    report = verify(args.condition, args.results, args.inference_verification)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report['cost_accounting'],indent=2))
