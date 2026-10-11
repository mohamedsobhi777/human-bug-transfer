"""Freeze three source-validation recovery bundles from preserved artifacts."""
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = Path('outputs/source-token-caps-semantic-v2')
    destination = base/'recovery-v3'
    assert not destination.exists(), 'Recovery inputs already prepared'
    protocol_path = Path('configs/source-token-cap-semantic-validation-v2.json')
    amendment_path = Path('configs/source-token-cap-semantic-recovery-v3.json')
    loss_path = Path('reports/source-token-caps-runtime-loss-v3.json')
    runner_path = Path('scripts/colab/infer_semantic_cap_recovery_v3.py')
    amendment = json.loads(amendment_path.read_text())
    protocol = json.loads(protocol_path.read_text())
    assert amendment['parent_protocol_sha256'] == digest(protocol_path)
    assert amendment['runtime_loss_report_sha256'] == digest(loss_path)
    for key, path in [('inference_report_sha256', 'reports/source-human-target-cap-semantic-inference-verified-v2.json'),
                      ('audited_report_sha256', 'reports/source-human-target-cap-semantic-audited-v2.json')]:
        assert amendment['conditions']['human-target'][key] == digest(Path(path))
    spec = importlib.util.spec_from_file_location('recovery_runner', runner_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(protocol['generation_config']['model'],
        revision=protocol['generation_config']['revision'], token=False, local_files_only=True)
    conditions = {}
    for condition in ('mutation-target', 'human-full', 'mutation-full'):
        source = base/f'{condition}-inference-input'
        request = json.loads((source/'request.json').read_text())
        assert request['condition'] == condition
        assert request['validation_protocol_sha256'] == digest(protocol_path)
        assert set(request['files_sha256']) == {'manifest.json','requests.json','run.json','runner.py'}
        for name, expected in request['files_sha256'].items():
            assert digest(source/name) == expected
        manifest = json.loads((source/'manifest.json').read_text())
        training_path = Path(f'reports/source-{condition}-cap-semantic-v2.json')
        training = json.loads(training_path.read_text())
        assert digest(training_path) == manifest['training_report_sha256']
        assert training['completion']['adapter_sha256'] == manifest['adapter_sha256']
        target = destination/condition
        shutil.copytree(source, target)
        for original, name in [(protocol_path,'protocol.json'), (amendment_path,'amendment.json'),
                               (loss_path,'runtime-loss.json'), (runner_path,'recovery_runner.py')]:
            shutil.copyfile(original, target/name)
        prefix = base/'mutation-target-prefix-001.jsonl'
        (target/'prefix.jsonl').write_bytes(prefix.read_bytes() if condition == 'mutation-target' else b'')
        recovery = dict(role='corrected_source_cap_recovery_request', condition=condition,
            preserved_rows=71 if condition == 'mutation-target' else 0,
            files_sha256={p.name:digest(p) for p in sorted(target.iterdir())},
            preparer_sha256=digest(Path(__file__)))
        (target/'recovery-request.json').write_text(json.dumps(recovery,indent=2)+'\n')
        bound = module.check_inputs(target, digest(target/'recovery-request.json'))
        module.check_prefix_tokens(bound[-1], bound[3], protocol['generation_config'], tokenizer)
        conditions[condition] = dict(request_sha256=digest(target/'recovery-request.json'),
            original_request_sha256=digest(target/'request.json'), preserved_rows=len(bound[-1]),
            pending_rows=112-len(bound[-1]), prefix_sha256=digest(target/'prefix.jsonl'),
            ordered_prefix_identities_seeds_prompt_tokens_and_bounds_verified=True,
            adapter_sha256=manifest['adapter_sha256'])
    report = dict(role='corrected_source_cap_recovery_inputs_prepared', conditions=conditions,
        amendment_sha256=digest(amendment_path), runner_sha256=digest(runner_path),
        preparer_sha256=digest(Path(__file__)), original_inference_unchanged=True,
        note='Inputs only. All four final checkpoints and original evaluation requests are unchanged; human-target requires no replay. No recovery inference or source efficacy claim.')
    output = Path('reports/source-token-caps-recovery-inputs-prepared-v3.json')
    assert not output.exists()
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
