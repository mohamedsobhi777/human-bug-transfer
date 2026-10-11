"""Require recovery provenance before the unchanged paired source analysis."""
import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from cexsearch.provenance import sha256_file, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--axis', choices=['target','full'], required=True)
    parser.add_argument('--human', type=Path, required=True)
    parser.add_argument('--mutation', type=Path, required=True)
    parser.add_argument('--human-audit', type=Path, required=True)
    parser.add_argument('--mutation-audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert not args.output.exists()
    original_script = Path('scripts/compare_semantic_token_cap_validation.py')
    assert sha256_file(original_script) == '26e8586fe08e31fc3f15d77eec9b8bdb48e728f2a56bb2aadfdbe1012974ce35'
    amendment_path = Path('configs/source-token-cap-semantic-recovery-v3.json')
    amendment = json.loads(amendment_path.read_text())
    protocol_path = Path('configs/source-token-cap-semantic-validation-v2.json')
    assert sha256_file(protocol_path) == amendment['parent_protocol_sha256']
    verifier_path = Path('scripts/verify_semantic_cap_recovery_v3.py')
    spec = importlib.util.spec_from_file_location('recovery_verifier', verifier_path)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    checks = {}
    for name in ('human','mutation'):
        condition = name+'-'+args.axis
        original_check = Path(f'reports/source-{condition}-cap-semantic-inference-verified-v2.json')
        if condition == 'human-target':
            assert sha256_file(original_check) == amendment['conditions'][condition]['inference_report_sha256']
            assert sha256_file(Path('reports/source-human-target-cap-semantic-audited-v2.json')) == amendment['conditions'][condition]['audited_report_sha256']
            checks[name] = dict(recovered=False, original_inference_verification_sha256=sha256_file(original_check))
            continue
        check_path = Path(f'reports/source-{condition}-cap-recovery-inference-verified-v3.json')
        saved = json.loads(check_path.read_text())
        result = Path('outputs/source-token-caps-semantic-v2')/f'{condition}-inference-downloaded/result'
        # Re-execute the independent byte/provenance check, not just a passed flag.
        assert verifier.verify(condition, result, original_check) == saved
        checks[name] = dict(recovered=True, verification_sha256=sha256_file(check_path),
            cost_accounting=saved['cost_accounting'])
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        intermediate = Path(temporary)/'comparison.json'
        subprocess.run([sys.executable,str(original_script),'--axis',args.axis,
            '--human',str(args.human),'--mutation',str(args.mutation),
            '--human-audit',str(args.human_audit),'--mutation-audit',str(args.mutation_audit),
            '--output',str(intermediate)],check=True)
        report = json.loads(intermediate.read_text())
    report['execution_recovery'] = dict(amendment_sha256=sha256_file(amendment_path),
        wrapper_sha256=sha256_file(Path(__file__)), verifier_sha256=sha256_file(verifier_path),
        conditions=checks,
        note='Original paired metric, bootstrap and independent positive-audit checks are unchanged. Preserved and recovered responses form the compared artifact. Extra lost-work costs and unknown work are reported separately; unavailable original outputs cannot be claimed numerically equivalent.')
    write_json(args.output,report)
    print(json.dumps(report['final'],indent=2))


if __name__ == '__main__':
    main()
