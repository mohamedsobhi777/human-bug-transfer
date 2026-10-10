import json
import runpy
import pytest

api = runpy.run_path('scripts/audit_matched_sources.py')


def test_matching_keeps_same_task_counts_and_deterministic_sources():
    human = {'p': [{'source_sha256': 'b'}, {'source_sha256': 'a'}], 'q': [{'source_sha256': 'c'}]}
    mutation = {'p': [{'source_sha256': 'd'}]}
    result = api['audit'](human, mutation)
    assert result['matched_examples_per_source'] == 1
    assert result['human_only'] == ['q']
    assert result['matched'][0]['sources'] == {'human': ['a'], 'synthetic_mutation': ['d']}


def test_stability_rejects_wrong_pool_before_selection(tmp_path):
    root = tmp_path/'pool'; root.mkdir()
    for file in ['summary.json', 'metadata.json']:
        (root/file).write_text('{}')
    audit = tmp_path/'audit'; audit.mkdir()
    (audit/'summary.json').write_text(json.dumps({'audit_errors': {}, 'programs_audited': 1, 'programs_expected': 1}))
    (audit/'metadata.json').write_text(json.dumps({'pools': []}))
    with pytest.raises(ValueError, match='provenance'):
        api['filter_stable']({}, audit, [root])


def test_context_filter_precedes_source_selection():
    pool = {'p': [{'id': 'p', 'source_sha256': 'a', 'source_kind': 'human'},
                  {'id': 'p', 'source_sha256': 'b', 'source_kind': 'human'}]}
    report = {'role': 'training_token_audit', 'max_length': 10, 'included_examples': 1,
              'rows': [dict(pool['p'][0], split='train', prompt_tokens=9, target_tokens=2, total_tokens=11, included=False),
                       dict(pool['p'][1], split='train', prompt_tokens=7, target_tokens=2, total_tokens=9, included=True)]}
    assert api['filter_token_eligible'](pool, report) == {'p': [pool['p'][1]]}
    report['rows'][0]['included'] = True
    with pytest.raises(ValueError, match='accounting'): api['filter_token_eligible'](pool, report)
