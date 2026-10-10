import pytest
from bugtransfer.token_budget import capped_occurrences


def test_whole_examples_stop_without_skipping_and_repeat_deterministically():
    rows=[dict(id='p',source_sha256=str(i),target_tokens=cost,total_tokens=cost+10) for i,cost in enumerate([2,7,3])]
    r=capped_occurrences(rows,field='target_tokens',budget=27,seed=10)
    assert r==capped_occurrences(rows,field='target_tokens',budget=27,seed=10)
    assert sum(rows[x['index']]['target_tokens'] for x in r['occurrences'])==r['used']
    assert r['used']<=27<r['used']+r['next_cost']
    assert {x['index'] for x in r['occurrences'][:3]}=={0,1,2}
    assert [x['pass_index'] for x in r['occurrences'][:6]]==[0,0,0,1,1,1]


def test_exact_boundary_and_unaffordable_first_example():
    rows=[dict(id='p',source_sha256='x',target_tokens=3,total_tokens=20)]
    assert capped_occurrences(rows,field='target_tokens',budget=6,seed=1)['used']==6
    assert capped_occurrences(rows,field='total_tokens',budget=19,seed=1)['occurrences']==[]
    with pytest.raises(ValueError):capped_occurrences(rows*2,field='target_tokens',budget=6,seed=1)
    with pytest.raises(ValueError):capped_occurrences(rows,field='bad',budget=6,seed=1)
