"""Outcome-independent whole-example prefixes under a token cap."""
import random


def capped_occurrences(rows, *, field, budget, seed):
    if field not in {'target_tokens','total_tokens'} or type(budget) is not int or budget<=0:
        raise ValueError('Invalid token cap')
    if not rows or any(type(r.get(field)) is not int or r[field]<=0 for r in rows):
        raise ValueError('Positive token costs required')
    keys=[(r['id'],r['source_sha256']) for r in rows]
    if len(set(keys))!=len(keys):raise ValueError('Input cohort must contain unique examples')
    order=sorted(range(len(rows)),key=lambda i:keys[i])
    chosen=[];used=0;pass_index=0
    while True:
        permutation=list(order);random.Random(seed+pass_index).shuffle(permutation)
        for index in permutation:
            cost=rows[index][field]
            if used+cost>budget:
                return dict(occurrences=chosen,used=used,slack=budget-used,
                            next_index=index,next_cost=cost,next_pass=pass_index)
            chosen.append(dict(index=index,pass_index=pass_index));used+=cost
        pass_index+=1
