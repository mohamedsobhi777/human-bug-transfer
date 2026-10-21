"""Supported-problem demo: find a verified counterexample for a C++ program.

Given a held-out problem with a verified judge (validator, two agreeing accepted references and the
checker) and a C++ program, the fine-tuned model proposes inputs with the evaluation prompt and
sampling settings; each input is judged by the unchanged VerifiedJudge, and the first input on which
the program exits normally with a wrong answer is reported with the expected and actual outputs.

Supported problems are the held-out validation and test problems whose judges were verified during
pool construction (`--list`). Without `--program`, a recorded human submission of the problem is used
(`--example`). Requires Docker (sandbox) and a CUDA GPU. Example:

    PY=../counterexample-search-rl/outputs/local-gpu-env-v1/bin/python
    HF_HUB_OFFLINE=1 $PY scripts/demo.py --problem 1030_E --example 0
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
SHARED = (HERE/'../counterexample-search-rl').resolve()
sys.path.insert(0, str(SHARED/'src'))
from cexsearch.episodes import judge_prediction
from cexsearch.judge import VerifiedJudge
from cexsearch.provenance import sha256_text
from cexsearch.training_data import counterexample_prompt

POOLS = [SHARED/'outputs/verified-validation-v2', SHARED/'outputs/verified-test-v1']
EXCLUDED = {'1208_D'}  # statement guarantee missing from its validator (test-semantic-review-v2)
ADAPTER = HERE/'outputs/source-semantic-equal-examples-v2/human-downloaded/result/adapter'
MODEL, REVISION = 'Qwen/Qwen3-4B', '1cfa9a7208912126459214e8b04321603b3df60c'
SAMPLING = dict(temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=2048)


def supported():
    problems = {}
    for pool in POOLS:
        for path in sorted(pool.glob('*-records.json')):
            problem_id = path.name[:-len('-records.json')]
            if problem_id not in EXCLUDED:
                problems[problem_id] = path
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--list', action='store_true', help='list supported problems and exit')
    p.add_argument('--problem')
    p.add_argument('--program', type=Path, help='C++ source to attack')
    p.add_argument('--example', type=int, default=0, help='index of a recorded submission when --program is omitted')
    p.add_argument('--adapter', type=Path, default=ADAPTER, help='LoRA adapter; "none" for the base model')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--seed', type=int, default=20261010)
    a = p.parse_args()
    problems = supported()
    if a.list or not a.problem:
        for problem_id, path in problems.items():
            records = json.loads(path.read_text())
            print(f'{problem_id:8s} {records[0]["split"]:10s} {len(records)} recorded submissions')
        return
    if a.problem not in problems:
        raise SystemExit(f'{a.problem} is not a supported problem (see --list)')
    records = json.loads(problems[a.problem].read_text())
    statement, references = records[0]['statement'], records[0]['reference_hashes']
    source = a.program.read_text() if a.program else records[a.example]['source']
    problem = json.loads((SHARED/'data/pool'/(a.problem+'.json')).read_text())
    header = (SHARED/'data/dependencies/testlib/testlib.h').read_text()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, torch_dtype=torch.bfloat16,
                                                 device_map='cuda', attn_implementation='sdpa')
    if str(a.adapter) != 'none':
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(a.adapter)).merge_and_unload()
    model.eval()
    messages = [{'role': 'user', 'content': counterexample_prompt(statement, source, 'public_pass')}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    batch = tokenizer(text, return_tensors='pt').to(model.device)
    prompt_tokens = batch['input_ids'].shape[1]
    stop = model.generation_config.eos_token_id
    stop = set(stop if isinstance(stop, list) else [stop])

    print(f'problem {a.problem}, program sha256 {sha256_text(source)[:12]}, {a.samples} samples', flush=True)
    with VerifiedJudge(problem, references, header) as judge:
        for sample in range(a.samples):
            set_seed(a.seed+sample)
            with torch.inference_mode():
                ids = model.generate(**batch, do_sample=True, pad_token_id=tokenizer.eos_token_id, **SAMPLING)[0, prompt_tokens:].tolist()
            ids = ids[:next((i+1 for i, t in enumerate(ids) if t in stop), len(ids))]
            response = tokenizer.decode(ids, skip_special_tokens=True)
            outcome = judge_prediction(judge, source, dict(status='generated', response=response))
            print(f'sample {sample}: {outcome["status"]}', flush=True)
            if outcome['found']:
                print('\nCOUNTEREXAMPLE (judge-verified: validator accepts, references agree, checker rejects the program; not independently audited)\n')
                print('input:\n'+outcome['input'])
                print('expected output:\n'+outcome['expected'])
                print('program output:\n'+outcome['candidate']['stdout'])
                return
    print('\nNo verified counterexample in', a.samples, 'samples.')


if __name__ == '__main__':
    main()
