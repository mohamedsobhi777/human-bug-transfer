"""Verify the corrected source first-attempt inference artifacts before execution judging."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from transformers import AutoTokenizer


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=['human','mutation'], required=True)
    parser.add_argument('--round', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Refusing to overwrite verification')
    protocol_path = Path('configs/source-semantic-validation-v2.json')
    protocol = json.loads(protocol_path.read_text())
    manifest = json.loads((args.round/'manifest.json').read_text())
    requests = json.loads((args.round/'requests.json').read_text())
    metadata = json.loads((args.results/'metadata.json').read_text())
    complete = json.loads((args.results/'complete.json').read_text())
    predictions = [json.loads(line) for line in (args.results/'predictions.jsonl').read_text().splitlines()]
    training_path = Path(f'reports/source-{args.condition}-semantic-equal-examples-verified-v2.json')
    assert manifest['corrected_training_verification_sha256'] == digest(training_path)
    assert manifest['corrected_validation_protocol_sha256'] == digest(protocol_path)
    assert manifest['role'] == 'validation_episode_round'
    assert metadata['role'] == 'episode_round_inference'
    assert metadata['manifest_sha256'] == digest(args.round/'manifest.json')
    for key in ('adapter_sha256', 'requests_sha256', 'round_index', 'seed'):
        assert metadata[key] == manifest[key], key
    training = json.loads(training_path.read_text())
    assert training['role'] == 'corrected_source_training_verified' and training['condition'] == args.condition
    assert manifest['source_condition'] == args.condition
    assert training['request_sha256'] == protocol['conditions'][args.condition]['training_request_sha256']
    expected_verifier = protocol['training_verifier_sha256']
    if args.condition == 'mutation':
        amendment_path = Path('configs/source-validation-verifier-amendment-v3.json')
        amendment = json.loads(amendment_path.read_text())
        assert amendment['role'] == 'source_validation_verifier_label_amendment'
        assert amendment['condition'] == args.condition
        assert amendment['parent_protocol_sha256'] == digest(protocol_path)
        assert amendment['original_verifier_sha256'] == expected_verifier
        assert manifest['training_verifier_amendment_sha256'] == digest(amendment_path)
        expected_verifier = amendment['accepted_verifier_sha256']
        assert expected_verifier == digest(Path('scripts/verify_semantic_source_training_v3.py'))
    assert training['verifier_sha256'] == expected_verifier
    assert training['completion']['optimizer_steps'] == 168 and training['completion']['epoch'] == 3.0
    assert metadata['adapter_sha256'] == training['completion']['adapter_sha256']
    assert metadata['parameters'] == manifest['generation_config'] == protocol['generation_config']
    assert metadata['round_index'] == 0 and metadata['seed'] == protocol['seed']
    assert 'A100' in metadata['gpu'] and metadata['torch'] == '2.11.0+cu130'
    assert digest(args.round/'requests.json') == protocol['source_requests_sha256'] == manifest['requests_sha256']
    assert digest(args.results/'predictions.jsonl') == complete['predictions_sha256']
    assert len(requests) == len(predictions) == complete['examples'] == manifest['active'] == protocol['programs']
    assert len({r['id'] for r in requests}) == protocol['problems']
    assert digest(Path('../counterexample-search-rl/scripts/colab/infer_episode_round.py')) == protocol['inference_script_sha256']
    assert digest(Path('../counterexample-search-rl/scripts/advance_episodes.py')) == protocol['judge_script_sha256']
    params = metadata['parameters']
    tokenizer = AutoTokenizer.from_pretrained(params['model'], revision=params['revision'], token=False, local_files_only=True)
    seen = set()
    for request, prediction in zip(requests, predictions, strict=True):
        identity = request['id'], request['source_sha256']
        assert identity not in seen
        seen.add(identity)
        assert request['split'] == 'validation' and request['attempt'] == 0
        payload = {k: v for k, v in request.items() if k != 'request_sha256'}
        assert hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == request['request_sha256']
        for key in ('id', 'source_sha256', 'attempt', 'request_sha256'):
            assert request[key] == prediction[key], key
        seed = (metadata['seed'] + int(hashlib.sha256(''.join(identity).encode()).hexdigest()[:8], 16)
                + request['attempt'] * 1_000_003) % 2**32
        assert prediction['seed'] == seed
        text = tokenizer.apply_chat_template(request['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompt_tokens = len(tokenizer(text)['input_ids'])
        assert prediction['prompt_tokens'] == prompt_tokens
        cap = request['max_new_tokens']
        assert 0 < cap <= params['max_new_tokens']
        if prompt_tokens + cap > params['max_context_tokens']:
            assert prediction['status'] == 'context_limit'
            assert prediction['generated_tokens'] == prediction['seconds'] == 0 and prediction['response'] == ''
        else:
            assert prediction['status'] == 'generated'
            assert type(prediction['generated_tokens']) is int and 1 <= prediction['generated_tokens'] <= cap
            assert prediction['truncated'] == (prediction['generated_tokens'] == cap)
            assert math.isfinite(prediction['seconds']) and prediction['seconds'] > 0
            assert isinstance(prediction['response'], str)
    report = dict(role='corrected_source_validation_inference_verified', condition=args.condition, passed=True,
        examples=len(predictions), problems=len({r['id'] for r in requests}),
        generated_tokens=sum(r['generated_tokens'] for r in predictions),
        prompt_tokens=sum(r['prompt_tokens'] for r in predictions),
        generation_seconds=sum(r['seconds'] for r in predictions),
        truncated=sum(r.get('truncated', False) for r in predictions),
        files_sha256={str(p): digest(p) for p in [protocol_path, training_path,
            args.round/'manifest.json', args.round/'requests.json', args.results/'metadata.json',
            args.results/'complete.json', args.results/'predictions.jsonl', Path(__file__)]},
        note='Exact ordered identities, prompts, seeds, metadata and reported token bounds verified. Raw generated token IDs were not retained; generation counts cannot be independently reconstructed from decoded text. No judging or efficacy claim.')
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
