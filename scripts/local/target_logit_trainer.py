"""Make a frozen Colab SFT trainer runnable on a 16 GB GPU, without changing its objective.

The frozen trainer materializes fp32 logits over the full 151k vocabulary for every
position (32 GB peak on an A100). Loss only uses completion tokens, so the patched
trainer projects only target positions through the frozen (non-LoRA) output layer, in
checkpointed chunks of 1024 positions so long completions fit, and computes the same
summed cross-entropy divided by `num_items_in_batch`. Exposure is counted in the
loss call because the model forward no longer receives labels.

`tests/test_target_logit_trainer.py` checks the loss and gradients against the stock
Trainer on real training rows.
"""
from pathlib import Path

PIP = """subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet',
                'transformers==4.57.1', 'accelerate==1.10.1', 'peft==0.17.1'], check=True)
"""
CLASS = '''
import torch
import torch.nn.functional as _F
from torch.utils.checkpoint import checkpoint as _checkpoint

CHUNK = 1024


def _chunk_loss(hidden, targets, weight):
    return _F.cross_entropy((hidden @ weight.T).float(), targets, reduction='sum')


class TargetLogitTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs['labels']
        if labels.shape[0] != 1:
            raise ValueError('Target-logit loss assumes per-device batch size 1')
        shifted = _F.pad(labels, (0, 1), value=-100)[0, 1:]
        keep = (shifted != -100).nonzero().squeeze(-1)
        if model.training:
            exposure['forwards'] += 1
            exposure['examples'] += int(inputs['input_ids'].shape[0])
            exposure['input_tokens'] += int(inputs['attention_mask'].sum())
            exposure['target_tokens'] += int((labels != -100).sum())
        base = model.get_base_model() if hasattr(model, 'get_base_model') else model
        if hasattr(base.lm_head, 'lora_A'):
            raise ValueError('Chunked loss assumes a frozen, non-LoRA output layer')
        hidden = base.model(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask']).last_hidden_state
        targets = shifted[keep]
        loss = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, len(keep), CHUNK):  # checkpointed chunks: fp32 logits never all live at once
            loss = loss + _checkpoint(_chunk_loss, hidden[0, keep[start:start+CHUNK]], targets[start:start+CHUNK],
                                      base.lm_head.weight, use_reentrant=False)
        if num_items_in_batch is None:
            loss = loss / len(keep)
        outputs = None
        if num_items_in_batch is not None:
            loss = loss / num_items_in_batch
        return (loss, outputs) if return_outputs else loss

'''
HOOK = "exposure_hook = model.register_forward_pre_hook(count_training_forward, with_kwargs=True)\n"


def patch(text, root_literal):
    for old in [PIP, root_literal, 'trainer = Trainer(', HOOK, 'exposure_hook.remove()\n']:
        if text.count(old) != 1:
            raise ValueError('Unexpected frozen trainer text: '+old[:40])
    text = text.replace(PIP, '')
    text = text.replace(root_literal, 'root = Path(sys.argv[1])')
    text = text.replace('trainer = Trainer(', CLASS+'trainer = TargetLogitTrainer(')
    text = text.replace(HOOK, '').replace('exposure_hook.remove()\n', '')
    return text


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trainer', type=Path)
    p.add_argument('root_literal')
    p.add_argument('output', type=Path)
    a = p.parse_args()
    a.output.write_text(patch(a.trainer.read_text(), a.root_literal))
