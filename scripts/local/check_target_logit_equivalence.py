"""GPU check: chunked target-only logits reproduce the stock Trainer loss and LoRA gradients.

Uses real rows from the frozen human and mutation exports, the pinned Qwen3-4B base and
the frozen LoRA settings. Dropout masks are matched by reseeding before each pass.
"""
import json
import sys
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).parent))
from target_logit_trainer import CLASS

bundle = Path('outputs/source-semantic-equal-examples-v2')
config = json.loads((bundle/'human/config.json').read_text())
tokenizer = AutoTokenizer.from_pretrained(config['model'], revision=config['revision'], token=False)
rows = []
for label in ['human', 'mutation']:
    kept = 0
    for line in (bundle/label/'train.jsonl').read_text().splitlines():
        messages = json.loads(line)['messages']
        prefix = tokenizer.apply_chat_template(messages[:1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
        if len(full) > 1200 or kept == 3:  # the stock full-vocabulary loss must also fit in 16 GB
            continue
        kept += 1
        rows.append({'input_ids': torch.tensor([full]), 'attention_mask': torch.ones(1, len(full), dtype=torch.long),
                     'labels': torch.tensor([[-100]*len(prefix)+full[len(prefix):]])})
model = AutoModelForCausalLM.from_pretrained(config['model'], revision=config['revision'],
    torch_dtype=torch.bfloat16, attn_implementation='sdpa', token=False).cuda()
model.config.use_cache = False
model = get_peft_model(model, LoraConfig(r=config['lora_rank'], lora_alpha=config['lora_alpha'],
    lora_dropout=0.05, target_modules='all-linear', bias='none', task_type='CAUSAL_LM'))
torch.manual_seed(0)
for name, p in model.named_parameters():  # nonzero B so LoRA gradients are informative
    if 'lora_B' in name:
        torch.nn.init.normal_(p, std=1e-3)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.enable_input_require_grads()
model.train()
namespace = {'Trainer': Trainer, 'exposure': dict(forwards=0, examples=0, input_tokens=0, target_tokens=0)}
exec(CLASS, namespace)
namespace['CHUNK'] = 8  # short rows still span several checkpointed chunks
args = TrainingArguments(output_dir='/tmp/unused-target-logit-check', report_to='none', bf16=True,
                         per_device_train_batch_size=1)
stock = Trainer(model=model, args=args)
patched = namespace['TargetLogitTrainer'](model=model, args=args)
assert stock.model_accepts_loss_kwargs and patched.model_accepts_loss_kwargs
items = torch.tensor(sum(int((r['labels'] != -100).sum()) for r in rows), device='cuda')
results = []
for index, row in enumerate(rows):
    inputs = {k: v.cuda() for k, v in row.items()}
    grads = []
    # Baseline: the stock loss with one appended non-target token has the same objective and
    # gradient in exact arithmetic; its bf16 difference measures kernel-shape rounding noise.
    padded = {'input_ids': torch.cat([inputs['input_ids'], inputs['input_ids'][:, -1:]], 1),
              'attention_mask': torch.cat([inputs['attention_mask'], inputs['attention_mask'][:, -1:]], 1),
              'labels': torch.cat([inputs['labels'], torch.full_like(inputs['labels'][:, -1:], -100)], 1)}
    for trainer, batch in [(stock, inputs), (patched, inputs), (stock, padded)]:
        model.zero_grad(set_to_none=True)
        torch.manual_seed(1000+index)
        loss = trainer.compute_loss(model, dict(batch), num_items_in_batch=items)
        loss.backward()
        grads.append((float(loss), {n: p.grad.detach().float().clone() for n, p in model.named_parameters() if p.grad is not None}))
    (a, ga), (b, gb), (c, gc) = grads
    assert ga.keys() == gb.keys() == gc.keys() and ga
    rel = lambda g, h: sum(float((g[n]-h[n]).norm()**2) for n in g)**0.5/sum(float(g[n].norm()**2) for n in g)**0.5
    results.append(dict(row=index, tokens=int(row['input_ids'].shape[1]), stock_loss=a, patched_loss=b,
                        relative_loss_difference=abs(a-b)/abs(a), relative_gradient_difference=rel(ga, gb),
                        stock_shape_noise_loss_difference=abs(a-c)/abs(a), stock_shape_noise_gradient_difference=rel(ga, gc)))
    print(results[-1], flush=True)
worst = max(r['relative_gradient_difference'] for r in results)
report = dict(role='target_logit_trainer_equivalence', rows=results, max_relative_loss_difference=max(r['relative_loss_difference'] for r in results),
              max_relative_gradient_difference=worst, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
              max_stock_shape_noise_gradient_difference=max(r['stock_shape_noise_gradient_difference'] for r in results),
              passed=worst <= 1.5*max(r['stock_shape_noise_gradient_difference'] for r in results)
                     and all(r['relative_loss_difference'] < 1e-3 for r in results),
              chunk=8, note='bf16 forward/backward; differences reflect kernel shape effects in the output projection, not a different objective.')
Path('reports/target-logit-trainer-equivalence-v4.json').write_text(json.dumps(report, indent=2)+'\n')
print('PASSED' if report['passed'] else 'FAILED', worst)
