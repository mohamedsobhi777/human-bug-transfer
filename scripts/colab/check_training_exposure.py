"""Exercise the exact frozen trainer hook with padding, backward recomputation, and eval."""
import ast
import hashlib
import json
from pathlib import Path
import torch
from torch.utils.checkpoint import checkpoint

source = Path('/content/icips-sft/trainer.py').read_bytes()
tree = ast.parse(source)
function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'count_training_forward')
counter = dict(forwards=0, examples=0, input_tokens=0, target_tokens=0)
scope = {'exposure': counter}
exec(compile(ast.Module(body=[function], type_ignores=[]), '<frozen-counter>', 'exec'), scope)

class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.weight = torch.nn.Parameter(torch.ones(3))
    def forward(self, input_ids, attention_mask, labels):
        return checkpoint(lambda x: (x*self.weight).square().sum(), input_ids.float(), use_reentrant=False)

tiny = Tiny()
hook = tiny.register_forward_pre_hook(scope['count_training_forward'], with_kwargs=True)
batch = dict(input_ids=torch.tensor([[1, 2, 0], [1, 3, 4]]),
             attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]]),
             labels=torch.tensor([[-100, 2, -100], [-100, 3, 4]]))
tiny(**batch).backward()
assert counter == dict(forwards=1, examples=2, input_tokens=5, target_tokens=3)
tiny.eval(); tiny(**batch)
assert counter['forwards'] == 1
tiny.train(); tiny(**batch).backward()
assert counter == dict(forwards=2, examples=4, input_tokens=10, target_tokens=6)
hook.remove()
report = dict(role='training_exposure_hook_check', trainer_sha256=hashlib.sha256(source).hexdigest(),
    torch=torch.__version__, counter=counter, excludes_padding_and_ignored_labels=True,
    excludes_eval=True, checkpoint_backward_not_double_counted=True)
Path('/content/training-exposure-check.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
