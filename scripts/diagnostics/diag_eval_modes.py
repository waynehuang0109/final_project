# Diagnostic: why does IRC-ParT seed 1 score near chance in eval mode while its training loss falls?
# Evaluates the same validation jets with the same weights four ways: eval/train mode x fp16/fp32.
# Run in the Colab notebook after the data cell (uses PROJECT, val_data, dev).
import torch, numpy as np, torch.nn.functional as F
from ircpart.models import build_model
dev = torch.device('cuda')

def score(model, data, idx, train_mode, amp, bs=256, seed=0):
    model.train(train_mode)
    torch.manual_seed(seed)
    loss, correct, nonfinite = 0.0, 0, 0
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            p4, mask, y = data.batch(idx[s:s + bs], dev)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = model(p4, mask)
            logits = logits.float()
            nonfinite += (~torch.isfinite(logits)).any(1).sum().item()
            loss += F.cross_entropy(logits, y, reduction='sum').item()
            correct += (logits.argmax(1) == y).sum().item()
    model.eval()
    return loss / len(idx), correct / len(idx), nonfinite

rng = np.random.default_rng(0)
idx = np.sort(rng.choice(len(val_data), 5000, replace=False))   # 5k jets from all classes
for run, ck in [('irc_s1', 'last.pt'), ('irc_s0', 'best.pt')]:
    m = build_model('irc').to(dev)
    m.load_state_dict(torch.load(f'{PROJECT}/runs/{run}/{ck}', map_location=dev, weights_only=False)['model'])
    for train_mode in (False, True):
        for amp in (True, False):
            l, a, nf = score(m, val_data, idx, train_mode, amp)
            print(f'{run}/{ck:8s} mode={"train" if train_mode else "eval "} {"fp16" if amp else "fp32"}: '
                  f'loss {l:.3f}  acc {a:.4f}  non-finite rows {nf}')
