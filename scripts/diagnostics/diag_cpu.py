# Diagnostic (CPU, fp32): same 1,000 validation jets, same weights, eval vs train mode.
import torch, numpy as np, torch.nn.functional as F
from ircpart.models import build_model
dev = torch.device('cpu'); torch.set_num_threads(2)
def score(model, idx, train_mode, bs=100):
    model.train(train_mode); torch.manual_seed(0)
    loss = 0.0; correct = 0; bad = 0
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            p4, mask, y = val_data.batch(idx[s:s + bs], dev)
            lg = model(p4, mask).float()
            bad += (~torch.isfinite(lg)).any(1).sum().item()
            loss += F.cross_entropy(lg, y, reduction='sum').item()
            correct += (lg.argmax(1) == y).sum().item()
    model.eval()
    return loss / len(idx), correct / len(idx), bad
idx = np.sort(np.random.default_rng(0).choice(len(val_data), 1000, replace=False))
for run, ck in [('irc_s1', 'last.pt'), ('irc_s0', 'best.pt')]:
    m = build_model('irc').to(dev)
    sd = torch.load(f'{PROJECT}/runs/{run}/{ck}', map_location=dev, weights_only=False)
    m.load_state_dict(sd['model'])
    for tm in (False, True):
        l, a, b = score(m, idx, tm)
        print(run, ck, 'step', sd.get('it'), 'train-mode' if tm else 'eval-mode ', 'fp32:', f'loss {l:.3f} acc {a:.3f} nonfinite {b}', flush=True)
