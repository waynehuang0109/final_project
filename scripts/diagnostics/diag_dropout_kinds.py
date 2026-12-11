# Which dropout matters? Turn on one kind at a time (model otherwise in eval mode).
import torch.nn as nn
def score_partial(model, idx, attn, other, bs=100):
    model.eval()
    for blk in list(model.net.blocks) + list(model.net.cls_blocks):
        blk.attn.train(attn)                       # attention-weight dropout (inside SDPA)
        for mod in [blk.drop] + [x for x in blk.ffn if isinstance(x, nn.Dropout)]:
            mod.train(other)                       # residual + feed-forward dropout
    torch.manual_seed(0); loss = 0.0; correct = 0
    with torch.no_grad():
        for s in range(0, len(idx), bs):
            p4, mask, y = val_data.batch(idx[s:s + bs], dev)
            lg = model(p4, mask).float()
            loss += F.cross_entropy(lg, y, reduction='sum').item()
            correct += (lg.argmax(1) == y).sum().item()
    model.eval()
    return loss / len(idx), correct / len(idx)
m = build_model('irc').to(dev)
m.load_state_dict(torch.load(f'{PROJECT}/runs/irc_s1/last.pt', map_location=dev, weights_only=False)['model'])
for attn, other in [(True, False), (False, True)]:
    l, a = score_partial(m, idx, attn, other)
    print(f'irc_s1 step 3500: attention dropout {"on " if attn else "off"}, residual/FFN dropout {"on " if other else "off"}: loss {l:.3f} acc {a:.3f}', flush=True)
