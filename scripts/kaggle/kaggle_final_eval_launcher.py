import glob, os, json, shutil, hashlib
os.chdir('/kaggle/working')
NB = 'jetclass-irc-train.ipynb'
src = [f for f in glob.glob('/kaggle/input/**/' + NB, recursive=True) if 'jet-model' in f]
print(src); assert len(src) == 1
nb = json.load(open(src[0]))
rep = [('nn.Dropout(dropout), nn.LayerNorm(dim * ffn_ratio)', 'nn.LayerNorm(dim * ffn_ratio), nn.Dropout(dropout)'),
       ("for log in sorted(glob.glob('/kaggle/input/**/*_s[0-9]/log.json', recursive=True)):", "for log in []:"),
       ('OPEN_TEST = False', 'OPEN_TEST = True')]
for old, new in rep:
    n = 0
    for c in nb['cells']:
        s = ''.join(c['source'])
        n += s.count(old)
        c['source'] = s.replace(old, new)
    assert n == 1, (old, n)
json.dump(nb, open(NB, 'w'))
SRC = {'part_s0': 'jetclass-irc-runs', 'pfn_s0': 'jetclass-irc-runs', 'part_s1': 'jetclass-irc-runs',
       'part_s2': '153c6f701', 'pfn_s2': '153c6f701',
       'irc_s0': 'fork-of-fork-of', 'irc_s1': 'fork-of-fork-of', 'irc_s2': 'notebook4824e08907'}
RUNS = '/kaggle/working/jetclass_irc/runs'
man = {}
for run, key in SRC.items():
    c = [os.path.dirname(f) for f in glob.glob(f'/kaggle/input/**/{run}/log.json', recursive=True) if key in f]
    print(run, key, c)
    assert len(c) == 1, (run, c)
    h = json.load(open(c[0] + '/log.json'))['history']
    assert h[-1]['it'] == 10000, (run, h[-1]['it'])
    shutil.copytree(c[0], f'{RUNS}/{run}')
    man[run] = {'source': c[0], 'last_it': h[-1]['it'], 'best_val_acc': max(r['val_acc'] for r in h),
                'best_pt_sha1': hashlib.sha1(open(c[0] + '/best.pt', 'rb').read()).hexdigest()[:12]}
man['pfn_s1'] = {'source': 'retrained in this notebook (same seed, code, budget); the original checkpoint is in fork-of-fork Version 1 output (best val acc 0.5781), not attachable'}
json.dump(man, open('/kaggle/working/jetclass_irc/final_eval_manifest.json', 'w'), indent=1)
for k, v in man.items(): print(k, v)
!jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 jetclass-irc-train.ipynb
