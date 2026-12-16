#!/usr/bin/env python3
"""Crash check for f43_flip_damage_map.py, 2026-12-16.

No dataset and no search: 240 molecules built from real scaffold cores, two
representations of random numbers, labels tied to one feature. It checks that the
experiment writes its rows, that a rerun writes none again, that a slice of the
units is the same work split in two, and that each guard stops the run it should.

Run:  python tests/experiments/framework/_smoke_f43.py
"""
import os, sys, warnings, json, glob
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(v,'1')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK','TRUE')
os.environ.setdefault('KIRBY_LGBM_THREADS','1')
os.environ['KIRBY_NO_COLD_SEARCH']='1.0'; os.environ['KIRBY_COLD_SEARCH_MAX_CONFIGS']='0'
_R=os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','..'))
import tempfile
os.environ.setdefault('KIRBY_CACHE_DIR', tempfile.mkdtemp(prefix='f43_smoke_'))
for p in ('src','tests','tests/experiments','tests/experiments/framework'):
    sys.path.insert(0, os.path.join(_R,p))
warnings.filterwarnings('ignore')
import numpy as np
import f43_flip_damage_map as f43

# 300 molecules, real-ish scaffold families, binary labels tied to feature 0.
cores=['c1ccccc1','c1ccncc1','C1CCCCC1','c1ccc2ccccc2c1','c1cscc1','C1CCNCC1',
 'c1ccc(cc1)-c1ccccc1','c1cc2cccc3cccc1c23','C1CCOC1','c1ccc2[nH]ccc2c1',
 'C1CCCC1','c1ccc2ncccc2c1','c1ccc2occc2c1','C1CCCNC1','c1cnc2ccccc2c1',
 'C1COCCN1','c1ccc2sccc2c1','C1CCCCCC1','c1cnccn1','C1CNCCN1',
 'c1ccc2[nH]nnc2c1','C1CCCCCCC1','c1cc2ccccc2cc1','C1COCCO1']
tails=['','C','CC','CCC','CO','CCO','CN','CCN','CCCC','OC']
smiles=[c+t for c in cores for t in tails]
n=len(smiles)
rng=np.random.RandomState(0)
X1=rng.randn(n,20).astype(np.float32)
X2=(rng.rand(n,64)>0.7).astype(np.float32)
y=(X1[:,0]+rng.randn(n)*0.5>0).astype(np.int64)
groups=np.repeat(np.arange(n//10),10)[:n]
data={'reps':{'ecfp4':X1,'pdv':X2},'labels':y,'groups':groups,'smiles':smiles,
      'task_type':'classification','augmentations':None}
print(f'{n} molecules')

out=os.path.join(tempfile.mkdtemp(prefix='f43_rows_'),'out')
os.system(f'rm -rf {out}')
PAIRS=(('lightgbm','ecfp4'),('lightgbm','pdv'))
print('--- ceiling + run, level 0.20, group_fraction 0.5, fold 0, 2 draws ---')
f43.run(data,'synthetic_clf',out,pairs=PAIRS,level=0.20,group_fraction=0.5,
        folds=(0,),draws=(0,1))
rows=[json.loads(l) for f in glob.glob(out+'/**/rows*.jsonl',recursive=True)
      for l in open(f)]
print(f'\n{len(rows)} rows written')
errs=[r for r in rows if r['error']]
print(f'{len(errs)} rows carry an error')
for e in errs[:3]: print('  ', e['condition'], e['error'][:110])
print('\nconditions:', sorted({r["condition"] for r in rows}))
print('score_source:', sorted({r["score_source"] for r in rows if r["score_source"]}))
print('level_unit:', sorted({str(r["level_unit"]) for r in rows}))
print('\nAUROC, lightgbm on ecfp4, draw 0:')
for r in sorted(rows, key=lambda r:(r['condition'],r['draw'])):
    if r['model']=='lightgbm' and r['rep']=='ecfp4' and r['draw']==0:
        print(f"  {r['condition']:<20}{r['score']:.4f}  moved {r['n_train_labels_moved']}")
print('\n--- resume: rerun writes nothing new ---')
f43.run(data,'synthetic_clf',out,pairs=PAIRS,level=0.20,group_fraction=0.5,
        folds=(0,),draws=(0,1))
rows2=sum(1 for f in glob.glob(out+'/**/rows*.jsonl',recursive=True) for _ in open(f))
print(f'rows after rerun: {rows2} (was {len(rows)})')


print()
cores=['c1ccccc1','c1ccncc1','C1CCCCC1','c1ccc2ccccc2c1','c1cscc1','C1CCNCC1',
 'c1ccc(cc1)-c1ccccc1','c1cc2cccc3cccc1c23','C1CCOC1','c1ccc2[nH]ccc2c1',
 'C1CCCC1','c1ccc2ncccc2c1','c1ccc2occc2c1','C1CCCNC1','c1cnc2ccccc2c1',
 'C1COCCN1','c1ccc2sccc2c1','C1CCCCCC1','c1cnccn1','C1CNCCN1',
 'c1ccc2[nH]nnc2c1','C1CCCCCCC1','c1cc2ccccc2cc1','C1COCCO1']
tails=['','C','CC','CCC','CO','CCO','CN','CCN','CCCC','OC']
smiles=[c+t for c in cores for t in tails]; n=len(smiles)
rng=np.random.RandomState(0)
X1=rng.randn(n,20).astype(np.float32); X2=(rng.rand(n,64)>0.7).astype(np.float32)
y=(X1[:,0]+rng.randn(n)*0.5>0).astype(np.int64)
groups=np.repeat(np.arange(n//10),10)[:n]
base=dict(reps={'ecfp4':X1,'pdv':X2},labels=y,groups=groups,smiles=smiles,
          augmentations=None)
P=(('lightgbm','ecfp4'),)
out=os.path.join(tempfile.mkdtemp(prefix='f43_rows_b_'),'out')

def guard(name, **kw):
    os.system(f'rm -rf {out}')
    d=dict(base, task_type=kw.pop('task_type','classification'))
    if kw.pop('drop_groups', False):
        # noise_groups_for builds the families from the SMILES, so a dataset with
        # neither has no families and a grouped flip has nothing to mislabel.
        d = dict(d, smiles=None, groups=None)
    try:
        f43.run(d,'synthetic_clf',out,pairs=P,folds=(0,),draws=(0,),**kw)
        print(f'  {name}: ran (no guard fired)')
    except SystemExit as e:
        print(f'  {name}: SystemExit -> {str(e)[:150]}')

print('guards:')
guard('regression dataset', task_type='regression', level=0.20, group_fraction=0.5)
guard('rate above the ceiling', level=0.20, group_fraction=0.2)
guard('no scaffold groups', level=0.20, group_fraction=0.5, drop_groups=True)

print('\nslice 0/2 then 1/2, then all:')
os.system(f'rm -rf {out}')
d=dict(base, task_type='classification')
for s in ('0/2','1/2'):
    f43.run(d,'synthetic_clf',out,slice_=s,pairs=P,level=0.20,
            group_fraction=0.5,folds=(0,),draws=(0,))
files=sorted(glob.glob(out+'/**/rows*.jsonl',recursive=True))
tot=0
for f in files:
    k=sum(1 for _ in open(f)); tot+=k
    print(f'  {os.path.basename(f)}: {k} rows')
os.system(f'rm -rf {out}')
f43.run(d,'synthetic_clf',out,pairs=P,level=0.20,group_fraction=0.5,
        folds=(0,),draws=(0,))
whole=sum(1 for f in glob.glob(out+'/**/rows*.jsonl',recursive=True) for _ in open(f))
print(f'  sliced total {tot}, unsliced {whole}, equal={tot==whole}')
