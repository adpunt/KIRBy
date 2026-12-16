"""Compare frequency rules with the preceding clean comparison, using the same rows."""
from pathlib import Path
import sys
import csv
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.framework.frequency_votes import frequency_lists, read
from experiments.framework.clean_reduction import result,sizes
from experiments.framework.clean_reduction_audit import audit


def proposals():
    def counts(x,y,models='either'):
        return ('count',models,x,y)
    for x,y in ((1,1),(2,2),(3,3),(4,5),(5,6),(10,12),(4,8)):
        yield f'top {x} at least {y}', 'equal',[counts(x,y)]*4
    for x,y in ((4,5),(5,6)):
        yield 'counts '+str(x),'equal',[counts(3,2),counts(10,12),counts(1,2,'pooled'),counts(x,y)]
    yield 'shares','equal',[('share','either',3,1/13),('share','either',1,1/8),
                            ('share','pooled',1,1/9),('budgets','either',2,1/4)]
    yield 'grouped','equal',[('axis','either',1,.075),('axis','either',3,49/96),
                             ('axis','pooled',1,31/240),('axis','pooled',1,1/7)]
    yield 'existing thresholds','equal',[('axis','pooled',x,y) for x,y in
                                          [(2,.20),(2,.20),(3,.10),(1,.10)]]
    for x in (1,2):
        yield f'weighted top {x}','inverse',[counts(x,1)]*4
    for field in range(4):
        yield f'weighted widen {field}','inverse',[counts(2 if i==field else 1,1) for i in range(4)]
    yield 'weighted count','inverse',[counts(x,1) for x in (1,2,1,2)]
    yield 'weighted strict','inverse',[counts(1,1),counts(2,1),counts(1,1),counts(2,9/7)]
    for threshold in (1,1.125):
        yield 'weighted budgets '+str(threshold),'inverse',[
            ('budget_count','either',x,y) for x,y in
            [(1,1),(2,1),(1,1),(2,threshold)]]


def report(directory):
    previous = {}
    with (directory/'clean_cutoffs.csv').open() as f:
        for row in csv.DictReader(f):
            if row['rule'] in ('conditional 3','best 1'):
                previous[row['dataset'],row['source'],row['model'],row['rule']] = row
    for r in read(directory/'frequency.jsonl.gz'):
        grid,src,ref,base = r['grid'],r['src'],r['ref'],r['base']
        for name,weight,rules in proposals():
            restore = r['source']=='calibrated'
            lists = frequency_lists([src],grid,rules,weight,restore)
            planned = sizes(lists,grid)
            independent = audit(src,lists,grid,base)
            for model in grid['models']:
                scores = result(src,ref,model,base.get(model),lists,planned[model])
                if scores['loss']!=independent[model]['gap'] or scores['surviving_rows']!=independent[model]['kept']:
                    raise ValueError('independent check failed')
                yield dict(dataset=r['ds'],source=r['source'],complete=r['complete'],fold=r['fold'],
                           rule=name,**scores,lists=json.dumps(lists,separators=(',',':')))
        for model in grid['models']:
            for name in ('conditional 3','best 1'):
                prior = previous[r['ds'],r['source'],model,name]
                row = result(src,ref,model,base.get(model),json.loads(prior['lists']),int(prior['planned_rows']))
                if any(str(v if v is not None else '')!=prior[k] for k,v in row.items()):
                    raise ValueError('earlier comparison mismatch')
                yield prior


if __name__=='__main__':
    writer = None
    for row in report(Path(sys.argv[1])):
        if writer is None:
            writer = csv.DictWriter(sys.stdout,fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
