from pathlib import Path
import sys
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from experiments.framework.frequency_votes import frequency_lists, matrices, members, votes
from experiments.reduced_search import Score, Search

GRID = dict(models=['rf','svm','dnn'],budgets=[10,20],importance_methods=['a','b','c'],
            allocation_methods=['power_2'],internal_evaluators=['match','rf'],rep_counts=[2,None])


def search(swapped=False):
    data = []
    for model in GRID['models']:
        for budget in GRID['budgets']:
            for i,(method,count) in enumerate([('a',2),('a',None),('b',None)]):
                if swapped:
                    method = 'b' if method=='a' else 'a'
                value = (.4,.5,.5)[i] if budget==10 else (.7,.65,.6)[i]
                data.append(Score(model,budget,(method,'power_2',model,count),value,(value,),None))
    return Search(dict(metric='rmse'),data,0)


def test_slots_and_distinct_budgets_differ_and_credit_ties():
    conf,axis = matrices([search()],GRID,3,check=True)
    i = members(GRID).index(('importance_method','a'))
    assert conf[1,0,i].tolist()==[3,5,2,2,2,5]
    assert conf[1,0,i+1].tolist()==[2,5,2,2,2,5]
    assert axis[1,0,0,i,0]==3
    assert axis[1,0,0,i+1,0]==2
    assert axis[1,0,0,i+2,1]==0


def test_outer_fold_union_and_absence():
    rules = [('count','either',1,1)]*4
    assert frequency_lists([search()],GRID,rules,'inverse',False)['importance_methods']==['a']
    assert frequency_lists([search(),search(True)],GRID,rules,'inverse',False)['importance_methods']==['a','b']
    assert frequency_lists([search()],GRID,rules,'inverse',True)['importance_methods']==['a','c']
    bad = search()
    bad.scores.pop()
    bad.scores = bad.scores[:-2]
    with pytest.raises(ValueError,match='model or budget'):
        frequency_lists([bad],GRID,rules,'equal',False)


def test_exact_reciprocal_threshold_and_three_models():
    grid = dict(GRID,budgets=list(range(8)))
    data = [Score(m,b,('a' if b==0 else 'b','power_2',m,2),float(b),(float(b),),None)
            for m in grid['models'] for b in grid['budgets']]
    src = Search(dict(metric='rmse'),data,0)
    lists = frequency_lists([src],grid,[('budget_count','either',1,1)]*4,'inverse',False)
    assert lists['importance_methods']==['a','b']
    assert votes(src,grid,1,'inverse')[0,2,0,0]==840
    assert frequency_lists([src],grid,[('count','pooled',1,3)]*4,'equal',False)['importance_methods']==['a','b']
