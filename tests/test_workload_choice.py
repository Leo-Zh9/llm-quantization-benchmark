from pathlib import Path
import pytest
from qrc import workload_choice as w


def make(idx, memory, decode):
    return w.Variant(0,idx,str(idx),((1,),(0,),(1,),(0,),(1,),(0,)),memory,memory+100,decode,0,100,0)


def test_fixed_weights_absolute_and_scenarios():
    rates=(1,1,1,0,0,0)
    assert [w.weighted(rates,s) for s in w.WEIGHTS]==[50,75,25]
    assert [w.weighted((0,0,0,1,1,1),s) for s in w.WEIGHTS]==[50,25,75]
    assert w.weighted((0,0,0,0,0,0),w.WEIGHTS[0])==0


def test_buffer_budget_exact_and_no_fit():
    a,b=make(0,1536,10),make(1,1536.001,20)
    assert w.eligible((a,b),8192,2)==(a,)
    assert not w.eligible((a,b),32768,2)
    assert w.choose((),{},8192) is None


def test_absolute_tolerance_speed_and_tie_breaks():
    a,b,c,d=make(0,1200,10),make(1,1000,20),make(2,900,20),make(3,900,20)
    p=w.choose((a,b,c,d),{0:90,1:89.1,2:89,3:89},8192)
    assert p['idx']==2 and p['gap']==1 and p['best']==90
    assert w.choose((a,b),{0:90,1:88.9999},8192)['idx']==0
    assert w.choose((a,b),{0:90,1:89.1},8192)['idx']==1


def test_reproducible_all_fixed_cases_and_tables():
    data=w.load(w.scores.ROOT/'scores')
    rows=w.analyze(data)
    assert len(rows)==20 and sum(bool(x['eligible']) for x in rows.values())==18
    changed=[]
    for key,row in rows.items():
        if row['eligible']:
            assert all(p['gap']<=1+w.EPSILON for p in row['picks'])
            changed.extend((key,j) for j in (1,2) if row['picks'][j]['idx']!=row['picks'][0]['idx'])
    assert len(changed)==4 and {key[0] for key,j in changed}=={3}
    assert rows[3,8192,2]['picks'][1]['balanced_regret']==pytest.approx(1.64,abs=.01)
    assert data[4,rows[4,8192,2]['picks'][0]['idx']].name=='Q8_0'
    assert data[4,rows[4,32768,2]['picks'][0]['idx']].name=='Q5_K_M'
    assert rows[3,8192,4]['differ_draws'][1]==1085
    report=(w.scores.ROOT/'reports/workload-priority-choice.md').read_text()
    tables=report.split('<!-- BEGIN GENERATED TABLES -->\n',1)[1].split('\n<!-- END GENERATED TABLES -->',1)[0]
    assert w.render(rows,data)==tables
