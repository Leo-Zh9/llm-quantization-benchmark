from pathlib import Path
import shutil

import pytest

from qrc import score_retention as r


def test_exact_pair_counts_and_decomposition():
    cell=r.paired((0,1,2,3,3))
    assert (cell.n,cell.ref,cell.quant,cell.lost,cell.gained)==(5,3,3,1,1)
    assert cell.loss==pytest.approx(100/3) and cell.gain==50
    assert cell.delta==0 and cell.discord==40
    result=r.macro([cell])
    assert result['retention']==100 and result['loss_penalty']==result['gain_credit']
    assert result['retention']==pytest.approx(100-result['loss_penalty']+result['gain_credit'])
    assert r.paired((0,1)).loss is None and r.paired((2,3)).gain is None


def test_pooled_vs_checkpoint_vs_family_and_fixed_eligibility():
    cells=[r.Paired(10,1,1,0),r.Paired(10,10,1,0),r.Paired(10,0,0,0)]
    assert r.pool(cells).loss==pytest.approx(200/11)
    mean,n=r.grouped(cells,'loss',((0,),(1,),(2,)))
    assert mean==55 and n==2
    weighted,n=r.grouped(cells,'loss',((0,1),(2,)))
    assert weighted==55 and n==1
    groups=r.eligible(cells,'loss',((0,),(1,),(2,)))
    changed=[r.Paired(10,0,0,0),cells[1],cells[2]]
    assert r.grouped(changed,'loss',groups,fixed=True)[0] is None
    assert r.interval([0.]*94,100)['bounds'] is None
    assert r.interval([0.]*95,100)['bounds']==[0.,0.]


def test_lower_baseline_amplifies_both_loss_and_gain():
    low=r.macro([r.Paired(100,20,5,5)])
    high=r.macro([r.Paired(100,80,5,5)])
    assert low['retention']==high['retention']==100
    assert low['loss_penalty']==low['gain_credit']==25
    assert high['loss_penalty']==high['gain_credit']==6.25
    assert r.reversal({0:{'accuracy':40,'retention':100},1:{'accuracy':80,'retention':90},2:{'accuracy':80,'retention':91}},(0,1,2))=={'reversed':2,'total':3}


def test_exact_outcome_bytes_reject_even_count_preserving_flip(tmp_path):
    src=r.scores.ROOT/'scores'; dest=tmp_path/'scores';shutil.copytree(src,dest)
    p=dest/'0_0.csv'; lines=p.read_text().splitlines()
    i=next(i for i,x in enumerate(lines) if x.startswith('0,') and x.endswith(',0'))
    j=next(i for i,x in enumerate(lines) if x.startswith('0,') and x.endswith(',1'))
    lines[i]=lines[i][:-1]+'1';lines[j]=lines[j][:-1]+'0'
    p.write_text('\n'.join(lines)+'\n')
    assert r.scores.validate(dest)==14448  # aggregate alone cannot identify that swap
    with pytest.raises(ValueError,match='outcome files differ'):
        r.load(dest)


def test_full_frozen_score_only_report_reproducible():
    data=r.load(r.scores.ROOT/'scores')
    suites,macros,reversals=r.analyze(data)
    assert suites['Q4_K_M',2]['family_loss']==pytest.approx(35.8580522964,abs=.0001)
    assert suites['Q4_K_M',4]['checkpoint_losses'][0]==pytest.approx(100*33/62)
    qwen=macros[0,'Q5_K_M']
    assert (qwen['lost'],qwen['gained'],qwen['discordant'])==(43,44,87)
    assert sum(x['all']['reversed'] for x in reversals.values())==13
    report=(r.scores.ROOT/'reports/score-retention-analysis.md').read_text()
    tables=report.split('<!-- BEGIN GENERATED TABLES -->\n',1)[1].split('\n<!-- END GENERATED TABLES -->',1)[0]
    assert r.render((suites,macros,reversals))==tables
