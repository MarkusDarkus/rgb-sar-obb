import numpy as np
from score import Scores

def test_one_reference_can_only_match_once():
    points=np.array([[[0.,0.],[.4,.4],[.3,.5],[-.1,.1]]])
    scores=Scores()
    scores.add(points,np.array([0]),np.repeat(points,2,axis=0),np.array([0,0]),np.array([.8,.7]))
    row=scores.report()["bridge"]
    assert row["tp"]==1 and row["precision"]==.5 and row["recall"]==1
    assert row["ap5095"]==1 and row["angle_mae"]<1e-5

def test_localization_does_not_count_as_correct_class():
    points=np.array([[[0.,0.],[1.,0.],[1.,.2],[0.,.2]]])
    scores=Scores()
    scores.add(points,np.array([0]),points,np.array([1]),np.array([.9]))
    rows=scores.report()
    assert rows["bridge"]["tp"]==0 and rows["harbor"]["pred"]==1

def test_no_candidate_preserves_denominator():
    points=np.array([[[0.,0.],[1.,0.],[1.,.2],[0.,.2]]])
    scores=Scores();scores.add(points,np.array([2]),points[:0],np.array([],int),np.array([]))
    item=scores.report()["oil tank"]
    assert item["gt"]==1 and item["pred"]==0 and item["recall"]==0
