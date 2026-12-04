import torch
import pytest
from fusion import FusionModule
from metrics import evaluate

RECT=[[0,0],[4,0],[4,2],[0,2]]


def test_duplicate_and_reversed_axis():
    result=evaluate({"a":[RECT]},[("a",.9,RECT[2:]+RECT[:2]),("a",.5,RECT)])
    assert result["tp"]==1 and result["ap"]==1 and result["angle_mae"]==0


def test_false_alarm_before_match():
    result=evaluate({"a":[RECT],"b":[]},[("b",1,RECT),("a",.7,RECT)])
    assert result["ap"]==.5


def test_empty():
    assert evaluate({"a":[RECT]},[])["recall"]==0


def test_fusion():
    model=FusionModule(16)
    a,b=torch.randn(2,1,9,16)
    z=model(a,b)
    torch.testing.assert_close(z,(a+b)/2)
    z.square().mean().backward()
    assert model.gate[-1].weight.grad.norm()>0
    with pytest.raises(ValueError):
        model(a,b[:,:4])


def test_center_roundtrip():
    from centers import targets, decode
    p = [[40,50],[100,110],[90,120],[30,60]]
    t = targets([p])
    t[0] = t[0]*24-12
    (score, box), = list(decode(t))
    result = evaluate({"a":[p]}, [("a",score,box)], .999)
    assert result["tp"] == 1
    assert result["angle_mae"] < .001


def test_m4_blocks(tmp_path,monkeypatch):
    import json
    import m4_train
    monkeypatch.setattr(m4_train, "DATA", tmp_path)
    (tmp_path/"m4_instructions.jsonl").write_text("\n".join(
        json.dumps({"tile":str(i),"corners_900":[]}) for i in range(96)))
    _, groups = m4_train.split()
    assert [len(g) for g in groups.values()] == [48,12,36]
    assert len(set(sum(groups.values(),[]))) == 96
