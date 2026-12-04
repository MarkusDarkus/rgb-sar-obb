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

