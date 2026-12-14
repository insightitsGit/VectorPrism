from types import SimpleNamespace
import numpy as np
import torch
import pytest
from vectorprism.relation_discovery import RelationDiscovery

def checkpoint():
    table = torch.nn.Embedding(2,128)
    with torch.no_grad():
        table.weight.zero_()
        table.weight[0,0]=2
        table.weight[1,0]=-2
    return dict(enabled_channels={"relational":True},relation_table=SimpleNamespace(table=table),relation_vocab=SimpleNamespace(itos=["directed","directed_by"]),model_version=1)

def tensor(x):
    t=np.zeros(1024)
    t[384]=x
    return t

def test_direction_and_abstention():
    d=RelationDiscovery(checkpoint(),max_distance=.1,min_margin=.5)
    assert d.nominate(tensor(0),tensor(2))["relation"]=="directed"
    assert d.nominate(tensor(2),tensor(0))["relation"]=="directed_by"
    assert d.nominate(tensor(0),tensor(0)) is None
    assert d.nominate(tensor(0),tensor(20)) is None
    assert d.nominate(tensor(0),tensor(2))["reasoning_admission"] is False

def test_disabled():
    c=checkpoint()
    c["enabled_channels"]={}
    with pytest.raises(ValueError):
        RelationDiscovery(c,max_distance=1,min_margin=0)
