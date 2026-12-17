import numpy as np
from vectorprism.retrieval_engine import PSMRetrievalEngine
from vectorprism.tensor_contract import PSMTensorContract as C


def test_disabled_channels_do_not_vote_before_top_k():
    def vec(x, noise):
        v = np.zeros(1024, np.float32)
        v[:16] = C.pack_header(C.BIT_DENSE | C.BIT_IDENTITY, 1, 0, 0)
        v[16:18] = x
        v[384:512] = noise
        v[896:] = noise
        return v
    q = vec([1, 0], 1000)
    good, bad = vec([1, 0], -1000), vec([0, 1], 1000)
    class DB:
        def query_dense_slice(self, **kw):
            return [dict(document_id='bad', tensor_1024d=bad),
                    dict(document_id='good', tensor_1024d=good)]
    engine = PSMRetrievalEngine(DB(), enabled_channels={"dense":True,"identity":True})
    assert engine.search(q, "why", top_k=1)[0]["document_id"] == "good"
    bad[896:] = np.nan
    assert engine.search(q, "why", top_k=1)[0]["document_id"] == "good"
