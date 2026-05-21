"""wave_search arc-topic bias — _most_on_topic picks the resonant candidate
closest to the active arc topic. Pure (stub encoder + graph), fast."""

import numpy as np

from process.wave_search import _most_on_topic


class _Enc:
    def encode(self, text):
        return np.asarray([1.0, 0.0])      # the "topic" points along x


class _Node:
    def __init__(self, emb):
        self.embedding = np.asarray(emb, dtype=float)


class _Graph:
    def __init__(self, nodes):
        self._nodes = nodes

    def get_node(self, nid):
        return self._nodes.get(nid)


class _RT:
    def __init__(self, nodes):
        self.text_encoder = _Enc()
        self.graph = _Graph(nodes)


def test_most_on_topic_picks_topic_aligned_candidate():
    rt = _RT({1: _Node([0.0, 1.0]),     # orthogonal to topic
              2: _Node([1.0, 0.0])})    # aligned with topic
    candidates = [(1, 0.9), (2, 0.7)]   # node 1 has the higher PHASE similarity
    nid, phase_sim = _most_on_topic(rt, candidates, "topic")
    assert nid == 2                     # but node 2 is on-topic → chosen
    assert phase_sim == 0.7             # its phase similarity carried through


def test_most_on_topic_none_when_no_nodes():
    rt = _RT({})                        # get_node returns None for all
    assert _most_on_topic(rt, [(1, 0.5)], "topic") is None
