"""Self-ingest enabler — `ingest_book(node_type=…)` stamps the fragment node type. The
substrate's own physics corpus (SELF_CORPUS_NODE_TYPE) must stay OUT of the analogy forks
(no physics→physics bridging) while a user-chosen book stays a legit fork-source."""
from types import SimpleNamespace

from api.runtime import Runtime
from process.analogy import KNOWN_NODE_TYPES, SELF_CORPUS_NODE_TYPE, is_known_node


def _node(node_type):
    return SimpleNamespace(type=node_type, extras={})


def test_self_corpus_type_is_not_a_fork_source():
    # Invariant: the self-physics corpus is deliberately NOT a known (fork) type.
    assert SELF_CORPUS_NODE_TYPE not in KNOWN_NODE_TYPES
    assert not is_known_node(_node(SELF_CORPUS_NODE_TYPE))   # → find_tuning_forks skips it
    assert is_known_node(_node("book_text"))                 # a user-chosen book = fork-source
    assert is_known_node(_node("user_message"))


def test_ingest_book_threads_node_type():
    rt = Runtime(auto_load=False)
    self_ids = rt.ingest_book(
        "Фазовый портрет — это мгновенное состояние субстрата.",
        node_type=SELF_CORPUS_NODE_TYPE, ticks_per_fragment=0,
    )
    book_ids = rt.ingest_book("A user-chosen book line.", ticks_per_fragment=0)
    assert self_ids and book_ids
    self_node = rt.graph.get_node(self_ids[0])
    book_node = rt.graph.get_node(book_ids[0])
    # Self-physics: stamped + excluded from forks (but still in the graph for RAG).
    assert self_node.type == SELF_CORPUS_NODE_TYPE
    assert not is_known_node(self_node)
    # Default: a user-chosen book stays a legit fork-source (unchanged behaviour).
    assert book_node.type == "book_text"
    assert is_known_node(book_node)
