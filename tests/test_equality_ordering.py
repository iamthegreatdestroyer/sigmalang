"""
Equality and ordering checks for the small value classes.

Covers:
- SemanticGlyph: comparison must give a plain bool even when the glyph
  carries an embedding array, and glyphs must work as set members.
- WorkItem and SearchResult: all four ordering comparisons agree.

The ordering tests evaluate every comparison first and assert on the
collected results. Asserting them one after another would let a static
checker treat the later ones as already implied by the earlier ones.
"""

import heapq
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from sigmalang.api.types import GlyphTier, SemanticGlyph  # noqa: E402
from sigmalang.core.parallel_processor import WorkItem  # noqa: E402
from sigmalang.core.semantic_search import Document, SearchResult  # noqa: E402


def _compare(a, b):
    """Every ordering comparison of a against b: (<, <=, >, >=)."""
    return (a < b, a <= b, a > b, a >= b)


def _glyph(embedding=None, meaning="thing", glyph_id=1):
    return SemanticGlyph(
        glyph_id=glyph_id,
        tier=GlyphTier.DOMAIN,
        semantic_category="entity",
        base_meaning=meaning,
        binary_code=bytes([glyph_id]),
        embedding=embedding,
    )


@pytest.mark.unit
class TestSemanticGlyphEquality:
    def test_equal_embeddings_in_separate_arrays_compare_true(self):
        a = _glyph(np.ones(4, dtype=np.float32))
        b = _glyph(np.ones(4, dtype=np.float32))
        result = a == b
        assert result is True

    def test_different_embeddings_compare_false(self):
        a = _glyph(np.ones(4, dtype=np.float32))
        b = _glyph(np.zeros(4, dtype=np.float32))
        result = a == b
        assert result is False
        assert a != b

    def test_embedding_present_on_one_side_only(self):
        a = _glyph(np.ones(4, dtype=np.float32))
        b = _glyph(None)
        assert a != b
        assert _glyph(None) == _glyph(None)

    def test_embeddings_of_different_length_compare_false(self):
        a = _glyph(np.ones(4, dtype=np.float32))
        b = _glyph(np.ones(8, dtype=np.float32))
        assert a != b

    def test_other_fields_still_count(self):
        # Same id and tier, different meaning: not the same glyph.
        assert _glyph(meaning="thing") != _glyph(meaning="other")

    def test_glyphs_with_embeddings_work_in_sets_and_dicts(self):
        a = _glyph(np.ones(4, dtype=np.float32))
        b = _glyph(np.ones(4, dtype=np.float32))
        assert hash(a) == hash(b)
        assert b in {a}
        assert {a: "x"}[b] == "x"
        assert len({a, b}) == 1

    def test_comparison_with_another_type(self):
        assert _glyph() != "glyph"
        assert _glyph() != 1


@pytest.mark.unit
class TestWorkItemOrdering:
    def test_higher_priority_sorts_first(self):
        low = WorkItem(id=1, data="a", priority=0, created_at=1.0)
        high = WorkItem(id=2, data="b", priority=5, created_at=2.0)
        assert _compare(high, low) == (True, True, False, False)
        assert _compare(low, high) == (False, False, True, True)

    def test_older_item_first_at_equal_priority(self):
        older = WorkItem(id=1, data="a", priority=1, created_at=1.0)
        newer = WorkItem(id=2, data="b", priority=1, created_at=2.0)
        assert _compare(older, newer) == (True, True, False, False)
        assert _compare(newer, older) == (False, False, True, True)
        assert sorted([newer, older]) == [older, newer]

    def test_same_key_is_le_and_ge_but_not_lt_or_gt(self):
        a = WorkItem(id=1, data="a", priority=1, created_at=1.0)
        b = WorkItem(id=2, data="b", priority=1, created_at=1.0)
        assert _compare(a, b) == (False, True, False, True)

    def test_heap_pops_in_scheduling_order(self):
        items = [
            WorkItem(id=1, data="a", priority=0, created_at=1.0),
            WorkItem(id=2, data="b", priority=2, created_at=3.0),
            WorkItem(id=3, data="c", priority=2, created_at=2.0),
        ]
        heap = list(items)
        heapq.heapify(heap)
        order = [heapq.heappop(heap).id for _ in range(3)]
        assert order == [3, 2, 1]


@pytest.mark.unit
class TestSearchResultOrdering:
    def test_all_four_comparisons_follow_score(self):
        low = SearchResult(document=Document(id="a", text="alpha"), score=0.2)
        high = SearchResult(document=Document(id="b", text="beta"), score=0.9)
        assert _compare(low, high) == (True, True, False, False)
        assert _compare(high, low) == (False, False, True, True)
        assert max(low, high) is high

    def test_equal_scores(self):
        a = SearchResult(document=Document(id="a", text="alpha"), score=0.5)
        b = SearchResult(document=Document(id="b", text="beta"), score=0.5)
        assert _compare(a, b) == (False, True, False, True)
