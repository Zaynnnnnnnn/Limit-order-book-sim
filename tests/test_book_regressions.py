"""Regression tests for bugs found in review. Each test reproduces a real failure."""
import pytest

from src.matching_engine import MatchingEngine
from src.types import Cancel, Limit, Market, Side


def test_liquidity_readded_at_swept_price_is_matchable():
    """A sweep that exhausts a level used to drop it from the heap but not the dict,
    so new orders at that price were invisible and unmatchable."""
    e = MatchingEngine()
    e.process(Limit("S1", Side.SELL, 100, 5))
    e.process(Market("B1", Side.BUY, 10))          # eats S1, tries to eat more -> level exhausted
    e.process(Limit("S2", Side.SELL, 100, 5))       # same price again
    assert e.book.best_ask() == 100
    trades = e.process(Market("B2", Side.BUY, 5))
    assert [(t.maker_order_id, t.qty) for t in trades] == [("S2", 5)]


def test_cancelled_only_level_is_not_best_bid():
    e = MatchingEngine()
    e.process(Limit("B1", Side.BUY, 99, 5))
    e.process(Limit("B2", Side.BUY, 98, 5))
    e.process(Cancel("B1"))
    assert e.book.best_bid() == 98


def test_crossing_limit_matches_readded_level():
    e = MatchingEngine()
    e.process(Limit("S1", Side.SELL, 100, 5))
    e.process(Market("B1", Side.BUY, 10))
    e.process(Limit("S2", Side.SELL, 100, 5))
    e.process(Limit("S3", Side.SELL, 105, 5))
    trades = e.process(Limit("B2", Side.BUY, 103, 5))
    assert [(t.maker_order_id, t.price) for t in trades] == [("S2", 100)]


def test_duplicate_order_id_rejected_even_if_fully_filled():
    e = MatchingEngine()
    e.process(Limit("S1", Side.SELL, 100, 5))
    e.process(Market("B1", Side.BUY, 5))            # B1 never rests, used to be forgotten
    with pytest.raises(ValueError):
        e.process(Market("B1", Side.BUY, 1))
