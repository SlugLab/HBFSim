import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pytest
from paired_wait import check_block, orders


def test_balance_and_cold_pages():
    assert ["".join(o) for o in orders(2)] == ["ZNNZ", "NZZN"]
    rows = [
        dict(
            mode=m,
            tokens=[[5, 9]],
            pages=77,
            wait_ns=0 if m == "Z" else 9,
            wall_ms=10 if m == "Z" else 11,
            events=2,
        )
        for m in "ZNNZ"
    ]
    assert check_block(rows, [[5, 9]]) == 1
    for key, value in [("pages", 0), ("wait_ns", 4), ("tokens", [[8, 7]])]:
        with pytest.raises(ValueError):
            check_block([dict(rows[0], **{key: value}), *rows[1:]], [[5, 9]])


def test_nonzero_wait_needs_the_same_launches_and_cold_pages():
    from paired_wait import verify_settle

    stats = dict(status="AVAILABLE", critical_wait_ns=128, realized_wait_ns=133)
    baseline = dict(mode="apply", timeouts=0, launches=2, pages=32, realized_ns=0)
    measured = dict(baseline, realized_ns=133)
    verify_settle(baseline, measured, stats)
    with pytest.raises(ValueError):
        verify_settle(baseline, dict(measured, pages=28), stats)
