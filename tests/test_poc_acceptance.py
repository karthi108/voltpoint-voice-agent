"""The portfolio demo's published scenario matrix is executable without inference."""
from poc_acceptance import run_acceptance


def test_poc_acceptance_matrix():
    total, errors = run_acceptance()
    assert total >= 30
    assert errors == []
