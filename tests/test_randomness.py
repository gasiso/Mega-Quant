"""Testes de estatística descritiva e auditoria formal de aleatoriedade."""

from __future__ import annotations

import numpy as np

from mega_quant.analytics.descriptive import analyze_descriptive, theoretical_sum_moments
from mega_quant.analytics.randomness import run_randomness_audit
from mega_quant.models import Draw


def _make_synthetic_uniform_draws(n: int = 1200, seed: int = 1234) -> list[Draw]:
    rng = np.random.default_rng(seed)
    draws: list[Draw] = []
    for i in range(1, n + 1):
        nums = tuple(sorted(int(x) for x in rng.choice(np.arange(1, 61), size=6, replace=False)))
        draws.append(Draw(contest=i, draw_date="2025-01-01", numbers=nums))
    return draws


def test_theoretical_sum_moments() -> None:
    mean, std = theoretical_sum_moments()
    assert mean == 183.0
    assert 40.5 < std < 40.65


def test_descriptive_and_randomness_audit_on_uniform_process() -> None:
    draws = _make_synthetic_uniform_draws(n=1500, seed=77)
    desc = analyze_descriptive(draws)
    assert desc.total_draws == 1500
    assert len(desc.number_stats) == 60
    assert abs(desc.sum_mean_empirical - 183.0) < 5.0
    assert abs(desc.mean_waiting_time_empirical - 9.0) < 0.8
    assert desc.bayesian_max_deviation_pct < 15.0

    audit = run_randomness_audit(draws)
    assert audit.total_pairs_tested == 1770
    assert audit.entropy_efficiency_pct > 99.5
    assert not audit.chi2_uniformity.reject_h0
    assert not audit.runs_test_sum.reject_h0
    assert not audit.autocorr_ljung_box.reject_h0
    assert not audit.waiting_time_geometric_test.reject_h0
    assert audit.pairs_significant_fdr_005 == 0
    assert audit.pairs_significant_bonferroni_005 == 0
