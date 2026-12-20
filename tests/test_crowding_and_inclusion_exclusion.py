"""Testes do Modelo Empírico Brasileiro de Crowding e Inclusão-Exclusão Exata."""

from __future__ import annotations

import math

from mega_quant.analytics.crowding_model import EmpiricalCrowdingModel
from mega_quant.analytics.probability import (
    pairwise_both_win_probability_6,
    portfolio_inclusion_exclusion_probs_6,
)
from mega_quant.config import DEFAULT_DB_PATH, TOTAL_COMBINATIONS
from mega_quant.data.repository import MegaQuantRepository


def test_exact_pairwise_intersection_probabilities() -> None:
    # Quina simultânea é impossível se interseção <= 3
    for ov in (0, 1, 2, 3):
        assert pairwise_both_win_probability_6(ov, 5) == 0.0
    # Interseção 4: exatamente 4 sorteios em 50.063.860 dão >= 5 em ambos
    assert math.isclose(pairwise_both_win_probability_6(4, 5), 4 / TOTAL_COMBINATIONS, rel_tol=1e-12)
    # Interseção 5: 55 sorteios (s=5 + 1 restante) + 5 sorteios (s=4 + a1 + b1) = 60 sorteios exatos
    assert math.isclose(pairwise_both_win_probability_6(5, 5), 60 / TOTAL_COMBINATIONS, rel_tol=1e-12)

    # Quadra simultânea é exatamente 0 para sobreposição 0 ou 1 (pelo Princípio da Casa dos Pombos: 4+4-6=2)
    # e cresce estritamente a partir de sobreposição 2 até 6
    q4_probs = [pairwise_both_win_probability_6(o, 4) for o in range(7)]
    assert q4_probs[0] == 0.0 and q4_probs[1] == 0.0
    assert all(q4_probs[i] < q4_probs[i + 1] for i in range(1, 6))


def test_inclusion_exclusion_proves_low_overlap_beats_high_overlap() -> None:
    # 2 jogos disjuntos vs 2 jogos compartilhando 5 dezenas
    disjoint = [(1, 2, 3, 4, 5, 6), (7, 8, 9, 10, 11, 12)]
    redundant = [(1, 2, 3, 4, 5, 6), (1, 2, 3, 4, 5, 7)]

    p_disj = portfolio_inclusion_exclusion_probs_6(disjoint)
    p_red = portfolio_inclusion_exclusion_probs_6(redundant)

    # Sena é exatamente igual (2 / 50.063.860) pois jogos distintos são mutuamente exclusivos
    assert math.isclose(p_disj["sena"], p_red["sena"], rel_tol=1e-12)
    # Quina e Quadra são ESTRITAMENTE maiores nos jogos disjuntos!
    assert p_disj["at_least_quina"] > p_red["at_least_quina"]
    assert p_disj["at_least_quadra"] > p_red["at_least_quadra"]


def test_brazilian_empirical_crowding_model_rankings() -> None:
    model = EmpiricalCrowdingModel.fallback_default()

    # Combinação com campeãs impopulares reais no Brasil (30, 31, 40, 41, 50, 52)
    k4_u, k5_u, k6_u, score_u = model.predict_crowding_multipliers((30, 31, 40, 41, 50, 52))
    # Combinação com campeãs super-apostadas no Brasil (03, 05, 07, 10, 13, 17)
    k4_c, k5_c, k6_c, score_c = model.predict_crowding_multipliers((3, 5, 7, 10, 13, 17))
    # Padrão extremo fora-da-amostra (1..6)
    _, _, k6_seq, score_seq = model.predict_crowding_multipliers((1, 2, 3, 4, 5, 6))

    assert k4_u < 0.70 and k5_u < 0.60 and k6_u < 0.45
    assert score_u > 80.0
    assert k6_c > 2.0 and score_c < 25.0
    assert k6_seq > 4.0 and score_seq < 15.0


def test_empirical_model_fits_real_caixa_database_if_available() -> None:
    if not DEFAULT_DB_PATH.exists():
        return
    repo = MegaQuantRepository(DEFAULT_DB_PATH)
    draws = repo.get_all_draws(include_tiers=True)
    if len(draws) < 1000:
        return

    model = EmpiricalCrowdingModel.fit_from_draws(draws)
    diag = model.diagnostics
    assert diag.source == "empirical_caixa"
    assert diag.sample_size >= 1500
    assert diag.oos_cv_r2 > 0.70
    assert diag.oos_cv_spearman > 0.84
    assert diag.sena_lr_pvalue < 1e-20
    # 50 e 40 estão entre as mais impopulares do Brasil; 13 e 05 entre as mais apostadas
    top_unpop_nums = {n for n, _ in diag.top_unpopular[:5]}
    top_crowd_nums = {n for n, _ in diag.top_crowded[:5]}
    assert 50 in top_unpop_nums and 40 in top_unpop_nums
    assert 13 in top_crowd_nums and 5 in top_crowd_nums
