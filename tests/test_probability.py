"""Testes de probabilidade exata, tabela oficial Caixa e modelo de Valor Esperado Poisson."""

from __future__ import annotations

import math

import pytest

from mega_quant.analytics.probability import (
    compute_portfolio_expected_value,
    exact_tier_probabilities,
    hypergeom_hit_probability,
    poisson_expected_prize_share,
    prize_multipliers,
)
from mega_quant.config import (
    TOTAL_COMBINATIONS,
    Modality,
    bet_combinations_count,
    bet_price,
    get_price_table,
)


def test_official_price_table_6_to_20() -> None:
    table = get_price_table(base_price=6.00)
    assert len(table) == 15
    assert table[0] == (6, 1, 6.0)
    assert table[1] == (7, 7, 42.0)
    assert table[2] == (8, 28, 168.0)
    assert table[4] == (10, 210, 1260.0)
    assert table[-1] == (20, 38760, 232560.0)


def test_invalid_bet_size_raises() -> None:
    with pytest.raises(ValueError):
        bet_combinations_count(5)
    with pytest.raises(ValueError):
        bet_price(21)


def test_hypergeom_probabilities_sum_to_one() -> None:
    for m in (6, 7, 10, 15, 20):
        total = sum(hypergeom_hit_probability(m, h) for h in range(7))
        assert math.isclose(total, 1.0, rel_tol=1e-12)


def test_exact_6_number_probabilities() -> None:
    p = exact_tier_probabilities(6)
    assert math.isclose(p["sena"], 1 / TOTAL_COMBINATIONS, rel_tol=1e-12)
    assert math.isclose(p["quina_exact"], 324 / TOTAL_COMBINATIONS, rel_tol=1e-12)
    assert math.isclose(p["quadra_exact"], 21465 / TOTAL_COMBINATIONS, rel_tol=1e-12)


def test_caixa_multiple_bet_prize_multipliers() -> None:
    # Jogo de 7 dezenas acertando 6 -> 1 Sena, 6 Quinas, 0 Quadras
    assert prize_multipliers(7, 6) == {"sena": 1, "quina": 6, "quadra": 0}
    # Jogo de 7 dezenas acertando 5 -> 0 Sena, 2 Quinas, 5 Quadras
    assert prize_multipliers(7, 5) == {"sena": 0, "quina": 2, "quadra": 5}
    # Jogo de 7 dezenas acertando 4 -> 0 Sena, 0 Quinas, 3 Quadras
    assert prize_multipliers(7, 4) == {"sena": 0, "quina": 0, "quadra": 3}
    # Jogo de 10 dezenas acertando 6 -> 1 Sena, 24 Quinas, 90 Quadras
    assert prize_multipliers(10, 6) == {"sena": 1, "quina": 24, "quadra": 90}


def test_poisson_split_model_and_anti_crowding_gain() -> None:
    assert poisson_expected_prize_share(0.0) == 1.0
    assert poisson_expected_prize_share(1.0) > poisson_expected_prize_share(10.0)

    ev_virada_unpopular = compute_portfolio_expected_value(
        modality=Modality.MEGA_DA_VIRADA,
        num_games=10,
        numbers_per_game=6,
        avg_crowding_multiplier=0.45,
    )
    assert ev_virada_unpopular.sena_split_gain_factor > 1.5
    assert ev_virada_unpopular.expected_return_anti_crowding > ev_virada_unpopular.expected_return_nominal
