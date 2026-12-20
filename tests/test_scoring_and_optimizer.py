"""Testes do modelo Anti-Crowding, otimizador de carteiras, Monte Carlo e orquestrador."""

from __future__ import annotations

import numpy as np

from mega_quant.config import Modality, Strategy
from mega_quant.engine.generator import generate_portfolio, resolve_strategy
from mega_quant.engine.scoring import evaluate_game
from mega_quant.models import Draw


def test_anti_crowding_distinguishes_crowded_vs_unpopular_games() -> None:
    hist = {(4, 5, 30, 33, 41, 52)}

    # Combinação fortemente popular: sequência/datas 1-6 + famosa
    crowded_seq = evaluate_game((1, 2, 3, 4, 5, 6), hist)
    # Combinação típica de datas de aniversário + PA
    crowded_bday = evaluate_game((3, 6, 9, 12, 15, 18), hist)
    # Combinação já sorteada no histórico
    repeated_hist = evaluate_game((4, 5, 30, 33, 41, 52), hist)
    # Combinação dispersa no volante com maioria > 31, sem padrões visuais ou PA
    unpopular = evaluate_game((14, 34, 39, 46, 53, 58), hist)

    assert unpopular.anti_crowding_score > 68.0
    assert unpopular.expected_crowding_multiplier < 0.72
    assert crowded_seq.anti_crowding_score < 20.0
    assert crowded_bday.anti_crowding_score < 35.0
    assert repeated_hist.already_drawn_before is True
    assert unpopular.anti_crowding_score > repeated_hist.anti_crowding_score
    assert unpopular.expected_crowding_multiplier < crowded_bday.expected_crowding_multiplier


def test_auto_strategy_selection_by_modality() -> None:
    s_virada, _ = resolve_strategy(Modality.MEGA_DA_VIRADA, Strategy.AUTO, num_games=10)
    assert s_virada == Strategy.ANTI_CROWDING

    s_reg_many, _ = resolve_strategy(Modality.REGULAR, Strategy.AUTO, num_games=10)
    assert s_reg_many == Strategy.MAX_DIVERSITY

    s_reg_one, _ = resolve_strategy(Modality.REGULAR, Strategy.AUTO, num_games=1)
    assert s_reg_one == Strategy.ANTI_CROWDING

    s_bolao, _ = resolve_strategy(Modality.BOLAO_FECHAMENTO, Strategy.AUTO, num_games=12)
    assert s_bolao == Strategy.COVERING_WHEEL


def test_portfolio_generation_diversity_and_uniqueness() -> None:
    rng = np.random.default_rng(10)
    sample_draws = [
        Draw(
            contest=i,
            draw_date="2026-01-01",
            numbers=tuple(sorted(int(x) for x in rng.choice(np.arange(1, 61), size=6, replace=False))),
        )
        for i in range(1, 51)
    ]

    portfolio = generate_portfolio(
        modality=Modality.REGULAR,
        num_games=10,
        strategy=Strategy.MAX_DIVERSITY,
        numbers_per_game=6,
        draws=sample_draws,
        run_monte_carlo=True,
        monte_carlo_simulations=5_000,
        seed=42,
    )
    assert len(portfolio.games) == 10
    assert len({g.numbers for g in portfolio.games}) == 10
    # 10 jogos de 6 dezenas diversificados devem cobrir pelo menos 45+ dezenas distintas das 60
    assert portfolio.metrics.unique_numbers_covered >= 45
    # Sobreposição máxima controlada (bem abaixo de 4)
    assert portfolio.metrics.max_pairwise_overlap <= 2
    assert portfolio.metrics.total_cost == 60.0
    assert portfolio.monte_carlo is not None
    assert portfolio.monte_carlo.simulations == 5_000


def test_virada_anti_crowding_portfolio_and_multiple_bet_sizes() -> None:
    p_virada = generate_portfolio(
        modality=Modality.MEGA_DA_VIRADA,
        num_games=8,
        strategy=Strategy.AUTO,
        numbers_per_game=6,
        run_monte_carlo=True,
        monte_carlo_simulations=5_000,
        seed=99,
    )
    assert p_virada.strategy_used == Strategy.ANTI_CROWDING
    assert p_virada.metrics.avg_anti_crowding_score >= 75.0
    assert p_virada.metrics.sena_split_gain_factor > 1.4

    # Aposta múltipla de 8 dezenas
    p_mult = generate_portfolio(
        modality=Modality.REGULAR,
        num_games=3,
        strategy=Strategy.MAX_DIVERSITY,
        numbers_per_game=8,
        run_monte_carlo=True,
        monte_carlo_simulations=3_000,
        seed=101,
    )
    assert p_mult.metrics.numbers_per_game == 8
    assert p_mult.metrics.simple_bets_equivalent == 3 * 28
    assert p_mult.metrics.total_cost == 3 * 168.0
