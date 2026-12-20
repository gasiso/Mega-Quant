"""Simulação de Monte Carlo vetorizada em NumPy com multiplicadores empíricos individuais por jogo."""

from __future__ import annotations

import numpy as np

from mega_quant.analytics.probability import (
    compute_portfolio_expected_value,
    poisson_expected_prize_share,
    prize_multipliers,
)
from mega_quant.config import DRAW_SIZE, TOTAL_COMBINATIONS, TOTAL_NUMBERS, Modality
from mega_quant.models import GameAnalysis, MonteCarloResult


def simulate_portfolio_monte_carlo(
    games: list[GameAnalysis],
    modality: Modality,
    simulations: int = 40_000,
    seed: int = 2026,
    sena_prize_override: float | None = None,
    ticket_volume_override: int | None = None,
) -> MonteCarloResult:
    """Executa simulação de Monte Carlo vetorizada com prêmios anti-rateio individuais por jogo."""
    if not games:
        raise ValueError("Carteira vazia para simulação Monte Carlo.")

    n_games = len(games)
    k = len(games[0].numbers)
    per_game_kappas = [
        (g.kappa_quadra, g.kappa_quina, g.expected_crowding_multiplier) for g in games
    ]

    ev_info = compute_portfolio_expected_value(
        modality=modality,
        num_games=n_games,
        numbers_per_game=k,
        sena_prize_override=sena_prize_override,
        ticket_volume_override=ticket_volume_override,
        per_game_kappas=per_game_kappas,
    )

    # Prêmios nominais (kappa = 1.0)
    sena_nom = ev_info.sena_pool_estimated * ev_info.expected_sena_share_nominal
    quina_nom = ev_info.quina_prize_estimated
    quadra_nom = ev_info.quadra_prize_estimated

    # Vetores individuais de prêmio ajustado por jogo (evita viés da desigualdade de Jensen!)
    p_sena_1 = 1.0 / TOTAL_COMBINATIONS
    t_vol = ev_info.ticket_volume_estimated
    sena_ac_vec = np.array(
        [
            ev_info.sena_pool_estimated
            * poisson_expected_prize_share(t_vol * p_sena_1 * max(0.22, g.expected_crowding_multiplier))
            for g in games
        ],
        dtype=np.float64,
    )
    quina_ac_vec = np.array([quina_nom / max(0.30, g.kappa_quina) for g in games], dtype=np.float64)
    quadra_ac_vec = np.array([quadra_nom / max(0.40, g.kappa_quadra) for g in games], dtype=np.float64)

    # Tabela oficial Caixa de multiplicadores para hits = 0..6
    mult_sena = np.array([prize_multipliers(k, h)["sena"] for h in range(7)], dtype=np.int32)
    mult_quina = np.array([prize_multipliers(k, h)["quina"] for h in range(7)], dtype=np.int32)
    mult_quadra = np.array([prize_multipliers(k, h)["quadra"] for h in range(7)], dtype=np.int32)

    port_mat = np.zeros((n_games, TOTAL_NUMBERS), dtype=np.uint8)
    for gi, g in enumerate(games):
        port_mat[gi, np.array(g.numbers, dtype=np.int32) - 1] = 1

    rng = np.random.default_rng(seed)

    batch_size = max(1_000, min(10_000, 2_000_000 // max(1, n_games)))
    max_hits_all = np.empty(simulations, dtype=np.uint8)
    payout_nom_all = np.empty(simulations, dtype=np.float64)
    payout_ac_all = np.empty(simulations, dtype=np.float64)

    total_quadras = 0
    total_quinas = 0
    total_senas = 0

    done = 0
    while done < simulations:
        cur = min(batch_size, simulations - done)
        noise = rng.random((cur, TOTAL_NUMBERS))
        chosen_cols = np.argpartition(noise, DRAW_SIZE, axis=1)[:, :DRAW_SIZE]
        draws_mat = np.zeros((cur, TOTAL_NUMBERS), dtype=np.uint8)
        rows = np.repeat(np.arange(cur), DRAW_SIZE)
        draws_mat[rows, chosen_cols.ravel()] = 1

        # Matriz de acertos: (cur, n_games)
        hits = draws_mat @ port_mat.T
        max_hits_all[done : done + cur] = hits.max(axis=1)

        q4_mat = mult_quadra[hits]
        q5_mat = mult_quina[hits]
        q6_mat = mult_sena[hits]

        q4_sum = q4_mat.sum(axis=1)
        q5_sum = q5_mat.sum(axis=1)
        q6_sum = q6_mat.sum(axis=1)

        total_quadras += int(q4_sum.sum())
        total_quinas += int(q5_sum.sum())
        total_senas += int(q6_sum.sum())

        payout_nom_all[done : done + cur] = q4_sum * quadra_nom + q5_sum * quina_nom + q6_sum * sena_nom
        payout_ac_all[done : done + cur] = (
            q4_mat @ quadra_ac_vec + q5_mat @ quina_ac_vec + q6_mat @ sena_ac_vec
        )
        done += cur

    hit_dist = {h: float(np.mean(max_hits_all == h)) for h in range(7)}

    return MonteCarloResult(
        simulations=simulations,
        seed=seed,
        prob_any_prize=float(np.mean(max_hits_all >= 4)),
        prob_quadra_or_better=float(np.mean(max_hits_all >= 4)),
        prob_quina_or_better=float(np.mean(max_hits_all >= 5)),
        prob_sena=float(np.mean(max_hits_all >= 6)),
        expected_quadras=total_quadras / simulations,
        expected_quinas=total_quinas / simulations,
        expected_senas=total_senas / simulations,
        mean_payout_nominal=float(np.mean(payout_nom_all)),
        mean_payout_anti_crowding=float(np.mean(payout_ac_all)),
        p95_payout=float(np.percentile(payout_ac_all, 95)),
        p99_payout=float(np.percentile(payout_ac_all, 99)),
        max_hits_observed=int(max_hits_all.max()),
        hit_distribution=hit_dist,
    )
