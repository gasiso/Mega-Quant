"""Orquestrador principal de geração de carteiras quantitativas por modalidade e estratégia."""

from __future__ import annotations

import math
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from mega_quant.analytics.crowding_model import EmpiricalCrowdingModel
from mega_quant.analytics.descriptive import compute_bayesian_weights
from mega_quant.analytics.probability import (
    compute_portfolio_expected_value,
    exact_tier_probabilities,
    portfolio_inclusion_exclusion_probs_6,
)
from mega_quant.config import (
    BASE_BET_PRICE,
    MODALITY_SPECS,
    TOTAL_NUMBERS,
    Modality,
    Strategy,
    bet_combinations_count,
    bet_price,
)
from mega_quant.engine.covering import (
    build_covering_wheel,
    recommend_pool_size,
    select_anti_crowding_pool,
)
from mega_quant.engine.monte_carlo import simulate_portfolio_monte_carlo
from mega_quant.engine.optimizer import OptimizationWeights, optimize_portfolio
from mega_quant.engine.scoring import evaluate_game
from mega_quant.models import Draw, GameAnalysis, Portfolio, PortfolioMetrics


def resolve_strategy(modality: Modality, requested: Strategy, num_games: int) -> tuple[Strategy, str]:
    """Seleciona automaticamente a metodologia quantitativa mais adequada à modalidade e ao porte N."""
    spec = MODALITY_SPECS[modality]
    if requested != Strategy.AUTO:
        rationale_map = {
            Strategy.ANTI_CROWDING: (
                "Estratégia Anti-Rateio Empírica (Teoria dos Jogos — calibrada nos dados oficiais da Caixa): "
                "minimiza densidade real de co-ganhadores brasileiros usando pesos econométricos validados out-of-sample."
            ),
            Strategy.MAX_DIVERSITY: (
                "Otimização Combinatória de Diversidade (Packing + Simulated Annealing): minimiza interseção "
                "exata de Quadra entre cartelas e equilibra exposição uniforme nas 60 dezenas."
            ),
            Strategy.COVERING_WHEEL: (
                "Fechamento Combinatório (Covering Design / Wheeling): maximiza cobertura condicional de "
                "Quadra/Quina sobre universo impopular brasileiro, auditado contra o limite de Schönheim."
            ),
            Strategy.STRUCTURAL_ENTROPY: (
                "Equilíbrio Estrutural (Entropia Máxima Combinatória): concentra combinações na região típica "
                "de soma, paridade e dispersão espacial com controle de redundância (sem alegar poder preditivo)."
            ),
            Strategy.BAYESIAN_SHRINKAGE: (
                "Empirical Bayes (Dirichlet-Multinomial com prior uniforme forte) + Otimização Combinatória: "
                "incorpora micro-regularização empírica com shrinkage quase uniforme e proteção anti-rateio."
            ),
        }
        return requested, rationale_map[requested]

    if modality == Modality.BOLAO_FECHAMENTO:
        if num_games >= 4:
            return Strategy.COVERING_WHEEL, spec.rationale
        return Strategy.MAX_DIVERSITY, (
            "Com menos de 4 jogos no bolão, maximização de diversidade e anti-rateio supera fechamento parcial."
        )
    if modality in (Modality.MEGA_DA_VIRADA, Modality.ESPECIAL, Modality.FINAL_0_5):
        return Strategy.ANTI_CROWDING, spec.rationale
    if num_games == 1:
        return Strategy.ANTI_CROWDING, (
            "Para uma única aposta regular, maximizar o índice Anti-Rateio empírico é a única alavanca com "
            "impacto matemático real no Valor Esperado parimutuel."
        )
    return Strategy.MAX_DIVERSITY, spec.rationale


def compute_portfolio_metrics(
    games: list[GameAnalysis],
    modality: Modality,
    covering_summary: dict[str, Any] | None = None,
    sena_prize_override: float | None = None,
    ticket_volume_override: int | None = None,
    mc_prob_quadra: float | None = None,
    crowding_model: EmpiricalCrowdingModel | None = None,
    base_price: float = BASE_BET_PRICE,
) -> PortfolioMetrics:
    """Computa métricas combinatórias exatas (inclusão-exclusão), diversidade, entropia e EV jogo-a-jogo."""
    n_games = len(games)
    k = len(games[0].numbers)
    simple_equiv = n_games * bet_combinations_count(k)
    total_cost = round(n_games * bet_price(k, base_price), 2)

    mat = np.zeros((n_games, TOTAL_NUMBERS), dtype=np.uint8)
    for gi, g in enumerate(games):
        mat[gi, np.array(g.numbers, dtype=np.int32) - 1] = 1

    usage = mat.sum(axis=0)
    unique_covered = int(np.sum(usage > 0))
    cov_pct = (unique_covered / TOTAL_NUMBERS) * 100.0

    if n_games > 1:
        ov = mat @ mat.T
        tri = ov[np.triu_indices(n_games, k=1)]
        avg_ov = float(np.mean(tri))
        max_ov = int(np.max(tri))
        min_hamming = 2 * (k - max_ov)
    else:
        avg_ov = 0.0
        max_ov = 0
        min_hamming = 0

    p_u = usage[usage > 0] / usage.sum()
    entropy = float(-np.sum(p_u * np.log2(p_u)))
    max_ent = math.log2(min(TOTAL_NUMBERS, n_games * k))

    avg_ac = float(np.mean([g.anti_crowding_score for g in games]))
    avg_kappa = float(np.mean([g.expected_crowding_multiplier for g in games]))

    # Probabilidades exatas (Inclusão-Exclusão de 2ª ordem para k=6; hipergeométrica para k>6)
    ie_quadra: float | None = None
    if k == 6:
        ie = portfolio_inclusion_exclusion_probs_6([g.numbers for g in games])
        p_sena = ie["sena"]
        p_quina = ie["at_least_quina"]
        ie_quadra = ie["at_least_quadra"]
        p_quadra = ie_quadra if n_games <= 40 else (mc_prob_quadra if mc_prob_quadra is not None else ie_quadra)
    else:
        p1 = exact_tier_probabilities(k)
        if n_games == 1:
            p_quadra, p_quina, p_sena = p1["at_least_quadra"], p1["at_least_quina"], p1["sena"]
        else:
            p_sena = 1.0 - (1.0 - p1["sena"]) ** n_games
            p_quina = 1.0 - (1.0 - p1["at_least_quina"]) ** n_games
            p_quadra = (
                mc_prob_quadra
                if mc_prob_quadra is not None
                else (1.0 - (1.0 - p1["at_least_quadra"]) ** n_games)
            )

    per_game_kappas = [
        (g.kappa_quadra, g.kappa_quina, g.expected_crowding_multiplier) for g in games
    ]
    ev = compute_portfolio_expected_value(
        modality=modality,
        num_games=n_games,
        numbers_per_game=k,
        avg_crowding_multiplier=avg_kappa,
        sena_prize_override=sena_prize_override,
        ticket_volume_override=ticket_volume_override,
        base_price=base_price,
        per_game_kappas=per_game_kappas,
    )

    model_src = crowding_model.diagnostics.source if crowding_model else "fallback_brazil_prior"
    model_r2 = crowding_model.diagnostics.oos_cv_r2 if crowding_model else 0.747

    return PortfolioMetrics(
        num_games=n_games,
        numbers_per_game=k,
        simple_bets_equivalent=simple_equiv,
        total_cost=total_cost,
        unique_numbers_covered=unique_covered,
        coverage_pct=round(cov_pct, 2),
        number_usage_min=int(usage.min()),
        number_usage_max=int(usage.max()),
        number_usage_std=round(float(np.std(usage)), 3),
        avg_pairwise_overlap=round(avg_ov, 3),
        max_pairwise_overlap=max_ov,
        min_hamming_distance=min_hamming,
        avg_anti_crowding_score=round(avg_ac, 2),
        avg_crowding_multiplier=round(avg_kappa, 4),
        portfolio_entropy_bits=round(entropy, 4),
        max_entropy_bits=round(max_ent, 4),
        prob_at_least_quadra=p_quadra,
        prob_at_least_quina=p_quina,
        prob_at_least_sena=p_sena,
        expected_return_nominal=round(ev.expected_return_nominal, 4),
        expected_return_anti_crowding=round(ev.expected_return_anti_crowding, 4),
        ev_ratio_nominal=round(ev.ev_ratio_nominal, 4),
        ev_ratio_anti_crowding=round(ev.ev_ratio_anti_crowding, 4),
        sena_split_gain_factor=round(ev.sena_split_gain_factor, 3),
        covering_summary=covering_summary,
        crowding_model_source=model_src,
        crowding_model_oos_r2=round(model_r2, 4),
        quadra_inclusion_exclusion_prob=round(ie_quadra, 6) if ie_quadra is not None else None,
    )


def generate_portfolio(
    modality: Modality,
    num_games: int,
    strategy: Strategy = Strategy.AUTO,
    numbers_per_game: int = 6,
    draws: list[Draw] | None = None,
    covering_pool: list[int] | None = None,
    covering_pool_size: int | None = None,
    run_monte_carlo: bool = True,
    monte_carlo_simulations: int = 40_000,
    seed: int | None = None,
    crowding_model: EmpiricalCrowdingModel | None = None,
) -> Portfolio:
    """Gera, otimiza (com calibração empírica brasileira), audita via Monte Carlo e empacota a carteira."""
    if num_games < 1:
        raise ValueError("A quantidade de jogos deve ser pelo menos 1.")
    bet_combinations_count(numbers_per_game)

    actual_seed = seed if seed is not None else int(np.random.SeedSequence().entropy % (2**31 - 1))
    spec = MODALITY_SPECS[modality]
    strategy_used, rationale = resolve_strategy(modality, strategy, num_games)

    # Ajusta modelo econométrico brasileiro automaticamente sobre o histórico real da Caixa
    active_model = crowding_model or EmpiricalCrowdingModel.fit_from_draws(draws)

    historical_set = {d.numbers for d in draws} if draws else set()
    latest_draw = max(draws, key=lambda d: d.contest) if draws else None
    target_contest = (
        latest_draw.next_contest
        if (latest_draw and latest_draw.next_contest)
        else (latest_draw.contest + 1 if latest_draw else None)
    )

    sena_override: float | None = None
    if latest_draw and latest_draw.estimated_next_prize > 0:
        if modality == Modality.MEGA_DA_VIRADA and latest_draw.estimated_next_prize >= 300_000_000:
            sena_override = latest_draw.estimated_next_prize
        elif modality in (Modality.REGULAR, Modality.FINAL_0_5) and latest_draw.estimated_next_prize < 300_000_000:
            sena_override = latest_draw.estimated_next_prize

    covering_summary: dict[str, Any] | None = None
    bayesian_probs: np.ndarray | None = None

    if strategy_used == Strategy.COVERING_WHEEL:
        rng = np.random.default_rng(actual_seed)
        if covering_pool:
            pool = sorted(set(int(x) for x in covering_pool))
        else:
            v = covering_pool_size or recommend_pool_size(num_games, numbers_per_game)
            pool = select_anti_crowding_pool(v, rng, crowding_model=active_model)
        raw_games, covering_summary = build_covering_wheel(
            pool=pool,
            num_games=num_games,
            numbers_per_game=numbers_per_game,
            target_t=4,
            seed=actual_seed,
            historical_set=historical_set,
        )
        games = [evaluate_game(g, historical_set, crowding_model=active_model) for g in raw_games]
        games.sort(key=lambda g: g.numbers)
    else:
        if strategy_used == Strategy.ANTI_CROWDING:
            weights = OptimizationWeights(
                anti_crowding=max(0.65, spec.anti_crowding_weight),
                diversity=0.55,
                balance=0.60,
                structural=0.05,
            )
        elif strategy_used == Strategy.MAX_DIVERSITY:
            weights = OptimizationWeights(
                anti_crowding=0.20,
                diversity=0.85,
                balance=0.95,
                structural=0.05,
            )
        elif strategy_used == Strategy.STRUCTURAL_ENTROPY:
            weights = OptimizationWeights(
                anti_crowding=0.30,
                diversity=0.50,
                balance=0.35,
                structural=0.70,
            )
        elif strategy_used == Strategy.BAYESIAN_SHRINKAGE:
            if draws:
                bayesian_probs = compute_bayesian_weights(draws, prior_strength_per_number=500.0)
            weights = OptimizationWeights(
                anti_crowding=spec.anti_crowding_weight,
                diversity=0.55,
                balance=0.35,
                structural=0.10,
            )
        else:
            weights = OptimizationWeights()

        games = optimize_portfolio(
            num_games=num_games,
            numbers_per_game=numbers_per_game,
            weights=weights,
            historical_set=historical_set,
            bayesian_probs=bayesian_probs,
            crowding_model=active_model,
            seed=actual_seed,
        )

    mc_res = None
    if run_monte_carlo:
        mc_res = simulate_portfolio_monte_carlo(
            games=games,
            modality=modality,
            simulations=monte_carlo_simulations,
            seed=actual_seed + 17,
            sena_prize_override=sena_override,
        )

    metrics = compute_portfolio_metrics(
        games=games,
        modality=modality,
        covering_summary=covering_summary,
        sena_prize_override=sena_override,
        mc_prob_quadra=mc_res.prob_quadra_or_better if mc_res else None,
        crowding_model=active_model,
    )

    now_utc = datetime.now(timezone.utc)
    pid = f"MQ-{now_utc.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"

    return Portfolio(
        portfolio_id=pid,
        created_at=now_utc.isoformat(),
        modality=modality,
        strategy_requested=strategy,
        strategy_used=strategy_used,
        target_contest=target_contest,
        games=games,
        metrics=metrics,
        monte_carlo=mc_res,
        rationale=rationale,
        parameters={
            "num_games_requested": num_games,
            "numbers_per_game": numbers_per_game,
            "seed": actual_seed,
            "covering_pool": covering_summary["pool"] if covering_summary else None,
            "sena_prize_reference": sena_override or spec.typical_sena_prize,
            "crowding_model_diagnostics": active_model.diagnostics.to_dict(),
        },
    )
