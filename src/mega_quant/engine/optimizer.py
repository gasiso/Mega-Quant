"""Otimizador combinatório multi-objetivo com Simulated Annealing e Modelo Empírico Brasileiro.

Otimiza conjuntamente:
1. Cobertura combinatória real de Quadra/Quina via tabela exata de interseção par-a-par (Packing).
2. Equilíbrio de exposição nas 60 dezenas (maximização de entropia da carteira).
3. Valor Esperado Anti-Crowding calibrado nos dados oficiais brasileiros da Caixa (60 bolas + volante 6x10).
4. Refinamento local em 2 estágios: troca de cartelas inteiras + mutação 1-bola via Simulated Annealing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mega_quant.analytics.crowding_model import EmpiricalCrowdingModel
from mega_quant.analytics.probability import pairwise_both_win_probability_6
from mega_quant.config import TOTAL_NUMBERS
from mega_quant.engine.scoring import (
    evaluate_game,
    get_default_crowding_model,
    structural_entropy_penalty,
)
from mega_quant.models import GameAnalysis


@dataclass(frozen=True)
class OptimizationWeights:
    """Pesos do funcional multi-objetivo de otimização de carteira."""

    anti_crowding: float = 0.40
    diversity: float = 0.45
    balance: float = 0.25
    structural: float = 0.10


# Penalidade exata normalizada de interseção de Quadra para k=6 (proporcional a P(Q_i ∩ Q_j) / P(Q_1))
_EXACT_QUADRA_OV_PENALTY_6 = np.array(
    [pairwise_both_win_probability_6(o, 4) / pairwise_both_win_probability_6(6, 4) for o in range(7)],
    dtype=np.float64,
)


def _build_sampling_probs(
    usage: np.ndarray,
    base_priors: np.ndarray,
    balance_strength: float,
) -> np.ndarray:
    """Distribuição adaptativa favorecendo dezenas sub-representadas na carteira atual."""
    mean_u = float(usage.mean())
    deficit = np.clip(mean_u - usage, -6.0, 6.0)
    adapt = np.exp(balance_strength * deficit)
    probs = base_priors * adapt
    total = probs.sum()
    if total <= 0 or not np.isfinite(total):
        return np.full(TOTAL_NUMBERS, 1.0 / TOTAL_NUMBERS)
    return probs / total


def _make_base_priors(
    anti_crowding_weight: float,
    crowding_model: EmpiricalCrowdingModel,
    bayesian_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Vetor base de pesos por dezena (1..60) derivado diretamente da regressão empírica brasileira."""
    if anti_crowding_weight > 0:
        # Temperatura moderada: prioriza fortemente dezenas impopulares reais do Brasil (50, 40, 41, 30, 52, 31...)
        # sem colapsar o universo de amostragem em apenas 6 números.
        temp = 4.2 * min(1.0, anti_crowding_weight / 0.65)
        priors = crowding_model.anti_crowding_ball_priors(temperature=temp).copy()
    else:
        priors = np.full(TOTAL_NUMBERS, 1.0 / TOTAL_NUMBERS, dtype=np.float64)

    if bayesian_probs is not None and len(bayesian_probs) == TOTAL_NUMBERS:
        norm_b = bayesian_probs / np.mean(bayesian_probs)
        priors *= norm_b
    return priors / priors.sum()


def optimize_portfolio(
    num_games: int,
    numbers_per_game: int,
    weights: OptimizationWeights,
    historical_set: set[tuple[int, ...]] | None = None,
    bayesian_probs: np.ndarray | None = None,
    crowding_model: EmpiricalCrowdingModel | None = None,
    seed: int = 42,
) -> list[GameAnalysis]:
    """Constrói e refina carteira via Construção Gulosa + Refinamento de Cartelas + Simulated Annealing 1-Bola."""
    if num_games < 1:
        raise ValueError("num_games deve ser >= 1.")

    rng = np.random.default_rng(seed)
    k = numbers_per_game
    hist = historical_set or set()
    model = crowding_model or get_default_crowding_model()

    if num_games <= 15:
        cands_per_step = 95
        refine_rounds = 24
        sa_steps = 120 if num_games >= 2 else 45
    elif num_games <= 60:
        cands_per_step = 55
        refine_rounds = 28
        sa_steps = 140
    elif num_games <= 200:
        cands_per_step = 30
        refine_rounds = 32
        sa_steps = 120
    else:
        cands_per_step = 20
        refine_rounds = 36
        sa_steps = 80

    base_priors = _make_base_priors(weights.anti_crowding, model, bayesian_probs)
    overlap_floor = max(1.0, math.floor((k * k) / TOTAL_NUMBERS))

    selected_games: list[GameAnalysis] = []
    selected_set: set[tuple[int, ...]] = set()
    selected_mat = np.zeros((num_games, TOTAL_NUMBERS), dtype=np.uint8)
    usage = np.zeros(TOTAL_NUMBERS, dtype=np.float64)

    def _score_candidate(
        cand_nums: tuple[int, ...],
        cand_vec: np.ndarray,
        existing_mat: np.ndarray,
        current_usage: np.ndarray,
    ) -> tuple[float, GameAnalysis]:
        analysis = evaluate_game(cand_nums, hist, crowding_model=model)

        # 1. Objetivo Anti-Crowding empírico (recompensa diretamente -log(kappa_sena) calibrado)
        # Normalizado: k6=0.25 -> +1.38, k6=0.50 -> +0.69, k6=1.0 -> 0.0, k6=2.0 -> -0.69
        ac_gain = -math.log(max(0.22, analysis.expected_crowding_multiplier))
        ac_term = ac_gain * weights.anti_crowding * 2.25

        # 2. Penalidade de sobreposição par-a-par (usa interseção exata de Quadra para k=6)
        if existing_mat.shape[0] > 0:
            overlaps = existing_mat @ cand_vec
            max_ov = int(overlaps.max())
            if k == 6:
                exact_ov_loss = float(_EXACT_QUADRA_OV_PENALTY_6[overlaps].sum())
                max_ov_pen = max(0.0, max_ov - 1.0) ** 2.2
                div_penalty = weights.diversity * (1.75 * max_ov_pen + 18.0 * exact_ov_loss)
            else:
                excess = np.maximum(0.0, overlaps.astype(np.float64) - overlap_floor)
                mean_excess_sq = float(np.mean(excess * excess))
                max_ov_pen = max(0.0, max_ov - overlap_floor) ** 2.15
                div_penalty = weights.diversity * (1.85 * max_ov_pen + 2.40 * mean_excess_sq)
        else:
            div_penalty = 0.0

        # 3. Balanceamento de exposição nas 60 dezenas (evita concentrar tudo nos mesmos 8 números)
        target_u = (current_usage.sum() + k) / TOTAL_NUMBERS
        cand_usage_excess = float(
            np.mean(np.maximum(0.0, (current_usage[cand_vec == 1] + 1.0) - target_u))
        )
        bal_penalty = weights.balance * 0.95 * cand_usage_excess

        # 4. Penalidade estrutural (entropia combinatória)
        struct_penalty = weights.structural * 1.40 * structural_entropy_penalty(analysis)

        # 5. Penalidade severa para combinação já sorteada no passado
        hist_penalty = 3.0 if analysis.already_drawn_before else 0.0

        total_score = ac_term - div_penalty - bal_penalty - struct_penalty - hist_penalty
        return total_score, analysis

    # --- Fase 1: Construção Gulosa com Amostragem Adaptativa ---
    for idx in range(num_games):
        probs = _build_sampling_probs(
            usage, base_priors, balance_strength=0.45 * (0.4 + weights.balance)
        )
        existing = selected_mat[:idx]

        best_score = -1e18
        best_analysis: GameAnalysis | None = None
        best_vec: np.ndarray | None = None

        attempts = 0
        generated = 0
        max_attempts = cands_per_step * 4
        while generated < cands_per_step and attempts < max_attempts:
            attempts += 1
            drawn = rng.choice(TOTAL_NUMBERS, size=k, replace=False, p=probs) + 1
            cand_nums = tuple(sorted(int(x) for x in drawn))
            if cand_nums in selected_set:
                continue
            if k == 6 and cand_nums in hist and attempts < max_attempts - 5:
                continue
            generated += 1

            vec = np.zeros(TOTAL_NUMBERS, dtype=np.uint8)
            vec[np.array(cand_nums, dtype=np.int32) - 1] = 1
            sc, analysis = _score_candidate(cand_nums, vec, existing, usage)
            if sc > best_score:
                best_score = sc
                best_analysis = analysis
                best_vec = vec

        assert best_analysis is not None and best_vec is not None
        selected_games.append(best_analysis)
        selected_set.add(best_analysis.numbers)
        selected_mat[idx] = best_vec
        usage += best_vec

    # --- Fase 2: Refinamento de Cartelas Inteiras (elimina jogos com maior redundância/pior score) ---
    if num_games >= 3 and refine_rounds > 0:
        for _ in range(refine_rounds):
            ov_mat = selected_mat @ selected_mat.T
            np.fill_diagonal(ov_mat, 0)
            row_max_ov = ov_mat.max(axis=1).astype(np.float64)
            ac_vec = np.array([g.anti_crowding_score / 100.0 for g in selected_games])
            worst_metric = weights.diversity * row_max_ov - weights.anti_crowding * ac_vec
            worst_metric += rng.uniform(0.0, 0.25, size=num_games)
            target_idx = int(np.argmax(worst_metric))

            old_game = selected_games[target_idx]
            old_vec = selected_mat[target_idx].copy()
            usage_without = usage - old_vec
            others_mat = np.delete(selected_mat, target_idx, axis=0)

            old_score, _ = _score_candidate(old_game.numbers, old_vec, others_mat, usage_without)
            probs = _build_sampling_probs(
                usage_without, base_priors, balance_strength=0.55 * (0.4 + weights.balance)
            )

            best_score = old_score
            best_new: tuple[GameAnalysis, np.ndarray] | None = None

            for _c in range(min(28, cands_per_step)):
                drawn = rng.choice(TOTAL_NUMBERS, size=k, replace=False, p=probs) + 1
                cand_nums = tuple(sorted(int(x) for x in drawn))
                if cand_nums in selected_set:
                    continue
                if k == 6 and cand_nums in hist:
                    continue
                vec = np.zeros(TOTAL_NUMBERS, dtype=np.uint8)
                vec[np.array(cand_nums, dtype=np.int32) - 1] = 1
                sc, analysis = _score_candidate(cand_nums, vec, others_mat, usage_without)
                if sc > best_score + 1e-6:
                    best_score = sc
                    best_new = (analysis, vec)

            if best_new is not None:
                new_analysis, new_vec = best_new
                selected_set.remove(old_game.numbers)
                selected_set.add(new_analysis.numbers)
                selected_games[target_idx] = new_analysis
                selected_mat[target_idx] = new_vec
                usage = usage_without + new_vec

    # --- Fase 3: Refinamento 1-Bola com Simulated Annealing (polimento fino de cada jogo) ---
    if sa_steps > 0:
        for step in range(sa_steps):
            temp = 0.08 * ((1.0 - step / sa_steps) ** 1.5)
            target_idx = int(rng.integers(0, num_games))
            old_game = selected_games[target_idx]
            old_vec = selected_mat[target_idx]
            usage_without = usage - old_vec
            others_mat = np.delete(selected_mat, target_idx, axis=0) if num_games > 1 else selected_mat[:0]
            old_score, _ = _score_candidate(old_game.numbers, old_vec, others_mat, usage_without)

            # Mutação 1-bola: troca 1 dezena atual por outra fora da cartela
            drop_pos = int(rng.integers(0, k))
            probs = _build_sampling_probs(
                usage_without, base_priors, balance_strength=0.45 * (0.4 + weights.balance)
            )
            probs = probs.copy()
            probs[old_vec == 1] = 0.0
            p_sum = probs.sum()
            if p_sum <= 0:
                continue
            probs /= p_sum
            add_num = int(rng.choice(TOTAL_NUMBERS, p=probs)) + 1

            new_list = list(old_game.numbers)
            new_list[drop_pos] = add_num
            cand_nums = tuple(sorted(new_list))
            if cand_nums in selected_set:
                continue
            if k == 6 and cand_nums in hist:
                continue

            new_vec = np.zeros(TOTAL_NUMBERS, dtype=np.uint8)
            new_vec[np.array(cand_nums, dtype=np.int32) - 1] = 1
            new_score, new_analysis = _score_candidate(cand_nums, new_vec, others_mat, usage_without)

            delta = new_score - old_score
            accept = delta > 1e-6 or (temp > 1e-4 and delta > -0.25 and rng.random() < math.exp(delta / temp))
            if accept:
                selected_set.remove(old_game.numbers)
                selected_set.add(cand_nums)
                selected_games[target_idx] = new_analysis
                selected_mat[target_idx] = new_vec
                usage = usage_without + new_vec

    selected_games.sort(key=lambda g: g.numbers)
    return selected_games
