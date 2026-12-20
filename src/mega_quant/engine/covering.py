"""Fechamentos Combinatórios (Covering Designs / Wheeling Systems) com Limite de Schönheim."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np

from mega_quant.analytics.crowding_model import EmpiricalCrowdingModel
from mega_quant.engine.scoring import get_default_crowding_model


def schonheim_lower_bound(v: int, k: int, t: int) -> int:
    """Limite teórico inferior de Schönheim para um Covering Design C(v, k, t)."""
    if not (1 <= t <= k <= v):
        raise ValueError(f"Parâmetros inválidos para Schönheim: v={v}, k={k}, t={t}")
    bound = 1
    for i in range(t - 1, -1, -1):
        bound = math.ceil(((v - i) / (k - i)) * bound)
    return bound


def recommend_pool_size(num_games: int, numbers_per_game: int = 6) -> int:
    """Sugere o tamanho ótimo do universo v para fechamento dado o orçamento de N jogos."""
    if numbers_per_game > 6:
        return min(30, max(numbers_per_game + 3, numbers_per_game + int(math.sqrt(num_games) * 2)))
    if num_games <= 4:
        return 9
    if num_games <= 8:
        return 10
    if num_games <= 14:
        return 12
    if num_games <= 25:
        return 14
    if num_games <= 45:
        return 16
    if num_games <= 80:
        return 18
    if num_games <= 150:
        return 20
    return min(28, 20 + int(math.log2(num_games / 150) * 3))


def select_anti_crowding_pool(
    pool_size: int,
    rng: np.random.Generator,
    prior_weights: np.ndarray | None = None,
    crowding_model: EmpiricalCrowdingModel | None = None,
) -> list[int]:
    """Seleciona universo de v dezenas usando a distribuição empírica brasileira de impopularidade."""
    if not (6 <= pool_size <= 60):
        raise ValueError(f"pool_size deve estar entre 6 e 60, recebido {pool_size}")

    model = crowding_model or get_default_crowding_model()
    weights = model.anti_crowding_ball_priors(temperature=5.0).copy()

    if prior_weights is not None and len(prior_weights) == 60:
        weights *= prior_weights

    weights /= weights.sum()
    chosen = rng.choice(np.arange(1, 61), size=pool_size, replace=False, p=weights)
    return sorted(int(x) for x in chosen)


def _evaluate_conditional_guarantee(
    pool: list[int],
    games: list[tuple[int, ...]],
    rng: np.random.Generator,
    max_exact_scenarios: int = 30_000,
) -> dict[str, Any]:
    """Calcula a taxa de cobertura condicional exata (ou Monte Carlo de alta precisão) do fechamento."""
    v = len(pool)
    idx_map = {n: i for i, n in enumerate(pool)}
    game_masks = np.zeros((len(games), v), dtype=np.uint8)
    for gi, g in enumerate(games):
        for n in g:
            if n in idx_map:
                game_masks[gi, idx_map[n]] = 1

    results: dict[str, Any] = {}
    for m_in_pool in (4, 5, 6):
        if m_in_pool > v:
            continue
        total_scenarios = math.comb(v, m_in_pool)
        exact = total_scenarios <= max_exact_scenarios
        if exact:
            combos = list(combinations(range(v), m_in_pool))
            scen_mat = np.zeros((len(combos), v), dtype=np.uint8)
            for si, comb in enumerate(combos):
                scen_mat[si, list(comb)] = 1
        else:
            n_samp = max_exact_scenarios
            scen_mat = np.zeros((n_samp, v), dtype=np.uint8)
            for si in range(n_samp):
                picked = rng.choice(v, size=m_in_pool, replace=False)
                scen_mat[si, picked] = 1

        hits = scen_mat @ game_masks.T
        max_hits = hits.max(axis=1)
        p_quadra = float(np.mean(max_hits >= 4))
        p_quina = float(np.mean(max_hits >= 5)) if m_in_pool >= 5 else 0.0
        p_sena = float(np.mean(max_hits >= 6)) if m_in_pool >= 6 else 0.0

        results[f"se_{m_in_pool}_no_universo"] = {
            "exato": exact,
            "cenarios_avaliados": int(scen_mat.shape[0]),
            "prob_quadra_ou_mais": round(p_quadra, 4),
            "prob_quina_ou_mais": round(p_quina, 4),
            "prob_sena": round(p_sena, 4),
        }
    return results


def build_covering_wheel(
    pool: list[int],
    num_games: int,
    numbers_per_game: int = 6,
    target_t: int = 4,
    seed: int = 42,
    historical_set: set[tuple[int, ...]] | None = None,
) -> tuple[list[tuple[int, ...]], dict[str, Any]]:
    """Constrói fechamento combinatório otimizado via Greedy Set Cover + Refinamento Local por Trocas."""
    pool_sorted = sorted(set(int(x) for x in pool))
    v = len(pool_sorted)
    k = numbers_per_game
    if v < k:
        raise ValueError(f"Universo ({v} dezenas) menor que dezenas por jogo ({k}).")

    max_possible_games = math.comb(v, k)
    effective_n = min(num_games, max_possible_games)
    rng = np.random.default_rng(seed)

    opt_t = min(target_t, k)
    if math.comb(v, opt_t) > 4_000:
        opt_t = 3
    if math.comb(v, opt_t) > 4_000:
        opt_t = 2

    t_tuples = list(combinations(range(v), opt_t))
    n_t = len(t_tuples)
    t_mat = np.zeros((n_t, v), dtype=np.uint8)
    for ti, tup in enumerate(t_tuples):
        t_mat[ti, list(tup)] = 1

    if max_possible_games <= 12_000:
        cand_indices = list(combinations(range(v), k))
    else:
        seen_c: set[tuple[int, ...]] = set()
        cand_indices = []
        target_cands = min(8_000, max(2_500, effective_n * 40))
        attempts = 0
        while len(cand_indices) < target_cands and attempts < target_cands * 5:
            attempts += 1
            c = tuple(sorted(int(x) for x in rng.choice(v, size=k, replace=False)))
            if c not in seen_c:
                seen_c.add(c)
                cand_indices.append(c)

    if historical_set and k == 6 and len(cand_indices) > effective_n:
        filtered = [
            c for c in cand_indices if tuple(pool_sorted[i] for i in c) not in historical_set
        ]
        if len(filtered) >= effective_n:
            cand_indices = filtered

    cand_mat = np.zeros((len(cand_indices), v), dtype=np.uint8)
    for ci, comb in enumerate(cand_indices):
        cand_mat[ci, list(comb)] = 1

    covered_counts = np.zeros(n_t, dtype=np.int32)
    usage_counts = np.zeros(v, dtype=np.int32)
    selected_idx: list[int] = []
    selected_set: set[int] = set()

    use_precomp = (len(cand_indices) * n_t) <= 30_000_000
    cov_matrix = (cand_mat @ t_mat.T) == opt_t if use_precomp else None

    # Fase 1: Construção gulosa de máxima cobertura marginal
    for _step in range(effective_n):
        uncovered_mask = covered_counts == 0
        remaining_uncovered = int(np.sum(uncovered_mask))

        if remaining_uncovered > 0:
            if cov_matrix is not None:
                gains = cov_matrix[:, uncovered_mask].sum(axis=1).astype(np.float64)
            else:
                sub_t = t_mat[uncovered_mask]
                gains = ((cand_mat @ sub_t.T) == opt_t).sum(axis=1).astype(np.float64)
        else:
            gains = np.zeros(len(cand_indices), dtype=np.float64)

        balance_penalty = (cand_mat @ usage_counts).astype(np.float64) * 0.08
        if selected_idx:
            sel_mat = cand_mat[selected_idx]
            max_ov = (cand_mat @ sel_mat.T).max(axis=1).astype(np.float64)
            overlap_penalty = np.maximum(0.0, max_ov - 2.0) ** 2 * 0.35
        else:
            overlap_penalty = 0.0

        tie_noise = rng.uniform(0.0, 1e-4, size=len(cand_indices))
        scores = gains - balance_penalty - overlap_penalty + tie_noise
        for si in selected_set:
            scores[si] = -1e12

        best_ci = int(np.argmax(scores))
        selected_idx.append(best_ci)
        selected_set.add(best_ci)
        usage_counts += cand_mat[best_ci]

        if cov_matrix is not None:
            covered_counts += cov_matrix[best_ci].astype(np.int32)
        else:
            covered_counts += ((t_mat @ cand_mat[best_ci]) == opt_t).astype(np.int32)

    # Fase 2: Refinamento Local por Troca 1-por-1 se ainda existirem t-tuplas descobertas
    if cov_matrix is not None and int(np.sum(covered_counts == 0)) > 0 and effective_n >= 2:
        for _round in range(min(20, effective_n * 2)):
            # Encontra o jogo selecionado com menor cobertura exclusiva (mais redundante)
            unique_cov = np.array(
                [int(np.sum(cov_matrix[ci] & (covered_counts == 1))) for ci in selected_idx]
            )
            pos = int(np.argmin(unique_cov))
            old_ci = selected_idx[pos]
            old_unique = int(unique_cov[pos])

            # Remove temporariamente e busca candidato que cubra estritamente mais t-tuplas descobertas
            after_remove = covered_counts - cov_matrix[old_ci].astype(np.int32)
            uncov = after_remove == 0
            gains = cov_matrix[:, uncov].sum(axis=1)
            for si in selected_set:
                gains[si] = -1
            best_new = int(np.argmax(gains))
            if int(gains[best_new]) > old_unique:
                covered_counts = after_remove + cov_matrix[best_new].astype(np.int32)
                selected_set.remove(old_ci)
                selected_set.add(best_new)
                selected_idx[pos] = best_new
            else:
                break

    games = [tuple(pool_sorted[i] for i in cand_indices[ci]) for ci in selected_idx]
    t_coverage_pct = float(np.mean(covered_counts > 0) * 100.0)
    schonheim_4 = schonheim_lower_bound(v, k, min(4, k))
    schonheim_opt = schonheim_lower_bound(v, k, opt_t)
    guarantees = _evaluate_conditional_guarantee(pool_sorted, games, rng)

    summary = {
        "pool": pool_sorted,
        "pool_size": v,
        "numbers_per_game": k,
        "games_generated": len(games),
        "optimized_t": opt_t,
        "t_tuples_covered_pct": round(t_coverage_pct, 2),
        "schonheim_bound_t4": schonheim_4,
        "schonheim_bound_opt_t": schonheim_opt,
        "conditional_guarantees": guarantees,
    }
    return games, summary
