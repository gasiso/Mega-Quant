"""Probabilidade combinatória exata, inclusão-exclusão par-a-par e Valor Esperado com rateio Poisson."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

from mega_quant.config import (
    BASE_BET_PRICE,
    DRAW_SIZE,
    MAX_BET_NUMBERS,
    MIN_BET_NUMBERS,
    MODALITY_SPECS,
    TOTAL_COMBINATIONS,
    TOTAL_NUMBERS,
    Modality,
    bet_combinations_count,
    bet_price,
)


def hypergeom_hit_probability(numbers_per_game: int, hits: int) -> float:
    """Probabilidade exata de um jogo com m dezenas acertar exatamente h das 6 sorteadas."""
    if not (MIN_BET_NUMBERS <= numbers_per_game <= MAX_BET_NUMBERS):
        raise ValueError(f"numbers_per_game inválido: {numbers_per_game}")
    if hits < 0 or hits > DRAW_SIZE or hits > numbers_per_game:
        return 0.0
    if DRAW_SIZE - hits > TOTAL_NUMBERS - numbers_per_game:
        return 0.0
    numerator = math.comb(numbers_per_game, hits) * math.comb(
        TOTAL_NUMBERS - numbers_per_game, DRAW_SIZE - hits
    )
    return numerator / TOTAL_COMBINATIONS


def prize_multipliers(numbers_per_game: int, hits: int) -> dict[str, int]:
    """Quantidade exata de prêmios (Sena, Quina, Quadra) ganhos ao acertar h dezenas num jogo de m dezenas."""
    if not (MIN_BET_NUMBERS <= numbers_per_game <= MAX_BET_NUMBERS):
        raise ValueError(f"numbers_per_game inválido: {numbers_per_game}")

    def count_tier(r: int) -> int:
        if hits < r or (numbers_per_game - hits) < (DRAW_SIZE - r):
            return 0
        return math.comb(hits, r) * math.comb(numbers_per_game - hits, DRAW_SIZE - r)

    return {
        "sena": count_tier(6),
        "quina": count_tier(5),
        "quadra": count_tier(4),
    }


def poisson_expected_prize_share(expected_other_winners: float) -> float:
    """Fração esperada do prêmio recebido condicionada a ganhar, sob K ~ Poisson(lambda) co-ganhadores.

    E[1 / (1 + K)] = (1 - exp(-lambda)) / lambda (com limite 1 quando lambda -> 0).
    """
    if expected_other_winners <= 1e-9:
        return 1.0
    return (1.0 - math.exp(-expected_other_winners)) / expected_other_winners


def exact_tier_probabilities(numbers_per_game: int) -> dict[str, float]:
    """Probabilidades exatas de ganhar ao menos Quadra, Quina e Sena em 1 aposta de m dezenas."""
    p6 = hypergeom_hit_probability(numbers_per_game, 6)
    p5 = hypergeom_hit_probability(numbers_per_game, 5)
    p4 = hypergeom_hit_probability(numbers_per_game, 4)
    return {
        "sena": p6,
        "quina_exact": p5,
        "quadra_exact": p4,
        "at_least_quina": p6 + p5,
        "at_least_quadra": p6 + p5 + p4,
    }


@lru_cache(maxsize=32)
def pairwise_both_win_probability_6(overlap: int, min_hits: int) -> float:
    """Probabilidade EXATA de dois jogos de 6 dezenas com interseção `overlap` ganharem simultaneamente (>= min_hits).

    Particiona as 60 dezenas em 4 blocos disjuntos:
      - S = C1 ∩ C2 (tamanho o)
      - A = C1 \\ C2 (tamanho 6 - o)
      - B = C2 \\ C1 (tamanho 6 - o)
      - R = restante (tamanho 60 - (12 - o))
    Conta exatamente todos os sorteios D de 6 dezenas com (s + a >= min_hits) e (s + b >= min_hits).
    """
    if not (0 <= overlap <= 6):
        raise ValueError(f"overlap inválido: {overlap}")
    a_size = 6 - overlap
    b_size = 6 - overlap
    r_size = TOTAL_NUMBERS - (12 - overlap)
    total_ways = 0
    for s in range(0, min(overlap, 6) + 1):
        for a in range(0, min(a_size, 6 - s) + 1):
            if s + a < min_hits:
                continue
            for b in range(0, min(b_size, 6 - s - a) + 1):
                if s + b < min_hits:
                    continue
                r = 6 - s - a - b
                if 0 <= r <= r_size:
                    total_ways += (
                        math.comb(overlap, s)
                        * math.comb(a_size, a)
                        * math.comb(b_size, b)
                        * math.comb(r_size, r)
                    )
    return total_ways / TOTAL_COMBINATIONS


def portfolio_inclusion_exclusion_probs_6(games_numbers: Sequence[tuple[int, ...]]) -> dict[str, float]:
    """Probabilidade de >=1 Sena, >=1 Quina e >=1 Quadra usando Inclusão-Exclusão de 2ª ordem EXATA.

    Para jogos distintos de 6 dezenas:
      - Sena: eventos são 100% mutuamente exclusivos -> soma é EXATA!
      - Quina: se max_overlap <= 3, eventos são 100% mutuamente exclusivos -> soma é EXATA!
               Se houver pares com overlap 4 ou 5, a correção par-a-par é exata em 2ª ordem.
      - Quadra: Bonferroni de 2ª ordem sum(P(Ai)) - sum_{i<j} P(Ai ∩ Aj) é extremamente preciso para
                carteiras pequenas/médias e prova diretamente o ganho de minimizar sobreposição!
    """
    n = len(games_numbers)
    if n == 0:
        return {"sena": 0.0, "at_least_quina": 0.0, "at_least_quadra": 0.0}

    p1 = exact_tier_probabilities(6)
    p_sena = min(1.0, n * p1["sena"])

    if n == 1:
        return {
            "sena": p_sena,
            "at_least_quina": p1["at_least_quina"],
            "at_least_quadra": p1["at_least_quadra"],
        }

    sets = [set(g) for g in games_numbers]
    pair_q5 = 0.0
    pair_q4 = 0.0
    for i in range(n):
        si = sets[i]
        for j in range(i + 1, n):
            ov = len(si.intersection(sets[j]))
            if ov >= 4:
                pair_q5 += pairwise_both_win_probability_6(ov, 5)
            if ov >= 2:
                pair_q4 += pairwise_both_win_probability_6(ov, 4)

    p_quina = max(0.0, min(1.0, n * p1["at_least_quina"] - pair_q5))
    # Para N grande, Bonferroni de 2ª ordem pode subestimar ligeiramente se sum_pairs crescer;
    # garantimos limite inferior positivo coerente.
    bonf_q4 = n * p1["at_least_quadra"] - pair_q4
    indep_q4 = 1.0 - (1.0 - p1["at_least_quadra"]) ** n
    p_quadra = max(0.0, min(1.0, bonf_q4 if bonf_q4 > 0.5 * indep_q4 else indep_q4))

    return {
        "sena": p_sena,
        "at_least_quina": p_quina,
        "at_least_quadra": p_quadra,
    }


@dataclass(frozen=True)
class ExpectedValueBreakdown:
    """Decomposição do Valor Esperado nominal vs ajustado por Anti-Crowding empírico brasileiro."""

    modality: Modality
    numbers_per_game: int
    num_games: int
    total_cost: float
    sena_pool_estimated: float
    quina_prize_estimated: float
    quadra_prize_estimated: float
    ticket_volume_estimated: int
    crowding_multiplier: float
    expected_sena_share_nominal: float
    expected_sena_share_anti_crowding: float
    sena_split_gain_factor: float
    expected_return_nominal: float
    expected_return_anti_crowding: float
    ev_ratio_nominal: float
    ev_ratio_anti_crowding: float


def compute_portfolio_expected_value(
    modality: Modality,
    num_games: int,
    numbers_per_game: int,
    avg_crowding_multiplier: float = 1.0,
    sena_prize_override: float | None = None,
    ticket_volume_override: int | None = None,
    base_price: float = BASE_BET_PRICE,
    per_game_kappas: Sequence[tuple[float, float, float]] | None = None,
) -> ExpectedValueBreakdown:
    """Calcula o Valor Esperado (EV) exato por jogo (evitando viés da Desigualdade de Jensen).

    Quando `per_game_kappas = [(kappa_quadra, kappa_quina, kappa_sena), ...]` é fornecido,
    calcula o retorno esperado individual de cada jogo usando os multiplicadores empiricamente
    calibrados nas 3 faixas da Caixa (Quadra, Quina e Sena) e soma exatamente.
    """
    spec = MODALITY_SPECS[modality]
    comb_per_game = bet_combinations_count(numbers_per_game)
    total_cost = round(num_games * bet_price(numbers_per_game, base_price), 2)

    sena_pool = (
        sena_prize_override
        if (sena_prize_override and sena_prize_override > 0)
        else spec.typical_sena_prize
    )
    ticket_vol = (
        ticket_volume_override
        if (ticket_volume_override and ticket_volume_override > 0)
        else spec.typical_ticket_volume
    )

    p_sena_1 = 1.0 / TOTAL_COMBINATIONS
    p_quina_1 = (math.comb(6, 5) * math.comb(54, 1)) / TOTAL_COMBINATIONS
    p_quadra_1 = (math.comb(6, 4) * math.comb(54, 2)) / TOTAL_COMBINATIONS

    # Cenário nominal (kappa = 1.0 em todas as faixas)
    lambda_sena_nom = ticket_vol * p_sena_1
    share_sena_nom = poisson_expected_prize_share(lambda_sena_nom)
    quina_nom = spec.typical_quina_prize
    quadra_nom = spec.typical_quadra_prize

    ev_per_simple_nom = (
        p_sena_1 * (sena_pool * share_sena_nom)
        + p_quina_1 * quina_nom
        + p_quadra_1 * quadra_nom
    )
    ret_nom = ev_per_simple_nom * (num_games * comb_per_game)

    # Cenário Anti-Crowding exato jogo-a-jogo (respeita convexidade de (1 - e^-lambda)/lambda)
    if per_game_kappas:
        kappas_list = list(per_game_kappas)
    else:
        # Fallback coerente quando chamado com um único multiplicador escalar
        k6 = max(0.22, avg_crowding_multiplier)
        k5 = max(0.30, k6 ** (1.28 / 1.74))
        k4 = max(0.40, k6 ** (1.0 / 1.74))
        kappas_list = [(k4, k5, k6)] * num_games

    ret_ac = 0.0
    shares_ac: list[float] = []
    k6_vals: list[float] = []
    for k4, k5, k6 in kappas_list:
        k4_c = max(0.40, k4)
        k5_c = max(0.30, k5)
        k6_c = max(0.22, k6)
        k6_vals.append(k6_c)

        share_sena_i = poisson_expected_prize_share(ticket_vol * p_sena_1 * k6_c)
        shares_ac.append(share_sena_i)

        # Em rateio parimutuel da Quina/Quadra (muitos ganhadores), o prêmio individual escala ~ 1/kappa
        quina_i = quina_nom / k5_c
        quadra_i = quadra_nom / k4_c

        ev_simple_i = (
            p_sena_1 * (sena_pool * share_sena_i)
            + p_quina_1 * quina_i
            + p_quadra_1 * quadra_i
        )
        ret_ac += ev_simple_i * comb_per_game

    mean_share_ac = sum(shares_ac) / len(shares_ac)
    mean_k6 = sum(k6_vals) / len(k6_vals)
    split_gain = mean_share_ac / share_sena_nom if share_sena_nom > 0 else 1.0

    return ExpectedValueBreakdown(
        modality=modality,
        numbers_per_game=numbers_per_game,
        num_games=num_games,
        total_cost=total_cost,
        sena_pool_estimated=sena_pool,
        quina_prize_estimated=quina_nom,
        quadra_prize_estimated=quadra_nom,
        ticket_volume_estimated=ticket_vol,
        crowding_multiplier=mean_k6,
        expected_sena_share_nominal=share_sena_nom,
        expected_sena_share_anti_crowding=mean_share_ac,
        sena_split_gain_factor=split_gain,
        expected_return_nominal=ret_nom,
        expected_return_anti_crowding=ret_ac,
        ev_ratio_nominal=ret_nom / total_cost if total_cost > 0 else 0.0,
        ev_ratio_anti_crowding=ret_ac / total_cost if total_cost > 0 else 0.0,
    )
