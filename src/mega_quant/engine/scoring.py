"""Avaliação individual de combinações baseada no Modelo Empírico Brasileiro (Caixa 2009–2026)."""

from __future__ import annotations

import math
from itertools import combinations

from mega_quant.analytics.crowding_model import (
    EmpiricalCrowdingModel,
    collinear_grid_max,
    longest_arithmetic_progression,
    mean_grid_distance,
)
from mega_quant.config import GRID_COLS
from mega_quant.models import GameAnalysis

# Reexporta utilitários geométricos para compatibilidade interna
_longest_arithmetic_progression = longest_arithmetic_progression
_collinear_grid_max = collinear_grid_max
_mean_grid_distance = mean_grid_distance

_DEFAULT_MODEL: EmpiricalCrowdingModel | None = None


def get_default_crowding_model() -> EmpiricalCrowdingModel:
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = EmpiricalCrowdingModel.fallback_default()
    return _DEFAULT_MODEL


def _grid_coords(num: int) -> tuple[int, int]:
    idx = num - 1
    return idx // GRID_COLS, idx % GRID_COLS


def evaluate_game(
    numbers: tuple[int, ...] | list[int],
    historical_set: set[tuple[int, ...]] | None = None,
    crowding_model: EmpiricalCrowdingModel | None = None,
) -> GameAnalysis:
    """Avalia uma combinação (6 a 20 dezenas) usando o modelo empírico brasileiro calibrado na Caixa."""
    nums = tuple(sorted(int(x) for x in numbers))
    k = len(nums)

    sum_val = sum(nums)
    even_cnt = sum(1 for n in nums if n % 2 == 0)
    odd_cnt = k - even_cnt
    high_gt31 = sum(1 for n in nums if n > 31)
    consec_pairs = sum(1 for i in range(k - 1) if nums[i + 1] - nums[i] == 1)
    span = nums[-1] - nums[0]

    coords = [_grid_coords(n) for n in nums]
    rows_used = len({r for r, _ in coords})
    cols_used = len({c for _, c in coords})

    already_drawn = False
    if historical_set:
        if k == 6:
            already_drawn = nums in historical_set
        elif k <= 10:
            already_drawn = any(sub in historical_set for sub in combinations(nums, 6))

    model = crowding_model or get_default_crowding_model()
    k4, k5, k6, score = model.predict_crowding_multipliers(nums, already_drawn_before=already_drawn)

    return GameAnalysis(
        numbers=nums,
        anti_crowding_score=score,
        expected_crowding_multiplier=k6,
        sum_values=sum_val,
        even_count=even_cnt,
        odd_count=odd_cnt,
        high_numbers_gt31=high_gt31,
        consecutive_pairs=consec_pairs,
        span=span,
        rows_used=rows_used,
        cols_used=cols_used,
        already_drawn_before=already_drawn,
        kappa_quadra=k4,
        kappa_quina=k5,
    )


def structural_entropy_penalty(analysis: GameAnalysis) -> float:
    """Penalidade suave para estratégia de Equilíbrio Estrutural (região de alta entropia combinatória)."""
    k = len(analysis.numbers)
    expected_sum = k * 30.5
    std_sum = math.sqrt(k * (60 - k) * 61 / 12.0)
    z_sum = abs(analysis.sum_values - expected_sum) / std_sum

    penalty = 0.0
    if z_sum > 1.35:
        penalty += (z_sum - 1.35) * 1.5

    even_ratio = analysis.even_count / k
    if even_ratio < 0.25 or even_ratio > 0.75:
        penalty += abs(even_ratio - 0.50) * 4.0

    min_rows = 3 if k == 6 else min(5, k // 2 + 1)
    if analysis.rows_used < min_rows:
        penalty += (min_rows - analysis.rows_used) * 1.2

    return penalty
