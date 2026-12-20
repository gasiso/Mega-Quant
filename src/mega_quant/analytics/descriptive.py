"""Estatística descritiva rigorosa comparando histórico real contra distribuições teóricas exatas."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from mega_quant.config import DRAW_SIZE, TOTAL_COMBINATIONS, TOTAL_NUMBERS
from mega_quant.models import Draw


@dataclass(frozen=True)
class NumberStat:
    """Estatística completa de uma dezena (1..60)."""

    number: int
    frequency: int
    expected_frequency: float
    z_score: float
    current_delay: int
    mean_delay: float
    max_delay: int
    bayesian_posterior_prob: float


@dataclass(frozen=True)
class DescriptiveReport:
    """Relatório descritivo completo do histórico da Mega-Sena."""

    total_draws: int
    first_contest: int
    last_contest: int
    first_date: str
    last_date: str
    special_draws_count: int
    virada_draws_count: int
    number_stats: list[NumberStat]
    most_frequent: list[NumberStat]
    least_frequent: list[NumberStat]
    longest_current_delay: list[NumberStat]
    sum_mean_empirical: float
    sum_std_empirical: float
    sum_mean_theoretical: float
    sum_std_theoretical: float
    sum_quantiles: dict[str, float]
    parity_empirical_vs_theoretical: dict[int, tuple[float, float]]  # even_count -> (emp, theo)
    high_gt31_empirical_vs_theoretical: dict[int, tuple[float, float]]
    consecutive_empirical_rate: float
    decade_distribution: dict[str, float]
    last_digit_distribution: dict[int, float]
    mean_waiting_time_empirical: float
    mean_waiting_time_theoretical: float
    bayesian_max_deviation_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_draws": self.total_draws,
            "first_contest": self.first_contest,
            "last_contest": self.last_contest,
            "first_date": self.first_date,
            "last_date": self.last_date,
            "special_draws_count": self.special_draws_count,
            "virada_draws_count": self.virada_draws_count,
            "sum_mean_empirical": round(self.sum_mean_empirical, 2),
            "sum_std_empirical": round(self.sum_std_empirical, 2),
            "sum_mean_theoretical": round(self.sum_mean_theoretical, 2),
            "sum_std_theoretical": round(self.sum_std_theoretical, 2),
            "sum_quantiles": self.sum_quantiles,
            "parity_empirical_vs_theoretical": {
                str(k): [round(v[0], 4), round(v[1], 4)]
                for k, v in self.parity_empirical_vs_theoretical.items()
            },
            "mean_waiting_time_empirical": round(self.mean_waiting_time_empirical, 3),
            "mean_waiting_time_theoretical": round(self.mean_waiting_time_theoretical, 3),
            "bayesian_max_deviation_pct": round(self.bayesian_max_deviation_pct, 4),
        }


def theoretical_sum_moments() -> tuple[float, float]:
    """Média e desvio padrão exatos da soma de 6 dezenas sorteadas sem reposição de {1..60}.

    E[S] = k * (M + 1) / 2 = 6 * 61 / 2 = 183.0
    Var(S) = k * (M - k) * (M + 1) / 12 = 6 * 54 * 61 / 12 = 1647.0 -> std = 40.58325
    """
    mean = DRAW_SIZE * (TOTAL_NUMBERS + 1) / 2.0
    var = DRAW_SIZE * (TOTAL_NUMBERS - DRAW_SIZE) * (TOTAL_NUMBERS + 1) / 12.0
    return mean, math.sqrt(var)


def compute_bayesian_weights(draws: list[Draw], prior_strength_per_number: float = 500.0) -> np.ndarray:
    """Posterior Dirichlet-Multinomial com prior uniforme forte (Empirical Bayes Shrinkage).

    Demonstra quantitativamente que sob prior uniforme bem calibrado (alpha_0 alto), o posterior
    converge muito próximo da uniformidade (1/60), evitando overfitting de ruído histórico.
    """
    counts = np.zeros(TOTAL_NUMBERS, dtype=np.float64)
    for d in draws:
        for n in d.numbers:
            counts[n - 1] += 1.0
    alpha_post = prior_strength_per_number + counts
    return alpha_post / alpha_post.sum()


def analyze_descriptive(draws: list[Draw]) -> DescriptiveReport:
    """Calcula estatísticas descritivas completas comparadas à teoria probabilística exata."""
    if not draws:
        raise ValueError("Histórico vazio: impossível gerar análise descritiva.")

    ordered = sorted(draws, key=lambda d: d.contest)
    n_draws = len(ordered)
    mat = np.array([d.numbers for d in ordered], dtype=np.int32)  # (N, 6)

    # Frequências e atrasos por dezena
    counts = np.bincount(mat.ravel(), minlength=TOTAL_NUMBERS + 1)[1:]
    p_draw = DRAW_SIZE / TOTAL_NUMBERS  # 0.10
    expected_freq = n_draws * p_draw
    std_freq = math.sqrt(n_draws * p_draw * (1.0 - p_draw))

    # Matriz de presença (N, 60) para cálculo exato de intervalos/atrasos
    presence = np.zeros((n_draws, TOTAL_NUMBERS), dtype=np.bool_)
    row_idx = np.repeat(np.arange(n_draws), DRAW_SIZE)
    presence[row_idx, mat.ravel() - 1] = True

    post_probs = compute_bayesian_weights(ordered, prior_strength_per_number=500.0)
    uniform_p = 1.0 / TOTAL_NUMBERS
    max_dev_pct = float(np.max(np.abs(post_probs - uniform_p) / uniform_p) * 100.0)

    all_gaps: list[int] = []
    number_stats: list[NumberStat] = []
    for num in range(1, TOTAL_NUMBERS + 1):
        idx = np.flatnonzero(presence[:, num - 1])
        if len(idx) == 0:
            cur_delay = n_draws
            mean_d = float(n_draws)
            max_d = n_draws
        else:
            cur_delay = int((n_draws - 1) - idx[-1])
            gaps = np.diff(idx) - 1  # sorteios sem aparecer entre duas ocorrências consecutivas
            if len(gaps) > 0:
                all_gaps.extend(gaps.tolist())
                mean_d = float(np.mean(gaps))
                max_d = int(max(int(np.max(gaps)), cur_delay))
            else:
                mean_d = float(cur_delay)
                max_d = cur_delay
        freq = int(counts[num - 1])
        z = (freq - expected_freq) / std_freq if std_freq > 0 else 0.0
        number_stats.append(
            NumberStat(
                number=num,
                frequency=freq,
                expected_frequency=expected_freq,
                z_score=z,
                current_delay=cur_delay,
                mean_delay=mean_d,
                max_delay=max_d,
                bayesian_posterior_prob=float(post_probs[num - 1]),
            )
        )

    # Distribuição da soma
    sums = mat.sum(axis=1)
    theo_sum_mean, theo_sum_std = theoretical_sum_moments()
    sum_quantiles = {
        "p05": float(np.percentile(sums, 5)),
        "p25": float(np.percentile(sums, 25)),
        "p50": float(np.percentile(sums, 50)),
        "p75": float(np.percentile(sums, 75)),
        "p95": float(np.percentile(sums, 95)),
    }

    # Paridade: empírica vs hipergeométrica exata (30 pares, 30 ímpares)
    evens_per_draw = (mat % 2 == 0).sum(axis=1)
    parity_cmp: dict[int, tuple[float, float]] = {}
    for e in range(DRAW_SIZE + 1):
        emp = float(np.mean(evens_per_draw == e))
        theo = (math.comb(30, e) * math.comb(30, DRAW_SIZE - e)) / TOTAL_COMBINATIONS
        parity_cmp[e] = (emp, theo)

    # Dezenas > 31 (fora de calendário: 29 dezenas em 32..60 e 31 dezenas em 1..31)
    high_gt31 = (mat > 31).sum(axis=1)
    high_cmp: dict[int, tuple[float, float]] = {}
    for h in range(DRAW_SIZE + 1):
        emp = float(np.mean(high_gt31 == h))
        theo = (math.comb(29, h) * math.comb(31, DRAW_SIZE - h)) / TOTAL_COMBINATIONS
        high_cmp[h] = (emp, theo)

    # Taxa de sorteios com ao menos 1 par consecutivo
    diffs = np.diff(mat, axis=1)
    consecutive_rate = float(np.mean(np.any(diffs == 1, axis=1)))

    # Décadas (linhas do volante 6x10)
    flat = mat.ravel()
    total_balls = len(flat)
    decades = {}
    for row in range(6):
        lo, hi = row * 10 + 1, (row + 1) * 10
        decades[f"{lo:02d}-{hi:02d}"] = float(np.sum((flat >= lo) & (flat <= hi)) / total_balls)

    # Finais (0..9)
    last_digits = {d: float(np.sum((flat % 10) == d) / total_balls) for d in range(10)}

    # Intervalo médio entre ocorrências: teórico Geométrico(p=0.10) = (1-p)/p = 9.0 sorteios
    mean_wait_emp = float(np.mean(all_gaps)) if all_gaps else 0.0
    mean_wait_theo = (1.0 - p_draw) / p_draw  # 9.0

    most_freq = sorted(number_stats, key=lambda s: (-s.frequency, s.number))[:10]
    least_freq = sorted(number_stats, key=lambda s: (s.frequency, s.number))[:10]
    longest_delay = sorted(number_stats, key=lambda s: (-s.current_delay, s.number))[:10]

    return DescriptiveReport(
        total_draws=n_draws,
        first_contest=ordered[0].contest,
        last_contest=ordered[-1].contest,
        first_date=ordered[0].draw_date,
        last_date=ordered[-1].draw_date,
        special_draws_count=sum(1 for d in ordered if d.is_special),
        virada_draws_count=sum(1 for d in ordered if d.special_type == "mega_da_virada"),
        number_stats=number_stats,
        most_frequent=most_freq,
        least_frequent=least_freq,
        longest_current_delay=longest_delay,
        sum_mean_empirical=float(np.mean(sums)),
        sum_std_empirical=float(np.std(sums, ddof=1)),
        sum_mean_theoretical=theo_sum_mean,
        sum_std_theoretical=theo_sum_std,
        sum_quantiles=sum_quantiles,
        parity_empirical_vs_theoretical=parity_cmp,
        high_gt31_empirical_vs_theoretical=high_cmp,
        consecutive_empirical_rate=consecutive_rate,
        decade_distribution=decades,
        last_digit_distribution=last_digits,
        mean_waiting_time_empirical=mean_wait_emp,
        mean_waiting_time_theoretical=mean_wait_theo,
        bayesian_max_deviation_pct=max_dev_pct,
    )
