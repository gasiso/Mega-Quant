"""Modelos de domínio tipados para o sistema Mega Quant."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from mega_quant.config import Modality, Strategy


@dataclass(frozen=True)
class PrizeTier:
    """Faixa oficial de premiação de um concurso."""

    tier: int  # 1 = Sena (6), 2 = Quina (5), 3 = Quadra (4)
    description: str
    winners: int
    prize_value: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Draw:
    """Representa um concurso oficial da Mega-Sena."""

    contest: int
    draw_date: str  # ISO YYYY-MM-DD
    numbers: tuple[int, ...]  # 6 dezenas ordenadas (1..60)
    draw_order: tuple[int, ...] = ()  # Ordem original de extração das bolas
    is_special: bool = False
    special_type: str = "regular"  # regular | final_0_5 | mega_da_virada | especial_comemorativo
    accumulated: bool = False
    revenue: float = 0.0
    next_contest: int | None = None
    next_draw_date: str | None = None
    estimated_next_prize: float = 0.0
    accumulated_next_prize: float = 0.0
    accumulated_0_5: float = 0.0
    accumulated_virada: float = 0.0
    location: str = ""
    prize_tiers: tuple[PrizeTier, ...] = ()
    source: str = ""

    def __post_init__(self) -> None:
        if len(self.numbers) != 6:
            raise ValueError(f"Concurso {self.contest}: esperado 6 dezenas, recebido {len(self.numbers)}")
        if len(set(self.numbers)) != 6 or any(n < 1 or n > 60 for n in self.numbers):
            raise ValueError(f"Concurso {self.contest}: dezenas inválidas {self.numbers}")

    def tier_map(self) -> dict[int, PrizeTier]:
        return {t.tier: t for t in self.prize_tiers}

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["numbers"] = list(self.numbers)
        data["draw_order"] = list(self.draw_order)
        data["prize_tiers"] = [t.to_dict() for t in self.prize_tiers]
        return data


@dataclass(frozen=True)
class GameAnalysis:
    """Métricas individuais de uma combinação gerada (com multiplicadores empíricos por faixa)."""

    numbers: tuple[int, ...]
    anti_crowding_score: float  # 0..100 (maior = menos popular / menor risco de rateio)
    expected_crowding_multiplier: float  # kappa_sena relativo (~0.22 a 6.50; menor é melhor)
    sum_values: int
    even_count: int
    odd_count: int
    high_numbers_gt31: int  # quantidade de dezenas > 31
    consecutive_pairs: int
    span: int  # max - min
    rows_used: int  # linhas do volante 6x10 ocupadas
    cols_used: int  # colunas do volante 6x10 ocupadas
    already_drawn_before: bool
    kappa_quadra: float = 1.0
    kappa_quina: float = 1.0

    def format_numbers(self) -> str:
        return " - ".join(f"{n:02d}" for n in self.numbers)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["numbers"] = list(self.numbers)
        return data


@dataclass(frozen=True)
class PortfolioMetrics:
    """Métricas matemáticas, combinatórias e financeiras da carteira de jogos."""

    num_games: int
    numbers_per_game: int
    simple_bets_equivalent: int
    total_cost: float
    unique_numbers_covered: int
    coverage_pct: float
    number_usage_min: int
    number_usage_max: int
    number_usage_std: float
    avg_pairwise_overlap: float
    max_pairwise_overlap: int
    min_hamming_distance: int
    avg_anti_crowding_score: float
    avg_crowding_multiplier: float
    portfolio_entropy_bits: float
    max_entropy_bits: float
    prob_at_least_quadra: float
    prob_at_least_quina: float
    prob_at_least_sena: float
    expected_return_nominal: float
    expected_return_anti_crowding: float
    ev_ratio_nominal: float
    ev_ratio_anti_crowding: float
    sena_split_gain_factor: float
    covering_summary: dict[str, Any] | None = None
    crowding_model_source: str = "empirical_caixa"
    crowding_model_oos_r2: float = 0.0
    quadra_inclusion_exclusion_prob: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MonteCarloResult:
    """Resultado de simulação de Monte Carlo vetorizada para uma carteira."""

    simulations: int
    seed: int
    prob_any_prize: float
    prob_quadra_or_better: float
    prob_quina_or_better: float
    prob_sena: float
    expected_quadras: float
    expected_quinas: float
    expected_senas: float
    mean_payout_nominal: float
    mean_payout_anti_crowding: float
    p95_payout: float
    p99_payout: float
    max_hits_observed: int
    hit_distribution: dict[int, float]  # max_hits_in_draw -> probabilidade empírica

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Portfolio:
    """Carteira completa de jogos gerada, validada e persistível."""

    portfolio_id: str
    created_at: str
    modality: Modality
    strategy_requested: Strategy
    strategy_used: Strategy
    target_contest: int | None
    games: list[GameAnalysis]
    metrics: PortfolioMetrics
    monte_carlo: MonteCarloResult | None = None
    rationale: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "portfolio_id": self.portfolio_id,
            "created_at": self.created_at,
            "modality": self.modality.value,
            "strategy_requested": self.strategy_requested.value,
            "strategy_used": self.strategy_used.value,
            "target_contest": self.target_contest,
            "rationale": self.rationale,
            "parameters": self.parameters,
            "metrics": self.metrics.to_dict(),
            "monte_carlo": self.monte_carlo.to_dict() if self.monte_carlo else None,
            "games": [g.to_dict() for g in self.games],
        }


@dataclass(frozen=True)
class SyncResult:
    """Resumo de uma operação de atualização da base histórica."""

    status: str  # up_to_date | updated | bootstrapped | offline_cache
    primary_source: str
    total_draws: int
    new_draws_added: int
    latest_contest: int
    latest_date: str
    next_contest: int | None
    next_draw_date: str | None
    estimated_next_prize: float
    elapsed_seconds: float
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IntegrityReport:
    """Relatório de validação cruzada e integridade da base local."""

    checked_at: str
    local_count: int
    min_contest: int
    max_contest: int
    missing_contests: tuple[int, ...]
    cross_check_sources: tuple[str, ...]
    sample_contests_checked: tuple[int, ...]
    mismatches: tuple[str, ...]
    is_valid: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
