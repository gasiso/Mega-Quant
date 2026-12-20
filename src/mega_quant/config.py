"""Configurações e regras oficiais vigentes da Mega-Sena (Caixa Econômica Federal)."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class Modality(str, Enum):
    """Modalidades suportadas da Mega-Sena."""

    REGULAR = "regular"
    MEGA_DA_VIRADA = "mega_da_virada"
    FINAL_0_5 = "final_0_5"
    ESPECIAL = "especial"
    BOLAO_FECHAMENTO = "bolao_fechamento"


class Strategy(str, Enum):
    """Estratégias quantitativas de geração e otimização de carteiras."""

    AUTO = "auto"
    ANTI_CROWDING = "anti_crowding"
    MAX_DIVERSITY = "max_diversity"
    COVERING_WHEEL = "covering_wheel"
    STRUCTURAL_ENTROPY = "structural_entropy"
    BAYESIAN_SHRINKAGE = "bayesian_shrinkage"


# Constantes combinatórias oficiais da Mega-Sena
TOTAL_NUMBERS: int = 60
DRAW_SIZE: int = 6
MIN_BET_NUMBERS: int = 6
MAX_BET_NUMBERS: int = 20
TOTAL_COMBINATIONS: int = math.comb(TOTAL_NUMBERS, DRAW_SIZE)  # 50.063.860

# Preço base da aposta simples de 6 dezenas (vigente Caixa 2025/2026: R$ 6,00)
# Permite override futuro via variável de ambiente sem alteração de código.
BASE_BET_PRICE: float = float(os.environ.get("MEGA_QUANT_BASE_PRICE", "6.00"))

# Percentual da arrecadação destinado ao prêmio bruto (Caixa vigente: 43,79%)
GROSS_PRIZE_PAYOUT_RATE: float = 0.4379

# Grade oficial do volante da Mega-Sena (6 linhas x 10 colunas)
GRID_ROWS: int = 6
GRID_COLS: int = 10

# Diretórios padrão (locais ao projeto)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = Path(os.environ.get("MEGA_QUANT_DATA_DIR", str(PROJECT_ROOT / "data")))
EXPORTS_DIR: Path = Path(os.environ.get("MEGA_QUANT_EXPORTS_DIR", str(PROJECT_ROOT / "exports")))
DEFAULT_DB_PATH: Path = DATA_DIR / "mega_quant.db"


@dataclass(frozen=True)
class ModalitySpec:
    """Especificação oficial e calibração quantitativa por modalidade."""

    modality: Modality
    display_name: str
    short_description: str
    accumulates: bool
    sena_share: float
    quina_share: float
    quadra_share: float
    final_0_5_reserve_share: float
    virada_reserve_share: float
    default_strategy: Strategy
    default_numbers_per_game: int
    anti_crowding_weight: float
    diversity_weight: float
    structural_weight: float
    typical_ticket_volume: int
    typical_sena_prize: float
    typical_quina_prize: float
    typical_quadra_prize: float
    rationale: str


MODALITY_SPECS: dict[Modality, ModalitySpec] = {
    Modality.REGULAR: ModalitySpec(
        modality=Modality.REGULAR,
        display_name="Mega-Sena Regular",
        short_description="Concursos regulares (terças, quintas e sábados/domingos) com acúmulo.",
        accumulates=True,
        sena_share=0.40,
        quina_share=0.10,
        quadra_share=0.10,
        final_0_5_reserve_share=0.25,
        virada_reserve_share=0.15,
        default_strategy=Strategy.MAX_DIVERSITY,
        default_numbers_per_game=6,
        anti_crowding_weight=0.35,
        diversity_weight=0.50,
        structural_weight=0.15,
        typical_ticket_volume=8_000_000,
        typical_sena_prize=25_000_000.0,
        typical_quina_prize=50_000.0,
        typical_quadra_prize=950.0,
        rationale=(
            "Em concursos regulares com volume moderado, maximizar cobertura combinatória e "
            "minimizar redundância entre jogos eleva P(>=1 prêmio), combinada com anti-rateio moderado."
        ),
    ),
    Modality.MEGA_DA_VIRADA: ModalitySpec(
        modality=Modality.MEGA_DA_VIRADA,
        display_name="Mega da Virada",
        short_description="Concurso especial de fim de ano — NÃO acumula (90% Sena, 5% Quina, 5% Quadra).",
        accumulates=False,
        sena_share=0.90,
        quina_share=0.05,
        quadra_share=0.05,
        final_0_5_reserve_share=0.0,
        virada_reserve_share=0.0,
        default_strategy=Strategy.ANTI_CROWDING,
        default_numbers_per_game=6,
        anti_crowding_weight=0.65,
        diversity_weight=0.28,
        structural_weight=0.07,
        typical_ticket_volume=500_000_000,
        typical_sena_prize=1_000_000_000.0,
        typical_quina_prize=65_000.0,
        typical_quadra_prize=1_050.0,
        rationale=(
            "Na Mega da Virada o volume extremo de apostas ocasionais gera forte concentração em datas (1-31) "
            "e padrões visuais. A estratégia Anti-Rateio Agressiva maximiza o valor esperado reduzindo a "
            "probabilidade de dividir o prêmio bilionário."
        ),
    ),
    Modality.FINAL_0_5: ModalitySpec(
        modality=Modality.FINAL_0_5,
        display_name="Mega-Sena Final 0 ou 5",
        short_description="Concursos terminados em 0 ou 5 com acúmulo extra de 25% das faixas regulares.",
        accumulates=True,
        sena_share=0.40,
        quina_share=0.10,
        quadra_share=0.10,
        final_0_5_reserve_share=0.25,
        virada_reserve_share=0.15,
        default_strategy=Strategy.ANTI_CROWDING,
        default_numbers_per_game=6,
        anti_crowding_weight=0.48,
        diversity_weight=0.40,
        structural_weight=0.12,
        typical_ticket_volume=25_000_000,
        typical_sena_prize=65_000_000.0,
        typical_quina_prize=55_000.0,
        typical_quadra_prize=1_000.0,
        rationale=(
            "Concursos de final 0 ou 5 atraem maior arrecadação e apostadores esporádicos. "
            "Equilibra proteção anti-rateio com alta diversificação combinatória."
        ),
    ),
    Modality.ESPECIAL: ModalitySpec(
        modality=Modality.ESPECIAL,
        display_name="Concurso Especial / Mega-Semana",
        short_description="Edições comemorativas (ex: 30 Anos — não acumula) ou ciclos especiais da Caixa.",
        accumulates=False,
        sena_share=0.90,
        quina_share=0.05,
        quadra_share=0.05,
        final_0_5_reserve_share=0.0,
        virada_reserve_share=0.0,
        default_strategy=Strategy.ANTI_CROWDING,
        default_numbers_per_game=6,
        anti_crowding_weight=0.55,
        diversity_weight=0.35,
        structural_weight=0.10,
        typical_ticket_volume=90_000_000,
        typical_sena_prize=300_000_000.0,
        typical_quina_prize=35_000.0,
        typical_quadra_prize=700.0,
        rationale=(
            "Concursos especiais sem acúmulo possuem pico de arrecadação e risco elevado de rateio; "
            "prioriza combinações impopulares com boa cobertura de carteira."
        ),
    ),
    Modality.BOLAO_FECHAMENTO: ModalitySpec(
        modality=Modality.BOLAO_FECHAMENTO,
        display_name="Bolão / Aposta Múltipla & Fechamento Combinatório",
        short_description="Fechamentos combinatórios (Covering Design) ou apostas múltiplas de 6 a 20 dezenas.",
        accumulates=True,
        sena_share=0.40,
        quina_share=0.10,
        quadra_share=0.10,
        final_0_5_reserve_share=0.25,
        virada_reserve_share=0.15,
        default_strategy=Strategy.COVERING_WHEEL,
        default_numbers_per_game=6,
        anti_crowding_weight=0.35,
        diversity_weight=0.55,
        structural_weight=0.10,
        typical_ticket_volume=20_000_000,
        typical_sena_prize=50_000_000.0,
        typical_quina_prize=50_000.0,
        typical_quadra_prize=950.0,
        rationale=(
            "Para bolões e carteiras concentradas, o fechamento combinatório otimiza a cobertura condicional "
            "de Quadra/Quina sobre um universo selecionado, respeitando o limite teórico de Schönheim."
        ),
    ),
}


def bet_combinations_count(numbers_per_game: int) -> int:
    """Quantidade de apostas simples de 6 dezenas equivalentes em um jogo de k dezenas."""
    if not (MIN_BET_NUMBERS <= numbers_per_game <= MAX_BET_NUMBERS):
        raise ValueError(
            f"Quantidade de dezenas deve estar entre {MIN_BET_NUMBERS} e {MAX_BET_NUMBERS}, recebido: {numbers_per_game}"
        )
    return math.comb(numbers_per_game, DRAW_SIZE)


def bet_price(numbers_per_game: int, base_price: float = BASE_BET_PRICE) -> float:
    """Custo oficial da aposta com k dezenas (6 a 20) segundo a tabela da Caixa."""
    return round(bet_combinations_count(numbers_per_game) * base_price, 2)


def get_price_table(base_price: float = BASE_BET_PRICE) -> list[tuple[int, int, float]]:
    """Retorna tabela oficial [(dezenas, apostas_equivalentes, valor_reais), ...] de 6 a 20."""
    return [
        (k, bet_combinations_count(k), bet_price(k, base_price))
        for k in range(MIN_BET_NUMBERS, MAX_BET_NUMBERS + 1)
    ]
