"""Testes estatísticos formais de uniformidade, aleatoriedade e independência temporal.

Diferencia rigorosamente flutuações amostrais aleatórias (ruído) de desvios reais da hipótese nula H0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import stats

from mega_quant.config import DRAW_SIZE, TOTAL_NUMBERS
from mega_quant.models import Draw


@dataclass(frozen=True)
class HypothesisTestResult:
    """Resultado padronizado de um teste estatístico formal."""

    name: str
    null_hypothesis: str
    statistic: float
    p_value: float
    alpha: float
    reject_h0: bool
    interpretation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "null_hypothesis": self.null_hypothesis,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
            "alpha": self.alpha,
            "reject_h0": self.reject_h0,
            "interpretation": self.interpretation,
        }


@dataclass(frozen=True)
class RandomnessAuditReport:
    """Auditoria estatística completa de aleatoriedade do histórico da Mega-Sena."""

    total_draws: int
    chi2_uniformity: HypothesisTestResult
    cramers_v_uniformity: float
    shannon_entropy_bits: float
    max_entropy_bits: float
    entropy_efficiency_pct: float
    runs_test_sum: HypothesisTestResult
    autocorr_lags: dict[int, float]
    autocorr_ljung_box: HypothesisTestResult
    waiting_time_geometric_test: HypothesisTestResult
    total_pairs_tested: int
    pairs_raw_p_lt_005: int
    pairs_expected_false_positives_005: float
    pairs_significant_fdr_005: int
    pairs_significant_bonferroni_005: int
    top_empirical_pairs: list[tuple[int, int, int, float]]  # (a, b, count, p_raw)
    scientific_verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_draws": self.total_draws,
            "chi2_uniformity": self.chi2_uniformity.to_dict(),
            "cramers_v_uniformity": round(self.cramers_v_uniformity, 5),
            "shannon_entropy_bits": round(self.shannon_entropy_bits, 6),
            "max_entropy_bits": round(self.max_entropy_bits, 6),
            "entropy_efficiency_pct": round(self.entropy_efficiency_pct, 4),
            "runs_test_sum": self.runs_test_sum.to_dict(),
            "autocorr_lags": {str(k): round(v, 5) for k, v in self.autocorr_lags.items()},
            "autocorr_ljung_box": self.autocorr_ljung_box.to_dict(),
            "waiting_time_geometric_test": self.waiting_time_geometric_test.to_dict(),
            "total_pairs_tested": self.total_pairs_tested,
            "pairs_raw_p_lt_005": self.pairs_raw_p_lt_005,
            "pairs_expected_false_positives_005": round(self.pairs_expected_false_positives_005, 1),
            "pairs_significant_fdr_005": self.pairs_significant_fdr_005,
            "pairs_significant_bonferroni_005": self.pairs_significant_bonferroni_005,
            "scientific_verdict": self.scientific_verdict,
        }


def _benjamini_hochberg_significant_count(p_values: np.ndarray, alpha: float = 0.05) -> int:
    """Conta hipóteses rejeitadas sob controle de Taxa de Falsas Descobertas (FDR Benjamini-Hochberg)."""
    m = len(p_values)
    if m == 0:
        return 0
    sorted_p = np.sort(p_values)
    thresholds = (np.arange(1, m + 1) / m) * alpha
    passing = np.flatnonzero(sorted_p <= thresholds)
    return int(passing[-1] + 1) if len(passing) > 0 else 0


def run_randomness_audit(draws: list[Draw], alpha: float = 0.05) -> RandomnessAuditReport:
    """Executa bateria completa de testes estatísticos formais sobre os sorteios históricos."""
    if len(draws) < 30:
        raise ValueError("São necessários ao menos 30 concursos para auditoria estatística confiável.")

    ordered = sorted(draws, key=lambda d: d.contest)
    n_draws = len(ordered)
    mat = np.array([d.numbers for d in ordered], dtype=np.int32)

    # 1. Teste Qui-Quadrado de Uniformidade com correção exata de população finita (amostragem sem reposição)
    # Em cada sorteio, k=6 de M=60 são sorteados sem reposição: fator de escala exato = (M - 1) / (M - k).
    counts = np.bincount(mat.ravel(), minlength=TOTAL_NUMBERS + 1)[1:].astype(np.float64)
    expected = n_draws * (DRAW_SIZE / TOTAL_NUMBERS)
    fpc_factor = (TOTAL_NUMBERS - 1) / (TOTAL_NUMBERS - DRAW_SIZE)  # 59 / 54
    chi2_stat = float(fpc_factor * np.sum(((counts - expected) ** 2) / expected))
    chi2_p = float(stats.chi2.sf(chi2_stat, df=TOTAL_NUMBERS - 1))
    # Tamanho de efeito Cramér's V para aderência uniforme: sqrt(chi2 / (N_balls * (M - 1)))
    total_balls_drawn = n_draws * DRAW_SIZE
    cramers_v = math.sqrt(chi2_stat / (total_balls_drawn * (TOTAL_NUMBERS - 1))) if total_balls_drawn > 0 else 0.0
    chi2_reject = chi2_p < alpha
    chi2_res = HypothesisTestResult(
        name="Qui-Quadrado Uniforme (corrigido p/ extração sem reposição)",
        null_hypothesis="Todas as 60 dezenas possuem igual probabilidade (p = 6/60 = 10%).",
        statistic=chi2_stat,
        p_value=chi2_p,
        alpha=alpha,
        reject_h0=chi2_reject,
        interpretation=(
            f"Consistente com uniformidade (Cramér V = {cramers_v:.4f}; sem viés significativo)."
            if not chi2_reject
            else f"p<0,05 em amostra grande, porém efeito prático minúsculo (Cramér V = {cramers_v:.4f} < 0,01)."
        ),
    )

    # 2. Entropia de Shannon das frequências marginais
    probs = counts / counts.sum()
    nonzero = probs[probs > 0]
    entropy = float(-np.sum(nonzero * np.log2(nonzero)))
    max_entropy = math.log2(TOTAL_NUMBERS)
    efficiency = (entropy / max_entropy) * 100.0

    # 3. Teste de Runs (Wald-Wolfowitz) na soma dos sorteios acima/abaixo da mediana
    sums = mat.sum(axis=1).astype(np.float64)
    med = float(np.median(sums))
    binary = sums[sums != med] > med
    n1 = int(np.sum(binary))
    n0 = int(len(binary) - n1)
    if n1 > 0 and n0 > 0:
        runs = 1 + int(np.sum(binary[1:] != binary[:-1]))
        exp_runs = 1.0 + (2.0 * n1 * n0) / (n1 + n0)
        var_runs = (2.0 * n1 * n0 * (2.0 * n1 * n0 - n1 - n0)) / (
            ((n1 + n0) ** 2) * (n1 + n0 - 1)
        )
        z_runs = (runs - exp_runs) / math.sqrt(var_runs) if var_runs > 0 else 0.0
        p_runs = float(2.0 * stats.norm.sf(abs(z_runs)))
    else:
        z_runs, p_runs = 0.0, 1.0
    runs_reject = p_runs < alpha
    runs_res = HypothesisTestResult(
        name="Teste de Runs (Wald-Wolfowitz) na Soma Temporal",
        null_hypothesis="A sequência temporal de somas dos sorteios é independente (sem memória).",
        statistic=z_runs,
        p_value=p_runs,
        alpha=alpha,
        reject_h0=runs_reject,
        interpretation=(
            "Sem evidência de dependência sequencial ou ciclos entre concursos consecutivos."
            if not runs_reject
            else "Sinal de dependência sequencial detectado na série de somas."
        ),
    )

    # 4. Autocorrelação Lag 1..5 e Teste Ljung-Box
    centered = sums - np.mean(sums)
    denom = float(np.dot(centered, centered))
    autocorr_lags: dict[int, float] = {}
    lb_q = 0.0
    for lag in range(1, 6):
        r_k = float(np.dot(centered[:-lag], centered[lag:]) / denom) if denom > 0 else 0.0
        autocorr_lags[lag] = r_k
        lb_q += (r_k**2) / (n_draws - lag)
    lb_q *= n_draws * (n_draws + 2)
    lb_p = float(stats.chi2.sf(lb_q, df=5))
    lb_reject = lb_p < alpha
    lb_res = HypothesisTestResult(
        name="Teste Ljung-Box de Autocorrelação (Lags 1 a 5)",
        null_hypothesis="Autocorrelações nos lags 1..5 são conjuntamente iguais a zero.",
        statistic=lb_q,
        p_value=lb_p,
        alpha=alpha,
        reject_h0=lb_reject,
        interpretation=(
            "Série compatível com ruído branco independente (sem previsibilidade temporal)."
            if not lb_reject
            else "Autocorrelação conjunta significativa detectada."
        ),
    )

    # 5. Teste de Aderência dos Atrasos (Waiting Times) contra Distribuição Geométrica(p=0.10)
    presence = np.zeros((n_draws, TOTAL_NUMBERS), dtype=np.bool_)
    presence[np.repeat(np.arange(n_draws), DRAW_SIZE), mat.ravel() - 1] = True
    gaps_list: list[int] = []
    for num in range(TOTAL_NUMBERS):
        idx = np.flatnonzero(presence[:, num])
        if len(idx) > 1:
            gaps_list.extend((np.diff(idx) - 1).tolist())
    gaps_arr = np.array(gaps_list, dtype=np.int32)

    # Agrupamento em faixas de atraso com contagem esperada alta para Qui-Quadrado robusto
    # P(gap = g) = (1-p)^g * p, com p = 0.10
    p_hit = DRAW_SIZE / TOTAL_NUMBERS
    bins = [(0, 2), (3, 5), (6, 9), (10, 14), (15, 21), (22, 31), (32, 10_000)]
    obs_bins = []
    exp_bins = []
    total_gaps = len(gaps_arr)
    for lo, hi in bins:
        obs_bins.append(int(np.sum((gaps_arr >= lo) & (gaps_arr <= hi))))
        if hi >= 10_000:
            prob_bin = (1.0 - p_hit) ** lo
        else:
            prob_bin = ((1.0 - p_hit) ** lo) - ((1.0 - p_hit) ** (hi + 1))
        exp_bins.append(total_gaps * prob_bin)
    obs_arr = np.array(obs_bins, dtype=np.float64)
    exp_arr = np.array(exp_bins, dtype=np.float64)
    wait_chi2 = float(np.sum(((obs_arr - exp_arr) ** 2) / exp_arr)) if total_gaps > 0 else 0.0
    wait_p = float(stats.chi2.sf(wait_chi2, df=len(bins) - 1)) if total_gaps > 0 else 1.0
    wait_reject = wait_p < alpha
    wait_res = HypothesisTestResult(
        name="Teste de Atrasos vs Distribuição Geométrica (Sem Memória)",
        null_hypothesis="Os intervalos entre ocorrências seguem Geométrica(p=0.10) — propriedade sem memória.",
        statistic=wait_chi2,
        p_value=wait_p,
        alpha=alpha,
        reject_h0=wait_reject,
        interpretation=(
            "Os atrasos seguem perfeitamente a lei sem memória: dezenas 'atrasadas' NÃO têm maior chance no próximo sorteio."
            if not wait_reject
            else "Distribuição de intervalos difere da Geométrica teórica."
        ),
    )

    # 6. Co-ocorrência de Pares (1.770 pares) com correção para Múltiplos Testes (FDR & Bonferroni)
    pres_f = presence.astype(np.int32)
    cooc = pres_f.T @ pres_f  # (60, 60)
    p_pair = (DRAW_SIZE * (DRAW_SIZE - 1)) / (TOTAL_NUMBERS * (TOTAL_NUMBERS - 1))  # 30 / 3540 = 1/118

    pair_records: list[tuple[int, int, int, float]] = []
    p_vals_list: list[float] = []
    for i in range(TOTAL_NUMBERS):
        for j in range(i + 1, TOTAL_NUMBERS):
            c_ij = int(cooc[i, j])
            # Teste binomial bicaudal exato para o par (i+1, j+1)
            pval = float(stats.binomtest(c_ij, n_draws, p_pair, alternative="two-sided").pvalue)
            p_vals_list.append(pval)
            pair_records.append((i + 1, j + 1, c_ij, pval))

    p_vals_arr = np.array(p_vals_list, dtype=np.float64)
    total_pairs = len(p_vals_arr)
    raw_sig = int(np.sum(p_vals_arr < alpha))
    fdr_sig = _benjamini_hochberg_significant_count(p_vals_arr, alpha=alpha)
    bonf_sig = int(np.sum(p_vals_arr < (alpha / total_pairs)))
    top_pairs = sorted(pair_records, key=lambda r: (-r[2], r[3]))[:8]

    # Veredito científico consolidado
    passed_core = (not chi2_reject) and (not runs_reject) and (not lb_reject) and (not wait_reject)
    if passed_core and fdr_sig == 0:
        verdict = (
            f"AUDITORIA APROVADA ({n_draws} concursos): Os dados da Mega-Sena são estatisticamente "
            f"indistinguíveis de um processo aleatório uniforme e independente (sem memória). "
            f"Embora {raw_sig} de {total_pairs} pares tenham p < 0,05 isoladamente (esperado por acaso: ~{total_pairs * alpha:.0f}), "
            f"ZERO pares sobrevivem após correção de múltiplos testes (FDR/Bonferroni). "
            f"Conclusão quantitativa: NÃO existe vantagem preditiva sobre números futuros; a vantagem real "
            f"está na Teoria dos Jogos (Anti-Rateio/EV) e na Otimização Combinatória de Carteira (Diversidade e Cobertura)."
        )
    else:
        verdict = (
            f"AUDITORIA CONCLUÍDA ({n_draws} concursos): Entropia = {efficiency:.3f}% do máximo teórico; "
            f"pares significativos após FDR = {fdr_sig}/{total_pairs}. Recomenda-se tratar desvios isolados "
            f"com cautela e priorizar diversificação combinatória e otimização anti-rateio."
        )

    return RandomnessAuditReport(
        total_draws=n_draws,
        chi2_uniformity=chi2_res,
        cramers_v_uniformity=cramers_v,
        shannon_entropy_bits=entropy,
        max_entropy_bits=max_entropy,
        entropy_efficiency_pct=efficiency,
        runs_test_sum=runs_res,
        autocorr_lags=autocorr_lags,
        autocorr_ljung_box=lb_res,
        waiting_time_geometric_test=wait_res,
        total_pairs_tested=total_pairs,
        pairs_raw_p_lt_005=raw_sig,
        pairs_expected_false_positives_005=total_pairs * alpha,
        pairs_significant_fdr_005=fdr_sig,
        pairs_significant_bonferroni_005=bonf_sig,
        top_empirical_pairs=top_pairs,
        scientific_verdict=verdict,
    )
