"""Modelo Econométrico Empírico de Crowding Brasileiro (calibrado nos dados reais da Caixa).

Estima diretamente o comportamento de apostas do público brasileiro a partir da arrecadação oficial
e do número real de ganhadores na Quadra, Quina e Sena (concursos de 2009 até o presente):

    kappa_quadra(t) = Ganhadores_Quadra(t) / (Apostas_Eq(t) * P(Quadra))

Ajusta uma Regressão Ridge com decaimento temporal exponencial (half-life = 800 concursos) sobre:
  - 60 indicadores individuais de dezena (captura preferências reais brasileiras como 13, 05, 07 vs 50, 40, 41, 30)
  - 7 features estruturais ortogonais no volante 6x10 (1 par consecutivo, 2+ consecutivos, colinearidade,
    dispersão espacial euclidiana, repetição de dígito final, desvio de paridade e células de borda)
E calibra o fator de escala Quadra -> Quina (OLS) e Quadra -> Sena (MLE Poisson GLM nos ganhadores reais
da Sena), combinando com salvaguardas para padrões extremos fora-da-amostra (ex: sequências longas, PAs >= 4,
combinações icônicas ou já sorteadas).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

from mega_quant.config import BASE_BET_PRICE, DRAW_SIZE, GRID_COLS, TOTAL_COMBINATIONS, TOTAL_NUMBERS
from mega_quant.models import Draw

P_QUADRA_1 = (math.comb(6, 4) * math.comb(54, 2)) / TOTAL_COMBINATIONS
P_QUINA_1 = (math.comb(6, 5) * math.comb(54, 1)) / TOTAL_COMBINATIONS
P_SENA_1 = 1.0 / TOTAL_COMBINATIONS

# Combinações icônicas/culturais com densidade extrema fora da distribuição aleatória
FAMOUS_CROWDED_COMBINATIONS: frozenset[tuple[int, ...]] = frozenset(
    {
        (1, 2, 3, 4, 5, 6),
        (4, 8, 15, 16, 23, 42),
        (5, 10, 15, 20, 25, 30),
        (10, 20, 30, 40, 50, 60),
        (7, 14, 21, 28, 35, 42),
        (1, 11, 21, 31, 41, 51),
        (6, 12, 18, 24, 30, 36),
    }
)

STRUCT_FEATURE_NAMES: tuple[str, ...] = (
    "consec_exact_1",
    "consec_excess_gt1",
    "max_collinear",
    "mean_grid_dist",
    "max_same_last",
    "even_dev_from_3",
    "border_cells",
)


def official_ticket_price_for_draw(draw_date_iso: str, contest: int) -> float | None:
    """Tabela histórica oficial de reajustes da aposta simples (6 dezenas) da Caixa (2009–2026+)."""
    if draw_date_iso < "2009-09-07":
        return None
    if draw_date_iso < "2014-05-11":
        return 2.00
    if draw_date_iso < "2015-05-25":
        return 2.50
    if contest < 2207:
        return 3.50
    if contest < 2588:
        return 4.50
    if contest < 2887:
        return 5.00
    return BASE_BET_PRICE


def _grid_coords(num: int) -> tuple[int, int]:
    idx = num - 1
    return idx // GRID_COLS, idx % GRID_COLS


def longest_arithmetic_progression(sorted_nums: tuple[int, ...]) -> int:
    """Tamanho da maior progressão aritmética (PA) contida na combinação."""
    n = len(sorted_nums)
    if n <= 2:
        return n
    num_set = set(sorted_nums)
    best = 2
    for i in range(n):
        for j in range(i + 1, n):
            diff = sorted_nums[j] - sorted_nums[i]
            length = 2
            nxt = sorted_nums[j] + diff
            while nxt in num_set:
                length += 1
                nxt += diff
            if length > best:
                best = length
    return best


def collinear_grid_max(sorted_nums: tuple[int, ...]) -> int:
    """Maior número de dezenas alinhadas em linha, coluna ou diagonal no volante 6x10."""
    coords = [_grid_coords(n) for n in sorted_nums]
    row_c: dict[int, int] = {}
    col_c: dict[int, int] = {}
    d1_c: dict[int, int] = {}
    d2_c: dict[int, int] = {}
    for r, c in coords:
        row_c[r] = row_c.get(r, 0) + 1
        col_c[c] = col_c.get(c, 0) + 1
        d1_c[r - c] = d1_c.get(r - c, 0) + 1
        d2_c[r + c] = d2_c.get(r + c, 0) + 1
    return max(max(row_c.values()), max(col_c.values()), max(d1_c.values()), max(d2_c.values()))


def mean_grid_distance(sorted_nums: tuple[int, ...]) -> float:
    """Distância euclidiana média entre pares de dezenas no volante 6x10."""
    coords = [_grid_coords(n) for n in sorted_nums]
    dists = [math.hypot(r1 - r2, c1 - c2) for (r1, c1), (r2, c2) in combinations(coords, 2)]
    return sum(dists) / len(dists) if dists else 0.0


def extract_structural_features_6(sorted_nums: tuple[int, ...]) -> np.ndarray:
    """Extrai as 7 features estruturais ortogonais para uma combinação de 6 dezenas."""
    consec = sum(1 for j in range(5) if sorted_nums[j + 1] - sorted_nums[j] == 1)
    consec_1 = 1.0 if consec == 1 else 0.0
    consec_2p = float(max(0, consec - 1))
    max_col = float(collinear_grid_max(sorted_nums))
    gdist = mean_grid_distance(sorted_nums)
    lasts = [x % 10 for x in sorted_nums]
    max_last = float(max(lasts.count(u) for u in set(lasts)))
    even_dev = float(abs(sum(1 for x in sorted_nums if x % 2 == 0) - 3))
    border = float(
        sum(1 for x in sorted_nums if (x - 1) // GRID_COLS in (0, 5) or (x - 1) % GRID_COLS in (0, 9))
    )
    return np.array([consec_1, consec_2p, max_col, gdist, max_last, even_dev, border], dtype=np.float64)


def _ood_extreme_penalty(
    sorted_nums: tuple[int, ...], already_drawn_before: bool
) -> float:
    """Salvaguarda fora-da-amostra (log-crowding aditivo) para padrões extremos raramente sorteados.

    Padrões como 01-02-03-04-05-06 ou PAs de 4+ termos quase nunca ocorrem em sorteios aleatórios
    (logo não aparecem na regressão), mas atraem dezenas de milhares de apostas humanas.
    """
    k = len(sorted_nums)
    pen = 0.0
    consec = sum(1 for i in range(k - 1) if sorted_nums[i + 1] - sorted_nums[i] == 1)
    max_ap = longest_arithmetic_progression(sorted_nums)
    max_col = collinear_grid_max(sorted_nums)

    if k == 6:
        if consec >= 3:
            pen += 0.55 * (consec - 2)
        if max_ap >= 4:
            pen += 0.45 * (max_ap - 3)
        if max_col >= 4:
            pen += 0.35 * (max_col - 3)
        if sorted_nums in FAMOUS_CROWDED_COMBINATIONS:
            pen += 1.65
    else:
        if max_ap >= max(5, k // 2 + 1):
            pen += 0.35

    if already_drawn_before:
        pen += 1.15
    return pen


@dataclass(frozen=True)
class CrowdingDiagnostics:
    """Métricas de validação econométrica fora-da-amostra do modelo empírico brasileiro."""

    source: str  # "empirical_caixa" | "fallback_brazil_prior"
    sample_size: int
    first_contest: int
    last_contest: int
    oos_cv_r2: float
    oos_cv_spearman: float
    oos_cv_rmse: float
    quina_scaling_gamma: float
    quina_spearman: float
    sena_scaling_gamma: float
    sena_total_winners: int
    sena_lr_chi2: float
    sena_lr_pvalue: float
    ridge_alpha: float
    recency_halflife: float
    top_unpopular: tuple[tuple[int, float], ...]  # (numero, beta_quadra)
    top_crowded: tuple[tuple[int, float], ...]  # (numero, beta_quadra)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "sample_size": self.sample_size,
            "first_contest": self.first_contest,
            "last_contest": self.last_contest,
            "oos_cv_r2": round(self.oos_cv_r2, 4),
            "oos_cv_spearman": round(self.oos_cv_spearman, 4),
            "oos_cv_rmse": round(self.oos_cv_rmse, 4),
            "quina_scaling_gamma": round(self.quina_scaling_gamma, 4),
            "quina_spearman": round(self.quina_spearman, 4),
            "sena_scaling_gamma": round(self.sena_scaling_gamma, 4),
            "sena_total_winners": self.sena_total_winners,
            "sena_lr_chi2": round(self.sena_lr_chi2, 2),
            "sena_lr_pvalue": self.sena_lr_pvalue,
            "top_unpopular": [[n, round(b, 4)] for n, b in self.top_unpopular],
            "top_crowded": [[n, round(b, 4)] for n, b in self.top_crowded],
        }


# Prior empírico brasileiro pré-ajustado nos 1.993 concursos oficiais da Caixa (2009–2026),
# usado exclusivamente quando não há histórico com arrecadação disponível (ex: testes sintéticos).
_FALLBACK_BALL_WEIGHTS = np.array(
    [
        0.088, 0.119, 0.183, 0.109, 0.224, 0.082, 0.210, 0.122, 0.141, 0.158,
        0.078, 0.133, 0.240, 0.045, 0.056, 0.048, 0.154, 0.032, 0.118, -0.085,
        0.046, 0.038, 0.105, 0.025, 0.058, 0.015, 0.096, 0.018, 0.028, -0.130,
        -0.127, -0.025, 0.102, -0.032, -0.040, -0.048, -0.035, -0.044, -0.103, -0.208,
        -0.177, -0.068, -0.052, -0.058, -0.065, -0.085, -0.060, -0.072, -0.064, -0.208,
        -0.111, -0.129, -0.081, -0.070, -0.095, -0.066, -0.059, -0.080, -0.102, -0.099,
    ],
    dtype=np.float64,
)
_FALLBACK_BALL_WEIGHTS -= _FALLBACK_BALL_WEIGHTS.mean()


class EmpiricalCrowdingModel:
    """Modelo empírico brasileiro de densidade relativa de apostas (Quadra, Quina e Sena)."""

    def __init__(
        self,
        ball_weights: np.ndarray,
        struct_weights: np.ndarray,
        struct_mean: np.ndarray,
        struct_std: np.ndarray,
        intercept: float,
        mean_log_k4: float,
        quina_gamma: float,
        sena_gamma: float,
        diagnostics: CrowdingDiagnostics,
        struct_scale: float = 0.25,
    ) -> None:
        self.ball_weights = ball_weights.astype(np.float64)
        self.struct_weights = struct_weights.astype(np.float64)
        self.struct_mean = struct_mean.astype(np.float64)
        self.struct_std = np.where(struct_std > 1e-9, struct_std, 1.0).astype(np.float64)
        self.intercept = float(intercept)
        self.mean_log_k4 = float(mean_log_k4)
        self.quina_gamma = float(quina_gamma)
        self.sena_gamma = float(sena_gamma)
        self.diagnostics = diagnostics
        self.struct_scale = float(struct_scale)

    @classmethod
    def fallback_default(cls) -> EmpiricalCrowdingModel:
        """Instância baseada nos coeficientes empíricos brasileiros (Caixa 2009–2026) para uso sem DB."""
        order = np.argsort(_FALLBACK_BALL_WEIGHTS)
        diag = CrowdingDiagnostics(
            source="fallback_brazil_prior",
            sample_size=0,
            first_contest=0,
            last_contest=0,
            oos_cv_r2=0.747,
            oos_cv_spearman=0.862,
            oos_cv_rmse=0.151,
            quina_scaling_gamma=1.28,
            quina_spearman=0.712,
            sena_scaling_gamma=1.74,
            sena_total_winners=0,
            sena_lr_chi2=0.0,
            sena_lr_pvalue=1.0,
            ridge_alpha=5.0,
            recency_halflife=800.0,
            top_unpopular=tuple((int(i + 1), float(_FALLBACK_BALL_WEIGHTS[i])) for i in order[:10]),
            top_crowded=tuple((int(i + 1), float(_FALLBACK_BALL_WEIGHTS[i])) for i in order[-10:][::-1]),
        )
        return cls(
            ball_weights=_FALLBACK_BALL_WEIGHTS.copy(),
            struct_weights=np.array([-0.045, -0.055, 0.025, -0.085, -0.045, 0.015, -0.015]),
            struct_mean=np.array([0.42, 0.08, 2.35, 4.22, 1.95, 0.90, 2.20]),
            struct_std=np.array([0.49, 0.30, 0.58, 0.65, 0.55, 0.78, 1.15]),
            intercept=-0.048,
            mean_log_k4=-0.048,
            quina_gamma=1.28,
            sena_gamma=1.74,
            diagnostics=diag,
            struct_scale=0.25,
        )

    @classmethod
    def fit_from_draws(
        cls,
        draws: list[Draw] | None,
        ridge_alpha: float = 5.0,
        recency_halflife: float = 800.0,
        min_samples: int = 120,
    ) -> EmpiricalCrowdingModel:
        """Ajusta o modelo diretamente sobre os concursos reais da Caixa com arrecadação e ganhadores."""
        if not draws:
            return cls.fallback_default()

        ordered = sorted(draws, key=lambda d: d.contest)
        recs: list[tuple[Draw, float, float, int, float, int, float]] = []

        # Detecção futura automática de reajuste de preço: se os últimos 30 concursos após 2026
        # tiverem preço implícito mediano > 15% acima do BASE_BET_PRICE, ajusta a razão de escala do bloco.
        future_implied: list[float] = []
        for d in ordered:
            if d.draw_date > "2026-12-31" and d.revenue > 1_000_000:
                q4 = d.tier_map().get(3)
                if q4 and q4.winners >= 50:
                    future_implied.append((d.revenue * P_QUADRA_1) / q4.winners)
        future_price_override: float | None = None
        if len(future_implied) >= 15:
            med_imp = float(np.median(future_implied[-30:])) / 1.05
            if abs(med_imp - BASE_BET_PRICE) / BASE_BET_PRICE > 0.14:
                future_price_override = round(med_imp * 2.0) / 2.0  # arredonda para múltiplos de R$ 0,50

        for d in ordered:
            price = official_ticket_price_for_draw(d.draw_date, d.contest)
            if price is None:
                continue
            if d.draw_date > "2026-12-31" and future_price_override is not None:
                price = future_price_override
            tm = d.tier_map()
            q4, q5, q6 = tm.get(3), tm.get(2), tm.get(1)
            if d.revenue > 1_000_000 and q4 and q4.winners >= 50:
                tickets = d.revenue / price
                exp_q4 = tickets * P_QUADRA_1
                exp_q5 = tickets * P_QUINA_1
                exp_q6 = tickets * P_SENA_1
                k4 = q4.winners / exp_q4
                if 0.25 <= k4 <= 5.0:
                    recs.append(
                        (
                            d,
                            k4,
                            q5.winners / exp_q5 if (q5 and q5.winners >= 5) else -1.0,
                            q5.winners if q5 else 0,
                            exp_q5,
                            q6.winners if q6 else 0,
                            exp_q6,
                        )
                    )

        if len(recs) < min_samples:
            return cls.fallback_default()

        n = len(recs)
        X_balls = np.zeros((n, TOTAL_NUMBERS), dtype=np.float64)
        X_struct = np.zeros((n, len(STRUCT_FEATURE_NAMES)), dtype=np.float64)
        y4 = np.zeros(n, dtype=np.float64)

        for i, rec in enumerate(recs):
            d = rec[0]
            for num in d.numbers:
                X_balls[i, num - 1] = 1.0
            X_struct[i] = extract_structural_features_6(d.numbers)
            y4[i] = math.log(rec[1])

        # Decaimento exponencial de recência (captura evolução gradual do uso da Surpresinha/digital)
        age = np.arange(n - 1, -1, -1, dtype=np.float64)
        sw = 0.5 ** (age / recency_halflife)
        sw /= sw.mean()

        struct_scale = 0.25
        s_mean = X_struct.mean(axis=0)
        s_std = np.where(X_struct.std(axis=0) > 1e-9, X_struct.std(axis=0), 1.0)
        X_all = np.hstack([X_balls, ((X_struct - s_mean) / s_std) * struct_scale])
        p_dim = X_all.shape[1]

        def _fit_ridge(X_tr: np.ndarray, y_tr: np.ndarray, w_tr: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
            W = w_tr[:, None]
            w_sum = float(w_tr.sum())
            mu_x = (W * X_tr).sum(axis=0) / w_sum
            mu_y = float((w_tr * y_tr).sum() / w_sum)
            Xc = X_tr - mu_x
            yc = y_tr - mu_y
            coef = np.linalg.solve((Xc * W).T @ Xc + ridge_alpha * np.eye(p_dim), (Xc * W).T @ yc)
            return coef, mu_y, mu_x

        # 1. Validação cruzada 10-fold fora-da-amostra (sem vazamento de dados!)
        k_folds = 10
        idx_all = np.arange(n)
        oos_preds = np.zeros(n, dtype=np.float64)
        fold_sizes = np.full(k_folds, n // k_folds)
        fold_sizes[: n % k_folds] += 1
        cur = 0
        for fs in fold_sizes:
            va = idx_all[cur : cur + fs]
            tr = np.concatenate([idx_all[:cur], idx_all[cur + fs :]])
            cur += fs
            # Padronização de features estruturais estritamente no treino do fold
            f_mu_s = X_struct[tr].mean(axis=0)
            f_sd_s = np.where(X_struct[tr].std(axis=0) > 1e-9, X_struct[tr].std(axis=0), 1.0)
            X_tr_f = np.hstack([X_balls[tr], ((X_struct[tr] - f_mu_s) / f_sd_s) * struct_scale])
            X_va_f = np.hstack([X_balls[va], ((X_struct[va] - f_mu_s) / f_sd_s) * struct_scale])
            coef_f, mu_y_f, mu_x_f = _fit_ridge(X_tr_f, y4[tr], sw[tr])
            oos_preds[va] = mu_y_f + (X_va_f - mu_x_f) @ coef_f

        oos_r2 = float(1.0 - np.sum((y4 - oos_preds) ** 2) / np.sum((y4 - y4.mean()) ** 2))
        oos_spearman = float(stats.spearmanr(y4, oos_preds).statistic)
        oos_rmse = math.sqrt(float(np.mean((y4 - oos_preds) ** 2)))

        # 2. Ajuste final completo em todos os dados
        coef_full, mu_y_full, mu_x_full = _fit_ridge(X_all, y4, sw)
        ball_w = coef_full[:TOTAL_NUMBERS].copy()
        ball_w_mean = float(ball_w.mean())
        ball_w -= ball_w_mean  # centraliza pesos das 60 bolas em média zero
        struct_w = coef_full[TOTAL_NUMBERS:].copy()

        # Intercepto exato quando avaliamos X_balls @ ball_w + (((s - s_mean)/s_std) * scale) @ struct_w
        # Como cada jogo de 6 bolas tem sum(X_balls)=6 e X_balls.mean ~ 0.1:
        intercept_exact = float(mu_y_full - mu_x_full[:TOTAL_NUMBERS] @ coef_full[:TOTAL_NUMBERS] + DRAW_SIZE * ball_w_mean - mu_x_full[TOTAL_NUMBERS:] @ struct_w)

        # 3. Calibração de escala fora-da-amostra: Quadra -> Quina (OLS sobre OOS preds)
        k5_vals = np.array([r[2] for r in recs], dtype=np.float64)
        mask5 = k5_vals > 0
        if int(mask5.sum()) >= 50:
            y5 = np.log(k5_vals[mask5])
            sl5, _, _, _, _ = stats.linregress(oos_preds[mask5], y5)
            quina_gamma = float(np.clip(sl5, 1.0, 1.75))
            quina_spearman = float(stats.spearmanr(oos_preds[mask5], y5).statistic)
        else:
            quina_gamma = 1.25
            quina_spearman = 0.0

        # 4. Calibração de escala fora-da-amostra: Quadra -> Sena (MLE Poisson GLM sobre OOS preds!)
        sena_obs = np.array([r[5] for r in recs], dtype=np.float64)
        sena_exp = np.array([r[6] for r in recs], dtype=np.float64)
        oos_centered = oos_preds - float(oos_preds.mean())
        total_sena_winners = int(sena_obs.sum())

        if total_sena_winners >= 20:
            def _neg_ll(gamma: float) -> float:
                lam = sena_exp * np.exp(gamma * oos_centered)
                return float(np.sum(lam - sena_obs * np.log(np.maximum(lam, 1e-12))))

            opt = minimize_scalar(_neg_ll, bounds=(0.5, 3.0), method="bounded")
            sena_gamma = float(np.clip(opt.x, 1.15, 2.20))
            lr_chi2 = max(0.0, 2.0 * (-float(opt.fun) - (-_neg_ll(0.0))))
            lr_p = float(stats.chi2.sf(lr_chi2, df=1))
        else:
            sena_gamma = 1.50
            lr_chi2 = 0.0
            lr_p = 1.0

        order = np.argsort(ball_w)
        diag = CrowdingDiagnostics(
            source="empirical_caixa",
            sample_size=n,
            first_contest=recs[0][0].contest,
            last_contest=recs[-1][0].contest,
            oos_cv_r2=oos_r2,
            oos_cv_spearman=oos_spearman,
            oos_cv_rmse=oos_rmse,
            quina_scaling_gamma=quina_gamma,
            quina_spearman=quina_spearman,
            sena_scaling_gamma=sena_gamma,
            sena_total_winners=total_sena_winners,
            sena_lr_chi2=lr_chi2,
            sena_lr_pvalue=lr_p,
            ridge_alpha=ridge_alpha,
            recency_halflife=recency_halflife,
            top_unpopular=tuple((int(i + 1), float(ball_w[i])) for i in order[:10]),
            top_crowded=tuple((int(i + 1), float(ball_w[i])) for i in order[-10:][::-1]),
        )

        return cls(
            ball_weights=ball_w,
            struct_weights=struct_w,
            struct_mean=s_mean,
            struct_std=s_std,
            intercept=intercept_exact,
            mean_log_k4=float(y4.mean()),
            quina_gamma=quina_gamma,
            sena_gamma=sena_gamma,
            diagnostics=diag,
            struct_scale=struct_scale,
        )

    def predict_crowding_multipliers(
        self,
        sorted_nums: tuple[int, ...],
        already_drawn_before: bool = False,
    ) -> tuple[float, float, float, float]:
        """Retorna (kappa_quadra, kappa_quina, kappa_sena, anti_crowding_score_0_100).

        Para apostas múltiplas (k > 6 dezenas), normaliza a contribuição das bolas para a escala
        equivalente de 6 dezenas (6/k * soma) garantindo comparabilidade direta.
        """
        k = len(sorted_nums)
        idx = np.array(sorted_nums, dtype=np.int32) - 1
        ball_term = float(self.ball_weights[idx].sum()) * (DRAW_SIZE / k)

        if k == 6:
            s_vec = extract_structural_features_6(sorted_nums)
            struct_term = float((((s_vec - self.struct_mean) / self.struct_std) * self.struct_scale) @ self.struct_weights)
        else:
            # Para jogos > 6 dezenas, estima o termo estrutural médio via dispersão no volante normalizada
            gdist = mean_grid_distance(sorted_nums)
            gdist_z = (gdist - self.struct_mean[3]) / self.struct_std[3]
            struct_term = float(gdist_z * self.struct_scale * self.struct_weights[3])

        ood_pen = _ood_extreme_penalty(sorted_nums, already_drawn_before)

        # Log-crowding na escala Quadra
        log_k4 = self.intercept + ball_term + struct_term + 0.45 * ood_pen
        # Desvio relativo à média empírica para projeção calibrada para Quina e Sena
        delta_log = (log_k4 - self.mean_log_k4)
        log_k5 = self.mean_log_k4 * 1.05 + self.quina_gamma * delta_log + 0.25 * ood_pen
        log_k6 = self.sena_gamma * delta_log + 0.65 * ood_pen

        # Modelo de Mistura com Surpresinha (fração conservadora theta=0,25 de apostas aleatórias uniformes
        # feitas por máquina na Caixa): impede extrapolação otimista na cauda inferior (kappa nunca cai abaixo do piso).
        surpresinha_floor = 0.25
        k4_raw = math.exp(log_k4)
        k5_raw = math.exp(log_k5)
        k6_raw = math.exp(log_k6)

        k4 = float(np.clip(surpresinha_floor + (1.0 - surpresinha_floor) * k4_raw, 0.42, 4.00))
        k5 = float(np.clip(surpresinha_floor + (1.0 - surpresinha_floor) * k5_raw, 0.38, 5.00))
        k6 = float(np.clip(surpresinha_floor + (1.0 - surpresinha_floor) * k6_raw, 0.35, 6.50))

        # Score intuitivo 0..100 baseado em log_k6 (k6=0.38 -> ~88, k6=0.55 -> ~77, k6=1.0 -> ~52, k6=2.5 -> ~17)
        score = 100.0 / (1.0 + math.exp(2.05 * (math.log(k6) - 0.04)))
        score = float(np.clip(score, 1.0, 99.5))
        return round(k4, 4), round(k5, 4), round(k6, 4), round(score, 2)

    def anti_crowding_ball_priors(self, temperature: float = 4.5) -> np.ndarray:
        """Distribuição de probabilidade por dezena favorecendo números empiricamente impopulares no Brasil."""
        logits = -temperature * self.ball_weights
        logits -= logits.max()
        w = np.exp(logits)
        return w / w.sum()
