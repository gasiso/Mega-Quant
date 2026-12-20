"""Exportadores estruturados de carteiras da Mega-Sena (CSV, JSON, TXT imprimível e Relatório Markdown)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from mega_quant.config import EXPORTS_DIR, MODALITY_SPECS
from mega_quant.models import Portfolio


def _fmt_brl(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def export_portfolio_csv(portfolio: Portfolio, output_dir: Path = EXPORTS_DIR) -> Path:
    """Exporta os jogos e métricas individuais para CSV compatível com planilhas."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{portfolio.portfolio_id}.csv"
    k = portfolio.metrics.numbers_per_game
    headers = (
        ["jogo_id"]
        + [f"d{i}" for i in range(1, k + 1)]
        + [
            "dezenas_formatadas",
            "anti_crowding_score",
            "kappa_sena",
            "kappa_quina",
            "kappa_quadra",
            "soma",
            "pares",
            "impares",
            "acima_31",
            "consecutivos",
            "linhas_volante",
            "colunas_volante",
        ]
    )
    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp, delimiter=";")
        writer.writerow(headers)
        for idx, g in enumerate(portfolio.games, start=1):
            writer.writerow(
                [idx]
                + [f"{n:02d}" for n in g.numbers]
                + [
                    g.format_numbers(),
                    f"{g.anti_crowding_score:.2f}",
                    f"{g.expected_crowding_multiplier:.4f}",
                    f"{g.kappa_quina:.4f}",
                    f"{g.kappa_quadra:.4f}",
                    g.sum_values,
                    g.even_count,
                    g.odd_count,
                    g.high_numbers_gt31,
                    g.consecutive_pairs,
                    g.rows_used,
                    g.cols_used,
                ]
            )
    return path


def export_portfolio_json(portfolio: Portfolio, output_dir: Path = EXPORTS_DIR) -> Path:
    """Exporta a carteira completa, métricas e simulação Monte Carlo em JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{portfolio.portfolio_id}.json"
    path.write_text(json.dumps(portfolio.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def export_portfolio_txt(portfolio: Portfolio, output_dir: Path = EXPORTS_DIR) -> Path:
    """Exporta lista limpa de jogos pronta para conferência ou preenchimento de volantes."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{portfolio.portfolio_id}.txt"
    spec = MODALITY_SPECS[portfolio.modality]
    m = portfolio.metrics
    lines = [
        f"MEGA QUANT — CARTEIRA {portfolio.portfolio_id}",
        f"Modalidade: {spec.display_name} | Estratégia: {portfolio.strategy_used.value}",
        f"Concurso alvo: {portfolio.target_contest or 'N/D'} | Jogos: {m.num_games} x {m.numbers_per_game} dezenas",
        f"Custo total oficial: {_fmt_brl(m.total_cost)} ({m.simple_bets_equivalent} apostas simples eq.)",
        f"Cobertura: {m.unique_numbers_covered}/60 dezenas ({m.coverage_pct:.1f}%) | "
        f"Sobreposição máx: {m.max_pairwise_overlap} | Anti-Rateio médio: {m.avg_anti_crowding_score:.1f}/100",
        "-" * 78,
    ]
    for idx, g in enumerate(portfolio.games, start=1):
        lines.append(
            f"Jogo {idx:03d}: {g.format_numbers()}   "
            f"[AR={g.anti_crowding_score:5.1f} | >31={g.high_numbers_gt31} | Soma={g.sum_values:3d}]"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_portfolio_markdown(portfolio: Portfolio, output_dir: Path = EXPORTS_DIR) -> Path:
    """Exporta relatório quantitativo completo da carteira em Markdown."""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{portfolio.portfolio_id}.md"
    spec = MODALITY_SPECS[portfolio.modality]
    m = portfolio.metrics
    mc = portfolio.monte_carlo

    md = [
        f"# Relatório Quantitativo — Carteira `{portfolio.portfolio_id}`",
        "",
        f"- **Data (UTC):** {portfolio.created_at}",
        f"- **Modalidade:** {spec.display_name}",
        f"- **Estratégia solicitada / aplicada:** `{portfolio.strategy_requested.value}` → `{portfolio.strategy_used.value}`",
        f"- **Concurso alvo:** {portfolio.target_contest or 'N/D'}",
        f"- **Fundamento:** {portfolio.rationale}",
        "",
        "## Resumo Financeiro e Combinatório",
        "",
        "| Métrica | Valor |",
        "| :--- | :--- |",
        f"| Jogos / Dezenas por jogo | {m.num_games} × {m.numbers_per_game} dezenas |",
        f"| Apostas simples equivalentes | {m.simple_bets_equivalent:,} |",
        f"| Custo total oficial | {_fmt_brl(m.total_cost)} |",
        f"| Cobertura do volante | {m.unique_numbers_covered}/60 dezenas ({m.coverage_pct:.1f}%) |",
        f"| Uso por dezena (mín / máx / DP) | {m.number_usage_min} / {m.number_usage_max} / {m.number_usage_std:.3f} |",
        f"| Sobreposição par-a-par (média / máx) | {m.avg_pairwise_overlap:.3f} / {m.max_pairwise_overlap} |",
        f"| Distância mínima de Hamming | {m.min_hamming_distance} |",
        f"| Entropia da carteira | {m.portfolio_entropy_bits:.4f} / {m.max_entropy_bits:.4f} bits |",
        f"| Score Anti-Rateio médio | {m.avg_anti_crowding_score:.2f} / 100 (κ Sena = {m.avg_crowding_multiplier:.3f}) |",
        f"| Modelo de Calibração | `{m.crowding_model_source}` (OOS 10-fold CV R² = {m.crowding_model_oos_r2:.4f}) |",
        f"| Ganho estimado anti-rateio na Sena | **{m.sena_split_gain_factor:.2f}×** vs aposta média |",
        f"| Prob. analítica ≥ Quadra / ≥ Quina / Sena | {m.prob_at_least_quadra:.4%} / {m.prob_at_least_quina:.6%} / {m.prob_at_least_sena:.8%} |",
        f"| Retorno esperado (Nominal vs Anti-Rateio) | {_fmt_brl(m.expected_return_nominal)} vs {_fmt_brl(m.expected_return_anti_crowding)} |",
        "",
    ]

    if m.covering_summary:
        cs = m.covering_summary
        pool_str = ", ".join(f"{n:02d}" for n in cs["pool"])
        md.extend(
            [
                "## Fechamento Combinatório (Covering Design)",
                "",
                f"- **Universo ({cs['pool_size']} dezenas):** `{pool_str}`",
                f"- **Limite inferior de Schönheim (t=4):** {cs['schonheim_bound_t4']} jogos",
                f"- **Cobertura de {cs['optimized_t']}-tuplas atingida:** {cs['t_tuples_covered_pct']:.2f}%",
                "",
            ]
        )

    if mc:
        md.extend(
            [
                f"## Simulação de Monte Carlo ({mc.simulations:,} sorteios independentes)",
                "",
                f"- **P(≥ 1 Quadra):** {mc.prob_quadra_or_better:.4%} (média: {mc.expected_quadras:.4f} quadras/sorteio)",
                f"- **P(≥ 1 Quina):** {mc.prob_quina_or_better:.5%} (média: {mc.expected_quinas:.5f} quinas/sorteio)",
                f"- **P(Sena observada):** {mc.prob_sena:.6%}",
                f"- **Retorno médio simulado (Nominal vs Anti-Rateio):** {_fmt_brl(mc.mean_payout_nominal)} vs {_fmt_brl(mc.mean_payout_anti_crowding)}",
                f"- **Percentil 99 do retorno:** {_fmt_brl(mc.p99_payout)}",
                "",
            ]
        )

    md.extend(
        [
            "## Jogos Gerados",
            "",
            "| # | Dezenas | Anti-Rateio | κ | Soma | Pares/Ímpares | >31 | Linhas×Colunas |",
            "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for idx, g in enumerate(portfolio.games, start=1):
        md.append(
            f"| {idx:03d} | `{g.format_numbers()}` | {g.anti_crowding_score:.1f} | "
            f"{g.expected_crowding_multiplier:.3f} | {g.sum_values} | "
            f"{g.even_count}P/{g.odd_count}I | {g.high_numbers_gt31} | {g.rows_used}×{g.cols_used} |"
        )

    md.extend(
        [
            "",
            "> **Nota de Rigor Científico:** Sorteios da Mega-Sena são eventos físicos independentes e equiprováveis. "
            "Nenhuma análise histórica prevê dezenas futuras. O valor quantitativo deste sistema reside na "
            "diversificação combinatória rigorosa, controle de redundância e redução da probabilidade de rateio "
            "do prêmio (Teoria dos Jogos).",
            "",
        ]
    )

    path.write_text("\n".join(md), encoding="utf-8")
    return path


def export_portfolio_all(portfolio: Portfolio, output_dir: Path = EXPORTS_DIR) -> dict[str, Path]:
    """Exporta simultaneamente nos 4 formatos (CSV, JSON, TXT e Markdown)."""
    return {
        "csv": export_portfolio_csv(portfolio, output_dir),
        "json": export_portfolio_json(portfolio, output_dir),
        "txt": export_portfolio_txt(portfolio, output_dir),
        "md": export_portfolio_markdown(portfolio, output_dir),
    }
