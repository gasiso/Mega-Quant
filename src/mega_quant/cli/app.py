"""Interface CLI interativa (Rich) e subcomandos automáticos do sistema Mega Quant."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table
from rich.text import Text

from mega_quant import __version__
from mega_quant.analytics.crowding_model import EmpiricalCrowdingModel
from mega_quant.analytics.descriptive import analyze_descriptive
from mega_quant.analytics.probability import exact_tier_probabilities, prize_multipliers
from mega_quant.analytics.randomness import run_randomness_audit
from mega_quant.config import (
    BASE_BET_PRICE,
    DEFAULT_DB_PATH,
    EXPORTS_DIR,
    MAX_BET_NUMBERS,
    MIN_BET_NUMBERS,
    MODALITY_SPECS,
    Modality,
    Strategy,
    bet_price,
    get_price_table,
)
from mega_quant.data.repository import MegaQuantRepository
from mega_quant.data.sync import SyncService
from mega_quant.engine.covering import recommend_pool_size
from mega_quant.engine.generator import generate_portfolio
from mega_quant.export.exporter import (
    export_portfolio_all,
    export_portfolio_csv,
    export_portfolio_json,
    export_portfolio_markdown,
    export_portfolio_txt,
)
from mega_quant.models import Draw, Portfolio, SyncResult

console = Console()


def fmt_brl(value: float) -> str:
    return f"R$ {value:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_odds(prob: float) -> str:
    if prob <= 0:
        return "∞"
    odds = 1.0 / prob
    if odds >= 1_000_000:
        return f"1 em {odds:,.0f}".replace(",", ".")
    return f"1 em {odds:,.1f}".replace(",", "X").replace(".", ",").replace("X", ".")


def render_banner() -> None:
    title = Text()
    title.append("MEGA QUANT", style="bold bright_green")
    title.append(f"  v{__version__}\n", style="dim cyan")
    title.append(
        "Sistema Quantitativo de Análise Estatística, Auditoria de Aleatoriedade e Otimização de Carteiras da Mega-Sena",
        style="white",
    )
    console.print(Panel(title, border_style="bright_green", box=box.DOUBLE, padding=(0, 2)))


def render_sync_status(sync_res: SyncResult, latest: Draw | None) -> None:
    status_color = {
        "up_to_date": "green",
        "updated": "bright_green",
        "bootstrapped": "bright_cyan",
        "offline_cache": "yellow",
    }.get(sync_res.status, "white")
    nums_str = " - ".join(f"{n:02d}" for n in latest.numbers) if latest else "N/D"
    next_info = (
        f"Concurso {sync_res.next_contest} ({sync_res.next_draw_date or 'data a definir'}) • "
        f"Prêmio estimado: [bold bright_yellow]{fmt_brl(sync_res.estimated_next_prize)}[/]"
        if sync_res.next_contest
        else "Sem previsão cadastrada"
    )
    body = (
        f"[bold]Base Local:[/] {sync_res.total_draws:,} concursos "
        f"([{status_color}]{sync_res.status}[/] via [cyan]{sync_res.primary_source}[/] em {sync_res.elapsed_seconds:.2f}s"
        f"{f', +{sync_res.new_draws_added} novos' if sync_res.new_draws_added else ''})\n"
        f"[bold]Último Concurso:[/] #{sync_res.latest_contest} ({sync_res.latest_date}) → "
        f"[bold bright_white]{nums_str}[/]\n"
        f"[bold]Próximo Sorteio:[/] {next_info}"
    )
    if sync_res.warnings:
        body += "\n[yellow]Avisos:[/] " + " | ".join(sync_res.warnings)
    console.print(Panel(body, title="Status dos Dados Oficiais", border_style="cyan", box=box.ROUNDED))


def render_portfolio(portfolio: Portfolio, max_rows_display: int = 35) -> None:
    spec = MODALITY_SPECS[portfolio.modality]
    m = portfolio.metrics
    mc = portfolio.monte_carlo

    summary_lines = [
        f"[bold]ID da Carteira:[/] [bright_cyan]{portfolio.portfolio_id}[/]  |  "
        f"[bold]Concurso Alvo:[/] #{portfolio.target_contest or 'N/D'}",
        f"[bold]Modalidade:[/] {spec.display_name}  |  "
        f"[bold]Estratégia Aplicada:[/] [bright_green]{portfolio.strategy_used.value}[/]"
        f"{' (seleção automática)' if portfolio.strategy_requested == Strategy.AUTO else ''}",
        f"[bold]Configuração:[/] {m.num_games} jogo(s) × {m.numbers_per_game} dezenas "
        f"({m.simple_bets_equivalent:,} apostas simples eq.)  |  "
        f"[bold]Custo Oficial:[/] [bold bright_yellow]{fmt_brl(m.total_cost)}[/]",
        f"[bold]Fundamento:[/] [dim]{portfolio.rationale}[/]",
    ]
    console.print(Panel("\n".join(summary_lines), title="Carteira Gerada", border_style="bright_green"))

    # Tabela de métricas quantitativas
    metrics_tbl = Table(title="Métricas Quantitativas, Diversidade e Valor Esperado", box=box.SIMPLE_HEAVY)
    metrics_tbl.add_column("Dimensão", style="bold cyan")
    metrics_tbl.add_column("Indicador", style="white")
    metrics_tbl.add_column("Valor", justify="right", style="bright_white")

    metrics_tbl.add_row(
        "Cobertura",
        "Dezenas distintas cobertas no volante",
        f"{m.unique_numbers_covered}/60 ({m.coverage_pct:.1f}%)",
    )
    metrics_tbl.add_row(
        "Equilíbrio",
        "Uso por dezena (mín / máx / desvio-padrão)",
        f"{m.number_usage_min} / {m.number_usage_max} / {m.number_usage_std:.2f}",
    )
    metrics_tbl.add_row(
        "Redundância",
        "Sobreposição par-a-par (média / máxima)",
        f"{m.avg_pairwise_overlap:.2f} / {m.max_pairwise_overlap} (Hamming mín = {m.min_hamming_distance})",
    )
    metrics_tbl.add_row(
        "Entropia",
        "Entropia de Shannon da carteira",
        f"{m.portfolio_entropy_bits:.3f} / {m.max_entropy_bits:.3f} bits",
    )
    metrics_tbl.add_row(
        "Anti-Rateio",
        "Score Anti-Crowding médio (0–100) / κ Sena relativo",
        f"[bright_green]{m.avg_anti_crowding_score:.1f}/100[/] (κ = {m.avg_crowding_multiplier:.3f})",
    )
    model_label = (
        f"Empírico Caixa (OOS R²={m.crowding_model_oos_r2:.1%})"
        if m.crowding_model_source == "empirical_caixa"
        else f"Prior Empírico Brasil (OOS R²={m.crowding_model_oos_r2:.1%})"
    )
    metrics_tbl.add_row(
        "Calibração",
        "Modelo econométrico de comportamento de apostas",
        f"[cyan]{model_label}[/]",
    )
    metrics_tbl.add_row(
        "Teoria dos Jogos",
        "Ganho esperado na Sena vs aposta média (menor split)",
        f"[bold bright_green]{m.sena_split_gain_factor:.2f}×[/]",
    )
    metrics_tbl.add_row(
        "Probabilidades",
        "P(≥ Quadra)  |  P(≥ Quina)  |  P(Sena)",
        f"{m.prob_at_least_quadra:.3%} ({fmt_odds(m.prob_at_least_quadra)})  |  "
        f"{fmt_odds(m.prob_at_least_quina)}  |  {fmt_odds(m.prob_at_least_sena)}",
    )
    metrics_tbl.add_row(
        "EV (Retorno Esperado)",
        "Nominal vs Ajustado Anti-Rateio",
        f"{fmt_brl(m.expected_return_nominal)} ({m.ev_ratio_nominal:.1%}) → "
        f"[bright_green]{fmt_brl(m.expected_return_anti_crowding)} ({m.ev_ratio_anti_crowding:.1%})[/]",
    )
    console.print(metrics_tbl)

    # Detalhes do Fechamento Combinatório se aplicável
    if m.covering_summary:
        cs = m.covering_summary
        pool_str = " ".join(f"{n:02d}" for n in cs["pool"])
        cov_tbl = Table(title="Auditoria do Fechamento Combinatório (Covering Design)", box=box.SIMPLE)
        cov_tbl.add_column("Cenário Condicional", style="cyan")
        cov_tbl.add_column("P(≥ Quadra)", justify="right", style="bright_green")
        cov_tbl.add_column("P(≥ Quina)", justify="right", style="yellow")
        cov_tbl.add_column("P(Sena)", justify="right", style="magenta")
        cov_tbl.add_column("Tipo de Cálculo", justify="right", style="dim")
        for label, info in cs["conditional_guarantees"].items():
            pretty_lbl = label.replace("se_", "Se ").replace("_no_universo", " dezenas sorteadas estiverem no universo")
            cov_tbl.add_row(
                pretty_lbl,
                f"{info['prob_quadra_ou_mais']:.2%}",
                f"{info['prob_quina_ou_mais']:.2%}",
                f"{info['prob_sena']:.2%}",
                f"{'Exato' if info['exato'] else 'Amostral'} ({info['cenarios_avaliados']:,})",
            )
        console.print(
            Panel(
                f"[bold]Universo ({cs['pool_size']} dezenas):[/] [bright_white]{pool_str}[/]\n"
                f"[bold]Limite Teórico de Schönheim (t=4):[/] {cs['schonheim_bound_t4']} jogos  |  "
                f"[bold]Cobertura de {cs['optimized_t']}-tuplas:[/] {cs['t_tuples_covered_pct']:.2f}%",
                border_style="magenta",
            )
        )
        console.print(cov_tbl)

    # Resumo Monte Carlo
    if mc:
        mc_text = (
            f"Simulações: [bold]{mc.simulations:,}[/] sorteios independentes  |  "
            f"P(≥1 prêmio): [bold bright_green]{mc.prob_any_prize:.3%}[/]  |  "
            f"Quadras médias/sorteio: [bold]{mc.expected_quadras:.4f}[/]  |  "
            f"Quinas médias/sorteio: [bold]{mc.expected_quinas:.5f}[/]  |  "
            f"Retorno médio (AR): [bold]{fmt_brl(mc.mean_payout_anti_crowding)}[/]  |  "
            f"P99: [bold]{fmt_brl(mc.p99_payout)}[/]"
        )
        console.print(Panel(mc_text, title="Validação Monte Carlo", border_style="blue", box=box.ROUNDED))

    # Tabela de Jogos
    games_tbl = Table(
        title=f"Jogos Gerados ({len(portfolio.games)} combinações)",
        box=box.MINIMAL_DOUBLE_HEAD,
        show_lines=False,
    )
    games_tbl.add_column("#", justify="right", style="dim", width=4, no_wrap=True)
    games_tbl.add_column("Dezenas", style="bold bright_white", no_wrap=(portfolio.metrics.numbers_per_game <= 8))
    games_tbl.add_column("AR", justify="right", style="bright_green", no_wrap=True)
    games_tbl.add_column("κ", justify="right", style="cyan", no_wrap=True)
    games_tbl.add_column("Soma", justify="right", no_wrap=True)
    games_tbl.add_column("P/I", justify="center", no_wrap=True)
    games_tbl.add_column(">31", justify="right", no_wrap=True)
    games_tbl.add_column("L×C", justify="center", no_wrap=True)

    display_games = portfolio.games[:max_rows_display]
    for idx, g in enumerate(display_games, start=1):
        games_tbl.add_row(
            f"{idx:03d}",
            g.format_numbers(),
            f"{g.anti_crowding_score:5.1f}",
            f"{g.expected_crowding_multiplier:.2f}",
            str(g.sum_values),
            f"{g.even_count}P/{g.odd_count}I",
            str(g.high_numbers_gt31),
            f"{g.rows_used}×{g.cols_used}",
        )
    console.print(games_tbl)
    if len(portfolio.games) > max_rows_display:
        console.print(
            f"[dim]... exibindo {max_rows_display} de {len(portfolio.games)} jogos. "
            f"Exporte em CSV/TXT/JSON/Markdown para visualizar a carteira completa.[/]"
        )


def render_statistical_audit(draws: list[Draw]) -> None:
    with console.status("[bold cyan]Executando análise descritiva, testes de aleatoriedade e regressão empírica brasileira...[/]"):
        desc = analyze_descriptive(draws)
        audit = run_randomness_audit(draws)
        crowding = EmpiricalCrowdingModel.fit_from_draws(draws)

    # 1. Tabela de Testes Formais de Hipótese
    ht_tbl = Table(
        title=f"Auditoria Científica de Aleatoriedade ({audit.total_draws:,} concursos reais)",
        box=box.ROUNDED,
    )
    ht_tbl.add_column("Teste Estatístico", style="bold cyan")
    ht_tbl.add_column("Estatística", justify="right")
    ht_tbl.add_column("p-valor", justify="right")
    ht_tbl.add_column("H₀ (α=5%)", justify="center")
    ht_tbl.add_column("Conclusão", style="white")

    for res in (
        audit.chi2_uniformity,
        audit.runs_test_sum,
        audit.autocorr_ljung_box,
        audit.waiting_time_geometric_test,
    ):
        badge = "[bold red]REJEITA H₀[/]" if res.reject_h0 else "[bold bright_green]NÃO REJEITA[/]"
        ht_tbl.add_row(
            res.name,
            f"{res.statistic:.3f}",
            f"{res.p_value:.4f}",
            badge,
            res.interpretation,
        )
    console.print(ht_tbl)

    # 2. Múltiplos testes (Pares) & Entropia
    extra_lines = [
        f"[bold]Entropia de Shannon:[/] {audit.shannon_entropy_bits:.5f} / {audit.max_entropy_bits:.5f} bits "
        f"([bright_green]{audit.entropy_efficiency_pct:.4f}%[/] do máximo teórico uniforme)",
        f"[bold]Autocorrelações da Soma (Lags 1–5):[/] "
        + "  ".join(f"lag{k}={v:+.4f}" for k, v in audit.autocorr_lags.items()),
        f"[bold]Co-ocorrência de Pares ({audit.total_pairs_tested:,} pares testados):[/] "
        f"{audit.pairs_raw_p_lt_005} com p<0,05 bruto (esperado por puro acaso: ~{audit.pairs_expected_false_positives_005:.0f}) → "
        f"[bold bright_green]{audit.pairs_significant_fdr_005} significativos após FDR (Benjamini-Hochberg)[/] | "
        f"[bold bright_green]{audit.pairs_significant_bonferroni_005} após Bonferroni[/]",
        f"[bold]Atraso Médio Empírico vs Teórico Geométrico(p=0,10):[/] "
        f"{desc.mean_waiting_time_empirical:.3f} vs {desc.mean_waiting_time_theoretical:.3f} sorteios",
        f"[bold]Soma Empírica vs Teórica:[/] média {desc.sum_mean_empirical:.2f} (teórica {desc.sum_mean_theoretical:.2f}) | "
        f"DP {desc.sum_std_empirical:.2f} (teórico {desc.sum_std_theoretical:.2f}) | "
        f"P05–P95: {desc.sum_quantiles['p05']:.0f}–{desc.sum_quantiles['p95']:.0f}",
        f"[bold]Empirical Bayes (Dirichlet prior α=500):[/] desvio máximo do posterior em relação a 1/60 = "
        f"[cyan]{desc.bayesian_max_deviation_pct:.2f}%[/]",
        "",
        f"[bold bright_yellow]VEREDITO CIENTÍFICO:[/] {audit.scientific_verdict}",
    ]
    console.print(Panel("\n".join(extra_lines), title="Diagnóstico Quantitativo & Epistemologia", border_style="yellow"))

    # 3. Top Frequências, Menos Sorteadas e Maiores Atrasos (informativo, com z-score)
    rank_tbl = Table(title="Resumo Descritivo das Dezenas (Informativo — Flutuações Amostrais)", box=box.SIMPLE)
    rank_tbl.add_column("Mais Frequentes (z-score)", style="green")
    rank_tbl.add_column("Menos Frequentes (z-score)", style="blue")
    rank_tbl.add_column("Maior Atraso Atual", style="yellow")
    for i in range(6):
        mf = desc.most_frequent[i]
        lf = desc.least_frequent[i]
        ld = desc.longest_current_delay[i]
        rank_tbl.add_row(
            f"{mf.number:02d} → {mf.frequency}× (z={mf.z_score:+.2f})",
            f"{lf.number:02d} → {lf.frequency}× (z={lf.z_score:+.2f})",
            f"{ld.number:02d} → {ld.current_delay} sorteios (máx hist: {ld.max_delay})",
        )
    console.print(rank_tbl)

    # 4. Paridade Empírica vs Hipergeométrica Exata
    par_tbl = Table(title="Distribuição de Paridade: Histórico Real vs Hipergeométrica Exata", box=box.SIMPLE)
    par_tbl.add_column("Pares / Ímpares", justify="center", style="cyan")
    par_tbl.add_column("Empírico (%)", justify="right")
    par_tbl.add_column("Teórico Exato (%)", justify="right")
    par_tbl.add_column("Diferença (p.p.)", justify="right")
    for e in range(7):
        emp, theo = desc.parity_empirical_vs_theoretical[e]
        par_tbl.add_row(
            f"{e}P / {6 - e}I",
            f"{emp * 100:.2f}%",
            f"{theo * 100:.2f}%",
            f"{(emp - theo) * 100:+.2f}",
        )
    console.print(par_tbl)

    # 5. Modelo Empírico Brasileiro de Crowding (Caixa 2009–2026)
    cd = crowding.diagnostics
    if cd.source == "empirical_caixa":
        c_lines = [
            f"[bold]Amostra Oficial Analisada:[/] {cd.sample_size:,} concursos com arrecadação e ganhadores "
            f"(#{cd.first_contest} a #{cd.last_contest})",
            f"[bold]Validação Cruzada Out-of-Sample (10-fold CV na Quadra):[/] "
            f"[bold bright_green]R² = {cd.oos_cv_r2:.4f}[/]  |  Spearman ρ = [bold bright_green]{cd.oos_cv_spearman:.4f}[/]  |  RMSE = {cd.oos_cv_rmse:.4f}",
            f"[bold]Escala Empírica Quadra → Quina:[/] γ = {cd.quina_scaling_gamma:.3f} (Spearman ρ = {cd.quina_spearman:.4f})",
            f"[bold]Escala Empírica Quadra → Sena (Poisson GLM, {cd.sena_total_winners} ganhadores reais):[/] "
            f"γ = [bold]{cd.sena_scaling_gamma:.3f}[/]  |  LR χ² = [bold]{cd.sena_lr_chi2:.2f}[/]  |  "
            f"p-valor = [bold bright_green]{cd.sena_lr_pvalue:.2e}[/]",
        ]
        console.print(
            Panel(
                "\n".join(c_lines),
                title="Modelo Econométrico Brasileiro de Crowding (Dados Reais da Caixa)",
                border_style="bright_cyan",
            )
        )
        pop_tbl = Table(
            title="Preferência Real do Apostador Brasileiro (Coeficientes β Empíricos na Quadra)",
            box=box.SIMPLE,
        )
        pop_tbl.add_column("Rank", justify="right", style="dim")
        pop_tbl.add_column("Mais Impopulares (MELHOR Anti-Rateio)", style="bright_green")
        pop_tbl.add_column("Mais Apostadas (PIOR Rateio)", style="red")
        for idx in range(min(10, len(cd.top_unpopular))):
            un_n, un_b = cd.top_unpopular[idx]
            cr_n, cr_b = cd.top_crowded[idx]
            pop_tbl.add_row(
                f"{idx + 1:02d}",
                f"{un_n:02d}  (β = {un_b:+.4f})",
                f"{cr_n:02d}  (β = {cr_b:+.4f})",
            )
        console.print(pop_tbl)


def render_price_and_probability_table() -> None:
    tbl = Table(
        title=f"Tabela Oficial Caixa — Preços (Base {fmt_brl(BASE_BET_PRICE)}) e Probabilidades Exatas",
        box=box.ROUNDED,
    )
    tbl.add_column("Dezenas", justify="center", style="bold cyan")
    tbl.add_column("Apostas Eq.", justify="right")
    tbl.add_column("Valor Oficial", justify="right", style="bright_yellow")
    tbl.add_column("Prob. Sena", justify="right", style="bright_green")
    tbl.add_column("Prob. Quina", justify="right")
    tbl.add_column("Prob. Quadra", justify="right")
    tbl.add_column("Se acertar 6 (S/Q/Qd)", justify="center", style="dim")

    for k, comb_cnt, price in get_price_table():
        p = exact_tier_probabilities(k)
        m6 = prize_multipliers(k, 6)
        tbl.add_row(
            str(k),
            f"{comb_cnt:,}".replace(",", "."),
            fmt_brl(price),
            fmt_odds(p["sena"]),
            fmt_odds(p["quina_exact"]),
            fmt_odds(p["quadra_exact"]),
            f"{m6['sena']} / {m6['quina']} / {m6['quadra']}",
        )
    console.print(tbl)


def check_portfolio_against_contest(repo: MegaQuantRepository, portfolio_id: str, contest: int) -> None:
    portfolio = repo.get_portfolio(portfolio_id)
    if not portfolio:
        console.print(f"[red]Carteira '{portfolio_id}' não encontrada.[/]")
        return
    draw = repo.get_draw(contest)
    if not draw:
        console.print(f"[red]Concurso {contest} não encontrado na base local.[/]")
        return

    drawn_set = set(draw.numbers)
    tier_map = draw.tier_map()
    sena_val = tier_map[1].prize_value if 1 in tier_map else 0.0
    quina_val = tier_map[2].prize_value if 2 in tier_map else 0.0
    quadra_val = tier_map[3].prize_value if 3 in tier_map else 0.0

    k = portfolio.metrics.numbers_per_game
    total_senas = total_quinas = total_quadras = 0
    total_payout = 0.0
    winning_rows: list[tuple[int, str, int, int, int, int, float]] = []

    for idx, g in enumerate(portfolio.games, start=1):
        hits = len(drawn_set.intersection(g.numbers))
        mult = prize_multipliers(k, hits)
        payout = mult["sena"] * sena_val + mult["quina"] * quina_val + mult["quadra"] * quadra_val
        total_senas += mult["sena"]
        total_quinas += mult["quina"]
        total_quadras += mult["quadra"]
        total_payout += payout
        if hits >= 4:
            winning_rows.append((idx, g.format_numbers(), hits, mult["sena"], mult["quina"], mult["quadra"], payout))

    nums_str = " - ".join(f"{n:02d}" for n in draw.numbers)
    console.print(
        Panel(
            f"[bold]Concurso #{draw.contest}[/] ({draw.draw_date}) → [bold bright_white]{nums_str}[/]\n"
            f"[bold]Carteira:[/] {portfolio.portfolio_id} ({portfolio.metrics.num_games} jogos × {k} dezenas | "
            f"Custo: {fmt_brl(portfolio.metrics.total_cost)})\n"
            f"[bold]Premiações:[/] Sena: [bright_green]{total_senas}[/] | Quina: [yellow]{total_quinas}[/] | "
            f"Quadra: [cyan]{total_quadras}[/]  |  [bold]Prêmio Bruto:[/] [bold bright_yellow]{fmt_brl(total_payout)}[/]",
            title="Conferência Oficial de Carteira",
            border_style="bright_green" if total_payout > 0 else "blue",
        )
    )
    if winning_rows:
        tbl = Table(title="Jogos Premiados", box=box.SIMPLE)
        tbl.add_column("Jogo #", justify="right")
        tbl.add_column("Dezenas")
        tbl.add_column("Acertos", justify="center")
        tbl.add_column("Sena / Quina / Quadra", justify="center")
        tbl.add_column("Valor", justify="right", style="bright_green")
        for idx, fmt_n, h, s, q, qd, pay in winning_rows:
            tbl.add_row(f"{idx:03d}", fmt_n, str(h), f"{s} / {q} / {qd}", fmt_brl(pay))
        console.print(tbl)


def interactive_generate_wizard(repo: MegaQuantRepository, draws: list[Draw]) -> None:
    """Fluxo principal simplificado perguntando modalidade, quantidade de jogos e estratégia."""
    console.print("\n[bold bright_green]═══ GERADOR QUANTITATIVO DE JOGOS ═══[/]\n")

    # 1. Modalidade
    mod_list = [
        Modality.REGULAR,
        Modality.MEGA_DA_VIRADA,
        Modality.FINAL_0_5,
        Modality.ESPECIAL,
        Modality.BOLAO_FECHAMENTO,
    ]
    mod_tbl = Table(box=box.SIMPLE, show_header=True)
    mod_tbl.add_column("Opção", justify="center", style="bold cyan", width=6)
    mod_tbl.add_column("Modalidade", style="bold white")
    mod_tbl.add_column("Regras & Estratégia Recomendada", style="dim")
    for idx, mod in enumerate(mod_list, start=1):
        sp = MODALITY_SPECS[mod]
        mod_tbl.add_row(str(idx), sp.display_name, f"{sp.short_description} [Auto → {sp.default_strategy.value}]")
    console.print(mod_tbl)

    mod_choice = IntPrompt.ask(
        "[bold]1. Qual modalidade deseja jogar?[/]",
        choices=[str(i) for i in range(1, len(mod_list) + 1)],
        default=1,
    )
    modality = mod_list[mod_choice - 1]
    spec = MODALITY_SPECS[modality]

    # 2. Quantidade de jogos e dezenas por jogo
    num_games = IntPrompt.ask(
        "[bold]2. Quantos jogos deseja gerar?[/] (ex: 1, 6, 10, 50, 200)",
        default=10,
    )
    while num_games < 1 or num_games > 2000:
        console.print("[yellow]Informe um valor entre 1 e 2000 jogos.[/]")
        num_games = IntPrompt.ask("[bold]Quantos jogos deseja gerar?[/]", default=10)

    numbers_per_game = 6
    if modality == Modality.BOLAO_FECHAMENTO or Confirm.ask(
        f"Deseja alterar a quantidade de dezenas por jogo? (atual: 6 dezenas = {fmt_brl(bet_price(6))}/jogo)",
        default=False,
    ):
        numbers_per_game = IntPrompt.ask(
            f"Quantas dezenas por jogo? ({MIN_BET_NUMBERS} a {MAX_BET_NUMBERS})",
            default=6,
        )
        while not (MIN_BET_NUMBERS <= numbers_per_game <= MAX_BET_NUMBERS):
            console.print(f"[yellow]Regra oficial Caixa: escolha entre {MIN_BET_NUMBERS} e {MAX_BET_NUMBERS} dezenas.[/]")
            numbers_per_game = IntPrompt.ask("Dezenas por jogo", default=6)

    est_cost = num_games * bet_price(numbers_per_game)
    console.print(
        f"[dim]→ Custo oficial estimado: {num_games} × {numbers_per_game} dezenas = "
        f"[bold yellow]{fmt_brl(est_cost)}[/][/]\n"
    )

    # 3. Estratégia quantitativa
    strat_list = [
        (Strategy.AUTO, f"Automática (Recomendada p/ {spec.display_name}: {spec.default_strategy.value})"),
        (Strategy.ANTI_CROWDING, "Anti-Rateio / Teoria dos Jogos (maximiza EV evitando datas e padrões populares)"),
        (Strategy.MAX_DIVERSITY, "Máxima Diversidade / Packing (minimiza sobreposição e maximiza cobertura de 60 dezenas)"),
        (Strategy.COVERING_WHEEL, "Fechamento Combinatório / Covering Design (garantia condicional com limite de Schönheim)"),
        (Strategy.STRUCTURAL_ENTROPY, "Equilíbrio Estrutural (entropia combinatória típica + controle de redundância)"),
        (Strategy.BAYESIAN_SHRINKAGE, "Empirical Bayes Regularizado (Dirichlet-Multinomial quase uniforme + diversidade)"),
    ]
    st_tbl = Table(box=box.SIMPLE)
    st_tbl.add_column("Opção", justify="center", style="bold cyan", width=6)
    st_tbl.add_column("Estratégia Quantitativa", style="white")
    for idx, (_, desc) in enumerate(strat_list, start=1):
        st_tbl.add_row(str(idx), desc)
    console.print(st_tbl)

    strat_choice = IntPrompt.ask(
        "[bold]3. Qual estratégia quantitativa deseja utilizar?[/]",
        choices=[str(i) for i in range(1, len(strat_list) + 1)],
        default=1,
    )
    strategy = strat_list[strat_choice - 1][0]

    covering_pool: list[int] | None = None
    covering_pool_size: int | None = None
    effective_is_wheel = strategy == Strategy.COVERING_WHEEL or (
        strategy == Strategy.AUTO and modality == Modality.BOLAO_FECHAMENTO and num_games >= 4
    )
    if effective_is_wheel:
        rec_v = recommend_pool_size(num_games, numbers_per_game)
        custom_pool_raw = Prompt.ask(
            f"Fechamento: digite suas dezenas separadas por espaço ou Enter para seleção automática Anti-Rateio ({rec_v} dezenas)",
            default="",
        ).strip()
        if custom_pool_raw:
            parsed = sorted(
                {int(tok) for tok in custom_pool_raw.replace(",", " ").split() if tok.isdigit() and 1 <= int(tok) <= 60}
            )
            if len(parsed) >= numbers_per_game:
                covering_pool = parsed
            else:
                console.print(
                    f"[yellow]Menos de {numbers_per_game} dezenas válidas informadas; usando seleção automática ({rec_v} dezenas).[/]"
                )
        if covering_pool is None:
            covering_pool_size = IntPrompt.ask(
                f"Tamanho do universo de dezenas para o fechamento ({numbers_per_game + 1} a 30)",
                default=rec_v,
            )
            covering_pool_size = max(numbers_per_game, min(60, covering_pool_size))

    mc_sims = 40_000 if num_games <= 150 else 20_000
    with console.status("[bold bright_green]Otimizando carteira combinatória e executando Monte Carlo...[/]"):
        portfolio = generate_portfolio(
            modality=modality,
            num_games=num_games,
            strategy=strategy,
            numbers_per_game=numbers_per_game,
            draws=draws,
            covering_pool=covering_pool,
            covering_pool_size=covering_pool_size,
            run_monte_carlo=True,
            monte_carlo_simulations=mc_sims,
        )
        repo.save_portfolio(portfolio)

    render_portfolio(portfolio)
    console.print(f"[green]✓ Carteira salva automaticamente no banco local ({portfolio.portfolio_id}).[/]")

    if Confirm.ask("Deseja exportar os resultados (CSV, JSON, TXT e Relatório Markdown)?", default=True):
        fmt = Prompt.ask(
            "Formato",
            choices=["todos", "csv", "json", "txt", "md"],
            default="todos",
        )
        if fmt == "todos":
            paths = export_portfolio_all(portfolio)
            for k_fmt, p in paths.items():
                console.print(f"  [cyan]{k_fmt.upper():4s}[/] → {p}")
        elif fmt == "csv":
            console.print(f"  [cyan]CSV[/] → {export_portfolio_csv(portfolio)}")
        elif fmt == "json":
            console.print(f"  [cyan]JSON[/] → {export_portfolio_json(portfolio)}")
        elif fmt == "txt":
            console.print(f"  [cyan]TXT[/] → {export_portfolio_txt(portfolio)}")
        elif fmt == "md":
            console.print(f"  [cyan]MD[/] → {export_portfolio_markdown(portfolio)}")


def run_interactive_app(db_path: Path = DEFAULT_DB_PATH) -> None:
    render_banner()
    repo = MegaQuantRepository(db_path)
    sync_service = SyncService(repo)

    with console.status("[bold cyan]Sincronizando base histórica com a API Oficial da Caixa...[/]"):
        sync_res = sync_service.sync()
    latest = repo.get_latest_draw()
    render_sync_status(sync_res, latest)
    draws = repo.get_all_draws(include_tiers=True)

    while True:
        console.print()
        menu = Table(box=box.SIMPLE, show_header=False)
        menu.add_column("Key", style="bold bright_cyan", width=4)
        menu.add_column("Action", style="white")
        menu.add_row("[1]", "[bold bright_green]Gerar Jogos Quantitativos[/] (Modalidade, Quantidade, Estratégia e Exportação)")
        menu.add_row("[2]", "Auditoria Estatística Completa & Testes Formais de Aleatoriedade")
        menu.add_row("[3]", "Conferir Carteiras Salvas contra Concursos Oficiais")
        menu.add_row("[4]", "Tabela Oficial de Preços, Probabilidades e Multiplicadores (6–20 dezenas)")
        menu.add_row("[5]", "Atualizar Dados & Executar Validação Cruzada Independente (Multi-Fonte)")
        menu.add_row("[6]", "Listar e Re-exportar Carteiras Registradas")
        menu.add_row("[0]", "Sair")
        console.print(Panel(menu, title="Menu Principal — Mega Quant", border_style="cyan"))

        choice = Prompt.ask("Escolha uma opção", choices=["0", "1", "2", "3", "4", "5", "6"], default="1")

        if choice == "0":
            console.print("[dim]Encerrando Mega Quant. Boas análises![/]")
            break
        elif choice == "1":
            interactive_generate_wizard(repo, draws)
        elif choice == "2":
            render_statistical_audit(draws)
        elif choice == "3":
            saved = repo.list_portfolios(limit=15)
            if not saved:
                console.print("[yellow]Nenhuma carteira salva ainda. Gere jogos primeiro na opção [1].[/]")
                continue
            ptbl = Table(title="Carteiras Salvas", box=box.SIMPLE)
            ptbl.add_column("#", justify="right", style="cyan")
            ptbl.add_column("ID")
            ptbl.add_column("Modalidade")
            ptbl.add_column("Jogos")
            ptbl.add_column("Custo", justify="right")
            for idx, item in enumerate(saved, start=1):
                ptbl.add_row(
                    str(idx),
                    item["portfolio_id"],
                    item["modality"],
                    f"{item['num_games']}×{item['numbers_per_game']}",
                    fmt_brl(item["total_cost"]),
                )
            console.print(ptbl)
            p_idx = IntPrompt.ask("Número da carteira para conferir", default=1)
            if 1 <= p_idx <= len(saved):
                pid = saved[p_idx - 1]["portfolio_id"]
                default_c = latest.contest if latest else 1
                contest = IntPrompt.ask("Número do concurso para conferir", default=default_c)
                check_portfolio_against_contest(repo, pid, contest)
        elif choice == "4":
            render_price_and_probability_table()
        elif choice == "5":
            with console.status("[bold cyan]Atualizando e validando integridade contra fontes independentes...[/]"):
                sync_res = sync_service.sync(force_refresh_latest=True)
                latest = repo.get_latest_draw()
                draws = repo.get_all_draws(include_tiers=True)
                integrity = sync_service.cross_validate(sample_size=5)
            render_sync_status(sync_res, latest)
            badge = "[bold bright_green]ÍNTEGRA E VERIFICADA[/]" if integrity.is_valid else "[bold red]ATENÇÃO: DIVERGÊNCIAS[/]"
            console.print(
                Panel(
                    f"[bold]Status:[/] {badge}\n"
                    f"[bold]Cobertura histórica:[/] concursos #{integrity.min_contest} a #{integrity.max_contest} "
                    f"({integrity.local_count:,} registros, {len(integrity.missing_contests)} ausentes)\n"
                    f"[bold]Fontes de validação cruzada:[/] {', '.join(integrity.cross_check_sources) or 'nenhuma'}\n"
                    f"[bold]Concursos auditados:[/] {', '.join(f'#{c}' for c in integrity.sample_contests_checked)}\n"
                    f"[bold]Divergências encontradas:[/] {len(integrity.mismatches)}",
                    title="Relatório de Validação Cruzada",
                    border_style="bright_green" if integrity.is_valid else "red",
                )
            )
            for mm in integrity.mismatches:
                console.print(f"  [red]• {mm}[/]")
        elif choice == "6":
            saved = repo.list_portfolios(limit=20)
            if not saved:
                console.print("[yellow]Nenhuma carteira registrada ainda.[/]")
                continue
            ptbl = Table(title="Histórico de Carteiras Geradas", box=box.SIMPLE)
            ptbl.add_column("#", justify="right", style="cyan")
            ptbl.add_column("ID", style="bright_white")
            ptbl.add_column("Data")
            ptbl.add_column("Modalidade")
            ptbl.add_column("Estratégia")
            ptbl.add_column("Jogos")
            ptbl.add_column("Custo", justify="right")
            for idx, item in enumerate(saved, start=1):
                ptbl.add_row(
                    str(idx),
                    item["portfolio_id"],
                    item["created_at"][:19].replace("T", " "),
                    item["modality"],
                    item["strategy_used"],
                    f"{item['num_games']}×{item['numbers_per_game']}",
                    fmt_brl(item["total_cost"]),
                )
            console.print(ptbl)
            if Confirm.ask("Deseja inspecionar e exportar alguma carteira?", default=False):
                p_idx = IntPrompt.ask("Número da carteira", default=1)
                if 1 <= p_idx <= len(saved):
                    port = repo.get_portfolio(saved[p_idx - 1]["portfolio_id"])
                    if port:
                        render_portfolio(port)
                        paths = export_portfolio_all(port)
                        for k_fmt, p in paths.items():
                            console.print(f"  [cyan]{k_fmt.upper():4s}[/] → {p}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mega-quant",
        description="Mega Quant — Sistema Quantitativo de Análise e Geração de Jogos da Mega-Sena.",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="Caminho do banco SQLite local.")
    sub = parser.add_subparsers(dest="command")

    # Subcomando: sync
    p_sync = sub.add_parser("sync", help="Sincroniza base histórica oficial e opcionalmente executa validação cruzada.")
    p_sync.add_argument("--validate", action="store_true", help="Executa validação cruzada multi-fonte.")

    # Subcomando: analyze
    sub.add_parser("analyze", help="Executa auditoria estatística e testes formais de aleatoriedade.")

    # Subcomando: table
    sub.add_parser("table", help="Exibe tabela oficial Caixa de preços e probabilidades (6 a 20 dezenas).")

    # Subcomando: generate
    p_gen = sub.add_parser("generate", help="Gera carteira quantitativa diretamente via CLI.")
    p_gen.add_argument(
        "--modality",
        "-m",
        choices=[m.value for m in Modality],
        default=Modality.REGULAR.value,
        help="Modalidade desejada.",
    )
    p_gen.add_argument("--games", "-n", type=int, default=10, help="Quantidade de jogos a gerar.")
    p_gen.add_argument("--numbers", "-k", type=int, default=6, help="Dezenas por jogo (6 a 20).")
    p_gen.add_argument(
        "--strategy",
        "-s",
        choices=[s.value for s in Strategy],
        default=Strategy.AUTO.value,
        help="Estratégia quantitativa.",
    )
    p_gen.add_argument("--pool-size", type=int, default=None, help="Tamanho do universo para fechamento combinatório.")
    p_gen.add_argument("--seed", type=int, default=None, help="Semente aleatória para reprodutibilidade.")
    p_gen.add_argument("--simulations", type=int, default=40_000, help="Número de simulações de Monte Carlo.")
    p_gen.add_argument("--export", choices=["none", "csv", "json", "txt", "md", "all"], default="all")
    p_gen.add_argument("--export-dir", type=Path, default=EXPORTS_DIR)
    p_gen.add_argument("--no-sync", action="store_true", help="Usa base local sem consultar a rede.")

    # Subcomando: check
    p_chk = sub.add_parser("check", help="Confere uma carteira salva contra um concurso oficial.")
    p_chk.add_argument("portfolio_id", help="ID da carteira (ex: MQ-...).")
    p_chk.add_argument("contest", type=int, help="Número do concurso oficial.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        try:
            run_interactive_app(db_path=args.db)
        except KeyboardInterrupt:
            console.print("\n[dim]Operação interrompida pelo usuário.[/]")
        return 0

    repo = MegaQuantRepository(args.db)
    sync_service = SyncService(repo)

    if args.command == "sync":
        render_banner()
        sync_res = sync_service.sync(force_refresh_latest=True)
        render_sync_status(sync_res, repo.get_latest_draw())
        if args.validate:
            rep = sync_service.cross_validate(sample_size=5)
            console.print(
                f"Validação cruzada: {'OK' if rep.is_valid else 'FALHOU'} "
                f"(fontes={rep.cross_check_sources}, divergências={len(rep.mismatches)})"
            )
            return 0 if rep.is_valid else 1
        return 0

    if args.command == "analyze":
        render_banner()
        if repo.get_draw_count() == 0:
            sync_service.sync()
        render_statistical_audit(repo.get_all_draws(include_tiers=True))
        return 0

    if args.command == "table":
        render_banner()
        render_price_and_probability_table()
        return 0

    if args.command == "check":
        render_banner()
        check_portfolio_against_contest(repo, args.portfolio_id, args.contest)
        return 0

    if args.command == "generate":
        render_banner()
        if not args.no_sync or repo.get_draw_count() == 0:
            sync_res = sync_service.sync()
            render_sync_status(sync_res, repo.get_latest_draw())
        draws = repo.get_all_draws(include_tiers=True)
        portfolio = generate_portfolio(
            modality=Modality(args.modality),
            num_games=args.games,
            strategy=Strategy(args.strategy),
            numbers_per_game=args.numbers,
            draws=draws,
            covering_pool_size=args.pool_size,
            run_monte_carlo=True,
            monte_carlo_simulations=args.simulations,
            seed=args.seed,
        )
        repo.save_portfolio(portfolio)
        render_portfolio(portfolio)
        if args.export != "none":
            if args.export == "all":
                paths = export_portfolio_all(portfolio, args.export_dir)
                for fmt_k, p in paths.items():
                    console.print(f"[cyan]Exportado ({fmt_k.upper()}):[/] {p}")
            elif args.export == "csv":
                console.print(f"[cyan]Exportado (CSV):[/] {export_portfolio_csv(portfolio, args.export_dir)}")
            elif args.export == "json":
                console.print(f"[cyan]Exportado (JSON):[/] {export_portfolio_json(portfolio, args.export_dir)}")
            elif args.export == "txt":
                console.print(f"[cyan]Exportado (TXT):[/] {export_portfolio_txt(portfolio, args.export_dir)}")
            elif args.export == "md":
                console.print(f"[cyan]Exportado (MD):[/] {export_portfolio_markdown(portfolio, args.export_dir)}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
