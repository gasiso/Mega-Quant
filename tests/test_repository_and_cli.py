"""Testes de repositório SQLite, sincronização com fallback, exportação e CLI."""

from __future__ import annotations

import json
from pathlib import Path

from mega_quant.cli.app import main
from mega_quant.config import Modality, Strategy
from mega_quant.data.providers import LotteryProvider
from mega_quant.data.repository import MegaQuantRepository
from mega_quant.data.sync import SyncService
from mega_quant.engine.generator import generate_portfolio
from mega_quant.export.exporter import export_portfolio_all
from mega_quant.models import Draw, PrizeTier


class _MockProvider(LotteryProvider):
    def __init__(self, name: str, draws: list[Draw], supports_bulk: bool = False, fail: bool = False) -> None:
        super().__init__()
        self.name = name
        self.supports_bulk = supports_bulk
        self._by_id = {d.contest: d for d in draws}
        self._draws = sorted(draws, key=lambda d: d.contest)
        self._fail = fail

    def fetch_latest(self) -> Draw:
        if self._fail:
            raise RuntimeError("simulated error")
        return self._draws[-1]

    def fetch_draw(self, contest: int) -> Draw:
        if self._fail:
            raise RuntimeError("simulated error")
        return self._by_id[contest]

    def fetch_all(self) -> list[Draw]:
        if self._fail:
            raise RuntimeError("simulated bulk error")
        return list(self._draws)


def _sample_draws(n: int = 120) -> list[Draw]:
    out = []
    for c in range(1, n + 1):
        base = ((c * 7) % 50) + 1
        nums = tuple(sorted([base, base + 1, base + 3, base + 5, base + 7, min(60, base + 9)]))
        out.append(
            Draw(
                contest=c,
                draw_date=f"2026-{(c % 12) + 1:02d}-{(c % 28) + 1:02d}",
                numbers=nums,
                draw_order=nums,
                is_special=(c == n),
                special_type="mega_da_virada" if c == n else "regular",
                next_contest=c + 1,
                next_draw_date="2027-01-01",
                estimated_next_prize=1_000_000_000.0 if c == n else 10_000_000.0,
                prize_tiers=(
                    PrizeTier(1, "6 acertos", 1, 50_000_000.0),
                    PrizeTier(2, "5 acertos", 25, 50_000.0),
                    PrizeTier(3, "4 acertos", 2000, 950.0),
                ),
                source="mock",
            )
        )
    return out


def test_repository_sync_fallback_and_cross_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    repo = MegaQuantRepository(db_path)

    full_draws = _sample_draws(125)
    bulk_partial = full_draws[:120]  # Simula bulk atrasado em 5 concursos

    failing_bulk = _MockProvider("failing_bulk", [], supports_bulk=True, fail=True)
    working_bulk = _MockProvider("working_bulk", bulk_partial, supports_bulk=True)
    primary = _MockProvider("caixa_mock", full_draws)
    cross = _MockProvider("lotoquant_mock", full_draws)

    svc = SyncService(
        repo=repo,
        primary_providers=[primary],
        bulk_providers=[failing_bulk, working_bulk],
        cross_check_providers=[cross],
    )
    res = svc.sync()
    assert res.status == "bootstrapped"
    assert res.total_draws == 125
    assert res.latest_contest == 125
    assert repo.get_missing_contests() == []

    # Segunda sincronização deve ser up_to_date sem novos concursos
    res2 = svc.sync()
    assert res2.status == "up_to_date"
    assert res2.new_draws_added == 0

    # Validação cruzada independente deve passar com zero divergências
    integrity = svc.cross_validate(sample_size=5)
    assert integrity.is_valid is True
    assert len(integrity.mismatches) == 0
    assert "caixa_mock" in integrity.cross_check_sources
    assert "lotoquant_mock" in integrity.cross_check_sources


def test_portfolio_persistence_export_and_cli(tmp_path: Path) -> None:
    db_path = tmp_path / "cli_test.db"
    export_dir = tmp_path / "exports"
    repo = MegaQuantRepository(db_path)
    draws = _sample_draws(60)
    repo.upsert_draws(draws)

    portfolio = generate_portfolio(
        modality=Modality.FINAL_0_5,
        num_games=5,
        strategy=Strategy.AUTO,
        draws=draws,
        run_monte_carlo=True,
        monte_carlo_simulations=2_000,
        seed=7,
    )
    repo.save_portfolio(portfolio)

    loaded = repo.get_portfolio(portfolio.portfolio_id)
    assert loaded is not None
    assert loaded.portfolio_id == portfolio.portfolio_id
    assert len(loaded.games) == 5
    assert loaded.metrics.total_cost == 30.0

    paths = export_portfolio_all(portfolio, export_dir)
    for fmt, p in paths.items():
        assert p.exists(), f"Arquivo {fmt} não criado"
        assert p.stat().st_size > 50

    parsed_json = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert len(parsed_json["games"]) == 5

    # Testa subcomandos CLI sem acesso à rede
    rc_gen = main(
        [
            "--db",
            str(db_path),
            "generate",
            "--no-sync",
            "-m",
            "mega_da_virada",
            "-n",
            "4",
            "-s",
            "auto",
            "--simulations",
            "2000",
            "--seed",
            "12",
            "--export",
            "txt",
            "--export-dir",
            str(export_dir),
        ]
    )
    assert rc_gen == 0

    rc_analyze = main(["--db", str(db_path), "analyze"])
    assert rc_analyze == 0

    rc_check = main(["--db", str(db_path), "check", portfolio.portfolio_id, "60"])
    assert rc_check == 0
