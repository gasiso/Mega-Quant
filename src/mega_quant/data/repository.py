"""Armazenamento local persistente em SQLite (WAL) para histórico, carteiras e auditoria."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mega_quant.config import DEFAULT_DB_PATH, Modality, Strategy
from mega_quant.models import (
    Draw,
    GameAnalysis,
    IntegrityReport,
    MonteCarloResult,
    Portfolio,
    PortfolioMetrics,
    PrizeTier,
)

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS draws (
    contest INTEGER PRIMARY KEY,
    draw_date TEXT NOT NULL,
    d1 INTEGER NOT NULL,
    d2 INTEGER NOT NULL,
    d3 INTEGER NOT NULL,
    d4 INTEGER NOT NULL,
    d5 INTEGER NOT NULL,
    d6 INTEGER NOT NULL,
    draw_order_json TEXT NOT NULL,
    is_special INTEGER NOT NULL DEFAULT 0,
    special_type TEXT NOT NULL DEFAULT 'regular',
    accumulated INTEGER NOT NULL DEFAULT 0,
    revenue REAL NOT NULL DEFAULT 0.0,
    next_contest INTEGER,
    next_draw_date TEXT,
    estimated_next_prize REAL NOT NULL DEFAULT 0.0,
    accumulated_next_prize REAL NOT NULL DEFAULT 0.0,
    accumulated_0_5 REAL NOT NULL DEFAULT 0.0,
    accumulated_virada REAL NOT NULL DEFAULT 0.0,
    location TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_draws_date ON draws(draw_date);
CREATE INDEX IF NOT EXISTS idx_draws_special ON draws(is_special, special_type);

CREATE TABLE IF NOT EXISTS prize_tiers (
    contest INTEGER NOT NULL,
    tier INTEGER NOT NULL,
    description TEXT NOT NULL,
    winners INTEGER NOT NULL DEFAULT 0,
    prize_value REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (contest, tier),
    FOREIGN KEY (contest) REFERENCES draws(contest) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS portfolios (
    portfolio_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    modality TEXT NOT NULL,
    strategy_requested TEXT NOT NULL,
    strategy_used TEXT NOT NULL,
    target_contest INTEGER,
    num_games INTEGER NOT NULL,
    numbers_per_game INTEGER NOT NULL,
    total_cost REAL NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    parameters_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL,
    monte_carlo_json TEXT
);

CREATE TABLE IF NOT EXISTS portfolio_games (
    portfolio_id TEXT NOT NULL,
    game_index INTEGER NOT NULL,
    numbers_json TEXT NOT NULL,
    anti_crowding_score REAL NOT NULL,
    expected_crowding_multiplier REAL NOT NULL,
    analysis_json TEXT NOT NULL,
    PRIMARY KEY (portfolio_id, game_index),
    FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sync_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    synced_at TEXT NOT NULL,
    status TEXT NOT NULL,
    primary_source TEXT NOT NULL,
    total_draws INTEGER NOT NULL,
    new_draws_added INTEGER NOT NULL,
    latest_contest INTEGER NOT NULL,
    elapsed_seconds REAL NOT NULL,
    warnings_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS integrity_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    checked_at TEXT NOT NULL,
    local_count INTEGER NOT NULL,
    min_contest INTEGER NOT NULL,
    max_contest INTEGER NOT NULL,
    missing_json TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    sample_json TEXT NOT NULL,
    mismatches_json TEXT NOT NULL,
    is_valid INTEGER NOT NULL
);
"""


class MegaQuantRepository:
    """Repositório SQLite local-first para histórico da Mega-Sena e carteiras geradas."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_draws(self, draws: list[Draw]) -> int:
        """Insere ou atualiza concursos em lote de forma transacional. Retorna quantidade inserida/atualizada."""
        if not draws:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            existing = {
                row["contest"]
                for row in conn.execute("SELECT contest FROM draws").fetchall()
            }
            new_count = sum(1 for d in draws if d.contest not in existing)

            draw_rows = []
            tier_rows = []
            for d in draws:
                d1, d2, d3, d4, d5, d6 = d.numbers
                draw_rows.append(
                    (
                        d.contest,
                        d.draw_date,
                        d1,
                        d2,
                        d3,
                        d4,
                        d5,
                        d6,
                        json.dumps(list(d.draw_order)),
                        1 if d.is_special else 0,
                        d.special_type,
                        1 if d.accumulated else 0,
                        d.revenue,
                        d.next_contest,
                        d.next_draw_date,
                        d.estimated_next_prize,
                        d.accumulated_next_prize,
                        d.accumulated_0_5,
                        d.accumulated_virada,
                        d.location,
                        d.source,
                        now_iso,
                    )
                )
                for t in d.prize_tiers:
                    tier_rows.append((d.contest, t.tier, t.description, t.winners, t.prize_value))

            conn.executemany(
                """
                INSERT INTO draws (
                    contest, draw_date, d1, d2, d3, d4, d5, d6,
                    draw_order_json, is_special, special_type, accumulated,
                    revenue, next_contest, next_draw_date, estimated_next_prize,
                    accumulated_next_prize, accumulated_0_5, accumulated_virada,
                    location, source, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(contest) DO UPDATE SET
                    draw_date = excluded.draw_date,
                    d1 = excluded.d1, d2 = excluded.d2, d3 = excluded.d3,
                    d4 = excluded.d4, d5 = excluded.d5, d6 = excluded.d6,
                    draw_order_json = excluded.draw_order_json,
                    is_special = excluded.is_special,
                    special_type = excluded.special_type,
                    accumulated = excluded.accumulated,
                    revenue = CASE WHEN excluded.revenue > 0 THEN excluded.revenue ELSE draws.revenue END,
                    next_contest = COALESCE(excluded.next_contest, draws.next_contest),
                    next_draw_date = COALESCE(excluded.next_draw_date, draws.next_draw_date),
                    estimated_next_prize = CASE
                        WHEN excluded.estimated_next_prize > 0 THEN excluded.estimated_next_prize
                        ELSE draws.estimated_next_prize END,
                    accumulated_next_prize = CASE
                        WHEN excluded.accumulated_next_prize > 0 THEN excluded.accumulated_next_prize
                        ELSE draws.accumulated_next_prize END,
                    accumulated_0_5 = CASE
                        WHEN excluded.accumulated_0_5 > 0 THEN excluded.accumulated_0_5
                        ELSE draws.accumulated_0_5 END,
                    accumulated_virada = CASE
                        WHEN excluded.accumulated_virada > 0 THEN excluded.accumulated_virada
                        ELSE draws.accumulated_virada END,
                    location = CASE WHEN excluded.location != '' THEN excluded.location ELSE draws.location END,
                    source = excluded.source,
                    updated_at = excluded.updated_at
                """,
                draw_rows,
            )

            if tier_rows:
                conn.executemany(
                    """
                    INSERT INTO prize_tiers (contest, tier, description, winners, prize_value)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(contest, tier) DO UPDATE SET
                        description = excluded.description,
                        winners = excluded.winners,
                        prize_value = excluded.prize_value
                    """,
                    tier_rows,
                )
        return new_count

    def _row_to_draw(self, row: sqlite3.Row, tiers: list[PrizeTier]) -> Draw:
        return Draw(
            contest=row["contest"],
            draw_date=row["draw_date"],
            numbers=(row["d1"], row["d2"], row["d3"], row["d4"], row["d5"], row["d6"]),
            draw_order=tuple(json.loads(row["draw_order_json"])),
            is_special=bool(row["is_special"]),
            special_type=row["special_type"],
            accumulated=bool(row["accumulated"]),
            revenue=float(row["revenue"]),
            next_contest=row["next_contest"],
            next_draw_date=row["next_draw_date"],
            estimated_next_prize=float(row["estimated_next_prize"]),
            accumulated_next_prize=float(row["accumulated_next_prize"]),
            accumulated_0_5=float(row["accumulated_0_5"]),
            accumulated_virada=float(row["accumulated_virada"]),
            location=row["location"],
            prize_tiers=tuple(tiers),
            source=row["source"],
        )

    def get_draw_count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM draws").fetchone()[0])

    def get_latest_draw(self) -> Draw | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM draws ORDER BY contest DESC LIMIT 1").fetchone()
            if not row:
                return None
            tiers = [
                PrizeTier(r["tier"], r["description"], r["winners"], float(r["prize_value"]))
                for r in conn.execute(
                    "SELECT * FROM prize_tiers WHERE contest = ? ORDER BY tier", (row["contest"],)
                ).fetchall()
            ]
            return self._row_to_draw(row, tiers)

    def get_draw(self, contest: int) -> Draw | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM draws WHERE contest = ?", (contest,)).fetchone()
            if not row:
                return None
            tiers = [
                PrizeTier(r["tier"], r["description"], r["winners"], float(r["prize_value"]))
                for r in conn.execute(
                    "SELECT * FROM prize_tiers WHERE contest = ? ORDER BY tier", (contest,)
                ).fetchall()
            ]
            return self._row_to_draw(row, tiers)

    def get_all_draws(self, special_type: str | None = None, include_tiers: bool = False) -> list[Draw]:
        with self._connect() as conn:
            if special_type:
                rows = conn.execute(
                    "SELECT * FROM draws WHERE special_type = ? ORDER BY contest ASC",
                    (special_type,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM draws ORDER BY contest ASC").fetchall()

            tiers_by_contest: dict[int, list[PrizeTier]] = {}
            if include_tiers:
                for tr in conn.execute("SELECT * FROM prize_tiers ORDER BY contest, tier").fetchall():
                    tiers_by_contest.setdefault(tr["contest"], []).append(
                        PrizeTier(tr["tier"], tr["description"], tr["winners"], float(tr["prize_value"]))
                    )
            return [self._row_to_draw(r, tiers_by_contest.get(r["contest"], [])) for r in rows]

    def get_missing_contests(self) -> list[int]:
        with self._connect() as conn:
            rows = conn.execute("SELECT contest FROM draws ORDER BY contest ASC").fetchall()
            if not rows:
                return []
            present = {r["contest"] for r in rows}
            max_c = rows[-1]["contest"]
            return sorted(set(range(1, max_c + 1)) - present)

    def get_historical_combinations_set(self) -> set[tuple[int, ...]]:
        """Retorna conjunto de todas as combinações de 6 dezenas já sorteadas."""
        with self._connect() as conn:
            rows = conn.execute("SELECT d1, d2, d3, d4, d5, d6 FROM draws").fetchall()
            return {(r["d1"], r["d2"], r["d3"], r["d4"], r["d5"], r["d6"]) for r in rows}

    def save_portfolio(self, portfolio: Portfolio) -> None:
        """Persiste uma carteira gerada e seus jogos individuais no banco local."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO portfolios (
                    portfolio_id, created_at, modality, strategy_requested, strategy_used,
                    target_contest, num_games, numbers_per_game, total_cost,
                    rationale, parameters_json, metrics_json, monte_carlo_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    portfolio.portfolio_id,
                    portfolio.created_at,
                    portfolio.modality.value,
                    portfolio.strategy_requested.value,
                    portfolio.strategy_used.value,
                    portfolio.target_contest,
                    portfolio.metrics.num_games,
                    portfolio.metrics.numbers_per_game,
                    portfolio.metrics.total_cost,
                    portfolio.rationale,
                    json.dumps(portfolio.parameters, ensure_ascii=False),
                    json.dumps(portfolio.metrics.to_dict(), ensure_ascii=False),
                    json.dumps(portfolio.monte_carlo.to_dict(), ensure_ascii=False)
                    if portfolio.monte_carlo
                    else None,
                ),
            )
            conn.execute("DELETE FROM portfolio_games WHERE portfolio_id = ?", (portfolio.portfolio_id,))
            conn.executemany(
                """
                INSERT INTO portfolio_games (
                    portfolio_id, game_index, numbers_json,
                    anti_crowding_score, expected_crowding_multiplier, analysis_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        portfolio.portfolio_id,
                        idx,
                        json.dumps(list(g.numbers)),
                        g.anti_crowding_score,
                        g.expected_crowding_multiplier,
                        json.dumps(g.to_dict(), ensure_ascii=False),
                    )
                    for idx, g in enumerate(portfolio.games, start=1)
                ],
            )

    def list_portfolios(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT portfolio_id, created_at, modality, strategy_used,
                       target_contest, num_games, numbers_per_game, total_cost
                FROM portfolios
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_portfolio(self, portfolio_id: str) -> Portfolio | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM portfolios WHERE portfolio_id = ?", (portfolio_id,)
            ).fetchone()
            if not row:
                return None
            game_rows = conn.execute(
                "SELECT analysis_json FROM portfolio_games WHERE portfolio_id = ? ORDER BY game_index ASC",
                (portfolio_id,),
            ).fetchall()

        games = []
        for gr in game_rows:
            g = json.loads(gr["analysis_json"])
            g["numbers"] = tuple(g["numbers"])
            games.append(GameAnalysis(**g))

        metrics = PortfolioMetrics(**json.loads(row["metrics_json"]))
        mc_raw = json.loads(row["monte_carlo_json"]) if row["monte_carlo_json"] else None
        if mc_raw is not None:
            mc_raw["hit_distribution"] = {int(k): float(v) for k, v in mc_raw["hit_distribution"].items()}
            mc = MonteCarloResult(**mc_raw)
        else:
            mc = None

        return Portfolio(
            portfolio_id=row["portfolio_id"],
            created_at=row["created_at"],
            modality=Modality(row["modality"]),
            strategy_requested=Strategy(row["strategy_requested"]),
            strategy_used=Strategy(row["strategy_used"]),
            target_contest=row["target_contest"],
            games=games,
            metrics=metrics,
            monte_carlo=mc,
            rationale=row["rationale"],
            parameters=json.loads(row["parameters_json"]),
        )

    def log_sync(
        self,
        status: str,
        primary_source: str,
        total_draws: int,
        new_draws_added: int,
        latest_contest: int,
        elapsed_seconds: float,
        warnings: tuple[str, ...] = (),
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sync_logs (
                    synced_at, status, primary_source, total_draws,
                    new_draws_added, latest_contest, elapsed_seconds, warnings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    status,
                    primary_source,
                    total_draws,
                    new_draws_added,
                    latest_contest,
                    elapsed_seconds,
                    json.dumps(list(warnings), ensure_ascii=False),
                ),
            )

    def log_integrity(self, report: IntegrityReport) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO integrity_checks (
                    checked_at, local_count, min_contest, max_contest,
                    missing_json, sources_json, sample_json, mismatches_json, is_valid
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.checked_at,
                    report.local_count,
                    report.min_contest,
                    report.max_contest,
                    json.dumps(list(report.missing_contests)),
                    json.dumps(list(report.cross_check_sources)),
                    json.dumps(list(report.sample_contests_checked)),
                    json.dumps(list(report.mismatches), ensure_ascii=False),
                    1 if report.is_valid else 0,
                ),
            )
