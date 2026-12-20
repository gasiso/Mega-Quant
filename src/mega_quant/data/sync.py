"""Orquestrador de sincronização automática, bootstrap histórico e validação cruzada multi-fonte."""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from mega_quant.data.providers import (
    CaixaOfficialProvider,
    GuidiProvider,
    LoteriasCaixaBulkProvider,
    LotoGestaoBulkProvider,
    LotoQuantProvider,
    LotteryProvider,
)
from mega_quant.data.repository import MegaQuantRepository
from mega_quant.models import Draw, IntegrityReport, SyncResult


class SyncService:
    """Mantém a base histórica local sincronizada, completa e validada contra fontes independentes."""

    def __init__(
        self,
        repo: MegaQuantRepository,
        primary_providers: list[LotteryProvider] | None = None,
        bulk_providers: list[LotteryProvider] | None = None,
        cross_check_providers: list[LotteryProvider] | None = None,
    ) -> None:
        self.repo = repo
        self.primary_providers = primary_providers or [
            CaixaOfficialProvider(),
            GuidiProvider(),
            LotoQuantProvider(),
        ]
        self.bulk_providers = bulk_providers or [
            LoteriasCaixaBulkProvider(),
            LotoGestaoBulkProvider(),
        ]
        self.cross_check_providers = cross_check_providers or [
            LotoQuantProvider(),
            GuidiProvider(),
        ]

    def _fetch_latest_with_fallback(self) -> tuple[Draw, LotteryProvider]:
        errors: list[str] = []
        for provider in self.primary_providers:
            try:
                return provider.fetch_latest(), provider
            except Exception as exc:
                errors.append(f"{provider.name}: {exc}")
        raise RuntimeError("Falha em todos os provedores ao buscar último concurso: " + "; ".join(errors))

    def _fetch_draw_with_fallback(self, contest: int, preferred: LotteryProvider | None = None) -> Draw:
        order = ([preferred] if preferred else []) + [
            p for p in self.primary_providers if p is not preferred
        ]
        errors: list[str] = []
        for provider in order:
            try:
                return provider.fetch_draw(contest)
            except Exception as exc:
                errors.append(f"{provider.name}: {exc}")
        raise RuntimeError(f"Não foi possível obter o concurso {contest}: " + "; ".join(errors))

    def _fetch_many_parallel(
        self, contests: list[int], preferred: LotteryProvider | None = None, max_workers: int = 6
    ) -> tuple[list[Draw], list[str]]:
        draws: list[Draw] = []
        warnings: list[str] = []
        if not contests:
            return draws, warnings
        with ThreadPoolExecutor(max_workers=min(max_workers, len(contests))) as pool:
            futures = {
                pool.submit(self._fetch_draw_with_fallback, c, preferred): c for c in contests
            }
            for fut in as_completed(futures):
                c = futures[fut]
                try:
                    draws.append(fut.result())
                except Exception as exc:
                    warnings.append(f"Concurso {c} indisponível: {exc}")
        draws.sort(key=lambda d: d.contest)
        return draws, warnings

    def sync(self, force_refresh_latest: bool = True) -> SyncResult:
        """Executa bootstrap (se banco vazio) ou sincronização incremental com a fonte oficial."""
        t0 = time.perf_counter()
        warnings: list[str] = []
        new_added = 0
        status = "up_to_date"
        primary_source = "local_cache"

        local_count = self.repo.get_draw_count()

        # 1. Bootstrap inicial rápido se banco estiver vazio ou muito incompleto
        if local_count < 100:
            bootstrapped = False
            for bulk_provider in self.bulk_providers:
                try:
                    bulk_draws = bulk_provider.fetch_all()
                    if bulk_draws:
                        new_added += self.repo.upsert_draws(bulk_draws)
                        primary_source = bulk_provider.name
                        status = "bootstrapped"
                        bootstrapped = True
                        break
                except Exception as exc:
                    warnings.append(f"Bulk {bulk_provider.name} falhou: {exc}")
            if not bootstrapped:
                warnings.append("Nenhum provedor bulk respondeu; tentando sincronização direta.")

        # 2. Consulta o último concurso oficial na Caixa (com fallback automático)
        try:
            latest_remote, active_provider = self._fetch_latest_with_fallback()
            primary_source = active_provider.name
        except Exception as exc:
            latest_local = self.repo.get_latest_draw()
            if latest_local is None:
                raise RuntimeError(
                    "Sem conexão com APIs e sem base histórica local disponível."
                ) from exc
            warnings.append(f"Modo offline (cache local usado): {exc}")
            elapsed = time.perf_counter() - t0
            self.repo.log_sync(
                status="offline_cache",
                primary_source="local_cache",
                total_draws=self.repo.get_draw_count(),
                new_draws_added=0,
                latest_contest=latest_local.contest,
                elapsed_seconds=elapsed,
                warnings=tuple(warnings),
            )
            return SyncResult(
                status="offline_cache",
                primary_source="local_cache",
                total_draws=self.repo.get_draw_count(),
                new_draws_added=0,
                latest_contest=latest_local.contest,
                latest_date=latest_local.draw_date,
                next_contest=latest_local.next_contest,
                next_draw_date=latest_local.next_draw_date,
                estimated_next_prize=latest_local.estimated_next_prize,
                elapsed_seconds=elapsed,
                warnings=tuple(warnings),
            )

        # Sempre grava/atualiza o último concurso oficial (contém estimativa do próximo concurso)
        local_latest = self.repo.get_latest_draw()
        local_max = local_latest.contest if local_latest else 0

        if force_refresh_latest or local_max < latest_remote.contest:
            added_latest = self.repo.upsert_draws([latest_remote])
            new_added += added_latest
            if added_latest > 0 and status != "bootstrapped":
                status = "updated"

        # 3. Preenche delta entre local_max e latest_remote.contest + eventuais buracos internos
        missing = self.repo.get_missing_contests()
        if local_max > 0 and latest_remote.contest > local_max + 1:
            delta = list(range(local_max + 1, latest_remote.contest))
            missing = sorted(set(missing) | set(delta))

        # Limite prudente de segurança para evitar varredura gigante acidental caso bulk falhe totalmente
        if missing:
            to_fetch = missing[-60:] if len(missing) > 60 else missing
            if len(missing) > 60:
                warnings.append(
                    f"Detectados {len(missing)} concursos ausentes; buscando os 60 mais recentes."
                )
            fetched, fetch_warnings = self._fetch_many_parallel(to_fetch, preferred=active_provider)
            warnings.extend(fetch_warnings)
            if fetched:
                added = self.repo.upsert_draws(fetched)
                new_added += added
                if status != "bootstrapped":
                    status = "updated"

        final_latest = self.repo.get_latest_draw() or latest_remote
        total_draws = self.repo.get_draw_count()
        elapsed = time.perf_counter() - t0

        self.repo.log_sync(
            status=status,
            primary_source=primary_source,
            total_draws=total_draws,
            new_draws_added=new_added,
            latest_contest=final_latest.contest,
            elapsed_seconds=elapsed,
            warnings=tuple(warnings),
        )

        return SyncResult(
            status=status,
            primary_source=primary_source,
            total_draws=total_draws,
            new_draws_added=new_added,
            latest_contest=final_latest.contest,
            latest_date=final_latest.draw_date,
            next_contest=final_latest.next_contest,
            next_draw_date=final_latest.next_draw_date,
            estimated_next_prize=final_latest.estimated_next_prize,
            elapsed_seconds=elapsed,
            warnings=tuple(warnings),
        )

    def cross_validate(self, sample_size: int = 5, seed: int = 42) -> IntegrityReport:
        """Valida a integridade da base local comparando concursos contra fontes independentes."""
        draws = self.repo.get_all_draws()
        now_iso = datetime.now(timezone.utc).isoformat()
        if not draws:
            report = IntegrityReport(
                checked_at=now_iso,
                local_count=0,
                min_contest=0,
                max_contest=0,
                missing_contests=(),
                cross_check_sources=(),
                sample_contests_checked=(),
                mismatches=("Base local vazia.",),
                is_valid=False,
            )
            self.repo.log_integrity(report)
            return report

        missing = tuple(self.repo.get_missing_contests())
        min_c = draws[0].contest
        max_c = draws[-1].contest
        by_contest = {d.contest: d for d in draws}

        # Sempre verifica concurso 1, último concurso, última Mega da Virada e amostra aleatória
        must_check = [min_c, max_c]
        viradas = [d.contest for d in draws if d.special_type == "mega_da_virada"]
        if viradas:
            must_check.append(viradas[-1])

        rng = random.Random(seed)
        pool_contests = [d.contest for d in draws if d.contest not in must_check]
        extra_n = max(0, sample_size - len(must_check))
        extra = rng.sample(pool_contests, k=min(extra_n, len(pool_contests)))
        sample_contests = tuple(sorted(set(must_check + extra)))

        mismatches: list[str] = []
        used_sources: list[str] = []

        # Valida contra Caixa Oficial + fontes independentes (usa fallback automático entre cross_check_providers)
        primary_validator = self.primary_providers[0]
        validators: list[LotteryProvider] = [primary_validator]
        for candidate in self.cross_check_providers:
            try:
                candidate.fetch_draw(sample_contests[-1])
                validators.append(candidate)
                break
            except Exception:
                continue

        for provider in validators:
            provider_responded = False
            for contest in sample_contests:
                local_draw = by_contest[contest]
                try:
                    remote = provider.fetch_draw(contest)
                    provider_responded = True
                    if remote.numbers != local_draw.numbers:
                        mismatches.append(
                            f"Concurso {contest} ({provider.name}): local={local_draw.numbers} != remoto={remote.numbers}"
                        )
                except Exception as exc:
                    # Registra aviso apenas se nenhuma outra fonte validar, sem quebrar por 1 timeout pontual
                    if provider is self.primary_providers[0]:
                        mismatches.append(f"Concurso {contest} falhou na validação ({provider.name}): {exc}")
            if provider_responded:
                used_sources.append(provider.name)

        is_valid = len(missing) == 0 and len(mismatches) == 0 and len(used_sources) >= 1
        report = IntegrityReport(
            checked_at=now_iso,
            local_count=len(draws),
            min_contest=min_c,
            max_contest=max_c,
            missing_contests=missing,
            cross_check_sources=tuple(used_sources),
            sample_contests_checked=sample_contests,
            mismatches=tuple(mismatches),
            is_valid=is_valid,
        )
        self.repo.log_integrity(report)
        return report
