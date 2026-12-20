"""Provedores de dados multi-fonte com fallback automático e validação cruzada.

Hierarquia empiricamente validada:
1. Caixa Oficial (servicebus2.caixa.gov.br) — Ground truth oficial para último concurso e consultas individuais.
2. LoteriasCaixa Bulk (loteriascaixa-api.herokuapp.com) — Carga histórica completa (~3100 concursos em ~1,2s).
3. Guidi API (api.guidi.dev.br) — Espelho fiel do schema oficial da Caixa (fallback individual).
4. LotoQuant (lotoquant.com.br/v1) — Fonte independente ultra-rápida para validação cruzada.
5. LotoGestão (lotogestao.com.br/dados-abertos) — Fallback secundário para carga histórica bulk (CC BY 4.0).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import httpx

from mega_quant.models import Draw, PrizeTier

DEFAULT_HEADERS = {
    "User-Agent": "MegaQuant/1.0 (+https://github.com/gasiso/Mega-Quant; statistical-research)",
    "Accept": "application/json, text/plain, */*",
}


def _parse_br_or_iso_date(raw: str | None) -> str:
    """Normaliza datas 'DD/MM/YYYY' ou 'YYYY-MM-DD' para ISO 'YYYY-MM-DD'."""
    if not raw:
        return ""
    raw = raw.strip()
    if len(raw) >= 10 and raw[4] == "-" and raw[7] == "-":
        return raw[:10]
    for fmt in ("%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(raw[:10], fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return raw


def classify_special_type(contest: int, draw_date_iso: str, is_special: bool) -> str:
    """Classifica o tipo do concurso com base nos metadados oficiais da Caixa."""
    if is_special:
        # Mega da Virada ocorre em 31/12 ou 01/01 (ex: concurso 2955 em 01/01/2026)
        if len(draw_date_iso) == 10:
            mm = int(draw_date_iso[5:7])
            dd = int(draw_date_iso[8:10])
            if (mm == 12 and dd >= 28) or (mm == 1 and dd <= 3):
                return "mega_da_virada"
        return "especial_comemorativo"
    if contest % 5 == 0:
        return "final_0_5"
    return "regular"


def _safe_float(val: Any) -> float:
    if val is None or val == "":
        return 0.0
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return 0.0


def _safe_int(val: Any) -> int:
    if val is None or val == "":
        return 0
    try:
        return int(val)
    except (ValueError, TypeError):
        return int(_safe_float(val))


def _parse_caixa_schema(payload: dict[str, Any], source: str) -> Draw:
    """Converte o schema JSON oficial da Caixa (usado também pela API Guidi) em Draw."""
    contest = _safe_int(payload["numero"])
    draw_date = _parse_br_or_iso_date(payload.get("dataApuracao"))
    nums = tuple(sorted(_safe_int(x) for x in payload["listaDezenas"]))
    raw_order = payload.get("dezenasSorteadasOrdemSorteio") or []
    draw_order = tuple(_safe_int(x) for x in raw_order if str(x).strip().isdigit())
    # Na API Caixa: indicadorConcursoEspecial == 2 significa concurso especial; 1 = regular
    ind_esp = _safe_int(payload.get("indicadorConcursoEspecial", 1))
    is_special = ind_esp == 2
    special_type = classify_special_type(contest, draw_date, is_special)

    tiers: list[PrizeTier] = []
    for item in payload.get("listaRateioPremio") or []:
        tiers.append(
            PrizeTier(
                tier=_safe_int(item.get("faixa")),
                description=str(item.get("descricaoFaixa", "")),
                winners=_safe_int(item.get("numeroDeGanhadores")),
                prize_value=_safe_float(item.get("valorPremio")),
            )
        )

    loc_parts = [p for p in [payload.get("localSorteio"), payload.get("nomeMunicipioUFSorteio")] if p]
    next_c = _safe_int(payload.get("numeroConcursoProximo")) or None

    return Draw(
        contest=contest,
        draw_date=draw_date,
        numbers=nums,
        draw_order=draw_order if len(draw_order) == 6 else nums,
        is_special=is_special,
        special_type=special_type,
        accumulated=bool(payload.get("acumulado", False)),
        revenue=_safe_float(payload.get("valorArrecadado")),
        next_contest=next_c,
        next_draw_date=_parse_br_or_iso_date(payload.get("dataProximoConcurso")) or None,
        estimated_next_prize=_safe_float(payload.get("valorEstimadoProximoConcurso")),
        accumulated_next_prize=_safe_float(payload.get("valorAcumuladoProximoConcurso")),
        accumulated_0_5=_safe_float(payload.get("valorAcumuladoConcurso_0_5")),
        accumulated_virada=_safe_float(payload.get("valorAcumuladoConcursoEspecial")),
        location=" - ".join(loc_parts),
        prize_tiers=tuple(sorted(tiers, key=lambda t: t.tier)),
        source=source,
    )


class LotteryProvider(ABC):
    """Interface abstrata de um provedor de dados da Mega-Sena."""

    name: str
    supports_bulk: bool = False

    def __init__(self, timeout: float = 15.0, max_retries: int = 2) -> None:
        self.timeout = timeout
        self.max_retries = max_retries

    def _get_json(self, url: str) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                with httpx.Client(
                    timeout=self.timeout,
                    headers=DEFAULT_HEADERS,
                    follow_redirects=True,
                ) as client:
                    resp = client.get(url)
                    resp.raise_for_status()
                    return resp.json()
            except Exception as exc:
                last_exc = exc
                if attempt < self.max_retries:
                    time.sleep(0.4 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

    @abstractmethod
    def fetch_latest(self) -> Draw:
        """Retorna o último concurso publicado."""

    @abstractmethod
    def fetch_draw(self, contest: int) -> Draw:
        """Retorna um concurso específico."""

    def fetch_all(self) -> list[Draw]:
        raise NotImplementedError(f"Provedor {self.name} não suporta carga bulk.")


class CaixaOfficialProvider(LotteryProvider):
    """API Oficial da Caixa Econômica Federal (fonte primária de verdade)."""

    name = "caixa_oficial"
    supports_bulk = False
    BASE_URL = "https://servicebus2.caixa.gov.br/portaldeloterias/api/megasena"

    def fetch_latest(self) -> Draw:
        payload = self._get_json(self.BASE_URL)
        return _parse_caixa_schema(payload, self.name)

    def fetch_draw(self, contest: int) -> Draw:
        payload = self._get_json(f"{self.BASE_URL}/{contest}")
        return _parse_caixa_schema(payload, self.name)


class GuidiProvider(LotteryProvider):
    """Espelho comunitário da API Caixa (api.guidi.dev.br) — fallback individual."""

    name = "guidi_api"
    supports_bulk = False
    BASE_URL = "https://api.guidi.dev.br/loteria/megasena"

    def fetch_latest(self) -> Draw:
        payload = self._get_json(f"{self.BASE_URL}/ultimo")
        return _parse_caixa_schema(payload, self.name)

    def fetch_draw(self, contest: int) -> Draw:
        payload = self._get_json(f"{self.BASE_URL}/{contest}")
        return _parse_caixa_schema(payload, self.name)


class LoteriasCaixaBulkProvider(LotteryProvider):
    """API LoteriasCaixa (Guto Alves) — carga histórica completa em 1 requisição."""

    name = "loteriascaixa_bulk"
    supports_bulk = True
    BASE_URL = "https://loteriascaixa-api.herokuapp.com/api/megasena"

    def _parse(self, payload: dict[str, Any]) -> Draw:
        contest = _safe_int(payload["concurso"])
        draw_date = _parse_br_or_iso_date(payload.get("data"))
        nums = tuple(sorted(_safe_int(x) for x in payload["dezenas"]))
        raw_order = payload.get("dezenasOrdemSorteio") or []
        draw_order = tuple(_safe_int(x) for x in raw_order if str(x).strip().isdigit())
        is_special = bool(payload.get("concursoEspecial", False))
        special_type = classify_special_type(contest, draw_date, is_special)

        tiers: list[PrizeTier] = []
        for item in payload.get("premiacoes") or []:
            tiers.append(
                PrizeTier(
                    tier=_safe_int(item.get("faixa")),
                    description=str(item.get("descricao", "")),
                    winners=_safe_int(item.get("ganhadores")),
                    prize_value=_safe_float(item.get("valorPremio")),
                )
            )

        return Draw(
            contest=contest,
            draw_date=draw_date,
            numbers=nums,
            draw_order=draw_order if len(draw_order) == 6 else nums,
            is_special=is_special,
            special_type=special_type,
            accumulated=bool(payload.get("acumulou", False)),
            revenue=_safe_float(payload.get("valorArrecadado")),
            next_contest=_safe_int(payload.get("proximoConcurso")) or None,
            next_draw_date=_parse_br_or_iso_date(payload.get("dataProximoConcurso")) or None,
            estimated_next_prize=_safe_float(payload.get("valorEstimadoProximoConcurso")),
            accumulated_next_prize=_safe_float(payload.get("valorAcumuladoProximoConcurso")),
            accumulated_0_5=_safe_float(payload.get("valorAcumuladoConcurso_0_5")),
            accumulated_virada=_safe_float(payload.get("valorAcumuladoConcursoEspecial")),
            location=str(payload.get("local") or ""),
            prize_tiers=tuple(sorted(tiers, key=lambda t: t.tier)),
            source=self.name,
        )

    def fetch_latest(self) -> Draw:
        return self._parse(self._get_json(f"{self.BASE_URL}/latest"))

    def fetch_draw(self, contest: int) -> Draw:
        return self._parse(self._get_json(f"{self.BASE_URL}/{contest}"))

    def fetch_all(self) -> list[Draw]:
        payload = self._get_json(self.BASE_URL)
        draws = [self._parse(item) for item in payload]
        draws.sort(key=lambda d: d.contest)
        return draws


class LotoQuantProvider(LotteryProvider):
    """API LotoQuant — fonte independente de baixa latência para validação cruzada."""

    name = "lotoquant"
    supports_bulk = False
    BASE_URL = "https://lotoquant.com.br/v1/resultados/megasena"

    def _parse(self, payload: dict[str, Any]) -> Draw:
        data = payload.get("dados", payload)
        contest = _safe_int(data["concurso"])
        draw_date = _parse_br_or_iso_date(data.get("data"))
        nums = tuple(sorted(_safe_int(x) for x in data["dezenas"]))
        is_special = bool(data.get("especial") or data.get("concurso_especial") or False)
        special_type = classify_special_type(contest, draw_date, is_special)

        tiers: list[PrizeTier] = []
        for idx, item in enumerate(data.get("premiacoes") or data.get("faixas") or [], start=1):
            tiers.append(
                PrizeTier(
                    tier=_safe_int(item.get("faixa") or idx),
                    description=str(item.get("descricao") or item.get("faixa_nome") or ""),
                    winners=_safe_int(item.get("ganhadores")),
                    prize_value=_safe_float(item.get("premio_reais") or (item.get("premio_centavos", 0) / 100.0)),
                )
            )

        est_centavos = data.get("premio_estimado_centavos")
        est_prize = float(est_centavos) / 100.0 if est_centavos is not None else _safe_float(data.get("premio_estimado"))

        return Draw(
            contest=contest,
            draw_date=draw_date,
            numbers=nums,
            draw_order=nums,
            is_special=is_special,
            special_type=special_type,
            accumulated=bool(data.get("acumulou", False)),
            revenue=_safe_float(data.get("arrecadacao_reais")),
            next_contest=_safe_int(data.get("proximo_concurso")) or None,
            next_draw_date=_parse_br_or_iso_date(data.get("proxima_data")) or None,
            estimated_next_prize=est_prize,
            prize_tiers=tuple(tiers),
            source=self.name,
        )

    def fetch_latest(self) -> Draw:
        return self._parse(self._get_json(self.BASE_URL))

    def fetch_draw(self, contest: int) -> Draw:
        return self._parse(self._get_json(f"{self.BASE_URL}/{contest}"))


class LotoGestaoBulkProvider(LotteryProvider):
    """LotoGestão Dados Abertos (CC BY 4.0) — fallback secundário de carga bulk."""

    name = "lotogestao_bulk"
    supports_bulk = True
    BULK_URL = "https://lotogestao.com.br/dados-abertos/mega-sena/completo.json"
    API_URL = "https://lotogestao.com.br/v1/mega-sena"

    def _parse_bulk_item(self, item: dict[str, Any]) -> Draw:
        contest = _safe_int(item["concurso"])
        draw_date = _parse_br_or_iso_date(item.get("data"))
        nums = tuple(sorted(_safe_int(x) for x in item["dezenas"]))
        raw_order = item.get("dezenas_ordem_sorteio") or []
        draw_order = tuple(_safe_int(x) for x in raw_order if str(x).strip().isdigit())
        is_special = str(item.get("classificacao", "regular")).lower() != "regular"
        special_type = classify_special_type(contest, draw_date, is_special)

        tiers: list[PrizeTier] = []
        for idx, p in enumerate(item.get("premiacoes") or [], start=1):
            tiers.append(
                PrizeTier(
                    tier=_safe_int(p.get("faixa") or idx),
                    description=str(p.get("descricao") or ""),
                    winners=_safe_int(p.get("ganhadores")),
                    prize_value=_safe_float(p.get("valor_reais") or p.get("valor_premio")),
                )
            )

        loc = " - ".join(x for x in [item.get("local"), item.get("cidade_uf")] if x)
        return Draw(
            contest=contest,
            draw_date=draw_date,
            numbers=nums,
            draw_order=draw_order if len(draw_order) == 6 else nums,
            is_special=is_special,
            special_type=special_type,
            accumulated=bool(item.get("acumulou", False)),
            revenue=_safe_float(item.get("arrecadacao_reais")),
            estimated_next_prize=_safe_float(item.get("estimativa_proximo_reais")),
            location=loc,
            prize_tiers=tuple(tiers),
            source=self.name,
        )

    def fetch_latest(self) -> Draw:
        payload = self._get_json(f"{self.API_URL}/ultimo")
        contest = _safe_int(payload["number"])
        draw_date = _parse_br_or_iso_date(payload.get("draw_date"))
        raw_nums = payload.get("numbers") or payload.get("dezenas") or []
        nums = tuple(sorted(_safe_int(x) for x in raw_nums))
        return Draw(
            contest=contest,
            draw_date=draw_date,
            numbers=nums,
            draw_order=nums,
            is_special=bool(payload.get("is_special", False)),
            special_type=classify_special_type(contest, draw_date, bool(payload.get("is_special", False))),
            accumulated=bool(payload.get("accumulated", False)),
            revenue=_safe_float(payload.get("revenue")),
            source=self.name,
        )

    def fetch_draw(self, contest: int) -> Draw:
        payload = self._get_json(f"{self.API_URL}/concurso/{contest}")
        draw_date = _parse_br_or_iso_date(payload.get("draw_date"))
        raw_nums = payload.get("numbers") or payload.get("dezenas") or []
        nums = tuple(sorted(_safe_int(x) for x in raw_nums))
        return Draw(
            contest=contest,
            draw_date=draw_date,
            numbers=nums,
            draw_order=nums,
            is_special=bool(payload.get("is_special", False)),
            special_type=classify_special_type(contest, draw_date, bool(payload.get("is_special", False))),
            accumulated=bool(payload.get("accumulated", False)),
            revenue=_safe_float(payload.get("revenue")),
            source=self.name,
        )

    def fetch_all(self) -> list[Draw]:
        payload = self._get_json(self.BULK_URL)
        draws = [self._parse_bulk_item(item) for item in payload]
        draws.sort(key=lambda d: d.contest)
        return draws
