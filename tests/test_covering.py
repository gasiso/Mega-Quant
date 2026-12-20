"""Testes de fechamento combinatório (Covering Designs) e limite de Schönheim."""

from __future__ import annotations

from mega_quant.engine.covering import build_covering_wheel, schonheim_lower_bound


def test_schonheim_lower_bound_known_values() -> None:
    # C(7, 6, 4) -> ceil(7/6 * ceil(6/5 * ceil(5/4 * ceil(4/3)))) = ceil(7/6 * ceil(6/5 * 3)) = ceil(7/6 * 4) = 5
    # Verificando fórmula padrão de Schönheim passo a passo:
    # i=3: ceil(4/3 * 1) = 2
    # i=2: ceil(5/4 * 2) = 3
    # i=1: ceil(6/5 * 3) = 4
    # i=0: ceil(7/6 * 4) = 5
    assert schonheim_lower_bound(7, 6, 4) == 5
    # C(6, 6, 4) = 1
    assert schonheim_lower_bound(6, 6, 4) == 1
    # C(8, 6, 4) = ceil(8/6 * ceil(7/5 * ceil(6/4 * ceil(5/3)))) = 7
    assert schonheim_lower_bound(8, 6, 4) == 7
    # C(10, 6, 4) = ceil(10/6 * ceil(9/5 * ceil(8/4 * ceil(7/3)))) = 19
    assert schonheim_lower_bound(10, 6, 4) == 19


def test_covering_wheel_achieves_high_conditional_coverage() -> None:
    pool = [4, 14, 22, 33, 37, 41, 46, 51, 55, 59]  # v = 10
    games, summary = build_covering_wheel(pool=pool, num_games=14, numbers_per_game=6, target_t=4, seed=42)

    assert len(games) == 14
    assert len(set(games)) == 14
    for g in games:
        assert len(g) == 6
        assert set(g).issubset(set(pool))

    # Se 6 dezenas sorteadas estiverem no universo de 10, 14 jogos bem cobertos garantem ~100% de Quadra!
    g6 = summary["conditional_guarantees"]["se_6_no_universo"]
    assert g6["exato"] is True
    assert g6["prob_quadra_ou_mais"] >= 0.99
    assert summary["schonheim_bound_t4"] == 19
