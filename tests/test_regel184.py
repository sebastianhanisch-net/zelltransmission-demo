"""Regel 184 und CTM (ztm_regel184.py): Handbeispiel F, Aufzählung aller Zustände. Orakel: Wolfram-Tabelle und die Formel c_{i-1}(1 - c_i) + c_i c_{i+1}; eigene Bruchfassung."""

from fractions import Fraction as Fr

import pytest

import ztm_regel184 as G


def _god_bruch(c):
    """Godunov-CTM zum Diagramm min(rho, 1 - rho) in Brüchen, eigene Fassung (ohne numpy, ohne ztm_ctm)."""
    n, halb = len(c), Fr(1, 2)

    def q(r):
        return min(r, 1 - r)

    y = [min(q(min(Fr(c[i]), halb)), q(max(Fr(c[(i + 1) % n]), halb))) for i in range(n)]
    return tuple(Fr(c[i]) + y[i - 1] - y[i] for i in range(n))


def test_wolfram_nummer_ist_184():
    assert G.wolfram_nummer() == 184


def test_formel_und_tabelle_stimmen_ueberein_und_erhalten_die_fahrzeugzahl():
    for n in range(3, 11):
        for m in range(1 << n):
            c = G.zustand(n, m)
            formel = tuple(c[i - 1] * (1 - c[i]) + c[i] * c[(i + 1) % n] for i in range(n))
            assert G.regel184(c) == formel
            assert sum(formel) == sum(c)


@pytest.mark.parametrize("n", range(3, 11))
def test_daganzo_form_mit_q_gleich_n_ist_regel_184_in_allen_zustaenden(n):
    for m in range(1 << n):
        c = G.zustand(n, m)
        assert G.daganzo(c, 1) == G.regel184(c), c


@pytest.mark.parametrize("n", range(3, 11))
def test_daganzo_form_mit_q_gleich_n_halbe_ist_das_godunov_ctm(n):
    for m in range(1 << n):
        c = G.zustand(n, m)
        halb = G.daganzo(tuple(Fr(x) for x in c), Fr(1, 2))
        assert halb == _god_bruch(c), c                      # gegen die eigene Bruchfassung
        assert tuple(Fr(x) for x in halb) == G.godunov(c), c  # gegen den numpy-Kern


def test_godunov_weicht_in_allen_zustaenden_ausser_leer_und_voll_ab_handwerte_6_62_1022():
    for n in range(3, 11):
        anders, alle = G.abweichungen(n, G.godunov)
        assert (anders, alle) == ((1 << n) - 2, 1 << n)
    assert [G.abweichungen(n, G.godunov)[0] for n in (3, 6, 10)] == [6, 62, 1022]
    for n in (3, 6):
        assert G.godunov((0,) * n) == (0,) * n and G.godunov((1,) * n) == (1,) * n   # leer und voll stimmen überein


def test_ein_fahrzeug_bewegt_sich_bei_regel_184_und_wird_im_godunov_ctm_geteilt():
    assert G.regel184((1, 0, 0, 0, 0)) == (0, 1, 0, 0, 0)
    assert G.godunov((1, 0, 0, 0, 0)) == (Fr(1, 2), Fr(1, 2), 0, 0, 0)
    spalten = G.vergleich_je_zustand((1, 0, 0, 0, 0))
    assert spalten["Daganzo-Form, Q = N/2"] == spalten["Godunov-CTM"] != spalten["Regel 184"]
    assert spalten["Daganzo-Form, Q = N"] == spalten["Regel 184"]


def test_godunov_erhaelt_die_fahrzeugzahl_auch_mit_bruchwerten():
    c = (1, 1, 0, 1, 0, 0, 1)
    for _ in range(20):
        c = G.godunov(c)
        assert sum(c) == 4 and all(0 <= x <= 1 for x in c)


def test_randfaelle_ring_aus_drei_zellen_und_unterschiedliche_fassungen():
    assert G.regel184((1, 1, 1)) == (1, 1, 1) and G.regel184((0, 0, 0)) == (0, 0, 0)
    assert G.daganzo((1, 1, 0), 1) == G.regel184((1, 1, 0)) == (1, 0, 1)
    assert G.daganzo((2, 0, 0), 2, fassung=2) == (0, 2, 0)   # mit Fassungsvermögen 2 und Q = 2 gibt es keine Teilung
