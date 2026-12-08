"""Orakel-Test zelltransmission-demo: das Godunov-CTM gegen einen anderen Rechenweg.

Orakel (ORACLE-PLAYBOOK §2, „geschlossene Formel / zweites Verfahren“): der Godunov-Fluss einer konkaven Flussfunktion hat die Min-Max-Form
F(a, b) = min f über [a, b] für a <= b und max f über [b, a] für a > b. Für konkaves f liegt das Minimum an einem Rand und das Maximum am Rand oder bei rho_c,
das Orakel prüft also nur drei Kandidaten und kennt weder „Senden“ noch „Empfangen“ des Kerns. Mit einer Kapazitätsgrenze je Zelle gilt min(F, cap_i, cap_j).
Das Orakel rechnet ganze Läufe (Schritt für Schritt, eigene Flussbildung, eigene Randbehandlung) und vergleicht alle Zellen mit `ztm_ctm.lauf`.
Zweites Orakel: die exakte Riemann-Lösung aus `ztm_riemann` (Rankine-Hugoniot, Fächer, Kontakte), unabhängig vom Verfahren: der Fehler muss bei Verdopplung von N fallen.
Das Orakel wurde vorher an Handbeispielen geprüft (test_orakel_handbeispiel)."""

import numpy as np
import pytest

import ztm_ctm as K
import ztm_measure as M
import ztm_riemann as R
from ztm_rng import SplitMix64

DIAGRAMME = {"dreieck": K.dreieck(), "greenshields": K.greenshields()}


def f(fd, r):
    """Flussfunktion nur aus den Parametern, ohne `fd.q` des Kerns."""
    if fd.art == "dreieck":
        return min(fd.vf * r, fd.w * (fd.rho_j - r))
    return fd.vf * r * (1.0 - r / fd.rho_j)


def rho_krit(fd):
    return fd.w * fd.rho_j / (fd.vf + fd.w) if fd.art == "dreieck" else fd.rho_j / 2.0


def godunov_min_max(fd, a, b):
    """Godunov-Fluss zwischen linker Dichte a und rechter Dichte b (konkaves f): Kandidaten Rand und rho_c."""
    rc = rho_krit(fd)
    if a <= b:
        return min(f(fd, a), f(fd, b))
    kandidaten = [a, b] + ([rc] if b <= rc <= a else [])
    return max(f(fd, r) for r in kandidaten)


def lauf_orakel(fd, rho0, lam, schritte, cap=None, links=None, rechts=None, ring=False):
    rho = [float(v) for v in rho0]
    n = len(rho)
    cap = [float("inf")] * n if cap is None else list(cap)
    for _ in range(schritte):
        fl = [0.0] * (n + 1)
        for i in range(1, n):
            fl[i] = min(godunov_min_max(fd, rho[i - 1], rho[i]), cap[i - 1], cap[i])
        if ring:
            fl[0] = fl[n] = min(godunov_min_max(fd, rho[-1], rho[0]), cap[-1], cap[0])
        else:
            a = rho[0] if links is None else links            # Geisterzelle links: wiederholte Randzelle oder fester Wert
            b = rho[-1] if rechts is None else rechts
            fl[0] = min(godunov_min_max(fd, a, rho[0]), cap[0])
            fl[n] = min(godunov_min_max(fd, rho[-1], b), cap[-1])
        rho = [rho[i] - lam * (fl[i + 1] - fl[i]) for i in range(n)]
    return np.array(rho)


def test_orakel_handbeispiel():
    """Das Orakel an Handwerten (Dreieck, v_f 100, w 20, rho_j 150): F(15, 105) = min(1500, 900) = 900, F(105, 15) = max bis rho_c = 2500, F(105, 60) = q(60) = 1800 (im Stau zählt der Zustand mit der kleineren Dichte), F(15, 15) = 1500."""
    fd = DIAGRAMME["dreieck"]
    assert godunov_min_max(fd, 15.0, 105.0) == pytest.approx(900.0)
    assert godunov_min_max(fd, 105.0, 15.0) == pytest.approx(2500.0)
    assert godunov_min_max(fd, 105.0, 60.0) == pytest.approx(1800.0)
    assert godunov_min_max(fd, 15.0, 15.0) == pytest.approx(1500.0)
    gs = DIAGRAMME["greenshields"]
    assert godunov_min_max(gs, 150.0, 0.0) == pytest.approx(3750.0)       # Fächer über rho_c = 75: Kapazität


@pytest.mark.parametrize("name", list(DIAGRAMME))
def test_ctm_lauf_stimmt_mit_dem_min_max_orakel_ueberein(name):
    fd = DIAGRAMME[name]
    rng = SplitMix64(31337 if name == "dreieck" else 31338)
    for k in range(40):
        n = 2 + int(rng.random() * 14)                                      # 2 bis 15 Zellen, auch der Randfall n = 2
        rho0 = [rng.random() * fd.rho_j if rng.random() > 0.15 else (0.0 if rng.random() < 0.5 else fd.rho_j) for _ in range(n)]
        c = 0.2 + 0.8 * rng.random()
        lam = c / fd.vf
        cap = [fd.q_max if rng.random() < 0.7 else (0.3 + 0.7 * rng.random()) * fd.q_max for _ in range(n)] if k % 2 else None
        links = rng.random() * fd.rho_j if k % 3 == 0 else None
        rechts = rng.random() * fd.rho_j if k % 4 == 0 else None
        ring = k % 5 == 0
        erwartet = lauf_orakel(fd, rho0, lam, 25, cap, links, rechts, ring)
        gemessen = K.lauf(fd, rho0, 1.0, lam, 25, q_cap=None if cap is None else np.array(cap), links=links, rechts=rechts, periodisch=ring).rho
        assert gemessen == pytest.approx(erwartet, abs=1e-9), (name, k)


def test_ctm_gegen_exakte_loesung_fehler_faellt_bei_doppelter_zellzahl():
    """Je Wellenart (Stoß, Fächer, Kontakt, Auflösung): der L1-Fehler gegen die exakte Riemann-Lösung ist bei 2 N kleiner als bei N (Mittel über 4 Lagen der Sprungstelle)."""
    faelle = [("dreieck", 15.0, 105.0), ("dreieck", 105.0, 15.0), ("dreieck", 20.0, 5.0), ("greenshields", 60.0, 130.0), ("greenshields", 120.0, 30.0)]
    for name, rl, rr in faelle:
        fd = DIAGRAMME[name]
        e = [M.l1_fehler(fd, rl, rr, n, 0.9, 4)[0] for n in (200, 400, 800)]
        assert e[0] > e[1] > e[2] > 0, (name, rl, rr, e)


def test_stoss_liegt_bei_der_rankine_hugoniot_lage():
    """Die Front des CTM-Stoßes (halber Pegel) liegt nach T bei x0 + s T, auf eine Zellbreite genau; s aus der Flussfunktion allein: s = (f(rr) - f(rl)) / (rr - rl)."""
    for name, rl, rr in (("dreieck", 15.0, 105.0), ("greenshields", 60.0, 130.0), ("greenshields", 20.0, 100.0)):
        fd = DIAGRAMME[name]
        n = 800
        dx = M.GEBIET_KM / n
        schritte, dt, _ = K.zeitschritt(fd, dx, M.ENDZEIT_H, 0.9)
        lauf = K.lauf(fd, K.anfangsmittel(rl, rr, M.SPRUNG_KM, M.GEBIET_KM, n), dx, dt, schritte)
        s = (f(fd, rr) - f(fd, rl)) / (rr - rl)
        front = K.front_kreuzung(lauf.rho, dx, 0.5 * (rl + rr))
        assert front == pytest.approx(M.SPRUNG_KM + s * M.ENDZEIT_H, abs=2 * dx), name


def test_fluss_orakel_gegen_riemann_stueck():
    """Die exakte Lösung (Riemann-Modul) und das Orakel sind in der Dichte-an-der-Kante einig: der Fluss an x = x0 ist F(rl, rr)."""
    rng = SplitMix64(99)
    for name, fd in DIAGRAMME.items():
        for _ in range(60):
            rl, rr = rng.random() * fd.rho_j, rng.random() * fd.rho_j
            rho_kante = float(R.dichte(fd, rl, rr, np.array([10.0]), 10.0, 0.05)[0])
            assert f(fd, rho_kante) == pytest.approx(godunov_min_max(fd, rl, rr), rel=1e-9, abs=1e-9), (name, rl, rr)
