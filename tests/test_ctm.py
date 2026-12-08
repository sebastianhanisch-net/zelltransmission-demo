"""CTM-Kern (ztm_ctm.py): Handrechnungen des Plans (Handbeispiele A, D, E, G, I, J), Orakel in Bruchrechnung, Erhaltung und Eigenschaften.

Das Orakel rechnet das Godunov-Verfahren in `fractions.Fraction` mit einer eigenen, getrennt geschriebenen Fassung (keine numpy-Funktion, kein Import
aus dem Kern): stimmen beide überein, ist weder die Formel noch die Indizierung zufällig richtig."""

import itertools
from fractions import Fraction as Fr

import numpy as np
import pytest

import ztm_ctm as K
from ztm_rng import SplitMix64


# ------------------------------------------------------------------ Bruch-Orakel (eigene Fassung, nur Standardbibliothek)
def q_bruch(art, vf, w, rj, r):
    if art == "dreieck":
        return min(vf * r, w * (rj - r))
    return vf * r * (1 - r / rj)


def rc_bruch(art, vf, w, rj):
    return w * rj / (vf + w) if art == "dreieck" else rj / 2


def schritt_bruch(art, vf, w, rj, rho, c, links=None, rechts=None, zufluss=None, ring=False, cap=None):
    """Ein Godunov-Schritt in Brüchen; c = v_f dt / dx, also dt/dx = c / v_f."""
    rc = rc_bruch(art, vf, w, rj)
    n = len(rho)
    kap = [None] * n if cap is None else cap

    def klemme(wert, i):
        return wert if kap[i] is None else min(wert, kap[i])

    send = [klemme(q_bruch(art, vf, w, rj, min(r, rc)), i) for i, r in enumerate(rho)]
    empf = [klemme(q_bruch(art, vf, w, rj, max(r, rc)), i) for i, r in enumerate(rho)]
    f = [None] * (n + 1)
    for i in range(1, n):
        f[i] = min(send[i - 1], empf[i])
    if ring:
        f[0] = f[n] = min(send[n - 1], empf[0])
    else:
        if zufluss is not None:
            f[0] = min(zufluss, empf[0])
        elif links is None:
            f[0] = min(send[0], empf[0])
        else:
            f[0] = min(q_bruch(art, vf, w, rj, min(links, rc)), empf[0])
        if rechts is None:
            f[n] = min(send[-1], empf[-1])
        else:
            f[n] = min(send[-1], q_bruch(art, vf, w, rj, max(rechts, rc)))
    lam = c / vf
    return [rho[i] - lam * (f[i + 1] - f[i]) for i in range(n)], f


FD = K.dreieck()
LAM_C1 = 1 / 100  # dt/dx bei C = 1 (v_f = 100)


# ------------------------------------------------------------------ Handbeispiel A: Diagramme
def test_diagramme_handwerte():
    assert (FD.rho_c, FD.q_max) == (25.0, 2500.0)
    assert (float(FD.q(15.0)), float(FD.q(105.0)), float(FD.q(0.0)), float(FD.q(150.0))) == (1500.0, 900.0, 0.0, 0.0)
    g = K.greenshields()
    assert (g.rho_c, g.q_max) == (75.0, 3750.0)
    assert (float(g.q(30.0)), float(g.q(60.0)), float(g.q(130.0))) == (2400.0, 3600.0, pytest.approx(5200 / 3))


def test_kapazitaet_ist_das_maximum_auf_feinem_gitter_zweites_verfahren():
    gitter = np.arange(0, 150.0001, 0.25)
    for fd, (rho_c, q_max) in ((FD, (25.0, 2500.0)), (K.greenshields(), (75.0, 3750.0))):
        q = fd.q(gitter)
        assert gitter[int(np.argmax(q))] == pytest.approx(rho_c) and q.max() == pytest.approx(q_max)
        assert fd.senden(gitter).max() == pytest.approx(q_max)          # Senden wächst bis zur Kapazität
        assert fd.empfangen(gitter).max() == pytest.approx(q_max)       # Empfangen fällt von der Kapazität


# ------------------------------------------------------------------ Handbeispiel D: ein CTM-Schritt von Hand
def test_handbeispiel_d_zwei_schritte():
    rho, f = K.schritt(FD, [10, 10, 60, 60, 10], LAM_C1)
    assert list(f) == [1000, 1000, 1000, 1800, 2500, 1000]
    assert list(rho) == [10, 10, 52, 53, 25]
    assert rho.sum() == 150.0
    rho2, f2 = K.schritt(FD, rho, LAM_C1)
    assert list(f2) == [1000, 1000, 1000, 1940, 2500, 2500]
    assert rho2 == pytest.approx([10, 10, 213 / 5, 237 / 5, 25])
    assert rho2.sum() == pytest.approx(135.0)  # 150 + dt/dx (Zufluss 1000 - Abfluss 2500) = 150 - 15


# ------------------------------------------------------------------ Handbeispiel E: negative Dichte ab C = 4/3
def test_handbeispiel_e_negative_dichte_ab_c_vier_drittel():
    for c, erwartet in ((1.0, 5.0), (0.5, 12.5), (1.5, -2.5)):
        neu, _ = K.schritt(FD, [5, 20, 20], c / 100, links=5, rechts=20)
        assert neu[1] == pytest.approx(erwartet), c
    for k in range(1, 134):
        assert K.schritt(FD, [5, 20, 20], k / 100 / 100, links=5, rechts=20)[0][1] >= -1e-12
    assert K.schritt(FD, [5, 20, 20], 1.34 / 100, links=5, rechts=20)[0][1] < 0


@pytest.mark.parametrize("vf, w, c_schwelle", [(100.0, 20.0, 1.0), (100.0, 100.0, 1.0), (60.0, 100.0, 0.6), (60.0, 150.0, 0.4)])
def test_zeitschrittschwelle_cstern_gegen_zufallstripel(vf, w, c_schwelle):
    """Eine Zeitebene auf einem langen Zufallsprofil prüft jede Zelle als Tripel (links, Mitte, rechts) in einem Zug."""
    fd = K.dreieck(vf, w, 150.0)
    assert K.cfl_schwelle(fd) == pytest.approx(c_schwelle)
    rng = SplitMix64(4242)
    rho = np.array([rng.random() * 150 for _ in range(30000)])
    rho[rng.below(30000)] = 0.0
    rho[::9] = np.where(np.arange(0, 30000, 9) % 2 == 0, 0.0, 150.0)  # Randwerte 0 und rho_j gezielt einmischen
    for c in (0.3 * c_schwelle, 0.7 * c_schwelle, c_schwelle * 0.999, c_schwelle):
        neu, _ = K.schritt(fd, rho, c / fd.vf)
        assert neu.min() >= -1e-9 and neu.max() <= 150 + 1e-9, (c, neu.min(), neu.max())
    neu, _ = K.schritt(fd, rho, 1.03 * c_schwelle / fd.vf)
    assert neu.min() < -1e-6 or neu.max() > 150 + 1e-6


def test_aufzaehlung_aller_tripel_bei_c_eins_und_knapp_darueber():
    werte = [Fr(5 * k) for k in range(31)]
    for c, verletzt in ((Fr(1), False), (Fr(101, 100), True)):
        gefunden = False
        for a, b, d in itertools.product(werte, repeat=3):
            neu, _ = schritt_bruch("dreieck", Fr(100), Fr(20), Fr(150), [a, b, d], c, links=a, rechts=d)
            if neu[1] < 0 or neu[1] > 150:
                gefunden = True
                break
        assert gefunden == verletzt, c


# ------------------------------------------------------------------ Handbeispiel G: Verschiebung bei C = 1, Verschmieren bei C = 1/2
def test_handbeispiel_g_verschiebung_und_verschmieren():
    rho = np.array([20.0] * 10 + [5.0] * 20)
    cur = rho
    for k in range(1, 11):
        cur, _ = K.schritt(FD, cur, LAM_C1, links=20, rechts=5)
        assert list(cur) == [20.0] * (10 + k) + [5.0] * (20 - k)
    cur, _ = K.schritt(FD, rho, LAM_C1 / 2, links=20, rechts=5)
    assert list(cur[9:12]) == [20.0, 12.5, 5.0]
    cur, _ = K.schritt(FD, cur, LAM_C1 / 2, links=20, rechts=5)
    assert list(cur[9:13]) == [20.0, 65 / 4, 35 / 4, 5.0]


# ------------------------------------------------------------------ Handbeispiel J: Ring
def test_handbeispiel_j_ring_summe_bleibt_exakt():
    rho = [Fr(k * 11 % 150) for k in range(12)]
    cur = np.array([float(x) for x in rho])
    for _ in range(40):
        cur, _ = K.schritt(FD, cur, 0.5 / 100, periodisch=True)
        assert cur.sum() == pytest.approx(sum(rho), abs=1e-9)
        assert cur.min() >= 0 and cur.max() <= 150


# ------------------------------------------------------------------ Orakel: Bruchrechnung gegen numpy
@pytest.mark.parametrize("art", ["dreieck", "greenshields"])
def test_orakel_bruchrechnung_gleicht_dem_kern_auf_zufallsprofilen(art):
    vf, w, rj = Fr(100), Fr(20), Fr(150)
    fd = K.dreieck(100, 20, 150) if art == "dreieck" else K.greenshields(100, 150)
    w_eff = w if art == "dreieck" else vf
    rng = SplitMix64(77)
    for fall in range(60):
        n = 3 + rng.below(8)
        rho_b = [Fr(rng.below(601), 4) for _ in range(n)]  # Vielfache von 1/4 in [0, 150]
        c = Fr(1 + rng.below(20), 20)                       # 0,05 ... 1
        kap = None
        if fall % 3 == 0:
            kap = [Fr(1500 + 100 * rng.below(8)) if rng.below(3) == 0 else None for _ in range(n)]
        arg = {}
        if fall % 4 == 1:
            arg = dict(links=Fr(rng.below(601), 4), rechts=Fr(rng.below(601), 4))
        elif fall % 4 == 2:
            arg = dict(zufluss=Fr(rng.below(2501)))
        elif fall % 4 == 3:
            arg = dict(ring=True)
        erw, f_erw = schritt_bruch(art, vf, w_eff, rj, rho_b, c, cap=kap, **arg)
        kern_arg = {k: (v if k == "ring" else float(v)) for k, v in arg.items()}
        if "ring" in kern_arg:
            kern_arg = {"periodisch": True}
        cap = None if kap is None else np.array([np.inf if x is None else float(x) for x in kap])
        rho_k, f_k = K.schritt(fd, [float(x) for x in rho_b], float(c) / 100, q_cap=cap, **kern_arg)
        assert list(rho_k) == pytest.approx([float(x) for x in erw], rel=1e-12, abs=1e-12), fall
        assert list(f_k) == pytest.approx([float(x) for x in f_erw], rel=1e-12, abs=1e-12), fall


# ------------------------------------------------------------------ Erhaltung, Wertebereich, Monotonie
def _zufallslauf(rng, mit_engpass=True):
    n = 60 + rng.below(101)
    rho0 = np.array([rng.random() * 150 for _ in range(n)])
    cap = np.full(n, np.inf)
    if mit_engpass:
        for _ in range(2):
            cap[rng.below(n)] = 800 + rng.random() * 1500
    rl, rr = rng.random() * 150, rng.random() * 150
    c = 0.3 + 0.7 * rng.random()
    return rho0, cap, rl, rr, c


def test_erhaltung_und_wertebereich_auf_300_zufallslaeufen_mit_zwei_engpaessen():
    """Plan B7: 300 Läufe, 60 bis 160 Zellen, zufällige Profile, zwei Engpässe, feste Ränder, C = 0,3 bis 1."""
    rng = SplitMix64(31415)
    schlimmster = 0.0
    for _ in range(300):
        rho0, cap, rl, rr, c = _zufallslauf(rng)
        dx = 0.1
        dt = c * dx / FD.vf
        r = K.lauf(FD, rho0, dx, dt, 40, q_cap=cap, links=rl, rechts=rr)
        schlimmster = max(schlimmster, r.bilanzfehler)
        assert r.rho.min() >= -1e-9 and r.rho.max() <= 150 + 1e-9
    assert schlimmster < 1e-12


def test_bilanzfehler_bleibt_auch_bei_verletzung_zunaechst_auf_rundung_c_1_5():
    rng = SplitMix64(2718)
    for _ in range(40):
        rho0 = np.array([rng.random() * 150 for _ in range(120)])
        r = K.lauf(FD, rho0, 0.1, 1.5 * 0.1 / 100, 80, links=50.0, rechts=50.0)
        assert r.bilanzfehler < 1e-9


def test_godunov_ist_monoton_bei_c_hoechstens_eins():
    rng = SplitMix64(99)
    for _ in range(200):
        n = 5 + rng.below(20)
        a = np.array([rng.random() * 150 for _ in range(n)])
        b = a + np.array([rng.random() * 20 * rng.below(2) for _ in range(n)])
        b = np.minimum(b, 150.0)
        c = 0.1 + 0.9 * rng.random()
        for fd in (FD, K.greenshields()):
            ra, _ = K.schritt(fd, a, c / fd.vf)
            rb, _ = K.schritt(fd, b, c / fd.vf)
            assert np.all(ra <= rb + 1e-9)


def test_stationaere_zustaende_bleiben_stehen():
    for rho in (0.0, 10.0, 25.0, 90.0, 150.0):
        neu, _ = K.schritt(FD, np.full(20, rho), 0.01)
        assert neu == pytest.approx(rho)


# ------------------------------------------------------------------ Handbeispiel I: Engpass, Front gegen Rankine-Hugoniot
def test_handbeispiel_i_engpass_front_und_abfluss():
    q_in, q_b = 2400.0, 2000.0
    ru, rq = q_in / FD.vf, 150 - q_b / FD.w
    assert (ru, rq) == (24.0, 50.0)
    s = (q_b - q_in) / (rq - ru)
    assert s == pytest.approx(-200 / 13)
    n, laenge, ende = 800, 20.0, 0.5
    dx = laenge / n
    schritte, dt, _ = K.zeitschritt(FD, dx, ende, 0.9)
    cap = np.full(n, np.inf)
    i_b = int(15.0 / dx)
    cap[i_b] = q_b
    r = K.lauf(FD, np.full(n, ru), dx, dt, schritte, q_cap=cap, zufluss=q_in, aufzeichnen=5)
    t = [z for z, rho in r.verlauf if z >= 0.4 * ende]
    pos = [K.front_kreuzung(rho[:i_b], dx, 37.0) for z, rho in r.verlauf if z >= 0.4 * ende]
    steigung = float(np.polyfit(t, pos, 1)[0])
    assert steigung == pytest.approx(-200 / 13, abs=0.3)
    assert r.fluss_letzter[i_b + 1] == pytest.approx(q_b)          # Abfluss aus dem Engpass = Kapazität des Engpasses
    assert 15.0 - pos[-1] == pytest.approx(200 / 13 * ende, abs=0.3)  # Rückstaulänge etwa |s| T


# ------------------------------------------------------------------ Hilfsfunktionen und Randfälle
def test_zeitschritt_ganze_schrittzahl_und_wirkliche_cfl():
    schritte, dt, c = K.zeitschritt(FD, 0.03, 0.08, 0.9)
    assert schritte == int(round(0.08 * 100 / (0.9 * 0.03))) and schritte * dt == pytest.approx(0.08)
    assert c == pytest.approx(100 * dt / 0.03) and abs(c - 0.9) < 0.05
    assert K.zeitschritt(FD, 1.0, 0.0001, 0.5)[0] == 1          # mindestens ein Schritt


def test_randfaelle_eine_zelle_leer_und_voll_nullkapazitaet():
    neu, f = K.schritt(FD, [0.0], 0.01)
    assert neu[0] == 0 and f[0] == f[1] == 0
    neu, f = K.schritt(FD, [150.0], 0.01)
    assert neu[0] == 150 and list(f) == [0, 0]
    neu, f = K.schritt(FD, [20.0], 0.01, links=20.0, rechts=20.0)    # eine Zelle im freien Verkehr: Zufluss = Abfluss
    assert neu[0] == pytest.approx(20.0) and f[0] == pytest.approx(f[1])
    neu, f = K.schritt(FD, [20.0, 20.0, 20.0], 0.01, q_cap=np.array([np.inf, 0.0, np.inf]))
    assert f[1] == 0 and f[2] == 0 and neu[1] == 20.0 and neu[0] > 20.0   # Kapazität 0 sperrt beide Ränder der Mittelzelle; links staut es
    g = K.dreieck(100, 100, 150)                                  # w = v_f: Dreieck symmetrisch, Schwelle 1
    assert g.rho_c == 75.0 and K.cfl_schwelle(g) == 1.0


def test_front_kreuzung_und_anfangsmittel():
    rho = K.anfangsmittel(10.0, 30.0, 5.0, 10.0, 10)      # Zellbreite 1, Sprung genau auf der Zellgrenze x = 5
    assert list(rho) == [10.0] * 5 + [30.0] * 5
    rho = K.anfangsmittel(10.0, 30.0, 5.25, 10.0, 10)
    assert rho[5] == pytest.approx(0.25 * 10 + 0.75 * 30) and rho.sum() == pytest.approx(10 * 5.25 + 30 * 4.75)
    assert K.front_kreuzung(np.array([10.0, 10.0, 30.0, 30.0]), 1.0, 20.0) == pytest.approx(2.0)
    assert np.isnan(K.front_kreuzung(np.array([10.0, 12.0]), 1.0, 50.0))
