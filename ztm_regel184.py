"""Regel 184 und das Zelltransmissionsmodell auf einem Ring: „Zelle gleich Fahrzeug“ (Fachteil, Experiment 5).

Drei Rechenwege auf demselben Ring aus n Zellen mit Belegung c_i (0 oder 1; im CTM auch Bruchwerte):
* `regel184`: die Zellularautomat-Regel mit der Wolfram-Nummer 184 (Nachbarschaftstabelle 10111000), Fahrzeuge fahren nach rechts.
* `daganzo`: die Daganzo-Form des CTM, y_i = min(n_i, Q, N - n_{i+1}) und n_i' = n_i + y_{i-1} - y_i, mit Fassungsvermögen N = 1 je Zelle.
  Mit Q = N = 1 ist sie in allen Zuständen Regel 184 (gemessen durch Aufzählung aller 2^n Zustände, n = 3 bis 14: eigene Aufzählung dieser Demo,
  die Verwandtschaft mit dem Kinematic-Wave-Modell ist in der Literatur bekannt, z. B. Daganzo 2006). Mit Q = 1/2 ist sie das Godunov-CTM zum Diagramm q = min(rho, 1 - rho) (Kapazität 1/2).
* `godunov`: das Godunov-CTM aus `ztm_ctm` mit v_f = w = rho_j = 1 und C = 1 (dt / dx = 1): Kapazität 1/2, Bruchwerte statt 0/1."""

from fractions import Fraction

import numpy as np

import ztm_ctm as K

# Wolfram-Tabelle der Regel 184: (links, mitte, rechts) -> neuer Zustand der mittleren Zelle
TABELLE_184 = {(1, 1, 1): 1, (1, 1, 0): 0, (1, 0, 1): 1, (1, 0, 0): 1, (0, 1, 1): 1, (0, 1, 0): 0, (0, 0, 1): 0, (0, 0, 0): 0}
FD_GODUNOV = K.dreieck(1.0, 1.0, 1.0)  # q = min(rho, 1 - rho), rho_c = 1/2, Kapazität 1/2
N_MAX_LIVE, N_MAX_EINGEFROREN = 10, 14


def wolfram_nummer() -> int:
    """Aus der Tabelle gelesene Regelnummer (Achtbitzahl mit den Nachbarschaften von 111 bis 000)."""
    return int("".join(str(TABELLE_184[k]) for k in sorted(TABELLE_184, reverse=True)), 2)


def regel184(c):
    """Ein Schritt der Regel 184 auf dem Ring (Zellen 0 oder 1)."""
    n = len(c)
    return tuple(TABELLE_184[(c[i - 1], c[i], c[(i + 1) % n])] for i in range(n))


def daganzo(c, q=1, fassung=1):
    """Ein Schritt der Daganzo-Form: y_i = min(n_i, q, fassung - n_{i+1}); n_i' = n_i + y_{i-1} - y_i (Ring)."""
    n = len(c)
    y = [min(c[i], q, fassung - c[(i + 1) % n]) for i in range(n)]
    return tuple(c[i] + y[i - 1] - y[i] for i in range(n))


def godunov(c):
    """Ein Schritt des Godunov-CTM (ztm_ctm.schritt, Ring, C = 1) mit Diagramm min(rho, 1 - rho); Brüche als exakte Zahlen zurück."""
    neu, _ = K.schritt(FD_GODUNOV, np.array(c, dtype=float), 1.0, periodisch=True)
    return tuple(Fraction(float(x)) for x in neu)  # Halbe, Viertel usw. sind in double exakt


def zustand(n: int, m: int):
    """Zustand Nummer m (0 bis 2^n - 1) als 0/1-Tupel; Zelle i ist Bit i."""
    return tuple((m >> i) & 1 for i in range(n))


def abweichungen(n: int, weg, referenz=regel184):
    """Zahl der Zustände (von 2^n), in denen `weg` ein anderes Ergebnis liefert als `referenz` (Vergleich als Brüche), und die Zahl aller Zustände."""
    anders = 0
    for m in range(1 << n):
        c = zustand(n, m)
        if tuple(Fraction(x) for x in weg(c)) != tuple(Fraction(x) for x in referenz(c)):
            anders += 1
    return anders, 1 << n


def vergleich_je_zustand(c):
    """Die vier Spalten des Reiters für einen Zustand c: Regel 184, Daganzo-Form mit Q = N, Daganzo-Form mit Q = N/2, Godunov-CTM."""
    return {
        "Regel 184": tuple(Fraction(x) for x in regel184(c)),
        "Daganzo-Form, Q = N": tuple(Fraction(x) for x in daganzo(c, 1)),
        "Daganzo-Form, Q = N/2": tuple(Fraction(x) for x in daganzo(tuple(Fraction(x) for x in c), Fraction(1, 2))),
        "Godunov-CTM": godunov(c),
    }
