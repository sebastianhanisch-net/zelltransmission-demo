"""CTM-Kern: Godunov-Form des Zelltransmissionsmodells (Cell Transmission Model, CTM) für eine Strecke, numpy-only.

Einheiten: km, h, Fahrzeuge (Fz) je Spur. Dichte rho in Fz/km, Fluss q in Fz/h, Geschwindigkeit in km/h, Zellenlänge dx in km, Zeitschritt dt in h.
Mehrspurig: Dichte und Kapazität mit der Spurzahl multiplizieren.

Fundamentaldiagramm: Dreieck (Standard der Linie: v_f = 100 km/h, w = 20 km/h, rho_j = 150 Fz/km, also rho_c = 25 Fz/km und
Kapazität 2500 Fz/h) oder Greenshields (v_f = 100 km/h, rho_j = 150 Fz/km, rho_c = 75 Fz/km, Kapazität 3750 Fz/h). Alle Werte sind Annahmen.

Senden S(rho) = q(min(rho, rho_c)), Empfangen R(rho) = q(max(rho, rho_c)); der Fluss über einen Zellrand ist min(S der Vorderzelle,
R der Hinterzelle), je Zelle höchstens die Kapazitätsgrenze q_cap (Engpass). Zeitschritt: C = v_f dt / dx ist die CFL-Zahl;
bis C* = v_f / max(v_f, w) bleiben die Dichten in [0, rho_j] (Messung, nicht Beweis).

Diese Datei gehört zu drei Demos der Linie (Kopien bis auf den Präfix `ztm_`, mit Kopier-Test): ändern nur an der Quelle."""

from dataclasses import dataclass

import numpy as np

VF_STD, W_STD, RHO_J_STD = 100.0, 20.0, 150.0


@dataclass(frozen=True)
class Diagramm:
    """Fundamentaldiagramm q(rho). `w` ist beim Dreieck die Rückwärtswelle, bei Greenshields die größte Steigung |q'| (= v_f bei rho_j)."""

    art: str
    vf: float
    w: float
    rho_j: float

    @property
    def rho_c(self) -> float:
        if self.art == "dreieck":
            return self.w * self.rho_j / (self.vf + self.w)
        return self.rho_j / 2.0

    @property
    def q_max(self) -> float:
        return float(self.q(np.array(self.rho_c)))

    def q(self, rho):
        rho = np.asarray(rho, dtype=float)
        if self.art == "dreieck":
            return np.minimum(self.vf * rho, self.w * (self.rho_j - rho))
        return self.vf * rho * (1.0 - rho / self.rho_j)

    def senden(self, rho):
        return self.q(np.minimum(np.asarray(rho, dtype=float), self.rho_c))

    def empfangen(self, rho):
        return self.q(np.maximum(np.asarray(rho, dtype=float), self.rho_c))


def dreieck(vf: float = VF_STD, w: float = W_STD, rho_j: float = RHO_J_STD) -> Diagramm:
    """Dreiecksdiagramm: q = min(v_f rho, w (rho_j - rho))."""
    return Diagramm("dreieck", float(vf), float(w), float(rho_j))


def greenshields(vf: float = VF_STD, rho_j: float = RHO_J_STD) -> Diagramm:
    """Greenshields-Diagramm: q = v_f rho (1 - rho / rho_j)."""
    return Diagramm("greenshields", float(vf), float(vf), float(rho_j))


def cfl_zahl(fd: Diagramm, dx: float, dt: float) -> float:
    """CFL-Zahl C = v_f dt / dx."""
    return fd.vf * dt / dx


def cfl_schwelle(fd: Diagramm) -> float:
    """C* = v_f / max(v_f, w): bis hierher keine Dichte außerhalb [0, rho_j] (gemessen, Dreieck und Greenshields)."""
    return fd.vf / max(fd.vf, fd.w)


def zeitschritt(fd: Diagramm, dx: float, endzeit: float, c_ziel: float):
    """Ganze Schrittzahl und Zeitschritt, so dass n * dt = endzeit gilt und C möglichst nahe an c_ziel liegt.

    Rückgabe (schritte, dt, c_wirklich). Die wirkliche CFL-Zahl weicht von c_ziel ab, weil die Schrittzahl ganz sein muss."""
    schritte = max(1, int(round(endzeit * fd.vf / (c_ziel * dx))))
    dt = endzeit / schritte
    return schritte, dt, cfl_zahl(fd, dx, dt)


def senden_empfangen(fd: Diagramm, rho, q_cap=None):
    """Senden und Empfangen je Zelle, mit der Kapazitätsgrenze q_cap (Zahl oder Feld je Zelle) gekappt."""
    s = fd.senden(rho)
    r = fd.empfangen(rho)
    if q_cap is not None:
        s = np.minimum(s, q_cap)
        r = np.minimum(r, q_cap)
    return s, r


def schritt(fd: Diagramm, rho, lam: float, q_cap=None, links=None, rechts=None, zufluss=None, periodisch: bool = False):
    """Ein Godunov-Schritt. lam = dt / dx. Rückgabe (neue Dichten, Flüsse an den n + 1 Zellrändern in Fz/h).

    Ränder (nicht periodisch): `links` / `rechts` = Dichte einer Geisterzelle; ohne Angabe wird die Randzelle wiederholt (offener Rand).
    `zufluss` (Fz/h) ersetzt `links`: Nachfrage am linken Rand, der Fluss ist min(zufluss, Empfangen der ersten Zelle).
    `periodisch`: Ring, die letzte Zelle fließt in die erste (Ränder werden ignoriert)."""
    rho = np.asarray(rho, dtype=float)
    n = len(rho)
    s, r = senden_empfangen(fd, rho, q_cap)
    flux = np.empty(n + 1)
    flux[1:n] = np.minimum(s[:-1], r[1:])
    if periodisch:
        flux[0] = flux[n] = min(s[-1], r[0])
    else:
        if zufluss is not None:
            flux[0] = min(float(zufluss), r[0])
        elif links is None:
            flux[0] = min(s[0], r[0])
        else:
            flux[0] = min(float(fd.senden(np.array(links))), r[0])
        if rechts is None:
            flux[n] = min(s[-1], r[-1])
        else:
            flux[n] = min(s[-1], float(fd.empfangen(np.array(rechts))))
    return rho - lam * (flux[1:] - flux[:-1]), flux


@dataclass
class Lauf:
    """Ergebnis von `lauf`: Dichten am Ende, relativer Bilanzfehler, Verlauf (Zeit, Dichten) und die Flüsse des letzten Schritts."""

    rho: np.ndarray
    bilanzfehler: float
    verlauf: list
    fluss_letzter: np.ndarray


def lauf(fd: Diagramm, rho0, dx: float, dt: float, schritte: int, q_cap=None, links=None, rechts=None, zufluss=None,
         periodisch: bool = False, aufzeichnen: int = 0) -> Lauf:
    """`schritte` Godunov-Schritte. `aufzeichnen` = k legt nach jedem k-ten Schritt (Zeit in h, Kopie der Dichten) in `verlauf` ab.

    Bilanzfehler: |(Masse am Ende - Masse am Anfang) - dt * Summe(Zufluss - Abfluss)| geteilt durch die Anfangsmasse
    (bei leerem Anfang durch die größere der übrigen Größen); er misst die Erhaltung der Fahrzeugzahl bis auf Rundung."""
    rho = np.array(rho0, dtype=float)
    lam = dt / dx
    m0 = rho.sum() * dx
    netto = 0.0
    verlauf = []
    flux = np.zeros(len(rho) + 1)
    for k in range(schritte):
        rho, flux = schritt(fd, rho, lam, q_cap, links, rechts, zufluss, periodisch)
        netto += (flux[0] - flux[-1]) * dt
        if aufzeichnen and (k + 1) % aufzeichnen == 0:
            verlauf.append(((k + 1) * dt, rho.copy()))
    m1 = rho.sum() * dx
    skala = abs(m0) if m0 != 0 else max(abs(m1), abs(netto), 1e-30)
    return Lauf(rho, abs((m1 - m0) - netto) / skala, verlauf, flux)


def anfangsmittel(rho_l: float, rho_r: float, x0: float, laenge: float, n: int):
    """Zellmittel eines Sprungs bei x0 (links rho_l, rechts rho_r) auf n Zellen der Strecke [0, laenge]: eine Zelle über dem Sprung bekommt den Mischwert."""
    dx = laenge / n
    rand_links = np.arange(n) * dx
    anteil_links = np.clip((x0 - rand_links) / dx, 0.0, 1.0)
    return anteil_links * rho_l + (1.0 - anteil_links) * rho_r


def front_kreuzung(rho, dx: float, niveau: float):
    """Erste Kreuzung des Niveaus von links (lineare Interpolation zwischen den Zellmitten) in km; nan, wenn es keine gibt."""
    rho = np.asarray(rho, dtype=float)
    d = rho - niveau
    idx = np.where(d[:-1] * d[1:] < 0)[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    x1, x2 = (i + 0.5) * dx, (i + 1.5) * dx
    return float(x1 + (niveau - rho[i]) / (rho[i + 1] - rho[i]) * (x2 - x1))
