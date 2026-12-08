"""Messroutinen der Demo: Fehler gegen die exakte Lösung, Konvergenzordnung je Wellenart, Zeitschrittverletzung, Rückstaufront am Engpass, Dauertest.

Jede Funktion ist rein (Eingaben rein, Zahlen raus) und wird in `tests/` einzeln geprüft; die teuren Reihen rechnet `tools/ztm_make_tables.py` einmal vor
und friert sie in `data/` ein. Zufall nur über `ztm_rng.SplitMix64`. Einheiten: km, h, Fz/km, Fz/h, km/h.

Zähleinheiten: L1-Fehler in Fahrzeugen = Integral |rho_CTM - rho_exakt| dx; N = Zahl der Zellen (je Verdopplung ein Lauf); Schrittzahl = Zahl der Zeitschritte."""

import numpy as np

import ztm_ctm as K
import ztm_riemann as R
from ztm_rng import SplitMix64

GEBIET_KM, ENDZEIT_H, SPRUNG_KM = 24.0, 0.08, 12.321   # Konvergenzmessung: Strecke, Endzeit, Sprungstelle
CFL_STRECKE_KM, CFL_ZELLEN, CFL_SPRUNG_KM, CFL_ENDZEIT_H = 20.0, 400, 8.642, 0.06   # „still falsch“-Fälle
KLASSEN = {
    "F": "frei–frei",
    "G": "gestaut–gestaut",
    "A": "Auflösung (links gestaut, rechts frei)",
    "B": "Aufbau (links frei, rechts gestaut)",
}


# ------------------------------------------------------------------ Fehler und Konvergenz
def lagen_der_sprungstelle(n: int, lagen: int, x0: float = SPRUNG_KM, laenge: float = GEBIET_KM):
    """Sprungstellen, gleichmäßig über eine Zellbreite verteilt: scharfe Stöße hängen an der Lage in der Zelle, darum wird gemittelt."""
    dx = laenge / n
    return [x0 + ((j + 0.5) / lagen - 0.5) * dx for j in range(lagen)]


def l1_fehler(fd, rho_l, rho_r, n, c_ziel, lagen=4, laenge=GEBIET_KM, endzeit=ENDZEIT_H, x0=SPRUNG_KM):
    """Mittlerer L1-Fehler (Fz) über `lagen` Lagen der Sprungstelle; zusätzlich größter Bilanzfehler und wirkliche CFL-Zahl."""
    dx = laenge / n
    schritte, dt, c_eff = K.zeitschritt(fd, dx, endzeit, c_ziel)
    fehler, bilanz = [], 0.0
    for xs in lagen_der_sprungstelle(n, lagen, x0, laenge):
        lauf = K.lauf(fd, K.anfangsmittel(rho_l, rho_r, xs, laenge, n), dx, dt, schritte)
        exakt = R.zellmittel(fd, rho_l, rho_r, xs, laenge, n, endzeit)
        fehler.append(float(np.abs(lauf.rho - exakt).sum() * dx))
        bilanz = max(bilanz, lauf.bilanzfehler)
    return float(np.mean(fehler)), bilanz, c_eff


def konvergenz(fd, rho_l, rho_r, c_ziel, zellzahlen, lagen_fn=lambda n: 4):
    """Fehler je Zellzahl, Ausgleichsgerade im Doppellogarithmus (Ordnung) und paarweise Ordnung je Verdopplung."""
    fehler = [l1_fehler(fd, rho_l, rho_r, n, c_ziel, lagen_fn(n))[0] for n in zellzahlen]
    return auswertung_ordnung(zellzahlen, fehler)


def auswertung_ordnung(zellzahlen, fehler, laenge=GEBIET_KM):
    """Ordnung aus (N, Fehler): Steigung der Ausgleichsgeraden von log(Fehler) über log(dx), und paarweise log2(e_i / e_{i+1}).

    Fehler unter 1e-9 Fz gelten als „exakt“ und gehen nicht in die Geraden ein (bei CFL 1 im freien Verkehr). Hat die Reihe weniger als 3 Fehler
    darüber, ist die Ordnung None."""
    n = np.array(zellzahlen, float)
    e = np.array(fehler, float)
    ok = e > 1e-9
    paarweise = [float(np.log(e[i] / e[i + 1]) / np.log(n[i + 1] / n[i])) for i in range(len(n) - 1) if ok[i] and ok[i + 1]]
    ordnung = float(np.polyfit(np.log(laenge / n[ok]), np.log(e[ok]), 1)[0]) if ok.sum() >= 3 else None
    return {"zellen": [int(v) for v in zellzahlen], "fehler": [float(v) for v in e], "ordnung": ordnung, "paarweise": paarweise}


# ------------------------------------------------------------------ Frontgeschwindigkeit gegen Rankine-Hugoniot
def _steigung(zeiten, orte, ab_zeit):
    t = np.array([z for z in zeiten if z >= ab_zeit])
    x = np.array([o for z, o in zip(zeiten, orte) if z >= ab_zeit])
    return float(np.polyfit(t, x, 1)[0])


def front_geschwindigkeit(fd, rho_l, rho_r, n=800, c_ziel=0.9, laenge=GEBIET_KM, endzeit=ENDZEIT_H, x0=SPRUNG_KM):
    """Gemessene Geschwindigkeit der Stoßfront (Steigung der Lage des halben Pegels über die zweite Hälfte der Zeit), Rankine-Hugoniot-Wert, Auflösung."""
    dx = laenge / n
    schritte, dt, _ = K.zeitschritt(fd, dx, endzeit, c_ziel)
    niveau = 0.5 * (rho_l + rho_r)
    lauf = K.lauf(fd, K.anfangsmittel(rho_l, rho_r, x0, laenge, n), dx, dt, schritte, aufzeichnen=max(1, schritte // 80))
    zeiten = [z for z, _ in lauf.verlauf]
    orte = [K.front_kreuzung(r, dx, niveau) for _, r in lauf.verlauf]
    return _steigung(zeiten, orte, endzeit / 2), R.rh_geschwindigkeit(fd, rho_l, rho_r), dx / (endzeit / 2)


def zufalls_stoesse(fd, seed, anzahl=200):
    """Zufällige Stöße rho_l < rho_r mit |s| > 1e-3 km/h (Zufalls-Seed gegeben)."""
    rng = SplitMix64(seed)
    faelle = []
    while len(faelle) < anzahl:
        rho_l = (0.02 + 0.88 * rng.random()) * fd.rho_j
        rho_r = rho_l + (0.05 + 0.90 * rng.random()) * (fd.rho_j - rho_l)
        if abs(R.rh_geschwindigkeit(fd, rho_l, rho_r)) >= 1e-3:
            faelle.append((rho_l, rho_r))
    return faelle


def abweichung_rh(fd, seed, n, anzahl=200, c_ziel=0.9):
    """Größte und mittlere Abweichung (km/h) der gemessenen Front von Rankine-Hugoniot über zufällige Stöße; dazu die Messauflösung dx / (T/2)."""
    abw, aufloesung = [], 0.0
    for rho_l, rho_r in zufalls_stoesse(fd, seed, anzahl):
        gemessen, rh, aufloesung = front_geschwindigkeit(fd, rho_l, rho_r, n, c_ziel)
        abw.append(abs(gemessen - rh))
    return {"groesste": float(max(abw)), "mittel": float(np.mean(abw)), "aufloesung": float(aufloesung), "anzahl": len(abw)}


# ------------------------------------------------------------------ Zustände auf den Ästen, Engpass
def rho_frei(fd, q):
    """Dichte auf dem freien Ast zum Fluss q (0 <= q <= Kapazität)."""
    if fd.art == "dreieck":
        return q / fd.vf
    return 0.5 * fd.rho_j * (1.0 - np.sqrt(max(0.0, 1.0 - q / fd.q_max)))


def rho_gestaut(fd, q):
    """Dichte auf dem gestauten Ast zum Fluss q."""
    if fd.art == "dreieck":
        return fd.rho_j - q / fd.w
    return 0.5 * fd.rho_j * (1.0 + np.sqrt(max(0.0, 1.0 - q / fd.q_max)))


def rueckstau_rh(fd, q_in, q_b):
    """Geschwindigkeit der Rückstaufront s = (Q_B - q_in) / (rho_q - rho_u): u = freier Zustand vor dem Stau, q = gestauter Zustand mit Fluss Q_B."""
    return (q_b - q_in) / (rho_gestaut(fd, q_b) - rho_frei(fd, q_in))


def engpass(fd, q_in, q_b, n=800, laenge=20.0, ort_engpass=15.0, endzeit=0.5, c_ziel=0.9, spalten=160, zeilen=100):
    """Engpass bei `ort_engpass` mit Kapazität q_b, Zufluss q_in von links (Strecke anfangs im freien Zustand zu q_in).

    Rückgabe: Frontsteigung (km/h, Pegel zwischen freiem und gestautem Zustand, ab 40 % der Zeit), Rankine-Hugoniot-Wert, Abfluss aus der Engpasszelle (Fz/h),
    Rückstaulänge am Ende (km, 0 wenn keine Front gefunden), Raum-Zeit-Feld (zeilen x spalten, Zellmittel) und die Achsen. Ohne Rückstau (q_in <= q_b) steht die Front bei nan."""
    dx = laenge / n
    schritte, dt, _ = K.zeitschritt(fd, dx, endzeit, c_ziel)
    i_b = int(ort_engpass / dx)
    cap = np.full(n, np.inf)
    cap[i_b] = q_b
    r_u = float(rho_frei(fd, min(q_in, fd.q_max)))
    rueckstau = q_in > q_b
    r_q = float(rho_gestaut(fd, q_b)) if rueckstau else float("nan")
    niveau = 0.5 * (r_u + r_q) if rueckstau else float("nan")
    lauf = K.lauf(fd, np.full(n, r_u), dx, dt, schritte, q_cap=cap, zufluss=q_in, aufzeichnen=max(1, schritte // zeilen))
    zeiten = np.array([z for z, _ in lauf.verlauf])
    if n % spalten:
        raise ValueError("Zellzahl muss durch die Zahl der Spalten des Raum-Zeit-Feldes teilbar sein")
    feld = np.array([r.reshape(spalten, -1).mean(axis=1) for _, r in lauf.verlauf])
    front = [K.front_kreuzung(r[:i_b], dx, niveau) for _, r in lauf.verlauf] if rueckstau else []
    steigung = float("nan")
    if rueckstau and not np.any(np.isnan([f for z, f in zip(zeiten, front) if z >= 0.4 * endzeit])):
        steigung = _steigung(list(zeiten), front, 0.4 * endzeit)
    laenge_stau = float(ort_engpass - front[-1]) if rueckstau and not np.isnan(front[-1]) else 0.0
    return {
        "steigung": steigung,
        "s_rh": float(rueckstau_rh(fd, q_in, q_b)) if rueckstau else float("nan"),
        "abfluss": float(lauf.fluss_letzter[i_b + 1]),
        "rueckstau_km": laenge_stau,
        "feld": feld,
        "zeiten": zeiten,
        "orte": (np.arange(spalten) + 0.5) * laenge / spalten,
        "front": np.array(front),
        "bilanzfehler": lauf.bilanzfehler,
        "rho_frei": r_u,
        "rho_gestaut": r_q,
        "i_engpass": i_b,
        "dx": dx,
    }


def zufalls_engpaesse(fd, seed, anzahl=100):
    """Zufällige Engpassfälle: Q_B zwischen 0,5 und 0,95 der Kapazität, q_in mindestens 3 % über Q_B, höchstens 99,5 % der Kapazität; |s| zwischen 2 und 28 km/h."""
    rng = SplitMix64(seed)
    faelle = []
    while len(faelle) < anzahl:
        q_b = (0.5 + 0.45 * rng.random()) * fd.q_max
        q_in = 1.03 * q_b + rng.random() * (0.995 * fd.q_max - 1.03 * q_b)
        s = rueckstau_rh(fd, q_in, q_b)
        if abs(s) * 0.5 > 14.0 or abs(s) < 2.0:
            continue
        faelle.append((float(q_in), float(q_b)))
    return faelle


def abweichung_engpass(fd, seed, n, anzahl=100):
    """Größte Abweichung der Rückstaufront von Rankine-Hugoniot und größte relative Abweichung des Abflusses von Q_B über zufällige Engpassfälle."""
    abw, ab = [], []
    for q_in, q_b in zufalls_engpaesse(fd, seed, anzahl):
        e = engpass(fd, q_in, q_b, n=n, spalten=20, zeilen=50)
        abw.append(abs(e["steigung"] - e["s_rh"]))
        ab.append(abs(e["abfluss"] - q_b) / q_b)
    return {"groesste": float(max(abw)), "mittel": float(np.mean(abw)), "abfluss_rel": float(max(ab)), "anzahl": len(abw)}


# ------------------------------------------------------------------ Zeitschrittverletzung
def schwelle_zufallstripel(fd, seed, tripel=40000, raster=None):
    """Kleinstes C aus dem Raster, bei dem ein Schritt über zufälligen Tripeln (0 und rho_j je in 12 % der Ziehungen) Dichten außerhalb [0, rho_j] erzeugt.

    Rückgabe (erstes C mit Verletzung oder None, Zahl der Verletzungen dort, Zahl der Verletzungen bei C <= C*)."""
    rng = SplitMix64(seed)

    def zieh():
        u = rng.random()
        return 0.0 if u < 0.12 else (fd.rho_j if u < 0.24 else rng.random() * fd.rho_j)

    t = np.array([[zieh(), zieh(), zieh()] for _ in range(tripel)])
    a, b, d = t[:, 0], t[:, 1], t[:, 2]
    zu = fd.senden(a), fd.senden(b), fd.empfangen(b), fd.empfangen(d)
    zu_links = np.minimum(zu[0], zu[2])
    zu_rechts = np.minimum(zu[1], zu[3])
    raster = raster if raster is not None else [round(0.30 + 0.01 * k, 2) for k in range(101)]
    c_stern = K.cfl_schwelle(fd)
    erste, n_erste, bis_stern = None, 0, 0
    for c in raster:
        neu = b - (c / fd.vf) * (zu_rechts - zu_links)
        n_verl = int(np.sum((neu < -1e-9) | (neu > fd.rho_j + 1e-9)))
        if n_verl > 0 and erste is None:
            erste, n_erste = c, n_verl
        if c <= c_stern + 1e-12:
            bis_stern += n_verl
    return erste, n_erste, bis_stern


def zufallspaare(seed, klasse, anzahl=30, diagramm=None):
    """Zustandspaare (links, rechts) der Klasse F, G, A oder B mit Unterschied mindestens 5 Fz/km (Dreieck als Standard)."""
    fd = diagramm or K.dreieck()
    rc = fd.rho_c
    rng = SplitMix64(seed)
    paare = []
    while len(paare) < anzahl:
        u, v = rng.random(), rng.random()
        frei = lambda x: 0.5 + x * (rc - 0.5)           # noqa: E731
        gestaut = lambda x: rc + x * (fd.rho_j - rc)     # noqa: E731
        links, rechts = {"F": (frei(u), frei(v)), "G": (gestaut(u), gestaut(v)), "A": (gestaut(u), frei(v)), "B": (frei(u), gestaut(v))}[klasse]
        if abs(links - rechts) >= 5.0:
            paare.append((links, rechts))
    return paare


def divergenz(paare, c, schritte, fd=None, n=CFL_ZELLEN, laenge=CFL_STRECKE_KM, x0=CFL_SPRUNG_KM):
    """Offene Ränder, Schrittzahl fest, dt = C dx / v_f (keine feste Endzeit). Anteil der Paare mit einer Zelle außerhalb [0, rho_j] und Ausmaß (kleinstes rho)."""
    fd = fd or K.dreieck()
    dx = laenge / n
    dt = c * dx / fd.vf
    aus, kleinste, groesste, bilanz = [], [], [], 0.0
    for rho_l, rho_r in paare:
        lauf = K.lauf(fd, K.anfangsmittel(rho_l, rho_r, x0, laenge, n), dx, dt, schritte)
        aus.append(bool(np.any((lauf.rho < -1e-9) | (lauf.rho > fd.rho_j + 1e-9))))
        kleinste.append(float(lauf.rho.min()))
        groesste.append(float(np.abs(lauf.rho).max()))
        bilanz = max(bilanz, lauf.bilanzfehler)
    return {"anteil": float(np.mean(aus)), "median_kleinstes": float(np.median(kleinste)), "kleinstes": float(min(kleinste)),
            "median_groesstes": float(np.median(groesste)), "bilanz": float(bilanz), "paare": len(paare)}


def urteil_klasse(anteil, schwelle_hoch=0.9, schwelle_niedrig=0.1):
    """Kriterium vorab (Plan B3): ab 90 % der Paare außerhalb = „divergiert“, bis 10 % = „bleibt zulässig“, dazwischen „gemischt“."""
    if anteil >= schwelle_hoch:
        return "divergiert"
    return "bleibt zulässig" if anteil <= schwelle_niedrig else "gemischt"


def still_falsch(rho_l, rho_r, c_ziel, fd=None):
    """Teil A: Dreieck, 400 Zellen auf 20 km, T = 0,06 h, Sprung bei 8,642 km. Front gegen exakte Front, Dichtebereich, L1 und Bilanzfehler."""
    fd = fd or K.dreieck()
    dx = CFL_STRECKE_KM / CFL_ZELLEN
    schritte, dt, c_eff = K.zeitschritt(fd, dx, CFL_ENDZEIT_H, c_ziel)
    lauf = K.lauf(fd, K.anfangsmittel(rho_l, rho_r, CFL_SPRUNG_KM, CFL_STRECKE_KM, CFL_ZELLEN), dx, dt, schritte)
    exakt = R.zellmittel(fd, rho_l, rho_r, CFL_SPRUNG_KM, CFL_STRECKE_KM, CFL_ZELLEN, CFL_ENDZEIT_H)
    niveau = 0.5 * (rho_l + rho_r) if (rho_l <= fd.rho_c or rho_r >= fd.rho_c) else 0.5 * (rho_r + fd.rho_c)
    return {
        "c_wirklich": c_eff, "schritte": schritte, "front": K.front_kreuzung(lauf.rho, dx, niveau), "front_exakt": K.front_kreuzung(exakt, dx, niveau),
        "kleinstes": float(lauf.rho.min()), "groesstes": float(lauf.rho.max()),
        "ausserhalb": int(np.sum((lauf.rho < -1e-9) | (lauf.rho > fd.rho_j + 1e-9))),
        "l1": float(np.abs(lauf.rho - exakt).sum() * dx), "bilanz": lauf.bilanzfehler, "rho": lauf.rho, "exakt": exakt,
    }


def richtung(seed, anzahl=60, c=1.25, schritte=160):
    """Freier Verkehr, 60 Paare, aufsteigend (links kleiner) und absteigend: Anteil der Paare, die den zulässigen Bereich verlassen."""
    fd = K.dreieck()
    rng = SplitMix64(seed)
    auf, ab = [], []
    while len(auf) < anzahl:
        a, b = 0.5 + rng.random() * (fd.rho_c - 0.5), 0.5 + rng.random() * (fd.rho_c - 0.5)
        if abs(a - b) >= 5.0:
            auf.append((min(a, b), max(a, b)))
            ab.append((max(a, b), min(a, b)))
    return {"aufsteigend": divergenz(auf, c, schritte, fd)["anteil"], "absteigend": divergenz(ab, c, schritte, fd)["anteil"], "paare": anzahl}


# ------------------------------------------------------------------ Dauertest Erhaltung
def dauertest_erhaltung(seed, laeufe=300, schritte=300):
    """300 Läufe mit zufälligen Profilen (60 bis 159 Zellen), zwei zufälligen Engpässen, zufälligen festen Rändern und C zwischen 0,3 und 1, Dreieck und Greenshields im Wechsel.

    Rückgabe: größter relativer Bilanzfehler und Zahl der Zellen außerhalb [0, rho_j] über alle Läufe und Schritte-Endstände."""
    rng = SplitMix64(seed)
    fds = (K.dreieck(), K.greenshields())
    schlimmster, aussen = 0.0, 0
    for k in range(laeufe):
        fd = fds[k % 2]
        n = 60 + int(rng.random() * 100)
        dx = 0.1 + 0.4 * rng.random()
        c = 0.3 + 0.7 * rng.random()
        rho0 = np.array([rng.random() * fd.rho_j for _ in range(n)])
        cap = np.full(n, fd.q_max)
        for _ in range(2):
            cap[int(rng.random() * n)] = (0.3 + 0.7 * rng.random()) * fd.q_max
        links, rechts = rng.random() * fd.rho_j, rng.random() * fd.rho_j
        lauf = K.lauf(fd, rho0, dx, c * dx / fd.vf, schritte, q_cap=cap, links=links, rechts=rechts)
        schlimmster = max(schlimmster, lauf.bilanzfehler)
        aussen += int(np.sum((lauf.rho < -1e-9) | (lauf.rho > fd.rho_j + 1e-9)))
    return {"bilanz": float(schlimmster), "ausserhalb": aussen, "laeufe": laeufe}
