"""Auswertung: Analysen der fünf Experimente und ihre Verdikte als reine Funktionen `verdict_*(...) -> (Art, Text)` (Art = Name einer st-Funktion).

Jede Zahl im Verdikttext wird aus der Rechnung gebildet (f-String), keine steht fest im Text. Einheiten: km, h, Fz/km, Fz/h, km/h; Δt wird in Sekunden gezeigt."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import ztm_constants as C
import ztm_ctm as K
import ztm_measure as M
import ztm_regel184 as G
import ztm_riemann as R

DATA = Path(__file__).resolve().parent / "data"

# Bänder der Ordnung je Wellenart (Plan, vorab festgelegt; Claims-Tests prüfen die gemessenen Werte dagegen)
ORDNUNGS_BAND = {"stoss": (0.90, 1.10), "faecher": (0.70, 0.95), "linear": (0.40, 0.60)}
WELLEN_NAMEN = {
    "keine": "keine Welle (beide Seiten gleich)",
    "stoss": "Stoß",
    "kontakt": "lineare Welle (Kontakt)",
    "aufloesung": "Auflösung mit Plateau (zwei Kontakte)",
    "faecher": "Fächer",
}


def dez(x, stellen=2):
    """Zahl mit Dezimalkomma."""
    return f"{x:.{stellen}f}".replace(".", ",")


def sig(x, stellen=3):
    """Zahl in Kurzschreibweise mit Dezimalkomma (g-Format)."""
    return f"{x:.{stellen}g}".replace(".", ",")


def tsd(n):
    """Ganzzahl mit Leerzeichen als Tausendertrennung (25 600)."""
    return f"{int(n):,}".replace(",", " ")


@lru_cache(maxsize=None)
def tabelle(name):
    """Eingefrorene Messreihe `data/ztm_<name>.json` (erzeugt von tools/ztm_make_tables.py)."""
    return json.loads((DATA / f"ztm_{name}.json").read_text(encoding="utf-8"))


def diagramm_von(name: str) -> K.Diagramm:
    return K.dreieck() if name == "Dreieck" else K.greenshields()


@dataclass(frozen=True)
class Settings:
    """Die Regler der Seitenleiste (Experiment 1)."""

    diagramm: str = C.DEFAULT_DIAGRAMM
    rho_l: float = C.DEFAULT_RHO_L
    rho_r: float = C.DEFAULT_RHO_R
    n: int = C.DEFAULT_N
    c: float = C.DEFAULT_C


def wellenart(fd: K.Diagramm, rho_l: float, rho_r: float) -> str:
    """Art der exakten Lösung: keine, stoss (nichtlinearer Stoß), kontakt (lineare Welle auf einem Ast des Dreiecks), aufloesung (Dreieck mit Plateau), faecher."""
    if rho_l == rho_r:
        return "keine"
    if rho_l < rho_r:
        if fd.art == "dreieck" and (rho_r <= fd.rho_c or rho_l >= fd.rho_c):
            return "kontakt"
        return "stoss"
    if fd.art == "greenshields":
        return "faecher"
    if rho_l <= fd.rho_c or rho_r >= fd.rho_c:
        return "kontakt"
    return "aufloesung"


def ordnungs_klasse(art: str) -> str:
    """Band-Schlüssel der Ordnung: stoss, faecher oder linear (Kontakt und Auflösung im Dreieck sind lineare Wellen)."""
    return {"stoss": "stoss", "faecher": "faecher", "kontakt": "linear", "aufloesung": "linear"}[art]


def front_niveau(fd: K.Diagramm, rho_l: float, rho_r: float) -> float:
    """Pegel, dessen erste Kreuzung von links als Front gilt (halber Pegel; bei Auflösung über rho_c der Pegel des freien Verkehrs)."""
    if rho_l <= fd.rho_c or rho_r >= fd.rho_c:
        return 0.5 * (rho_l + rho_r)
    return 0.5 * (rho_r + fd.rho_c)


def front_exakt(fd: K.Diagramm, rho_l: float, rho_r: float, x0: float, t: float):
    """Lage der Front zur Zeit t (km): Stoß und Kontakt am Sprung, bei Auflösung der Kontakt des freien Verkehrs (rechte Welle); sonst None."""
    art = wellenart(fd, rho_l, rho_r)
    if art in ("stoss", "kontakt", "aufloesung"):
        return x0 + R.fronten(fd, rho_l, rho_r)[-1] * t
    return None


# ------------------------------------------------------------------ Experiment 1: eine Welle gegen die exakte Lösung
@dataclass
class WellenAnalyse:
    fd: K.Diagramm
    art: str
    n: int
    dx: float
    dt: float
    schritte: int
    c_wirklich: float
    x: np.ndarray
    rho_ctm: np.ndarray
    rho_exakt: np.ndarray
    x_fein: np.ndarray
    rho_fein: np.ndarray
    l1: float
    bilanzfehler: float
    front_ctm: float
    front_exakt: float | None
    s_rh: float | None
    rho_l: float
    rho_r: float


def analyse_welle(s: Settings) -> WellenAnalyse:
    fd = diagramm_von(s.diagramm)
    dx = C.STRECKE_KM / s.n
    schritte, dt, c_eff = K.zeitschritt(fd, dx, C.ENDZEIT_H, s.c)
    lauf = K.lauf(fd, K.anfangsmittel(s.rho_l, s.rho_r, C.SPRUNG_KM, C.STRECKE_KM, s.n), dx, dt, schritte)
    exakt = R.zellmittel(fd, s.rho_l, s.rho_r, C.SPRUNG_KM, C.STRECKE_KM, s.n, C.ENDZEIT_H)
    art = wellenart(fd, s.rho_l, s.rho_r)
    x_fein = np.linspace(0.0, C.STRECKE_KM, 1200)
    f_ex = front_exakt(fd, s.rho_l, s.rho_r, C.SPRUNG_KM, C.ENDZEIT_H)
    f_ctm = K.front_kreuzung(lauf.rho, dx, front_niveau(fd, s.rho_l, s.rho_r)) if f_ex is not None else float("nan")
    return WellenAnalyse(
        fd, art, s.n, dx, dt, schritte, c_eff, (np.arange(s.n) + 0.5) * dx, lauf.rho, exakt, x_fein,
        R.dichte(fd, s.rho_l, s.rho_r, x_fein, C.SPRUNG_KM, C.ENDZEIT_H), float(np.abs(lauf.rho - exakt).sum() * dx), lauf.bilanzfehler,
        f_ctm, f_ex, (R.fronten(fd, s.rho_l, s.rho_r)[-1] if f_ex is not None else None), s.rho_l, s.rho_r,
    )


def verdict_welle(a: WellenAnalyse):
    """Verdikt zu Experiment 1; ohne Welle (beide Seiten gleich) meldet es ausdrücklich keinen Effekt."""
    kopf = f"Nach {dez(C.ENDZEIT_H)} h ({dez(C.ENDZEIT_H * 60, 1)} min), N = {a.n}, Δx = {dez(a.dx * 1000, 0)} m, Δt = {dez(a.dt * C.ZEIT_SEKUNDEN_JE_STUNDE)} s (C = {dez(a.c_wirklich, 3)})"
    if a.art == "keine":
        return "info", f"{kopf}: beide Seiten haben {dez(a.rho_l, 1)} Fz/km, es gibt keine Welle. Das CTM bleibt gleichmäßig, L1 = {sig(a.l1)} Fz gegen die exakte Lösung."
    if a.art == "faecher":
        return "info", (f"{kopf}: ein stetiger Fächer (kein scharfer Sprung) zwischen {dez(a.rho_l, 1)} und {dez(a.rho_r, 1)} Fz/km, das CTM weicht um L1 = {dez(a.l1)} Fz von der exakten Lösung ab; "
                        f"Bilanzfehler {sig(a.bilanzfehler, 2)}.")
    wo = f"liegt die Front bei x = {dez(a.front_ctm)} km (exakt {dez(a.front_exakt)} km); das CTM liegt um {dez(abs(a.front_ctm - a.front_exakt), 3)} km daneben"
    zusatz = {
        "stoss": f"Rankine-Hugoniot-Geschwindigkeit {dez(a.s_rh)} km/h" + (" (der Rückstau wächst gegen die Fahrtrichtung)" if a.s_rh < 0 else ""),
        "kontakt": f"lineare Welle mit {dez(a.s_rh)} km/h",
        "aufloesung": f"Front des freien Verkehrs mit {dez(a.s_rh)} km/h, dahinter das Plateau bei {dez(a.fd.rho_c, 1)} Fz/km",
    }[a.art]
    return "info", f"{kopf}: {wo}, L1 = {dez(a.l1)} Fz; {zusatz}."


# ------------------------------------------------------------------ Experiment 2: Konvergenzordnung je Welle
def konvergenz_live(s: Settings, zellzahlen=C.N_LIVE, lagen=C.LAGEN_LIVE):
    """Live-Messung der Seitenleisten-Welle (N = 100 bis 6400, je Zellzahl Mittel über vier Lagen der Sprungstelle)."""
    fd = diagramm_von(s.diagramm)
    r = M.konvergenz(fd, s.rho_l, s.rho_r, s.c, list(zellzahlen), lambda n: lagen)
    r["art"] = wellenart(fd, s.rho_l, s.rho_r)
    r["diagramm"], r["c"], r["von"], r["nach"] = s.diagramm, s.c, s.rho_l, s.rho_r
    return r


def verdict_ordnung(r: dict, lagen_text: str = "4 Lagen (ab N = 12 800: 2)"):
    """Verdikt zu Experiment 2 für eine Messung `r` (mit art, diagramm, c, zellen, ordnung, paarweise)."""
    art = r["art"]
    if art == "keine":
        return "info", "Beide Seiten gleich: keine Welle, der Fehler ist null bei jeder Zellzahl; eine Ordnung gibt es nicht."
    kopf = f"{WELLEN_NAMEN[art]}, {r['diagramm']}, {dez(r['von'], 1)} → {dez(r['nach'], 1)} Fz/km, C = {dez(r['c'], 1)}, N = {tsd(r['zellen'][0])} bis {tsd(r['zellen'][-1])}, je Zellzahl Mittel über {lagen_text}"
    if r["ordnung"] is None:
        return "info", f"{kopf}: der Fehler liegt bei allen Zellzahlen unter 1e-9 Fz, die Lösung ist praktisch exakt; es gibt keine Ordnung zu messen."
    p = r["ordnung"]
    lo, hi = ORDNUNGS_BAND[ordnungs_klasse(art)]
    faktor = 2.0**-p
    satz = f"{kopf}: Ordnung {dez(p, 2)} (Ausgleichsgerade); doppelt so viele Zellen verkleinern den Fehler auf das {dez(faktor, 2)}-fache."
    if lo <= p <= hi:
        if art == "faecher":
            satz += " Ob die Ordnung bei feineren Zellen gegen 1 strebt, bleibt offen (siehe die eingefrorene Reihe)."
        return "success", satz
    return "warning", satz + f" Das liegt außerhalb des erwarteten Bandes {dez(lo)} bis {dez(hi)} für diese Wellenart."


def fein_urteil(paarweise_letzte: list):
    """Kriterium vorab: letzte zwei paarweise Ordnungen im Mittel >= 0,92 „strebt gegen 1“, < 0,88 „bleibt deutlich unter 1“, sonst „offen“."""
    m = float(np.mean(paarweise_letzte[-2:]))
    if m >= 0.92:
        return "strebt gegen 1", m
    return ("bleibt deutlich unter 1", m) if m < 0.88 else ("offen", m)


# ------------------------------------------------------------------ Experiment 3: Zeitschritt zu groß
WELLEN_EXP3 = {
    "Auflösung des Rückstaus (105 → 7,5)": (105.0, 7.5),
    "Freier Verkehr, absteigend (20 → 5)": (20.0, 5.0),
    "Freier Verkehr, aufsteigend (5 → 20)": (5.0, 20.0),
}
DIAGRAMME_EXP3 = {"Standard-Dreieck (v_f 100, w 20 km/h)": (100.0, 20.0), "Gegenfall w > v_f (v_f 60, w 100 km/h)": C.GEGENFALL}


@dataclass
class ZeitschrittAnalyse:
    fd: K.Diagramm
    c: float
    c_stern: float
    schritte: int
    kleinstes: float
    groesstes: float
    ausserhalb: int
    erster_verletzter_schritt: int | None
    bilanzfehler: float
    front: float
    front_exakt: float | None
    l1: float
    x: np.ndarray
    rho: np.ndarray
    rho_exakt: np.ndarray
    endzeit: float


def analyse_zeitschritt(vf: float, w: float, rho_l: float, rho_r: float, c: float, schritte: int) -> ZeitschrittAnalyse:
    fd = K.dreieck(vf, w, C.RHO_J)
    dx = C.CFL_STRECKE_KM / C.CFL_N
    dt = c * dx / fd.vf
    lauf = K.lauf(fd, K.anfangsmittel(rho_l, rho_r, C.CFL_SPRUNG_KM, C.CFL_STRECKE_KM, C.CFL_N), dx, dt, schritte, aufzeichnen=1)
    erster = None
    for k, (_, r) in enumerate(lauf.verlauf, start=1):
        if r.min() < -1e-9 or r.max() > fd.rho_j + 1e-9:
            erster = k
            break
    endzeit = schritte * dt
    exakt = R.zellmittel(fd, rho_l, rho_r, C.CFL_SPRUNG_KM, C.CFL_STRECKE_KM, C.CFL_N, endzeit)
    f_ex = front_exakt(fd, rho_l, rho_r, C.CFL_SPRUNG_KM, endzeit)
    niveau = front_niveau(fd, rho_l, rho_r)
    return ZeitschrittAnalyse(
        fd, c, K.cfl_schwelle(fd), schritte, float(lauf.rho.min()), float(lauf.rho.max()),
        int(np.sum((lauf.rho < -1e-9) | (lauf.rho > fd.rho_j + 1e-9))), erster, lauf.bilanzfehler,
        K.front_kreuzung(lauf.rho, dx, niveau), f_ex, float(np.abs(lauf.rho - exakt).sum() * dx), (np.arange(C.CFL_N) + 0.5) * dx, lauf.rho, exakt, endzeit,
    )


def verdict_zeitschritt(a: ZeitschrittAnalyse):
    """Drei Fälle: C <= C* (zulässig), C > C* mit zulässigen Dichten („still falsch“), Dichten außerhalb des zulässigen Bereichs („ungültig“)."""
    if a.ausserhalb > 0:
        return "error", (f"Rechnung ungültig nach {a.erster_verletzter_schritt} Schritten: Dichten von {sig(a.kleinstes)} bis {sig(a.groesstes)} Fz/km (zulässig 0 bis {dez(a.fd.rho_j, 0)}), "
                         f"{a.ausserhalb} von {C.CFL_N} Zellen außerhalb. Auch die Fahrzeugzahl ist nicht mehr verlässlich (Bilanzfehler {sig(a.bilanzfehler, 2)}). "
                         f"Wie weit die Dichten auslaufen, hängt an der Schrittzahl ({a.schritte} hier), nicht nur an C = {dez(a.c, 2)}.")
    front = ""
    if a.front_exakt is not None and not np.isnan(a.front):
        d = a.front - a.front_exakt
        front = f"Front bei x = {dez(a.front)} km (exakt {dez(a.front_exakt)} km)"
        if a.c > a.c_stern and abs(d) > 0.5 * C.CFL_STRECKE_KM / C.CFL_N:
            front = f"Front um {dez(abs(d))} km {'zu weit hinten (gegen die Fahrtrichtung)' if d < 0 else 'zu weit vorn (in Fahrtrichtung)'} (x = {dez(a.front)} km, exakt {dez(a.front_exakt)} km)"
    if a.c <= a.c_stern + 1e-12:
        return "success", (f"C = {dez(a.c, 2)} ≤ C* = {dez(a.c_stern, 2)}: alle Dichten liegen in [0, {dez(a.fd.rho_j, 0)}] ({dez(a.kleinstes, 1)} bis {dez(a.groesstes, 1)} Fz/km), "
                           f"die Fahrzeugzahl ist bis auf Rundung erhalten (Bilanzfehler {sig(a.bilanzfehler, 2)})" + (f"; {front}" if front else "") + f"; L1 = {dez(a.l1)} Fz.")
    return "warning", (f"C = {dez(a.c, 2)} > C* = {dez(a.c_stern, 2)}: still falsch. Alle Dichten bleiben zulässig ({dez(a.kleinstes, 1)} bis {dez(a.groesstes, 1)} Fz/km), "
                       f"die Fahrzeugzahl ist bis auf Rundung erhalten (Bilanzfehler {sig(a.bilanzfehler, 2)}), aber " + (f"{front}" if front else "die Front ist nicht bestimmbar") + f"; L1 = {dez(a.l1)} Fz. "
                       f"Keine Meldung zeigt es an.")


# ------------------------------------------------------------------ Experiment 4: Rückstau am Engpass
ENGPASS_PRESETS = {
    "Knapp über der Kapazität": (2100.0, 2000.0),
    "Stark überlastet": (2400.0, 1200.0),
    "Zufluss unter der Kapazität": (1500.0, 2000.0),
}


def analyse_engpass(q_in: float, q_b: float):
    return M.engpass(K.dreieck(), q_in, q_b, n=C.ENGPASS_N, laenge=C.ENGPASS_STRECKE_KM, ort_engpass=C.ENGPASS_ORT_KM, endzeit=C.ENGPASS_ENDZEIT_H)


def verdict_engpass(e: dict, q_in: float, q_b: float):
    if q_in <= q_b:
        return "info", f"Zufluss {dez(q_in, 0)} Fz/h ≤ Kapazität des Engpasses {dez(q_b, 0)} Fz/h: kein Rückstau, Abfluss gleich Zufluss ({dez(e['abfluss'], 0)} Fz/h)."
    if np.isnan(e["steigung"]):
        return "warning", f"Rückstau, aber die Front ließ sich nicht verfolgen (Abfluss {dez(e['abfluss'], 0)} Fz/h)."
    return "warning", (f"Rückstau: die Front läuft mit {dez(e['steigung'])} km/h gegen die Fahrtrichtung (Rankine-Hugoniot {dez(e['s_rh'])} km/h); nach {dez(C.ENGPASS_ENDZEIT_H)} h ist der Stau "
                       f"{dez(e['rueckstau_km'])} km lang (|s| · t = {dez(abs(e['s_rh']) * C.ENGPASS_ENDZEIT_H)} km). Der Abfluss aus dem Engpass ist {dez(e['abfluss'], 0)} Fz/h, "
                       f"also die Kapazität {dez(q_b, 0)} Fz/h und nicht der Zufluss {dez(q_in, 0)} Fz/h.")


def zufalls_engpass(seed: int):
    """Ein zufälliger Fall (Zufluss, Kapazität) für das Dreieck, aus dem Zufalls-Seed der Demo."""
    return M.zufalls_engpaesse(K.dreieck(), int(seed), 1)[0]


# ------------------------------------------------------------------ Experiment 5: Regel 184
RING_PRESETS = {
    "Ein Fahrzeug": lambda n: (1,) + (0,) * (n - 1),
    "Zwei Fahrzeuge hintereinander": lambda n: (1, 1) + (0,) * (n - 2),
    "Jede zweite Zelle besetzt": lambda n: tuple((i + 1) % 2 for i in range(n)),
    "Leer": lambda n: (0,) * n,
    "Voll": lambda n: (1,) * n,
}


def bruch_text(x) -> str:
    """Bruchzahl als „1/2“ oder „0“ oder „1“."""
    return str(x)


def verdict_regel184(n: int, abweichend: int, alle: int):
    """`abweichend` Zustände von `alle`, in denen das Godunov-CTM von Regel 184 abweicht (live gezählt)."""
    return "success", (f"Regel 184 und die Daganzo-Form mit Q = N stimmen in allen {alle} Zuständen des Rings mit n = {n} überein. Mit Q = N/2 ist die Daganzo-Form das Godunov-CTM, "
                       f"und das weicht in {abweichend} von {alle} Zuständen von Regel 184 ab (nur „leer“ und „voll“ stimmen überein): dort steht ein Bruchwert statt 0/1, ein Fahrzeug wird geteilt.")


# ------------------------------------------------------------------ eingefrorene Reihen für Experiment 2 und die Kernfragen
KONV_NAMEN = {
    "dreieck|stoss_aufbau": "Dreieck, Stoß (Rückstau-Aufbau) 15 → 105",
    "dreieck|kontakt_frei": "Dreieck, lineare Welle im freien Verkehr 20 → 5",
    "dreieck|kontakt_gestaut": "Dreieck, lineare Welle im Stau 100 → 60",
    "dreieck|aufloesung": "Dreieck, Auflösung des Rückstaus 105 → 15",
    "dreieck|kontakt_aufbau_gestaut": "Dreieck, lineare Welle (beide Zustände im Stau, aufsteigend) 60 → 120",
    "greenshields|stoss_aufbau": "Greenshields, Stoß 60 → 130",
    "greenshields|faecher_frei": "Greenshields, Fächer im freien Verkehr 60 → 20",
    "greenshields|faecher_gestaut": "Greenshields, Fächer im Stau 130 → 90",
    "greenshields|aufloesung_120_30": "Greenshields, Auflösung des Rückstaus 120 → 30",
    "greenshields|aufloesung_stark": "Greenshields, starke Auflösung 140 → 10",
}


def konvergenz_schluessel(c=0.9):
    """Schlüssel der eingefrorenen Konvergenzreihen zu einer CFL-Zahl, in der Reihenfolge von KONV_NAMEN."""
    return [f"{k}|{c}" for k in KONV_NAMEN if f"{k}|{c}" in tabelle("konvergenz")["faelle"]]


def konvergenz_fall(schluessel: str) -> dict:
    """Eingefrorene Konvergenzreihe mit Wellenart und Anzeigename des Diagramms (für `verdict_ordnung`)."""
    r = dict(tabelle("konvergenz")["faelle"][schluessel])
    anzeige = "Dreieck" if r["diagramm"] == "dreieck" else "Greenshields"
    r["art"] = wellenart(diagramm_von(anzeige), r["von"], r["nach"])
    r["diagramm"] = anzeige
    return r


def verdict_cfl1(cfl1: dict):
    """Falle „C = 1 ist exakt“: nur wo v_f T / Δx ganzzahlig ist, sonst schwankt der Fehler mit der Zellzahl."""
    ganz = [z for z in cfl1["zeilen"] if z["ganzzahlig"]]
    nicht = [z for z in cfl1["zeilen"] if not z["ganzzahlig"]]
    return "info", (f"Freier Kontakt 20 → 5, Dreieck, C = 1 als Ziel: bei N = {', '.join(str(z['zellen']) for z in ganz)} (v_f T / Δx ganzzahlig) ist der Fehler höchstens {sig(max(z['l1'] for z in ganz), 2)} Fz, "
                    f"bei N = {', '.join(str(z['zellen']) for z in nicht)} (nicht ganzzahlig, wirkliche CFL-Zahl {dez(min(z['c_wirklich'] for z in nicht), 4)} bis {dez(max(z['c_wirklich'] for z in nicht), 4)} statt 1) {sig(min(z['l1'] for z in nicht), 2)} bis {sig(max(z['l1'] for z in nicht), 2)} Fz. "
                    "„Bei C = 1 exakt“ gilt nur für freien Verkehr mit ganzzahliger Schrittzahl.")


def verdict_klassen(cfl: dict, c: float):
    """Verdikt zur eingefrorenen Klassentabelle bei einem C: je Klasse der Anteil bei 20 und bei 160 Schritten und das Urteil nach dem vorab festgelegten Kriterium."""
    namen = {"F": "frei–frei", "G": "gestaut–gestaut", "A": "Auflösung (links gestaut, rechts frei)", "B": "Aufbau (links frei, rechts gestaut)"}
    teile = []
    for k, name in namen.items():
        z20, z160 = cfl["klassen"][f"{k}|{c}|20"], cfl["klassen"][f"{k}|{c}|160"]
        teile.append(f"{name}: {dez(100 * z20['anteil'], 0)} % bei 20 Schritten, {dez(100 * z160['anteil'], 0)} % bei 160 ({z160['urteil']})")
    return "info", (f"C = {dez(c, 3)}, je {cfl['klassen'][f'F|{c}|20']['paare']} Zufallspaare, Dreieck, Anteil der Paare mit einer Zelle außerhalb [0, ρ_j]: " + "; ".join(teile)
                    + ". Kriterium vorab: ab 90 % „divergiert“, bis 10 % „bleibt zulässig“, dazwischen „gemischt“. Die Anteile schwanken mit der Stichprobe.")


def verdict_front_gefroren(front: dict):
    """Eingefrorene Ergebnisse von Front und Abfluss am Engpass (100 Zufallsfälle je Diagramm)."""
    d, g = front["engpass"]["dreieck|800"], front["engpass"]["greenshields|800"]
    return "info", (f"Eingefroren: je {d['anzahl']} zufällige Engpassfälle und Diagramm, N = 800: größte Abweichung der Front von Rankine-Hugoniot {dez(d['groesste'], 3)} km/h (Dreieck) und "
                    f"{dez(g['groesste'], 3)} km/h (Greenshields); größte relative Abweichung des Abflusses von Q_B {sig(max(d['abfluss_rel'], g['abfluss_rel']), 2)}.")


def kernfragen():
    """Die drei Kernantworten aus den eingefrorenen Reihen, jede mit ihren Bedingungen im selben Satz; Rückgabe [(Art, Text), ...]."""
    front, cfl, fein, kv = tabelle("front"), tabelle("cfl"), tabelle("fein"), tabelle("konvergenz")["faelle"]
    dt, st = front["dauertest"], front["stoesse"]
    erhaltung = (
        f"**1. Erhaltung und Front.** Mit einem Fundamentaldiagramm (Dreieck oder Greenshields) und C ≤ 1 blieb die Fahrzeugzahl erhalten: in {dt['laeufe']} Läufen mit Zufallsprofilen (nicht Riemann-Anfangswerten), zwei Engpässen und festen Rändern "
        f"war der relative Bilanzfehler höchstens {sig(dt['bilanz'], 2)}, und nach 300 Schritten lag keine Zelle außerhalb von [0, ρ_j] (C zwischen 0,3 und 1). Die Front eines Sprungs ρ_L < ρ_R lief mit der Rankine-Hugoniot-Geschwindigkeit: größte Abweichung bei N = 800 "
        f"{dez(st['dreieck|800']['groesste'], 2)} km/h (Dreieck) und {dez(st['greenshields|800']['groesste'], 2)} km/h (Greenshields) über je {st['dreieck|800']['anzahl']} zufällige Sprünge (zum Vergleich: eine Zelle je halbe Laufzeit sind {dez(st['dreieck|800']['aufloesung'], 2)} km/h)."
    )
    ordnung09 = lambda name: dez(kv[f"{name}|{C.DEFAULT_C}"]["ordnung"], 2)      # eingefrorene Reihen bei C = 0,9
    f_aufl = fein["faelle"]["aufloesung_120_30"]
    o_tri_stoss = ordnung09("dreieck|stoss_aufbau")
    o_grn_stoss = ordnung09("greenshields|stoss_aufbau")
    o_grn_faecher = ordnung09("greenshields|faecher_frei")
    o_grn_aufl = ordnung09("greenshields|aufloesung_120_30")
    o_tri_kontakt = ordnung09("dreieck|kontakt_frei")
    urteil, mittel = fein_urteil(f_aufl["paarweise"])
    ordnung = (
        f"**2. Ordnung je Wellenart.** Der Fehler gegen die exakte Lösung fiel je nach Welle verschieden schnell (N = 200 bis 25 600, C = 0,9): Stoß Ordnung {o_tri_stoss} (Dreieck, 15 → 105) und "
        f"{o_grn_stoss} (Greenshields, 60 → 130); Greenshields-Fächer {o_grn_faecher} (60 → 20) und {o_grn_aufl} (120 → 30); "
        f"lineare Welle im Dreieck {o_tri_kontakt} (20 → 5). Bei sehr feinen Zellen (N = {tsd(f_aufl['zellen'][0])} bis {tsd(f_aufl['zellen'][-1])}) ist die Ordnung des Fächers 120 → 30 im Mittel der letzten zwei Verdopplungen {dez(mittel, 2)}: "
        f"nach dem vorab festgelegten Kriterium „{urteil}“."
    )
    sf = cfl["still_falsch"]["aufloesung_105_7.5|1.5"]
    front_ex = front_exakt(K.dreieck(), 105.0, 7.5, C.CFL_SPRUNG_KM, M.CFL_ENDZEIT_H)      # Kontakt des freien Verkehrs mit v_f, analytisch wie in Experiment 3
    sf1 = cfl["still_falsch"]["aufloesung_105_7.5|1.0"]
    kl = cfl["klassen"]
    zeitschritt = (
        f"**3. Zeitschritt zu groß.** Bei C > 1 kann die Rechnung ohne Meldung falsch oder ungültig werden, je nach Welle auf zwei Arten (an fünf gemessenen Wellen: drei betroffen, zwei nicht). *Still falsch:* in der Auflösung 105 → 7,5 (Dreieck, N = {C.CFL_N}) bleiben die Dichten bei C = {dez(sf['c_wirklich'], 2)} in [{dez(sf['kleinstes'], 1)}; {dez(sf['groesstes'], 0)}], "
        f"aber die Front liegt bei x = {dez(sf['front'])} km statt {dez(front_ex)} km (bei C = 1: {dez(sf1['front'])} km), L1 = {dez(sf['l1'], 1)} Fz. "
        f"*Ungültig:* bei Zuständen im freien Ast verlassen bei C = 1,25 nach {C.SCHRITTE_WAHL[-1]} Schritten {dez(100 * kl['F|1.25|160']['anteil'], 0)} % von {kl['F|1.25|160']['paare']} Zufallspaaren den Bereich [0, ρ_j] (bei Aufbau {dez(100 * kl['B|1.25|160']['anteil'], 0)} %, "
        f"gestaut–gestaut und Auflösung {dez(100 * max(kl['G|1.25|160']['anteil'], kl['A|1.25|160']['anteil']), 0)} %); das Ausmaß wächst mit der Schrittzahl um Größenordnungen "
        f"(Median der kleinsten Dichte bei 20 / 40 / 80 / 160 Schritten: {' / '.join(sig(kl[f'F|1.25|{s}']['median_kleinstes'], 2) for s in C.SCHRITTE_WAHL)} Fz/km), darum gibt es hier keine Einzelzahl dafür."
    )
    return [("success", erhaltung), ("info", ordnung), ("warning", zeitschritt)]
