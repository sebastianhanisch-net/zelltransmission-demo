"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Rechenbudget (DEMO-PLAYBOOK §1c): Standardansicht in wenigen Sekunden. Kosten am Regler-Maximum (numpy, ein Lauf; N = Zellen, S = Schritte):
Experiment 1 O(N · S) mit S ≈ 2,4 N (N = 2000: etwa 0,6 s), Experiment 2 live O(N²) bis N = 6400 mit 4 Lagen (etwa 3 s, hinter einem Knopf),
Experiment 3 N = 400 fest (S ≤ 160, unter 0,1 s), Experiment 4 N = 800 fest (2 222 Schritte, etwa 0,3 s). Alles Größere ist eingefroren (`data/`)."""

# --- Seitenleiste: die Welle von Experiment 1 --------------------------------------------------------------------------------------------
DIAGRAMME = ("Dreieck", "Greenshields")
DEFAULT_DIAGRAMM = "Dreieck"
RHO_MIN, RHO_MAX, RHO_STEP = 0.0, 150.0, 0.5       # Dichte in Fz/km (rho_j = 150)
DEFAULT_RHO_L, DEFAULT_RHO_R = 15.0, 105.0
N_MIN, N_MAX, N_STEP, DEFAULT_N = 50, 2000, 50, 800   # Zellen auf 24 km
C_MIN, C_MAX, C_STEP, DEFAULT_C = 0.3, 1.0, 0.05, 0.9    # CFL-Zahl v_f dt / dx (über 1: Experiment 3)

# --- feste Annahmen (Einheiten km, h, Fz je Spur) ------------------------------------------------------------------------------------------
VF, W, RHO_J = 100.0, 20.0, 150.0                  # Dreieck: v_f, w (km/h), rho_j (Fz/km); rho_c = 25, Kapazität 2500 Fz/h
STRECKE_KM, ENDZEIT_H, SPRUNG_KM = 24.0, 0.08, 12.321
ZEIT_SEKUNDEN_JE_STUNDE = 3600.0

# Experiment 2
N_LIVE = tuple(100 * 2**k for k in range(7))         # 100 ... 6400
LAGEN_LIVE = 4

# Experiment 3 (Gegenfall mit w > v_f)
GEGENFALL = (60.0, 100.0)                           # v_f, w mit w > v_f: Schwelle C* = 0,6
CFL_N, CFL_STRECKE_KM, CFL_SPRUNG_KM = 400, 20.0, 8.642
C3_MIN, C3_MAX, C3_STEP, DEFAULT_C3 = 0.5, 2.0, 0.05, 1.5
SCHRITTE_WAHL = (20, 40, 80, 160)
DEFAULT_SCHRITTE = 80

# Experiment 4
Q_IN_MIN, Q_IN_MAX, Q_B_MIN, Q_B_MAX, Q_STEP = 500, 2500, 500, 2500, 50
ENGPASS_N, ENGPASS_STRECKE_KM, ENGPASS_ORT_KM, ENGPASS_ENDZEIT_H = 800, 20.0, 15.0, 0.5
ZUFALLS_SEED_MAX, DEFAULT_ZUFALLS_SEED = 999999, 17

# Experiment 5
RING_MIN, RING_MAX, DEFAULT_RING = 3, 10, 6

COLOR_CTM = "#2F6B65"
COLOR_EXAKT = "#c0392b"
COLOR_OTHER = "rgba(150,150,150,0.55)"
COLOR_LINE = "#4c78a8"

DEFAULT_PRESET = "Rückstau-Aufbau"
PRESETS = {
    "Rückstau-Aufbau": {"diagramm": "Dreieck", "rho_l": 15.0, "rho_r": 105.0, "n": 800, "c": 0.9},
    "Auflösung des Rückstaus": {"diagramm": "Dreieck", "rho_l": 105.0, "rho_r": 7.5, "n": 800, "c": 0.9},
    "Anfahren an der Ampel": {"diagramm": "Greenshields", "rho_l": 150.0, "rho_r": 0.0, "n": 800, "c": 0.9},
    "Fächer im freien Verkehr": {"diagramm": "Greenshields", "rho_l": 60.0, "rho_r": 20.0, "n": 800, "c": 0.9},
    "Lineare Welle (freier Verkehr)": {"diagramm": "Dreieck", "rho_l": 20.0, "rho_r": 5.0, "n": 800, "c": 0.9},
    "Gleichmäßiger Verkehr (kein Sprung)": {"diagramm": "Dreieck", "rho_l": 40.0, "rho_r": 40.0, "n": 800, "c": 0.9},
}
PRESET_HELP = {
    "Rückstau-Aufbau": "Dreieck: vorn Stau (105 Fz/km), hinten freier Verkehr (15 Fz/km). Die Front des Rückstaus läuft gegen die Fahrtrichtung (Stoß).",
    "Auflösung des Rückstaus": "Dreieck: Stau (105 Fz/km) löst sich zu fast leerer Straße (7,5 Fz/km) auf: zwei Kontakte und ein Plateau bei rho_c.",
    "Anfahren an der Ampel": "Greenshields: Fahrzeuge stehen dicht (150 Fz/km), vor ihnen ist die Straße leer. Stetiger Fächer, kein Stoß.",
    "Fächer im freien Verkehr": "Greenshields: freier Verkehr dünnt sich von 60 auf 20 Fz/km aus (Fächer). Ordnung des Fehlers hier unter 1.",
    "Lineare Welle (freier Verkehr)": "Dreieck: beide Zustände im freien Ast (20 und 5 Fz/km): ein Kontakt mit v_f, lineare Welle. Ordnung des Fehlers 1/2.",
    "Gleichmäßiger Verkehr (kein Sprung)": "Beide Seiten 40 Fz/km: es gibt keine Welle. Der Fehler ist null; ein Preset ohne Effekt.",
}
