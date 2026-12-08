"""Eingefrorene Messreihen (data/ztm_*.json): vollständig, ohne nan, und eine Teilmenge wird mit dem Erzeuger `tools/ztm_make_tables.py` neu gerechnet und verglichen."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

WURZEL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WURZEL / "tools"))

import ztm_make_tables as MT  # noqa: E402


def _alle_zahlen(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _alle_zahlen(v)
    elif isinstance(x, list):
        for v in x:
            yield from _alle_zahlen(v)
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        yield x


@pytest.mark.parametrize("name", list(MT.TEILE))
def test_datei_ist_da_und_hat_nur_endliche_zahlen(name):
    pfad = WURZEL / "data" / f"ztm_{name}.json"
    assert pfad.is_file()
    daten = json.loads(pfad.read_text(encoding="utf-8"))
    assert daten and all(np.isfinite(z) for z in _alle_zahlen(daten))
    assert b"\r\n" not in pfad.read_bytes()                       # LF, auch unter Windows


def test_konvergenz_reihen_haben_acht_zellzahlen_und_wachsende_n():
    f = json.loads((WURZEL / "data" / "ztm_konvergenz.json").read_text(encoding="utf-8"))["faelle"]
    for k, r in f.items():
        assert r["zellen"] == sorted(r["zellen"]) and r["zellen"][0] == 200 and len(r["zellen"]) == (8 if k.endswith("|0.9") else 6), k
        assert len(r["fehler"]) == len(r["zellen"]) and all(e > 0 for e in r["fehler"]), k


def test_erzeuger_pruefung_rechnet_eine_teilmenge_neu_und_findet_keine_abweichung(capsys):
    """`--check` des Erzeugers: Konvergenz bis N = 1600, feine Zellen (zwei Zellzahlen), Zeitschritt, C = 1, Lagen, Regel 184 bis n = 12, Front N = 200, Dauertest."""
    assert MT.pruefen() == 0
    assert "0 Fehler" in capsys.readouterr().out


def test_erzeuger_pruefung_meldet_eine_veraenderte_datei(tmp_path, monkeypatch, capsys):
    """Gegenprobe: wird eine Zahl in einer Datei verändert, schlägt die Prüfung an (sonst wäre sie wirkungslos)."""
    import shutil

    shutil.copytree(WURZEL / "data", tmp_path / "data")
    pfad = tmp_path / "data" / "ztm_cfl1.json"
    d = json.loads(pfad.read_text(encoding="utf-8"))
    d["zeilen"][1]["l1"] *= 1.5
    pfad.write_text(json.dumps(d), encoding="utf-8")
    monkeypatch.setattr(MT, "DATA", tmp_path / "data")
    assert MT.pruefen() == 1
    assert "cfl1" in capsys.readouterr().out
