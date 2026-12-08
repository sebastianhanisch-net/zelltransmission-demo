"""Kopier-Tests: `ztm_ctm.py` (CTM-Kern) und `ztm_rng.py` (SplitMix64) sind Kopien, die in Schwesterdemos der Linie wörtlich wiederkehren.

Zwei Prüfungen je Datei: (1) gespeicherter Hash über den Quelltext (Zeilenende LF, Präfix `ztm_` durch `@@_` ersetzt; läuft immer);
(2) Vergleich mit dem Nachbarordner, wenn er neben diesem Ordner liegt (überspringt sich sonst, der Hash-Test läuft trotzdem).
Wer den Kern ändert, ändert ihn in allen Kopien und trägt den neuen Hash hier ein."""

import hashlib
from pathlib import Path

import pytest

WURZEL = Path(__file__).resolve().parent.parent
HASH_CTM = "50052510301576dcb0edfffe5aa1ef3f69445c507288935fe41dfe7f2efa7808"
HASH_RNG = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
# Nachbarn: (Ordner, Präfix) der Demos, die den CTM-Kern kopieren; sie sind unveröffentlicht und liegen nur lokal daneben.
NACHBARN = (("kapazitaetsabfall-demo", "kfa_"), ("auffahrt-dosierung-demo", "rmd_"))


def _normiert(pfad: Path, praefix: str) -> str:
    return pfad.read_bytes().decode("utf-8").replace("\r\n", "\n").replace(praefix, "@@_")


def _hash(pfad: Path, praefix: str) -> str:
    return hashlib.sha256(_normiert(pfad, praefix).encode("utf-8")).hexdigest()


def test_ctm_quelltext_stimmt_mit_dem_gespeicherten_hash_ueberein():
    assert _hash(WURZEL / "ztm_ctm.py", "ztm_") == HASH_CTM


def test_rng_quelltext_stimmt_mit_dem_gespeicherten_hash_ueberein():
    assert _hash(WURZEL / "ztm_rng.py", "ztm_") == HASH_RNG


def test_rng_ist_die_vorlage_des_website_repos_falls_vorhanden():
    vorlage = WURZEL.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"
    if not vorlage.is_file():
        pytest.skip("Vorlage nicht neben diesem Ordner")
    assert _normiert(vorlage, "ztm_") == _normiert(WURZEL / "ztm_rng.py", "ztm_")


@pytest.mark.parametrize("ordner, praefix", NACHBARN)
def test_ctm_kopie_im_nachbarordner_ist_gleich_bis_auf_den_praefix(ordner, praefix):
    kopie = WURZEL.parent / ordner / f"{praefix}ctm.py"
    if not kopie.is_file():
        pytest.skip(f"{ordner} liegt nicht neben diesem Ordner")
    assert _normiert(kopie, praefix) == _normiert(WURZEL / "ztm_ctm.py", "ztm_")
