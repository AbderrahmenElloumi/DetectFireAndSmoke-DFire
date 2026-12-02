"""Tests de la liste des exécutions et du format des fichiers de prédictions."""
import json

import pytest

from feufumee.yolo import EXECUTIONS, PLANCHER_CONFIANCE, ecrire_predictions, executer, nom_execution


def test_la_liste_contient_les_12_executions_prevues():
    assert len(EXECUTIONS) == 12
    assert set(EXECUTIONS) == {
        (modele, graine) for modele in ("yolov8n", "yolov8s", "yolo11n", "yolo11s") for graine in (0, 1, 2)
    }


def test_le_nom_d_execution_indique_le_modele_et_la_graine():
    assert nom_execution("yolo11s", 2) == "yolo11s_graine2"


def _lire_jsonl(fichier):
    return [json.loads(ligne) for ligne in fichier.read_text(encoding="utf-8").splitlines()]


def test_un_enregistrement_par_image_avec_classe_confiance_et_coordonnees_normalisees(tmp_path):
    fichier = tmp_path / "predictions_test.jsonl"
    ecrire_predictions(fichier, [
        ("test/images/a.jpg", [1.0, 0.0], [0.912345, 0.5], [[0.5, 0.4, 0.1, 0.2], [0.123456, 0.654321, 0.3, 0.25]]),
        ("test/images/b.jpg", [], [], []),
    ])
    assert _lire_jsonl(fichier) == [
        {"image": "test/images/a.jpg", "boites": [[1, 0.9123, 0.5, 0.4, 0.1, 0.2], [0, 0.5, 0.1235, 0.6543, 0.3, 0.25]]},
        {"image": "test/images/b.jpg", "boites": []},  # image sans détection : enregistrement avec liste vide
    ]


def test_les_boites_sous_le_plancher_de_confiance_sont_ecartees(tmp_path):
    assert PLANCHER_CONFIANCE == 0.001
    fichier = tmp_path / "predictions_val.jsonl"
    ecrire_predictions(fichier, [("train/images/c.jpg", [0, 1], [0.001, 0.0009], [[0.5, 0.5, 0.1, 0.1]] * 2)])
    assert _lire_jsonl(fichier) == [{"image": "train/images/c.jpg", "boites": [[0, 0.001, 0.5, 0.5, 0.1, 0.1]]}]


def test_un_nom_de_modele_inconnu_est_refuse_avant_tout_calcul(tmp_path):
    with pytest.raises(ValueError, match=r"yolov11s.*yolo11s"):
        executer("yolov11s", 0, tmp_path, tmp_path, tmp_path)
    assert not any(tmp_path.iterdir())  # rien n'est écrit
