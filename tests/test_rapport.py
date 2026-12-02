"""Tests du tableau de comparaison des modèles et de la relecture des CSV."""
import math

from feufumee.rapport import lire_csv, tableau_comparaison


def _resume(modele, mesure, moyenne, ecart_type, partie="test", choix_seuil="sans_seuil", classe="toutes"):
    return {"modele": modele, "rappel_cible": 0.9, "partie": partie, "choix_seuil": choix_seuil, "mesure": mesure,
            "classe": classe, "moyenne": moyenne, "ecart_type": ecart_type, "nombre_graines": 3}


def test_le_tableau_donne_moyenne_et_ecart_type_et_marque_la_ligne_de_base():
    resume = [_resume("yolov8n", "mAP50", 0.7471, 0.0042), _resume("yolo11s", "mAP50", 0.7612, 0.0031)]
    colonnes = {"mAP@0,5 (test)": ("test", "sans_seuil", "mAP50", "toutes")}
    latences = {"yolov8n": {"gpu": (5.12, 0.31)}, "yolo11s": {"gpu": (8.0, 0.5)}}
    tableau = tableau_comparaison(resume, colonnes, latences)
    lignes = tableau.splitlines()
    assert lignes[0] == "| Modèle | mAP@0,5 (test) | Latence GPU (ms) |"
    # ordre fixe des modèles (YOLOv8 puis YOLO11), ligne de base marquée, virgule décimale
    assert lignes[2] == "| YOLOv8n (référence) | 0,747 ± 0,004 | 5,1 ± 0,3 |"
    assert lignes[3] == "| YOLO11s | 0,761 ± 0,003 | 8,0 ± 0,5 |"


def test_un_csv_relu_rend_les_nombres_et_garde_le_texte(tmp_path):
    (tmp_path / "r.csv").write_text("modele,graine,valeur,ecart_type\nyolov8n,2,0.25,nan\n", encoding="utf-8")
    [ligne] = lire_csv(tmp_path / "r.csv")
    assert (ligne["modele"], ligne["graine"], ligne["valeur"]) == ("yolov8n", 2, 0.25)
    assert math.isnan(ligne["ecart_type"])
