"""Tests de la lecture des résultats, des poids et des textes d'alerte de la Démonstration."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from feufumee.yolo import IOU_NMS, TAILLE_IMAGE
from feufumee.demonstration import (
    AVERTISSEMENT, bandeau_alerte, bandeau_alerte_video, chemin_poids, dessiner, lire_resultats, predire,
)

FUMEE, FEU = 0, 1


def _resultats(dossier):
    """Un dossier `resultats/` minimal : modèle retenu yolo11s graine 0, plus une autre graine et un autre modèle."""
    (dossier / "modele_retenu.json").write_text(json.dumps({
        "modele": "yolo11s", "graine": 0, "seuil_calibre": 0.2625, "fichier_poids": "yolo11s_graine0.pt",
    }), encoding="utf-8")
    lignes = ["modele,graine,rappel_cible,partie,choix_seuil,mesure,classe,valeur"]
    for modele, graine, decalage in (("yolo11s", 0, 0.0), ("yolo11s", 1, 0.1), ("yolov8n", 0, 0.2)):
        for partie in ("val", "test"):
            ajout = decalage + (0.05 if partie == "val" else 0.0)
            lignes += [
                f"{modele},{graine},0.9,{partie},sans_seuil,mAP50,toutes,{0.7608 + ajout}",
                f"{modele},{graine},0.9,{partie},sans_seuil,mAP50-95,toutes,{0.4344 + ajout}",
                f"{modele},{graine},0.9,{partie},defaut,rappel_image,toutes,{0.5 + ajout}",
                f"{modele},{graine},0.9,{partie},calibre,rappel_image,toutes,{0.9270 + ajout}",
                f"{modele},{graine},0.9,{partie},calibre,taux_fausses_alertes,toutes,{0.01646 + ajout}",
                f"{modele},{graine},0.9,{partie},calibre,rappel_petits_foyers,toutes,{0.5683 + ajout}",
            ]
    (dossier / "executions.csv").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    (dossier / "latence.csv").write_text(
        "modele,appareil,moyenne_ms,ecart_type_ms\n"
        "yolov8n,cuda:0,7.0,1.6\nyolov8n,cpu,25.0,2.5\n"
        "yolo11s,cuda:0,8.62,2.2\nyolo11s,cpu,56.7,4.6\n",
        encoding="utf-8",
    )
    return dossier


def test_les_resultats_donnent_le_modele_retenu_et_son_seuil_calibre(tmp_path):
    retenu, _ = lire_resultats(_resultats(tmp_path))
    assert (retenu["modele"], retenu["graine"], retenu["seuil_calibre"]) == ("yolo11s", 0, 0.2625)


def test_les_metriques_sont_celles_du_test_pour_la_graine_chargee_avec_virgule_decimale(tmp_path):
    _, metriques = lire_resultats(_resultats(tmp_path))
    assert metriques == [
        ("mAP@0,5", "0,761"),
        ("mAP@0,5:0,95", "0,434"),
        ("Rappel au niveau de l'image (seuil calibré)", "0,927"),
        ("Taux de Fausses alertes sur les Images négatives (seuil calibré)", "0,016"),
        ("Rappel des Petits foyers (seuil calibré)", "0,568"),
        ("Latence GPU (ms)", "8,6"),
        ("Latence CPU (ms)", "56,7"),
    ]


def test_les_poids_sont_cherches_dans_le_dossier_des_poids(tmp_path):
    (tmp_path / "yolo11s_graine0.pt").write_bytes(b"poids")
    assert chemin_poids(tmp_path, {"fichier_poids": "yolo11s_graine0.pt"}) == tmp_path / "yolo11s_graine0.pt"


def test_des_poids_absents_donnent_une_erreur_qui_dit_ou_les_mettre(tmp_path):
    with pytest.raises(FileNotFoundError, match="yolo11s_graine0.pt"):
        chemin_poids(tmp_path, {"fichier_poids": "yolo11s_graine0.pt"})


def test_sans_detection_pas_d_alerte():
    assert bandeau_alerte([]) == "Aucune détection au-dessus du seuil : pas d'alerte."


def test_une_detection_declenche_l_alerte_experimentale_avec_le_compte_par_classe():
    assert bandeau_alerte([FUMEE, FEU, FUMEE]) == (
        "**ALERTE EXPÉRIMENTALE** (non certifiée) : feu (1), fumée (2)."
    )


def test_la_video_sans_detection_ne_declenche_pas_d_alerte():
    assert bandeau_alerte_video([[], [], []], images_par_seconde=10) == (
        "Aucune détection au-dessus du seuil sur les 3 images de la vidéo : pas d'alerte."
    )


def test_la_video_compte_les_images_en_alerte_et_donne_le_moment_de_la_premiere():
    classes = [[], [], [], [FEU], [FEU, FUMEE], []]
    assert bandeau_alerte_video(classes, images_par_seconde=2) == (
        "**ALERTE EXPÉRIMENTALE** (non certifiée) sur 2 images de la vidéo sur 6, "
        "première à 1,5 s : feu (2), fumée (1)."
    )


def test_le_dessin_garde_la_taille_de_l_image_et_trace_les_boites():
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    dessin = dessiner(image, [FEU], [0.52], [[10, 20, 60, 80]])
    assert dessin.shape == image.shape
    assert dessin.any()
    assert not image.any()  # l'image d'origine n'est pas modifiée


class _Tenseur(list):
    def int(self):
        return _Tenseur(int(v) for v in self)

    def tolist(self):
        return list(self)


class _ModeleFactice:
    """Remplace un modèle Ultralytics : garde l'image et les réglages reçus, renvoie une détection."""

    def predict(self, image, **reglages):
        self.image, self.reglages = image, reglages
        boites = SimpleNamespace(cls=_Tenseur([1.0]), conf=_Tenseur([0.6]), xyxy=_Tenseur([[1, 2, 3, 4]]))
        return [SimpleNamespace(boxes=boites)]


def test_la_prediction_donne_au_modele_une_image_bgr_et_les_reglages_de_l_evaluation():
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[..., 0] = 255  # rouge en RGB
    modele = _ModeleFactice()
    assert predire(modele, image, 0.3) == ([1], [0.6], [[1, 2, 3, 4]])
    assert (modele.image[..., 2] == 255).all() and not modele.image[..., 0].any()  # rouge en dernier : BGR
    assert modele.reglages == {"conf": 0.3, "iou": IOU_NMS, "imgsz": TAILLE_IMAGE, "verbose": False}


def test_l_avertissement_dit_que_ce_n_est_pas_un_systeme_certifie():
    assert "prototype de recherche" in AVERTISSEMENT
    assert "pas un système de sécurité certifié" in AVERTISSEMENT
