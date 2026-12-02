"""Tests de l'évaluation sur de petits fichiers écrits à la main, aux réponses connues."""
import csv
import json
import math

import pytest
from PIL import Image

from feufumee.evaluation import (
    agreger, calibrer_seuil, choisir_modele, evaluer_campagne, evaluer_execution, fausses_alertes, lire_predictions,
    lire_verite, mesures, petits_foyers_manques,
)

FUMEE, FEU = 0, 1


def _ajouter_image(racine, image, etiquettes=None, taille=(640, 640)):
    """Crée l'image `image` (chemin relatif, ex. `test/images/a.jpg`) et son fichier d'étiquettes.

    `etiquettes` : liste de (classe, x, y, largeur, hauteur). None : pas de fichier (Image négative).
    """
    partie, _, nom = image.split("/")
    (racine / partie / "images").mkdir(parents=True, exist_ok=True)
    (racine / partie / "labels").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", taille).save(racine / partie / "images" / nom)
    if etiquettes is not None:
        lignes = "".join(" ".join(str(v) for v in e) + "\n" for e in etiquettes)
        (racine / partie / "labels" / nom.replace(".jpg", ".txt")).write_text(lignes)


def _ecrire_predictions(fichier, predictions):
    """`predictions` : {image: [[classe, confiance, x, y, largeur, hauteur], ...]}, même format que l'export."""
    fichier.write_text("".join(json.dumps({"image": i, "boites": b}) + "\n" for i, b in predictions.items()))
    return fichier


def _evaluer(tmp_path, images, predictions, seuil):
    """`images` : {image: étiquettes (voir _ajouter_image) ou (étiquettes, taille)}."""
    racine = tmp_path / "D-Fire"
    for image, etiquettes in images.items():
        if isinstance(etiquettes, tuple):
            _ajouter_image(racine, image, *etiquettes)
        else:
            _ajouter_image(racine, image, etiquettes)
    lues = lire_predictions(_ecrire_predictions(tmp_path / "predictions_test.jsonl", predictions))
    return mesures(lues, lire_verite(racine, list(images)), seuil)


def test_precision_rappel_et_f1_par_classe_avec_iou_0_5_et_meme_classe(tmp_path):
    images = {
        "test/images/a.jpg": [(FEU, 0.5, 0.5, 0.2, 0.2), (FUMEE, 0.2, 0.2, 0.2, 0.2)],
        "test/images/b.jpg": [(FEU, 0.5, 0.5, 0.4, 0.4)],
    }
    predictions = {
        "test/images/a.jpg": [
            [FEU, 0.9, 0.5, 0.5, 0.2, 0.2],     # feu exact : vrai positif
            [FEU, 0.8, 0.2, 0.2, 0.2, 0.2],     # bonne place, mauvaise classe : faux positif feu
            [FUMEE, 0.7, 0.25, 0.2, 0.2, 0.2],  # décalée de 0,05 : IoU = 0,6 >= 0,5, vrai positif fumée
        ],
        "test/images/b.jpg": [
            [FEU, 0.9, 0.5, 0.5, 0.4, 0.2],     # moitié de la boîte : IoU = 0,5, vrai positif (seuil inclus)
            [FEU, 0.6, 0.5, 0.5, 0.4, 0.4],     # doublon d'une boîte déjà trouvée : faux positif
        ],
    }
    m = _evaluer(tmp_path, images, predictions, seuil=0.25)
    # feu : 2 vrais positifs, 2 faux positifs, 0 manqué
    assert m[("precision", "fire")] == pytest.approx(0.5)
    assert m[("rappel", "fire")] == pytest.approx(1.0)
    assert m[("f1", "fire")] == pytest.approx(2 / 3)
    # fumée : 1 vrai positif, 0 faux positif, 0 manqué
    assert m[("precision", "smoke")] == pytest.approx(1.0)
    assert m[("rappel", "smoke")] == pytest.approx(1.0)
    assert m[("f1", "smoke")] == pytest.approx(1.0)


def test_une_boite_sous_l_iou_0_5_ne_compte_pas(tmp_path):
    images = {"test/images/a.jpg": [(FEU, 0.5, 0.5, 0.2, 0.2)]}
    # décalée de 0,1 : intersection 0,1 x 0,2, union 0,06 : IoU = 1/3
    predictions = {"test/images/a.jpg": [[FEU, 0.9, 0.6, 0.5, 0.2, 0.2]]}
    m = _evaluer(tmp_path, images, predictions, seuil=0.25)
    assert m[("precision", "fire")] == 0
    assert m[("rappel", "fire")] == 0
    assert m[("f1", "fire")] == 0


def test_les_detections_sous_le_seuil_sont_ignorees_et_le_seuil_est_inclus(tmp_path):
    images = {"test/images/a.jpg": [(FEU, 0.5, 0.5, 0.2, 0.2)], "test/images/n.jpg": None}
    predictions = {
        "test/images/a.jpg": [[FEU, 0.5, 0.5, 0.5, 0.2, 0.2]],  # confiance égale au seuil : gardée
        "test/images/n.jpg": [[FEU, 0.4999, 0.5, 0.5, 0.2, 0.2]],  # sous le seuil : ignorée
    }
    m = _evaluer(tmp_path, images, predictions, seuil=0.5)
    assert m[("precision", "fire")] == 1
    assert m[("taux_fausses_alertes", "toutes")] == 0


def test_sans_aucune_detection_le_rappel_est_nul_et_la_precision_non_definie(tmp_path):
    images = {"test/images/a.jpg": [(FEU, 0.5, 0.5, 0.2, 0.2), (FUMEE, 0.5, 0.5, 0.6, 0.6)], "test/images/n.jpg": None}
    m = _evaluer(tmp_path, images, {"test/images/a.jpg": [], "test/images/n.jpg": []}, seuil=0.25)
    for classe in ("fire", "smoke"):
        assert m[("rappel", classe)] == 0
        assert m[("f1", classe)] == 0
        assert math.isnan(m[("precision", classe)])  # aucune détection : précision non définie
    assert m[("rappel_image", "toutes")] == 0
    assert m[("taux_fausses_alertes", "toutes")] == 0


def test_sur_des_images_sans_verite_terrain_toute_detection_est_un_faux_positif(tmp_path):
    images = {"test/images/n1.jpg": None, "test/images/n2.jpg": []}  # sans fichier, fichier vide
    predictions = {"test/images/n1.jpg": [[FEU, 0.9, 0.5, 0.5, 0.2, 0.2]], "test/images/n2.jpg": []}
    m = _evaluer(tmp_path, images, predictions, seuil=0.25)
    assert m[("precision", "fire")] == 0
    assert math.isnan(m[("rappel", "fire")])  # aucune boîte de feu à trouver : rappel non défini
    assert math.isnan(m[("rappel_image", "toutes")])  # aucune image avec feu ou fumée


def test_rappel_image_et_taux_de_fausses_alertes_sur_les_images_negatives(tmp_path):
    images = {
        "test/images/p1.jpg": [(FEU, 0.5, 0.5, 0.2, 0.2)],
        "test/images/p2.jpg": [(FUMEE, 0.5, 0.5, 0.2, 0.2)],
        "test/images/p3.jpg": [(FEU, 0.5, 0.5, 0.2, 0.2)],
        "test/images/p4.jpg": [(FEU, 0.5, 0.5, 0.2, 0.2)],
        "test/images/n1.jpg": None,
        "test/images/n2.jpg": None,
        "test/images/n3.jpg": None,
        "test/images/n4.jpg": None,
    }
    predictions = {
        "test/images/p1.jpg": [[FEU, 0.9, 0.5, 0.5, 0.2, 0.2]],
        # Vue « alerte » : une détection de n'importe quelle classe, n'importe où, déclenche l'alerte.
        "test/images/p2.jpg": [[FEU, 0.9, 0.1, 0.1, 0.1, 0.1]],
        "test/images/p3.jpg": [[FEU, 0.1, 0.5, 0.5, 0.2, 0.2]],  # sous le seuil : image manquée
        "test/images/p4.jpg": [],
        "test/images/n1.jpg": [[FUMEE, 0.3, 0.5, 0.5, 0.2, 0.2]],  # Fausse alerte
        "test/images/n2.jpg": [[FEU, 0.1, 0.5, 0.5, 0.2, 0.2]],  # sous le seuil
        "test/images/n3.jpg": [],
        "test/images/n4.jpg": [],
    }
    m = _evaluer(tmp_path, images, predictions, seuil=0.25)
    assert m[("rappel_image", "toutes")] == pytest.approx(0.5)
    assert m[("taux_fausses_alertes", "toutes")] == pytest.approx(0.25)


def test_rappel_par_taille_de_boite_avec_le_seuil_des_petits_foyers_a_640_pixels(tmp_path):
    # Image de 1280 x 640 : ramenée à 640 px de côté maximal, elle est divisée par 2.
    # Boîte 0,04 x 0,08 : 51,2 x 51,2 px, soit 25,6 x 25,6 à 640 px : Petit foyer (aire < 32 x 32).
    # (Un calcul naïf « coordonnée x 640 » donnerait 25,6 x 51,2 = 1 311 px² : pas un Petit foyer.)
    # Boîte 0,06 x 0,12 : 38,4 x 38,4 à 640 px : autre boîte.
    images = {
        "test/images/large.jpg": ([(FEU, 0.2, 0.5, 0.04, 0.08), (FEU, 0.7, 0.5, 0.06, 0.12)], (1280, 640)),
        "test/images/carre.jpg": ([(FUMEE, 0.2, 0.5, 0.04, 0.04), (FUMEE, 0.7, 0.5, 0.06, 0.06)], (640, 640)),
    }
    predictions = {
        "test/images/large.jpg": [[FEU, 0.9, 0.2, 0.5, 0.04, 0.08]],  # petit feu trouvé, grand feu manqué
        "test/images/carre.jpg": [[FUMEE, 0.9, 0.7, 0.5, 0.06, 0.06]],  # petite fumée manquée, grande trouvée
    }
    m = _evaluer(tmp_path, images, predictions, seuil=0.25)
    assert m[("rappel_petits_foyers", "fire")] == 1
    assert m[("rappel_autres_boites", "fire")] == 0
    assert m[("rappel_petits_foyers", "smoke")] == 0
    assert m[("rappel_autres_boites", "smoke")] == 1
    assert m[("rappel_petits_foyers", "toutes")] == pytest.approx(0.5)
    assert m[("rappel_autres_boites", "toutes")] == pytest.approx(0.5)


@pytest.fixture
def validation(tmp_path):
    """5 images avec feu (meilleures confiances 0,9 / 0,8 / 0,6 / 0,3 / aucune) et 1 Image négative."""
    racine = tmp_path / "D-Fire"
    confiances = {"p1": [0.9, 0.2], "p2": [0.8], "p3": [0.6], "p4": [0.3], "p5": []}
    predictions = {}
    for nom, liste in confiances.items():
        _ajouter_image(racine, f"train/images/{nom}.jpg", [(FEU, 0.5, 0.5, 0.2, 0.2)])
        predictions[f"train/images/{nom}.jpg"] = [[FEU, c, 0.5, 0.5, 0.2, 0.2] for c in liste]
    _ajouter_image(racine, "train/images/n1.jpg", None)
    predictions["train/images/n1.jpg"] = [[FUMEE, 0.95, 0.5, 0.5, 0.2, 0.2]]  # n'entre pas dans le rappel
    lues = lire_predictions(_ecrire_predictions(tmp_path / "predictions_val.jsonl", predictions))
    return lues, lire_verite(racine, list(predictions))


@pytest.mark.parametrize("rappel_cible, attendu", [(0.2, 0.9), (0.6, 0.6), (0.7, 0.3), (0.8, 0.3)])
def test_la_calibration_renvoie_le_seuil_le_plus_haut_qui_atteint_le_rappel_image_cible(validation, rappel_cible, attendu):
    predictions, verite = validation
    seuil = calibrer_seuil(predictions, verite, rappel_cible)
    assert seuil == attendu
    assert mesures(predictions, verite, seuil)[("rappel_image", "toutes")] >= rappel_cible
    assert mesures(predictions, verite, seuil + 1e-4)[("rappel_image", "toutes")] < rappel_cible


def test_un_rappel_cible_inatteignable_est_signale_par_none(validation):
    predictions, verite = validation
    assert calibrer_seuil(predictions, verite, 1.0) is None  # p5 n'a aucune détection


@pytest.mark.parametrize("rappel_cible", [0, -0.1, 1.2])
def test_un_rappel_cible_hors_de_0_1_est_refuse(validation, rappel_cible):
    with pytest.raises(ValueError, match="rappel cible"):
        calibrer_seuil(*validation, rappel_cible)


def test_la_calibration_sans_image_positive_est_refusee(tmp_path):
    racine = tmp_path / "D-Fire"
    _ajouter_image(racine, "train/images/n1.jpg", None)
    predictions = lire_predictions(_ecrire_predictions(tmp_path / "p.jsonl", {"train/images/n1.jpg": []}))
    with pytest.raises(ValueError, match="aucune image avec feu ou fumée"):
        calibrer_seuil(predictions, lire_verite(racine, ["train/images/n1.jpg"]), 0.9)


# mAP tel que `yolo.executer` l'écrit dans metriques.json (calculé par Ultralytics).
MAP_ULTRALYTICS = {
    partie: {"mAP50": base, "mAP50-95": base / 2,
             "par_classe": {"smoke": {"mAP50": base + 0.1, "mAP50-95": 0.3}, "fire": {"mAP50": base - 0.1, "mAP50-95": 0.2}}}
    for partie, base in (("val", 0.6), ("test", 0.7))
}


def _execution(tmp_path, val, test, modele="yolov8n", graine=1):
    """Dossier d'exécution comme l'archive de `yolo.executer` : listes, metriques.json, prédictions.

    `val`, `test` : {image: (étiquettes, prédictions)}. Renvoie (dossier, racine D-Fire).
    """
    racine, dossier = tmp_path / "D-Fire", tmp_path / f"{modele}_graine{graine}"
    (dossier / "listes").mkdir(parents=True)
    (dossier / "metriques.json").write_text(json.dumps({"modele": modele, "graine": graine, **MAP_ULTRALYTICS}))
    for partie, contenu in (("val", val), ("test", test)):
        for image, (etiquettes, _) in contenu.items():
            _ajouter_image(racine, image, etiquettes)
        (dossier / "listes" / f"{partie}.txt").write_text("".join(f"{i}\n" for i in contenu))
        _ecrire_predictions(dossier / f"predictions_{partie}.jsonl", {i: p for i, (_, p) in contenu.items()})
    return dossier, racine


def _valeur(lignes, partie, choix_seuil, mesure, classe="toutes"):
    trouvees = [
        l["valeur"] for l in lignes
        if (l["partie"], l["choix_seuil"], l["mesure"], l["classe"]) == (partie, choix_seuil, mesure, classe)
    ]
    assert len(trouvees) == 1, trouvees
    return trouvees[0]


FEU_CENTRE = (FEU, 0.5, 0.5, 0.2, 0.2)


@pytest.fixture
def execution(tmp_path):
    val = {
        "train/images/p1.jpg": ([FEU_CENTRE], [[FEU, 0.9, 0.5, 0.5, 0.2, 0.2]]),
        "train/images/p2.jpg": ([FEU_CENTRE], [[FEU, 0.4, 0.5, 0.5, 0.2, 0.2]]),
        "train/images/n1.jpg": (None, []),
    }
    test = {
        "test/images/q1.jpg": ([FEU_CENTRE], [[FEU, 0.3, 0.5, 0.5, 0.2, 0.2]]),
        "test/images/m1.jpg": (None, [[FEU, 0.35, 0.5, 0.5, 0.2, 0.2]]),
    }
    return _execution(tmp_path, val, test)


def test_le_seuil_calibre_sur_la_validation_est_applique_au_test_et_compare_au_seuil_par_defaut(execution):
    dossier, racine = execution
    lignes = evaluer_execution(dossier, racine, rappel_cible=1.0)
    assert {(l["modele"], l["graine"], l["rappel_cible"]) for l in lignes} == {("yolov8n", 1, 1.0)}
    for partie in ("val", "test"):
        assert _valeur(lignes, partie, "defaut", "seuil") == 0.25
        assert _valeur(lignes, partie, "calibre", "seuil") == 0.4  # 2e meilleure confiance de validation
    assert _valeur(lignes, "val", "calibre", "rappel_image") == 1
    # Au seuil par défaut, le test a son feu et une Fausse alerte ; au seuil calibré, ni l'un ni l'autre.
    assert _valeur(lignes, "test", "defaut", "rappel_image") == 1
    assert _valeur(lignes, "test", "defaut", "taux_fausses_alertes") == 1
    assert _valeur(lignes, "test", "calibre", "rappel_image") == 0
    assert _valeur(lignes, "test", "calibre", "taux_fausses_alertes") == 0


def test_chaque_mesure_est_ecrite_pour_chaque_partie_et_chaque_seuil(execution):
    lignes = evaluer_execution(*execution, rappel_cible=1.0)
    attendues = (
        {(m, c) for m in ("precision", "rappel", "f1", "rappel_petits_foyers", "rappel_autres_boites") for c in ("smoke", "fire")}
        | {("rappel_petits_foyers", "toutes"), ("rappel_autres_boites", "toutes")}
        | {("rappel_image", "toutes"), ("taux_fausses_alertes", "toutes"), ("seuil", "toutes")}
    )
    for partie in ("val", "test"):
        for choix in ("defaut", "calibre"):
            assert {(l["mesure"], l["classe"]) for l in lignes if (l["partie"], l["choix_seuil"]) == (partie, choix)} == attendues
    sans_seuil = {(m, c) for m in ("mAP50", "mAP50-95") for c in ("smoke", "fire", "toutes")}
    for partie in ("val", "test"):
        assert {(l["mesure"], l["classe"]) for l in lignes if (l["partie"], l["choix_seuil"]) == (partie, "sans_seuil")} == sans_seuil
    assert len(lignes) == 4 * len(attendues) + 2 * len(sans_seuil)


def test_le_map_d_ultralytics_est_repris_sans_seuil_pour_chaque_partie_et_chaque_classe(execution):
    lignes = evaluer_execution(*execution, rappel_cible=1.0)
    assert _valeur(lignes, "val", "sans_seuil", "mAP50") == 0.6
    assert _valeur(lignes, "test", "sans_seuil", "mAP50-95") == 0.35
    assert _valeur(lignes, "test", "sans_seuil", "mAP50", "smoke") == pytest.approx(0.8)
    assert _valeur(lignes, "val", "sans_seuil", "mAP50-95", "fire") == 0.2


def test_un_rappel_cible_inatteignable_est_signale_et_seul_le_seuil_par_defaut_est_evalue(tmp_path):
    val = {"train/images/p1.jpg": ([FEU_CENTRE], [])}  # aucune détection : aucun seuil n'atteint le rappel cible
    test = {"test/images/q1.jpg": ([FEU_CENTRE], [])}
    with pytest.warns(UserWarning, match="inatteignable"):
        lignes = evaluer_execution(*_execution(tmp_path, val, test), rappel_cible=0.9)
    assert {l["choix_seuil"] for l in lignes} == {"defaut", "sans_seuil"}  # aucun seuil calibré


def test_un_fichier_de_predictions_qui_ne_couvre_pas_la_liste_d_images_est_refuse(tmp_path):
    dossier, racine = _execution(tmp_path, {"train/images/p1.jpg": ([FEU_CENTRE], [])}, {"test/images/q1.jpg": ([FEU_CENTRE], [])})
    (dossier / "listes" / "test.txt").write_text("test/images/q1.jpg\ntest/images/q2.jpg\n")
    with pytest.raises(ValueError, match=r"predictions_test\.jsonl.*q2\.jpg"):
        evaluer_execution(dossier, racine, rappel_cible=0.9)


def _ligne(modele, graine, valeur, mesure="rappel", classe="fire"):
    return {"modele": modele, "graine": graine, "rappel_cible": 0.9, "partie": "test", "choix_seuil": "defaut",
            "mesure": mesure, "classe": classe, "valeur": valeur}


def test_l_agregation_donne_moyenne_et_ecart_type_sur_les_graines_par_modele():
    lignes = [_ligne("yolov8n", g, v) for g, v in ((0, 0.5), (1, 0.6), (2, 0.7))]
    lignes += [_ligne("yolo11n", g, v) for g, v in ((0, 0.2), (1, 0.2), (2, 0.8))]
    lignes += [_ligne("yolov8n", 0, 0.1, mesure="precision")]
    resume = {(r["modele"], r["mesure"]): r for r in agreger(lignes)}
    assert len(resume) == 3
    v8 = resume[("yolov8n", "rappel")]
    assert (v8["rappel_cible"], v8["partie"], v8["choix_seuil"], v8["classe"]) == (0.9, "test", "defaut", "fire")
    assert v8["moyenne"] == pytest.approx(0.6)
    assert v8["ecart_type"] == pytest.approx(0.1)  # écart-type d'échantillon (n - 1) : 3 graines
    assert v8["nombre_graines"] == 3
    assert resume[("yolo11n", "rappel")]["moyenne"] == pytest.approx(0.4)
    assert resume[("yolo11n", "rappel")]["ecart_type"] == pytest.approx(math.sqrt(0.12))
    assert resume[("yolov8n", "precision")]["nombre_graines"] == 1
    assert math.isnan(resume[("yolov8n", "precision")]["ecart_type"])  # une seule graine : non défini


def test_une_valeur_non_definie_rend_la_moyenne_non_definie():
    resume = agreger([_ligne("yolov8n", 0, 0.5), _ligne("yolov8n", 1, math.nan)])
    assert math.isnan(resume[0]["moyenne"])


def test_la_campagne_ecrit_les_deux_fichiers_csv_au_format_fixe(execution, tmp_path):
    dossier, racine = execution
    sortie = tmp_path / "results"
    lignes, resume = evaluer_campagne([dossier], racine, rappel_cible=1.0, sortie=sortie)
    with open(sortie / "executions.csv", encoding="utf-8", newline="") as f:
        executions = list(csv.DictReader(f))
    with open(sortie / "resume.csv", encoding="utf-8", newline="") as f:
        lues = list(csv.DictReader(f))
    assert list(executions[0]) == ["modele", "graine", "rappel_cible", "partie", "choix_seuil", "mesure", "classe", "valeur"]
    assert list(lues[0]) == ["modele", "rappel_cible", "partie", "choix_seuil", "mesure", "classe", "moyenne", "ecart_type", "nombre_graines"]
    assert len(executions) == len(lignes) and len(lues) == len(resume) == len(lignes)  # une seule graine
    seuil = next(l for l in executions if (l["partie"], l["choix_seuil"], l["mesure"]) == ("test", "calibre", "seuil"))
    assert float(seuil["valeur"]) == 0.4


def test_le_nombre_d_images_requis_n_est_pas_gonfle_par_l_arrondi_des_flottants():
    # 0,07 x 100 vaut 7,000000000000001 en flottant : il faut 7 images, pas 8.
    verite = {f"p{i}": [(FEU, 0.5, 0.5, 0.2, 0.2, False)] for i in range(100)}
    predictions = {f"p{i}": [(FEU, (100 - i) / 100, 0.5, 0.5, 0.2, 0.2)] for i in range(100)}
    assert calibrer_seuil(predictions, verite, 0.07) == 0.94  # 7e meilleure confiance


def test_les_petits_foyers_manques_sont_listes_et_les_autres_boites_ignorees(tmp_path):
    racine = tmp_path / "D-Fire"
    petit_feu, petit_trouve = (FEU, 0.2, 0.2, 0.04, 0.04), (FUMEE, 0.7, 0.7, 0.04, 0.04)  # 25,6 px de côté à 640 px
    grand = (FEU, 0.5, 0.5, 0.3, 0.3)
    _ajouter_image(racine, "test/images/a.jpg", [petit_feu, petit_trouve, grand])
    _ajouter_image(racine, "test/images/b.jpg", None)
    predictions = {
        "test/images/a.jpg": [
            [FUMEE, 0.9, 0.7, 0.7, 0.04, 0.04],  # petit foyer de fumée trouvé
            [FEU, 0.2, 0.2, 0.2, 0.04, 0.04],    # sur le petit feu, mais sous le seuil : manqué
            [FUMEE, 0.9, 0.2, 0.2, 0.04, 0.04],  # sur le petit feu, mais mauvaise classe : ne compte pas
        ],
        "test/images/b.jpg": [],
    }
    lues = lire_predictions(_ecrire_predictions(tmp_path / "p.jsonl", predictions))
    verite = lire_verite(racine, list(predictions))
    # le grand feu, manqué lui aussi, n'est pas un Petit foyer
    assert petits_foyers_manques(lues, verite, seuil=0.25) == [("test/images/a.jpg", FEU, 0.2, 0.2, 0.04, 0.04)]
    assert petits_foyers_manques(lues, verite, seuil=0.1) == []


def _map_val(modele, graine, valeur):
    return {"modele": modele, "graine": graine, "rappel_cible": 0.9, "partie": "val", "choix_seuil": "sans_seuil",
            "mesure": "mAP50", "classe": "toutes", "valeur": valeur}


def test_le_modele_retenu_a_le_meilleur_map50_de_validation_et_sa_meilleure_graine():
    lignes = [_map_val("yolov8n", g, v) for g, v in ((0, 0.60), (1, 0.62), (2, 0.61))]
    lignes += [_map_val("yolo11s", g, v) for g, v in ((0, 0.70), (1, 0.71), (2, 0.72))]
    # le test n'entre jamais dans le choix, ni du modèle ni de la graine
    lignes += [{**_map_val("yolov8n", 0, 0.99), "partie": "test"}, {**_map_val("yolo11s", 0, 0.99), "partie": "test"}]
    latences = {"yolov8n": 5.0, "yolo11s": 9.0}
    assert choisir_modele(lignes, agreger(lignes), latences) == ("yolo11s", 2)


def test_entre_modeles_a_moins_d_un_ecart_type_du_meilleur_le_plus_rapide_est_retenu():
    # yolov8s : moyenne 0,70, écart-type 0,02 ; yolo11n (0,69) est dans la marge, yolov8n (0,60) non.
    lignes = [_map_val("yolov8s", g, v) for g, v in ((0, 0.68), (1, 0.70), (2, 0.72))]
    lignes += [_map_val("yolo11n", g, v) for g, v in ((0, 0.69), (1, 0.70), (2, 0.68))]
    lignes += [_map_val("yolov8n", g, v) for g, v in ((0, 0.60), (1, 0.60), (2, 0.60))]
    latences = {"yolov8s": 9.0, "yolo11n": 6.0, "yolov8n": 4.0}
    assert choisir_modele(lignes, agreger(lignes), latences) == ("yolo11n", 1)


def test_les_fausses_alertes_sont_les_detections_qui_ne_touchent_aucune_boite_de_verite():
    verite = {
        "test/images/neg.jpg": [],
        "test/images/pos.jpg": [(FEU, 0.25, 0.25, 0.1, 0.1, False)],
    }
    predictions = {
        "test/images/neg.jpg": [
            [FUMEE, 0.5, 0.5, 0.5, 0.2, 0.2],    # Image négative : Fausse alerte
            [FEU, 0.2, 0.5, 0.5, 0.2, 0.2],      # sous le seuil : ignorée
        ],
        "test/images/pos.jpg": [
            [FUMEE, 0.25, 0.8, 0.8, 0.1, 0.1],   # loin de toute boîte, seuil inclus : Fausse alerte
            [FUMEE, 0.9, 0.27, 0.27, 0.1, 0.1],  # touche le feu (IoU faible, autre classe) : pas une Fausse alerte
            [FEU, 0.9, 0.25, 0.25, 0.1, 0.1],    # vrai positif
        ],
    }
    lues = {i: [tuple(b) for b in boites] for i, boites in predictions.items()}
    assert fausses_alertes(lues, verite, seuil=0.25) == [
        ("test/images/neg.jpg", FUMEE, 0.5, 0.5, 0.5, 0.2, 0.2, True),
        ("test/images/pos.jpg", FUMEE, 0.25, 0.8, 0.8, 0.1, 0.1, False),
    ]


def test_une_detection_qui_touche_seulement_le_bord_d_une_boite_est_une_fausse_alerte():
    # Boîtes côte à côte : intersection d'aire nulle, IoU 0.
    verite = {"test/images/a.jpg": [(FEU, 0.25, 0.5, 0.1, 0.1, False)]}
    lues = {"test/images/a.jpg": [(FEU, 0.9, 0.35, 0.5, 0.1, 0.1)]}
    assert fausses_alertes(lues, verite, seuil=0.25) == [("test/images/a.jpg", FEU, 0.9, 0.35, 0.5, 0.1, 0.1, False)]
