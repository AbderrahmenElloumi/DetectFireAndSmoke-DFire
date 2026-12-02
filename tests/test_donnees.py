"""Tests du découpage D-Fire sur de petits jeux de données synthétiques."""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from feufumee.donnees import chemin_image, ecrire_description_ultralytics, preparer_decoupage

SEUIL = 4


def _motif(graine):
    """Image 64x64 à gros blocs aléatoires : deux graines différentes donnent des hachages éloignés."""
    blocs = np.random.default_rng(graine).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return Image.fromarray(blocs).resize((64, 64), Image.NEAREST)


def _quasi_copie(image):
    """Même image avec un léger bruit, comme deux trames consécutives d'une vidéo."""
    pixels = np.asarray(image).astype(int) + np.random.default_rng(0).integers(-3, 4, (64, 64, 3))
    return Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))


def _ajouter(racine, partie, nom, image, etiquette="0 0.5 0.5 0.2 0.2\n"):
    (racine / partie / "images").mkdir(parents=True, exist_ok=True)
    (racine / partie / "labels").mkdir(parents=True, exist_ok=True)
    image.save(racine / partie / "images" / f"{nom}.jpg", quality=95)
    if etiquette is not None:
        (racine / partie / "labels" / f"{nom}.txt").write_text(etiquette)


@pytest.fixture
def dfire(tmp_path):
    """20 images d'entraînement distinctes, 1 groupe de 3 Quasi-doublons, 5 images de test dont 2 ont des Quasi-doublons en entraînement."""
    racine = tmp_path / "D-Fire"
    for i in range(20):
        _ajouter(racine, "train", f"tr{i:02d}", _motif(i))
    base = _motif(100)
    _ajouter(racine, "train", "video_a", base)
    _ajouter(racine, "train", "video_b", _quasi_copie(base))
    _ajouter(racine, "train", "video_c", _quasi_copie(_quasi_copie(base)))
    for i in range(3):
        _ajouter(racine, "test", f"te{i}", _motif(200 + i))
    _ajouter(racine, "test", "te_fuite", _quasi_copie(_motif(5)))
    _ajouter(racine, "test", "te_video", _quasi_copie(base))  # proche des 3 images du groupe vidéo
    return racine


def _lire(fichier):
    return fichier.read_text().split()


def test_l_ensemble_de_test_officiel_reste_intact(dfire, tmp_path):
    sortie = tmp_path / "decoupage"
    preparer_decoupage(dfire, sortie, fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    attendu = [
        "test/images/te0.jpg",
        "test/images/te1.jpg",
        "test/images/te2.jpg",
        "test/images/te_fuite.jpg",
        "test/images/te_video.jpg",
    ]
    assert _lire(sortie / "test.txt") == attendu


def test_la_validation_represente_10_pourcent_de_l_entrainement(dfire, tmp_path):
    sortie = tmp_path / "decoupage"
    preparer_decoupage(dfire, sortie, fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    entrainement, validation = _lire(sortie / "train.txt"), _lire(sortie / "val.txt")
    assert len(validation) == 2  # 10 % de 23 images, arrondi
    assert not set(entrainement) & set(validation)
    assert len(entrainement) + len(validation) == 23


GROUPE_VIDEO = {"train/images/video_a.jpg", "train/images/video_b.jpg", "train/images/video_c.jpg"}


@pytest.mark.parametrize("graine", range(10))
def test_un_groupe_de_quasi_doublons_n_est_jamais_coupe(dfire, tmp_path, graine):
    sortie = tmp_path / "decoupage"
    preparer_decoupage(dfire, sortie, fraction_validation=0.3, graine=graine, seuil_hachage=SEUIL)
    validation = set(_lire(sortie / "val.txt"))
    assert GROUPE_VIDEO <= validation or not GROUPE_VIDEO & validation


def test_la_meme_graine_donne_le_meme_decoupage_et_une_autre_graine_un_autre(dfire, tmp_path):
    validations = []
    for nom, graine in [("a", 0), ("b", 0), ("c", 1)]:
        preparer_decoupage(dfire, tmp_path / nom, fraction_validation=0.3, graine=graine, seuil_hachage=SEUIL)
        validations.append(_lire(tmp_path / nom / "val.txt"))
    assert validations[0] == validations[1]
    assert validations[0] != validations[2]


def test_le_rapport_compte_les_quasi_doublons_plantes(dfire, tmp_path):
    sortie = tmp_path / "decoupage"
    rapport = preparer_decoupage(dfire, sortie, fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    assert rapport["nombre_paires_entrainement"] == 3  # a-b, a-c, b-c
    assert rapport["groupes"] == [sorted(GROUPE_VIDEO)]
    assert rapport["nombre_paires_entrainement_test"] == 4  # te_fuite-tr05, puis te_video avec chaque image du groupe
    images_test = rapport["images_test_avec_quasi_doublon"]
    assert sorted(images_test) == ["test/images/te_fuite.jpg", "test/images/te_video.jpg"]
    assert images_test["test/images/te_fuite.jpg"] == "train/images/tr05.jpg"
    assert images_test["test/images/te_video.jpg"] in GROUPE_VIDEO
    assert json.loads((sortie / "quasi_doublons.json").read_text(encoding="utf-8")) == rapport


def test_une_image_sans_fichier_d_etiquettes_est_une_image_negative(dfire, tmp_path):
    _ajouter(dfire, "train", "sans_etiquette", _motif(300), etiquette=None)
    _ajouter(dfire, "train", "etiquette_vide", _motif(301), etiquette="")
    _ajouter(dfire, "test", "test_sans_etiquette", _motif(302), etiquette=None)
    sortie = tmp_path / "decoupage"
    rapport = preparer_decoupage(dfire, sortie, fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    listes = _lire(sortie / "train.txt") + _lire(sortie / "val.txt")
    assert "train/images/sans_etiquette.jpg" in listes
    assert "test/images/test_sans_etiquette.jpg" in _lire(sortie / "test.txt")
    assert rapport["images_negatives"] == {"train": 2, "test": 1}


@pytest.mark.parametrize(
    "ligne",
    [
        "0 0.5 0.5 0.2",  # quatre champs au lieu de cinq
        "0 0.5 0.5 0.2 0.2 0.9",  # six champs
        "feu 0.5 0.5 0.2 0.2",  # classe non numérique
        "2 0.5 0.5 0.2 0.2",  # classe inconnue (D-Fire n'a que 0 et 1)
        "0 0.5 abc 0.2 0.2",  # coordonnée non numérique
        "1 1.5 0.5 0.2 0.2",  # centre x hors de [0, 1]
        "1 0.5 1.5 0.2 0.2",  # centre y hors de [0, 1]
        "1 -0.1 0.5 0.2 0.2",  # coordonnée négative
        "1 0.5 0.5 1.2 0.2",  # largeur au-delà de la tolérance de 1,1
        "1 0.5 0.5 0.2 1.2",  # hauteur au-delà de la tolérance de 1,1
        "1 0.5 0.5 -0.2 0.2",  # largeur négative
    ],
)
@pytest.mark.parametrize("partie", ["train", "test"])
def test_une_etiquette_mal_formee_leve_une_erreur_claire(dfire, tmp_path, ligne, partie):
    _ajouter(dfire, partie, "abimee", _motif(400), etiquette=f"0 0.5 0.5 0.2 0.2\n{ligne}\n")
    with pytest.raises(ValueError, match=rf"{partie}.labels.abimee.txt.*ligne 2"):
        preparer_decoupage(dfire, tmp_path / "decoupage", fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    assert not (tmp_path / "decoupage").exists()  # rien n'est écrit : pas de découpage à moitié fait


def test_la_description_ultralytics_pointe_vers_les_images_de_cette_machine(dfire, tmp_path):
    listes = tmp_path / "decoupage"
    preparer_decoupage(dfire, listes, fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    description = ecrire_description_ultralytics(dfire, listes, tmp_path / "ultralytics")
    contenu = yaml.safe_load(description.read_text(encoding="utf-8"))
    assert contenu["names"] == {0: "smoke", 1: "fire"}
    for partie, nombre in [("train", 21), ("val", 2), ("test", 5)]:
        chemins = (tmp_path / "ultralytics" / contenu[partie]).read_text(encoding="utf-8").splitlines()
        assert len(chemins) == nombre
        assert all(Path(c).is_absolute() and Path(c).exists() for c in chemins)


def test_la_description_refuse_un_dossier_d_fire_incomplet(dfire, tmp_path):
    listes = tmp_path / "decoupage"
    preparer_decoupage(dfire, listes, fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    (dfire / "test" / "images" / "te1.jpg").unlink()
    with pytest.raises(FileNotFoundError, match=r"test/images/te1\.jpg"):
        ecrire_description_ultralytics(dfire, listes, tmp_path / "ultralytics")


def test_une_boite_qui_deborde_un_peu_du_cadre_est_acceptee_et_signalee(dfire, tmp_path):
    # Cas réel de l'Ensemble de test officiel : fumée qui remplit l'image, largeur annotée 1,056.
    _ajouter(dfire, "test", "fumee_large", _motif(500), etiquette="0 0.5 0.4 1.056 0.8\n")
    rapport = preparer_decoupage(dfire, tmp_path / "decoupage", fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    assert rapport["boites_debordantes"] == [["test/images/fumee_large.jpg", "0 0.5 0.4 1.056 0.8"]]


def _deplacer_vers_val(racine, nom):
    """Copie Kaggle de D-Fire : une partie de l'entraînement officiel est rangée dans `val/`."""
    for dossier, extension in (("images", "jpg"), ("labels", "txt")):
        (racine / "val" / dossier).mkdir(parents=True, exist_ok=True)
        (racine / "train" / dossier / f"{nom}.{extension}").rename(racine / "val" / dossier / f"{nom}.{extension}")


def test_une_image_d_entrainement_rangee_dans_val_est_retrouvee(dfire, tmp_path):
    listes = tmp_path / "decoupage"
    preparer_decoupage(dfire, listes, fraction_validation=0.1, graine=0, seuil_hachage=SEUIL)
    _deplacer_vers_val(dfire, "tr03")
    assert chemin_image(dfire, "train/images/tr03.jpg") == dfire / "val" / "images" / "tr03.jpg"
    description = ecrire_description_ultralytics(dfire, listes, tmp_path / "ultralytics")
    contenu = yaml.safe_load(description.read_text(encoding="utf-8"))
    chemins = [
        c for partie in ("train", "val")
        for c in (tmp_path / "ultralytics" / contenu[partie]).read_text(encoding="utf-8").splitlines()
    ]
    assert (dfire / "val" / "images" / "tr03.jpg").resolve().as_posix() in chemins


def test_une_image_de_test_n_est_jamais_cherchee_dans_val(dfire):
    (dfire / "val" / "images").mkdir(parents=True)
    (dfire / "test" / "images" / "te1.jpg").rename(dfire / "val" / "images" / "te1.jpg")
    with pytest.raises(FileNotFoundError, match=r"test/images/te1\.jpg"):
        chemin_image(dfire, "test/images/te1.jpg")


def test_une_image_absente_partout_leve_une_erreur_claire(dfire):
    with pytest.raises(FileNotFoundError, match=r"train/images/inconnue\.jpg"):
        chemin_image(dfire, "train/images/inconnue.jpg")
