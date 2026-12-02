"""Tests de l'échantillonnage, de l'étiquetage et du comptage des Fausses alertes."""
import csv

import pytest

from feufumee.typologie import (
    CAUSES, compter_causes, creer_fichier_etiquetage, echantillonner, etiqueter, lire_etiquetage, prochaine,
)

FUMEE, FEU = 0, 1


def _fausses_alertes(n):
    """`n` Fausses alertes au format de `evaluation.fausses_alertes`, une par image."""
    return [(f"test/images/{i:03d}.jpg", i % 2, 0.5, 0.5, 0.5, 0.1, 0.1, i % 3 == 0) for i in range(n)]


def _fichier(tmp_path, n=4):
    fichier = tmp_path / "fausses_alertes_etiquetees.csv"
    creer_fichier_etiquetage(_fausses_alertes(n), fichier)
    return fichier


def test_le_meme_tirage_revient_avec_la_meme_graine_et_change_avec_une_autre():
    elements = _fausses_alertes(50)
    assert echantillonner(elements, 10, graine=0) == echantillonner(elements, 10, graine=0)
    assert echantillonner(elements, 10, graine=0) != echantillonner(elements, 10, graine=1)


def test_le_tirage_donne_le_nombre_demande_sans_doublon():
    tirage = echantillonner(_fausses_alertes(50), 10, graine=0)
    assert len(tirage) == len(set(tirage)) == 10


def test_le_tirage_ne_depend_pas_de_l_ordre_d_entree():
    elements = _fausses_alertes(50)
    assert echantillonner(elements, 10, graine=0) == echantillonner(elements[::-1], 10, graine=0)


def test_avec_moins_d_elements_que_demande_le_tirage_les_garde_tous():
    elements = _fausses_alertes(5)
    assert sorted(echantillonner(elements, 10, graine=0)) == sorted(elements)


def test_le_fichier_d_etiquetage_liste_chaque_fausse_alerte_sans_cause(tmp_path):
    lignes = lire_etiquetage(_fichier(tmp_path, n=2))
    assert lignes == [
        {"numero": 1, "image": "test/images/000.jpg", "classe": "smoke", "confiance": 0.5, "x": 0.5, "y": 0.5,
         "largeur": 0.1, "hauteur": 0.1, "image_negative": True, "cause": ""},
        {"numero": 2, "image": "test/images/001.jpg", "classe": "fire", "confiance": 0.5, "x": 0.5, "y": 0.5,
         "largeur": 0.1, "hauteur": 0.1, "image_negative": False, "cause": ""},
    ]


def test_un_fichier_d_etiquetage_existant_n_est_jamais_ecrase(tmp_path):
    fichier = _fichier(tmp_path)
    etiqueter(fichier, 1, "nuages")
    with pytest.raises(FileExistsError, match="existe déjà"):
        creer_fichier_etiquetage(_fausses_alertes(4), fichier)
    assert lire_etiquetage(fichier)[0]["cause"] == "nuages"


def test_la_cause_choisie_est_enregistree_et_relue_pour_reprendre(tmp_path):
    fichier = _fichier(tmp_path)
    assert prochaine(fichier) == 1
    etiqueter(fichier, 1, "vapeur")
    etiqueter(fichier, 3, "lumiere")
    # reprise : relu depuis le fichier, la première ligne sans cause vient ensuite
    assert prochaine(fichier) == 2
    assert [l["cause"] for l in lire_etiquetage(fichier)] == ["vapeur", "", "lumiere", ""]


def test_une_cause_peut_etre_corrigee(tmp_path):
    fichier = _fichier(tmp_path)
    etiqueter(fichier, 1, "nuages")
    etiqueter(fichier, 1, "brouillard")
    assert lire_etiquetage(fichier)[0]["cause"] == "brouillard"


def test_quand_tout_est_etiquete_il_n_y_a_plus_de_suivante(tmp_path):
    fichier = _fichier(tmp_path, n=2)
    etiqueter(fichier, 1, "autre")
    etiqueter(fichier, 2, "non_annote")
    assert prochaine(fichier) is None


def test_une_cause_inconnue_est_refusee_et_le_fichier_reste_intact(tmp_path):
    fichier = _fichier(tmp_path)
    with pytest.raises(ValueError, match="Cause inconnue"):
        etiqueter(fichier, 1, "fumee")
    assert prochaine(fichier) == 1


def test_un_numero_inconnu_est_refuse(tmp_path):
    fichier = _fichier(tmp_path)
    with pytest.raises(ValueError, match="Aucune Fausse alerte numéro 9"):
        etiqueter(fichier, 9, "nuages")


def test_les_causes_sont_comptees_dans_l_ordre_fixe_avec_les_images_negatives_a_part(tmp_path):
    fichier = _fichier(tmp_path)  # images 0 et 3 négatives
    for numero, cause in ((1, "nuages"), (2, "nuages"), (3, "lumiere"), (4, "nuages")):
        etiqueter(fichier, numero, cause)
    sortie = tmp_path / "typologie.csv"
    comptes = compter_causes(fichier, sortie)
    assert [c["cause"] for c in comptes] == list(CAUSES)
    nuages = comptes[0]
    assert (nuages["nombre"], nuages["sur_images_negatives"], nuages["part"]) == (3, 2, 0.75)
    assert comptes[list(CAUSES).index("brouillard")]["nombre"] == 0
    with open(sortie, encoding="utf-8", newline="") as entree:
        relues = list(csv.DictReader(entree))
    assert list(relues[0]) == ["cause", "libelle", "nombre", "part", "sur_images_negatives"]
    assert relues[0]["nombre"] == "3"


def test_le_comptage_est_refuse_tant_qu_il_reste_des_fausses_alertes_sans_cause(tmp_path):
    fichier = _fichier(tmp_path)
    etiqueter(fichier, 1, "nuages")
    with pytest.raises(ValueError, match="3 Fausse"):
        compter_causes(fichier, tmp_path / "typologie.csv")
    assert not (tmp_path / "typologie.csv").exists()
