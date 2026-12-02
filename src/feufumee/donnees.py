"""Préparation des données D-Fire : découpage et Quasi-doublons."""
import json
from pathlib import Path

import imagehash
import yaml
import numpy as np
from PIL import Image

CLASSES = {0: "smoke", 1: "fire"}  # identifiants des classes D-Fire
TOLERANCE_TAILLE = 1.1  # largeur et hauteur maximales acceptées (voir _verifier_ligne)


def _images(racine, partie):
    dossier = Path(racine) / partie / "images"
    return sorted(f"{partie}/images/{f.name}" for f in dossier.glob("*.jpg"))  # D-Fire : uniquement des .jpg


def _ecrire_liste(fichier, chemins):
    fichier.write_text("".join(f"{c}\n" for c in chemins), encoding="utf-8")


def etiquettes(racine, image):
    """Lignes YOLO valides d'une image. Pas de fichier d'étiquettes ou fichier vide : Image négative (aucune ligne)."""
    partie, _, nom = image.split("/")
    fichier = Path(racine) / partie / "labels" / f"{Path(nom).stem}.txt"
    if not fichier.exists():
        return []
    lignes = [ligne.strip() for ligne in fichier.read_text(encoding="utf-8").splitlines()]
    for numero, ligne in enumerate(lignes, start=1):
        if ligne:
            _verifier_ligne(ligne, fichier, numero)
    return [ligne for ligne in lignes if ligne]


def _verifier_ligne(ligne, fichier, numero):
    """Une ligne YOLO : `classe x_centre y_centre largeur hauteur`, coordonnées normalisées.

    Le centre doit être dans [0, 1]. La largeur et la hauteur peuvent dépasser 1 jusqu'à
    TOLERANCE_TAILLE : l'Ensemble de test officiel contient des boîtes de fumée qui remplissent
    l'image et débordent légèrement du cadre (jusqu'à 1,056). On les garde telles quelles.
    """
    champs = ligne.split()
    try:
        if len(champs) != 5:
            raise ValueError(f"5 champs attendus, {len(champs)} trouvés")
        classe = int(champs[0])
        if classe not in CLASSES:
            raise ValueError(f"classe {classe} inconnue, classes attendues : {sorted(CLASSES)}")
        x, y, largeur, hauteur = (float(c) for c in champs[1:])
        if not (0 <= x <= 1 and 0 <= y <= 1):
            raise ValueError("centre hors de [0, 1]")
        if not (0 <= largeur <= TOLERANCE_TAILLE and 0 <= hauteur <= TOLERANCE_TAILLE):
            raise ValueError(f"largeur ou hauteur hors de [0, {TOLERANCE_TAILLE}]")
    except ValueError as erreur:
        raise ValueError(f"Étiquette mal formée dans {fichier}, ligne {numero} : « {ligne} » ({erreur})") from None


def _deborde(ligne):
    return any(float(c) > 1 for c in ligne.split()[3:])


def _examiner_etiquettes(racine, images):
    """Vérifie toutes les étiquettes. Renvoie le nombre d'Images négatives et les boîtes qui débordent du cadre."""
    negatives, debordantes = 0, []
    for chemin in images:
        lignes = etiquettes(racine, chemin)
        negatives += not lignes
        debordantes += [[chemin, ligne] for ligne in lignes if _deborde(ligne)]
    return negatives, debordantes


def _hachages(racine, images):
    """Hachage perceptuel (pHash, 64 bits) de chaque image, sous forme d'entiers."""
    valeurs = []
    for chemin in images:
        with Image.open(Path(racine) / chemin) as image:
            bits = imagehash.phash(image).hash.flatten()
        valeurs.append(int("".join("1" if b else "0" for b in bits), 2))
    return np.array(valeurs, dtype=np.uint64)


def _paires_proches(hachages_a, hachages_b, seuil, meme_ensemble):
    """Paires (i, j) dont les hachages diffèrent d'au plus `seuil` bits (distance de Hamming)."""
    paires = []
    for i, h in enumerate(hachages_a):
        debut = i + 1 if meme_ensemble else 0
        distances = np.bitwise_count(hachages_b[debut:] ^ h)
        paires += [(i, debut + int(j)) for j in np.flatnonzero(distances <= seuil)]
    return paires


def _groupes(n, paires):
    """Regroupe les images reliées par une chaîne de Quasi-doublons (union-find)."""
    parent = list(range(n))

    def racine_de(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in paires:
        parent[racine_de(i)] = racine_de(j)
    groupes = {}
    for i in range(n):
        groupes.setdefault(racine_de(i), []).append(i)
    return list(groupes.values())


def preparer_decoupage(racine, sortie, fraction_validation, graine, seuil_hachage):
    """Découpe D-Fire en entraînement / validation / Ensemble de test officiel, sans fuite de données.

    `racine` contient `train/` et `test/`, chacun avec `images/` et `labels/` (format YOLO).
    Écrit dans `sortie` : `train.txt`, `val.txt`, `test.txt` (chemins relatifs à `racine`)
    et `quasi_doublons.json`. Renvoie le rapport de Quasi-doublons.
    `seuil_hachage` : distance de Hamming maximale (en bits, sur 64) entre deux pHash pour
    parler de Quasi-doublons.
    """
    images = _images(racine, "train")
    images_test = _images(racine, "test")
    # Lecture de toutes les étiquettes avant d'écrire quoi que ce soit : une étiquette
    # mal formée arrête tout avec un message clair au lieu d'un découpage à moitié écrit.
    negatives_train, debordantes_train = _examiner_etiquettes(racine, images)
    negatives_test, debordantes_test = _examiner_etiquettes(racine, images_test)

    # Fuite de données : D-Fire contient de nombreuses trames d'une même vidéo.
    # Si une trame est en entraînement et sa voisine en validation, le score de validation est gonflé.
    # On regroupe donc les Quasi-doublons et on place chaque groupe entier d'un seul côté.
    hachages = _hachages(racine, images)
    paires = _paires_proches(hachages, hachages, seuil_hachage, meme_ensemble=True)
    groupes = _groupes(len(images), paires)

    cible = round(fraction_validation * len(images))
    validation = []
    for k in np.random.default_rng(graine).permutation(len(groupes)):
        if len(validation) + len(groupes[k]) <= cible:
            validation += [images[i] for i in groupes[k]]

    # L'Ensemble de test officiel n'est pas modifié : on compte seulement les Quasi-doublons
    # qu'il partage avec l'entraînement, pour que l'article rapporte ce risque de fuite.
    paires_test = _paires_proches(hachages, _hachages(racine, images_test), seuil_hachage, meme_ensemble=False)
    rapport = {
        "fraction_validation": fraction_validation,
        "graine": graine,
        "seuil_hachage": seuil_hachage,
        "images_negatives": {"train": negatives_train, "test": negatives_test},
        "boites_debordantes": debordantes_train + debordantes_test,
        "nombre_paires_entrainement": len(paires),
        "groupes": sorted(sorted(images[i] for i in g) for g in groupes if len(g) > 1),
        "nombre_paires_entrainement_test": len(paires_test),
        # Pour chaque image de test concernée, une image d'entraînement proche (pour vérifier à l'œil).
        "images_test_avec_quasi_doublon": {images_test[j]: images[i] for i, j in sorted(paires_test, key=lambda p: p[1])},
    }

    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    _ecrire_liste(sortie / "train.txt", sorted(set(images) - set(validation)))
    _ecrire_liste(sortie / "val.txt", sorted(validation))
    _ecrire_liste(sortie / "test.txt", images_test)
    (sortie / "quasi_doublons.json").write_text(json.dumps(rapport, indent=1, ensure_ascii=False), encoding="utf-8")
    return rapport


def chemin_image(racine, relatif):
    """Chemin sur cette machine d'une image des listes de `decoupage/` (`train/images/x.jpg`).

    La copie Kaggle de D-Fire utilisée pour l'entraînement range une partie de l'entraînement officiel dans
    un dossier `val/` à elle : une image `train/...` absente de `train/` est cherchée dans `val/`.
    Les images de test ne sont cherchées que dans `test/`.
    """
    racine = Path(racine)
    partie, _, nom = relatif.split("/")
    dossiers = ("train", "val") if partie == "train" else (partie,)
    for dossier in dossiers:
        chemin = racine / dossier / "images" / nom
        if chemin.exists():
            return chemin
    raise FileNotFoundError(f"Image {relatif} absente de {racine} : dossier D-Fire incomplet ou mauvais dossier.")


def ecrire_description_ultralytics(racine, dossier_listes, sortie):
    """Écrit la description du jeu de données pour Ultralytics, avec les chemins de cette machine.

    Les listes versionnées (`dossier_listes`) gardent des chemins relatifs à la racine D-Fire,
    pour que Kaggle et les PC locaux utilisent le même découpage. Cette fonction les recopie
    dans `sortie` avec des chemins absolus, puis écrit `dfire.yaml`. Renvoie le chemin du YAML.
    """
    racine, sortie = Path(racine).resolve(), Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    for partie in ("train", "val", "test"):
        absolus = []
        for relatif in (Path(dossier_listes) / f"{partie}.txt").read_text(encoding="utf-8").splitlines():
            absolus.append(chemin_image(racine, relatif).as_posix())
        _ecrire_liste(sortie / f"{partie}.txt", absolus)
    description = {
        "path": sortie.resolve().as_posix(),
        "train": "train.txt",
        "val": "val.txt",
        "test": "test.txt",
        "names": CLASSES,
    }
    fichier = sortie / "dfire.yaml"
    fichier.write_text(yaml.safe_dump(description, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return fichier
