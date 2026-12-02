"""Évaluation à partir des fichiers de prédictions."""
import csv
import json
import math
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from feufumee.donnees import CLASSES, chemin_image, etiquettes

IOU_MIN = 0.5
# Les coordonnées des prédictions sont arrondies à 4 décimales : un IoU de 0,5 exact peut sortir
# du calcul en 0,49999999999999994. Cette tolérance garde le seuil « IoU >= 0,5 » inclusif.
TOLERANCE_IOU = 1e-9
# Petit foyer : aire < 32 x 32 pixels une fois l'image ramenée à 640 px de côté maximal.
AIRE_PETIT_FOYER = 32 * 32


def lire_predictions(fichier):
    """Lit un fichier de prédictions (voir yolo.ecrire_predictions).

    Renvoie {image: [(classe, confiance, x, y, largeur, hauteur), ...]}.
    """
    predictions = {}
    for ligne in open(fichier, encoding="utf-8"):
        enregistrement = json.loads(ligne)
        predictions[enregistrement["image"]] = [tuple(b) for b in enregistrement["boites"]]
    return predictions


def lire_verite(racine, images):
    """Boîtes de vérité terrain de chaque image : {image: [(classe, x, y, largeur, hauteur, petit), ...]}.

    `petit` : la boîte est un Petit foyer. Il faut la taille de l'image en pixels : une boîte de
    0,05 x 0,05 n'a pas la même aire sur une image carrée et sur une image deux fois plus large.
    """
    verite = {}
    for image in images:
        boites = []
        for ligne in etiquettes(racine, image):
            classe, *coordonnees = ligne.split()
            boites.append((int(classe), *(float(v) for v in coordonnees)))
        if boites:
            with Image.open(chemin_image(racine, image)) as fichier:  # lit seulement l'en-tête
                largeur_image, hauteur_image = fichier.size
            echelle = 640 / max(largeur_image, hauteur_image)
            boites = [
                (c, x, y, l, h, l * largeur_image * h * hauteur_image * echelle**2 < AIRE_PETIT_FOYER)
                for c, x, y, l, h in boites
            ]
        verite[image] = boites
    return verite


def _coins(x, y, largeur, hauteur):
    return x - largeur / 2, y - hauteur / 2, x + largeur / 2, y + hauteur / 2


def _iou(a, b):
    """IoU de deux boîtes (x, y, largeur, hauteur). Les coordonnées normalisées suffisent :
    l'IoU ne change pas quand on étire l'image différemment en largeur et en hauteur."""
    ax1, ay1, ax2, ay2 = _coins(*a)
    bx1, by1, bx2, by2 = _coins(*b)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _apparier(detections, boites):
    """Appariement glouton classique (VOC, COCO) dans une image et pour une classe.

    Les détections sont prises de la plus sûre à la moins sûre ; chacune prend la boîte de vérité
    libre avec le plus grand IoU, si cet IoU est >= 0,5. Renvoie les indices des boîtes trouvées.
    """
    trouvees = set()
    for detection in sorted(detections, key=lambda d: -d[1]):
        meilleur, indice = IOU_MIN - TOLERANCE_IOU, None
        for i, boite in enumerate(boites):
            if i not in trouvees:
                iou = _iou(detection[2:], boite[1:5])
                if iou >= meilleur:
                    meilleur, indice = iou, i
        if indice is not None:
            trouvees.add(indice)
    return trouvees


def _ratio(numerateur, denominateur):
    return numerateur / denominateur if denominateur else math.nan


def mesures(predictions, verite, seuil):
    """Toutes les mesures d'une exécution sur une partie, au seuil de confiance `seuil`.

    Une détection compte si sa confiance est >= `seuil`. Renvoie {(mesure, classe): valeur}.
    Une mesure sans aucun cas (ex. précision sans aucune détection) vaut NaN (non définie).
    """
    resultat = {}
    # Par taille : {petit (True / False): [boîtes trouvées, boîtes], toutes classes confondues}.
    par_taille_toutes = {True: [0, 0], False: [0, 0]}
    for classe, nom in CLASSES.items():
        vrais_positifs = detections = boites_verite = 0
        par_taille = {True: [0, 0], False: [0, 0]}
        for image, boites in verite.items():
            boites = [b for b in boites if b[0] == classe]
            retenues = [d for d in predictions[image] if d[0] == classe and d[1] >= seuil]
            trouvees = _apparier(retenues, boites)
            vrais_positifs += len(trouvees)
            detections += len(retenues)
            boites_verite += len(boites)
            for i, boite in enumerate(boites):
                for compte in (par_taille[boite[5]], par_taille_toutes[boite[5]]):
                    compte[0] += i in trouvees
                    compte[1] += 1
        resultat[("precision", nom)] = _ratio(vrais_positifs, detections)
        resultat[("rappel", nom)] = _ratio(vrais_positifs, boites_verite)
        resultat[("f1", nom)] = _ratio(2 * vrais_positifs, detections + boites_verite)
        resultat[("rappel_petits_foyers", nom)] = _ratio(*par_taille[True])
        resultat[("rappel_autres_boites", nom)] = _ratio(*par_taille[False])
    resultat[("rappel_petits_foyers", "toutes")] = _ratio(*par_taille_toutes[True])
    resultat[("rappel_autres_boites", "toutes")] = _ratio(*par_taille_toutes[False])

    # Vue « alerte » au niveau de l'image : une détection de n'importe quelle classe, n'importe où
    # dans l'image, déclenche l'alerte. Positive = au moins une boîte de feu ou de fumée.
    alertes = {image: any(d[1] >= seuil for d in predictions[image]) for image in verite}
    positives = [image for image, boites in verite.items() if boites]
    negatives = [image for image, boites in verite.items() if not boites]
    resultat[("rappel_image", "toutes")] = _ratio(sum(alertes[i] for i in positives), len(positives))
    # Fausse alerte : part des Images négatives avec au moins une détection au-dessus du seuil.
    resultat[("taux_fausses_alertes", "toutes")] = _ratio(sum(alertes[i] for i in negatives), len(negatives))
    return resultat


def petits_foyers_manques(predictions, verite, seuil):
    """Petits foyers sans détection de même classe (IoU >= 0,5, confiance >= `seuil`).

    Même appariement que `mesures`. Renvoie [(image, classe, x, y, largeur, hauteur), ...].
    """
    manques = []
    for image, boites in verite.items():
        for classe in CLASSES:
            de_la_classe = [b for b in boites if b[0] == classe]
            retenues = [d for d in predictions[image] if d[0] == classe and d[1] >= seuil]
            trouvees = _apparier(retenues, de_la_classe)
            manques += [(image, *b[:5]) for i, b in enumerate(de_la_classe) if b[5] and i not in trouvees]
    return manques


def fausses_alertes(predictions, verite, seuil):
    """Détections (confiance >= `seuil`) posées sur une région sans feu ni fumée.

    Une détection est une Fausse alerte si elle ne recouvre aucune boîte de vérité, quelle que soit la
    classe (IoU nul) : sur une Image négative, toutes les détections le sont. Une détection mal placée
    ou de mauvaise classe sur un vrai feu n'en est pas une : elle touche une boîte.
    Renvoie [(image, classe, confiance, x, y, largeur, hauteur, image_negative), ...], dans l'ordre de `verite`.
    """
    trouvees = []
    for image, boites in verite.items():
        for classe, confiance, *coordonnees in predictions[image]:
            if confiance >= seuil and all(_iou(coordonnees, b[1:5]) == 0 for b in boites):
                trouvees.append((image, classe, confiance, *coordonnees, not boites))
    return trouvees


def calibrer_seuil(predictions, verite, rappel_cible):
    """Seuil le plus haut dont le rappel au niveau image (voir `mesures`) atteint `rappel_cible`.

    À appliquer à la validation seulement ; le seuil obtenu sert ensuite sur l'Ensemble de test officiel.
    Une image positive déclenche l'alerte dès que sa détection la plus sûre dépasse le seuil : il faut
    donc que k = ⌈rappel_cible x nombre d'images positives⌉ images aient une détection au-dessus du
    seuil, et le seuil le plus haut est la k-ième meilleure confiance. Renvoie None si moins de k
    images positives ont la moindre détection (rappel cible inatteignable, même au plancher 0,001).
    """
    if not 0 < rappel_cible <= 1:
        raise ValueError(f"Le rappel cible doit être dans ]0, 1], reçu {rappel_cible}.")
    positives = [image for image, boites in verite.items() if boites]
    if not positives:
        raise ValueError("Calibration impossible : aucune image avec feu ou fumée.")
    meilleures = sorted((max(d[1] for d in predictions[i]) for i in positives if predictions[i]), reverse=True)
    k = math.ceil(rappel_cible * len(positives) - 1e-9)  # 1e-9 : 0,07 x 100 vaut 7,000000000000001 en flottant
    return meilleures[k - 1] if k <= len(meilleures) else None


SEUIL_DEFAUT = 0.25  # seuil de confiance par défaut d'Ultralytics en prédiction


def evaluer_execution(dossier, racine, rappel_cible):
    """Toutes les mesures d'une exécution (dossier extrait de `<modele>_graine<graine>.zip`).

    Le seuil est calibré sur la validation (voir `calibrer_seuil`), puis chaque mesure est calculée
    sur la validation et sur l'Ensemble de test officiel, au seuil par défaut et au seuil calibré.
    `racine` : dossier D-Fire de cette machine (étiquettes et tailles d'images).
    Renvoie une ligne par mesure (colonnes : voir `evaluer_campagne`). Si le rappel cible est
    inatteignable, un avertissement le signale et seul le seuil par défaut est évalué.
    """
    dossier = Path(dossier)
    infos = json.loads((dossier / "metriques.json").read_text(encoding="utf-8"))
    parties = {}
    for partie in ("val", "test"):
        fichier = dossier / f"predictions_{partie}.jsonl"
        predictions = lire_predictions(fichier)
        images = (dossier / "listes" / f"{partie}.txt").read_text(encoding="utf-8").splitlines()
        # Une image absente du fichier serait comptée comme « aucune détection » : on refuse.
        ecarts = sorted(set(images) ^ set(predictions))
        if ecarts:
            raise ValueError(
                f"{fichier} ne correspond pas à la liste {partie}.txt : {len(ecarts)} image(s) en écart, dont {ecarts[:5]}"
            )
        parties[partie] = (predictions, lire_verite(racine, images))

    seuils = {"defaut": SEUIL_DEFAUT, "calibre": calibrer_seuil(*parties["val"], rappel_cible)}
    if seuils["calibre"] is None:
        warnings.warn(f"{dossier.name} : rappel cible {rappel_cible} inatteignable sur la validation ; seuil par défaut seulement.")
        del seuils["calibre"]

    lignes = []
    for partie, (predictions, verite) in parties.items():
        for choix_seuil, seuil in seuils.items():
            valeurs = {("seuil", "toutes"): seuil, **mesures(predictions, verite, seuil)}
            lignes += [
                {"modele": infos["modele"], "graine": infos["graine"], "rappel_cible": rappel_cible, "partie": partie,
                 "choix_seuil": choix_seuil, "mesure": mesure, "classe": classe, "valeur": valeur}
                for (mesure, classe), valeur in valeurs.items()
            ]
    # mAP d'Ultralytics (metriques.json), sans seuil de décision. Sur le test, Ultralytics écarte
    # 4 images dont une boîte dépasse le bord de plus de 1 % (voir yolo.executer).
    for partie in ("val", "test"):
        cartes = {"toutes": infos[partie], **infos[partie]["par_classe"]}
        lignes += [
            {"modele": infos["modele"], "graine": infos["graine"], "rappel_cible": rappel_cible, "partie": partie,
             "choix_seuil": "sans_seuil", "mesure": mesure, "classe": classe, "valeur": carte[mesure]}
            for classe, carte in cartes.items() for mesure in ("mAP50", "mAP50-95")
        ]
    return lignes


CLE_RESUME = ("modele", "rappel_cible", "partie", "choix_seuil", "mesure", "classe")


def agreger(lignes):
    """Moyenne et écart-type d'échantillon (n - 1) de chaque mesure sur les graines d'un même modèle.

    Une valeur NaN rend la moyenne NaN : une mesure non définie pour une graine n'est pas cachée.
    Avec une seule graine, l'écart-type vaut NaN.
    """
    groupes = {}
    for ligne in lignes:
        groupes.setdefault(tuple(ligne[c] for c in CLE_RESUME), []).append(ligne["valeur"])
    return [
        {**dict(zip(CLE_RESUME, cle)), "moyenne": float(np.mean(valeurs)),
         "ecart_type": float(np.std(valeurs, ddof=1)) if len(valeurs) > 1 else math.nan, "nombre_graines": len(valeurs)}
        for cle, valeurs in groupes.items()
    ]


def choisir_modele(lignes, resume, latences_gpu):
    """Modèle et graine retenus, sans jamais regarder l'Ensemble de test officiel.

    Règle : le modèle au meilleur mAP@0,5 moyen de validation ; parmi les modèles dont la moyenne est à
    moins d'un écart-type (celui du meilleur) de la sienne, le plus rapide sur GPU (`latences_gpu` :
    {modele: latence moyenne}). Graine : celle du meilleur mAP@0,5 de validation pour ce modèle.
    `lignes`, `resume` : sorties de `evaluer_campagne`. Renvoie (modele, graine).
    """
    def est_map_val(ligne):
        return (ligne["partie"], ligne["choix_seuil"], ligne["mesure"], ligne["classe"]) == ("val", "sans_seuil", "mAP50", "toutes")

    candidats = [r for r in resume if est_map_val(r)]
    meilleur = max(candidats, key=lambda r: r["moyenne"])
    proches = [r["modele"] for r in candidats if r["moyenne"] >= meilleur["moyenne"] - meilleur["ecart_type"]]
    modele = min(proches, key=lambda m: latences_gpu[m])
    graine = max((l for l in lignes if est_map_val(l) and l["modele"] == modele), key=lambda l: l["valeur"])["graine"]
    return modele, graine


def _ecrire_csv(fichier, lignes):
    with open(fichier, "w", encoding="utf-8", newline="") as sortie:
        ecrivain = csv.DictWriter(sortie, fieldnames=list(lignes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(lignes)


def evaluer_campagne(dossiers, racine, rappel_cible, sortie):
    """Évalue chaque dossier d'exécution et écrit deux fichiers CSV dans `sortie`.

    - `executions.csv` : une ligne par exécution et par mesure. Colonnes : modele, graine,
      rappel_cible, partie (val ou test), choix_seuil (defaut ou calibre), mesure, classe
      (smoke, fire ou toutes), valeur.
    - `resume.csv` : une ligne par modèle et par mesure, sur les graines. Colonnes : modele,
      rappel_cible, partie, choix_seuil, mesure, classe, moyenne, ecart_type, nombre_graines.

    Mesures : precision, rappel, f1, rappel_petits_foyers, rappel_autres_boites (par classe ;
    les deux dernières aussi pour « toutes ») ; rappel_image, taux_fausses_alertes et seuil
    (classe « toutes ») ; mAP50 et mAP50-95 d'Ultralytics (choix_seuil « sans_seuil », par classe
    et « toutes »). Une valeur non définie (aucun cas) est écrite « nan ».
    Renvoie (lignes de executions.csv, lignes de resume.csv).
    """
    lignes = [ligne for dossier in dossiers for ligne in evaluer_execution(dossier, racine, rappel_cible)]
    resume = agreger(lignes)
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=True)
    _ecrire_csv(sortie / "executions.csv", lignes)
    _ecrire_csv(sortie / "resume.csv", resume)
    return lignes, resume
