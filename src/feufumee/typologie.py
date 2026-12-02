"""Typologie des Fausses alertes : tirage d'un échantillon, étiquetage à la main, comptage par cause."""
import csv
import os
import random
from pathlib import Path

from feufumee.donnees import CLASSES

# Causes possibles, dans l'ordre des comptes et de la figure. Clé écrite dans le fichier : libellé.
CAUSES = {
    "nuages": "Nuages",
    "brouillard": "Brouillard",  # brouillard, brume
    "lumiere": "Lumière",  # soleil, coucher de soleil, lampe, phare, reflet
    "vapeur": "Vapeur",
    "non_annote": "Non annoté",  # vrai feu ou vraie fumée que les annotations de D-Fire oublient
    "autre": "Autre",
}
COLONNES = ("numero", "image", "classe", "confiance", "x", "y", "largeur", "hauteur", "image_negative", "cause")


def echantillonner(elements, nombre, graine):
    """Tirage aléatoire sans remise de `nombre` éléments (tous s'il y en a moins), graine fixe.

    Les éléments sont d'abord triés : le tirage ne dépend que de leur contenu et de la graine,
    pas de l'ordre dans lequel ils arrivent.
    """
    elements = sorted(elements)
    return random.Random(graine).sample(elements, min(nombre, len(elements)))


def _ecrire(fichier, lignes):
    """Écrit d'abord un fichier temporaire, puis le met à la place : une interruption au milieu
    de l'écriture ne peut pas effacer les causes déjà saisies."""
    temporaire = Path(str(fichier) + ".tmp")
    with open(temporaire, "w", encoding="utf-8", newline="") as sortie:
        ecrivain = csv.DictWriter(sortie, fieldnames=COLONNES)
        ecrivain.writeheader()
        for ligne in lignes:
            ecrivain.writerow({**ligne, "image_negative": int(ligne["image_negative"])})
    os.replace(temporaire, fichier)


def creer_fichier_etiquetage(fausses_alertes, fichier):
    """Fichier CSV à remplir : une ligne par Fausse alerte (format de `evaluation.fausses_alertes`),
    numérotées à partir de 1 dans l'ordre reçu, colonne `cause` vide.

    Refuse d'écraser un fichier existant : il peut contenir des causes saisies à la main.
    """
    if Path(fichier).exists():
        raise FileExistsError(f"{fichier} existe déjà : il peut contenir des étiquettes saisies à la main.")
    _ecrire(fichier, [
        {"numero": numero, "image": image, "classe": CLASSES[classe], "confiance": confiance, "x": x, "y": y,
         "largeur": largeur, "hauteur": hauteur, "image_negative": negative, "cause": ""}
        for numero, (image, classe, confiance, x, y, largeur, hauteur, negative) in enumerate(fausses_alertes, 1)
    ])


def lire_etiquetage(fichier):
    """Lignes du fichier d'étiquetage, avec les nombres et `image_negative` (booléen) convertis."""
    with open(fichier, encoding="utf-8", newline="") as entree:
        lignes = list(csv.DictReader(entree))
    for ligne in lignes:
        ligne["numero"] = int(ligne["numero"])
        for cle in ("confiance", "x", "y", "largeur", "hauteur"):
            ligne[cle] = float(ligne[cle])
        ligne["image_negative"] = ligne["image_negative"] == "1"
    return lignes


def prochaine(fichier):
    """Numéro de la première Fausse alerte sans cause ; None quand tout est étiqueté."""
    return next((l["numero"] for l in lire_etiquetage(fichier) if not l["cause"]), None)


def etiqueter(fichier, numero, cause):
    """Enregistre `cause` (une clé de CAUSES) pour la Fausse alerte `numero`. Une cause déjà saisie est remplacée."""
    if cause not in CAUSES:
        raise ValueError(f"Cause inconnue : {cause!r}. Causes possibles : {', '.join(CAUSES)}.")
    lignes = lire_etiquetage(fichier)
    ligne = next((l for l in lignes if l["numero"] == numero), None)
    if ligne is None:
        raise ValueError(f"Aucune Fausse alerte numéro {numero} dans {fichier}.")
    ligne["cause"] = cause
    _ecrire(fichier, lignes)


def compter_causes(fichier, sortie):
    """Nombre de Fausses alertes par cause, écrit dans le CSV `sortie` et renvoyé.

    Colonnes : cause, libelle, nombre, part (du total étiqueté), sur_images_negatives (combien
    étaient sur une Image négative). Une ligne par cause, dans l'ordre de CAUSES, zéros compris.
    Refusé tant qu'une Fausse alerte n'a pas de cause : les comptes seraient faux.
    """
    lignes = lire_etiquetage(fichier)
    restantes = sum(not l["cause"] for l in lignes)
    if restantes:
        raise ValueError(f"{restantes} Fausse(s) alerte(s) encore sans cause dans {fichier}.")
    comptes = [
        {"cause": cause, "libelle": libelle, "nombre": sum(l["cause"] == cause for l in lignes),
         "part": sum(l["cause"] == cause for l in lignes) / len(lignes),
         "sur_images_negatives": sum(l["cause"] == cause and l["image_negative"] for l in lignes)}
        for cause, libelle in CAUSES.items()
    ]
    with open(sortie, "w", encoding="utf-8", newline="") as fichier_sortie:
        ecrivain = csv.DictWriter(fichier_sortie, fieldnames=list(comptes[0]))
        ecrivain.writeheader()
        ecrivain.writerows(comptes)
    return comptes


def etiqueter_en_boucle(racine, fichier):
    """Outil d'étiquetage pour le Carnet : montre une Fausse alerte à la fois (image entière et zone
    agrandie, détection en rouge) et demande sa cause au clavier. Chaque réponse est enregistrée tout
    de suite ; relancer reprend à la première Fausse alerte sans cause. « q » arrête."""
    import io

    import matplotlib.pyplot as plt
    from IPython.display import Image, clear_output, display

    from feufumee.rapport import _zone

    choix = dict(enumerate(CAUSES, 1))
    lignes = {l["numero"]: l for l in lire_etiquetage(fichier)}
    while (numero := prochaine(fichier)) is not None:
        l = lignes[numero]
        clear_output(wait=True)
        figure, (gauche, droite) = plt.subplots(1, 2, figsize=(10, 4.5))
        _zone(gauche, racine, l["image"], l["x"], l["y"], l["largeur"], l["hauteur"], entiere=True)
        _zone(droite, racine, l["image"], l["x"], l["y"], l["largeur"], l["hauteur"])
        nom_classe = {"smoke": "fumée", "fire": "feu"}[l["classe"]]
        figure.suptitle(f"Fausse alerte {numero} sur {len(lignes)} : « {nom_classe} », confiance {l['confiance']:.2f}")
        # PNG affiché par IPython : marche même quand matplotlib est en mode « Agg » (sans fenêtre),
        # mode que les figures de l'article activent (rapport._style).
        png = io.BytesIO()
        figure.savefig(png, format="png", dpi=80, bbox_inches="tight")
        plt.close(figure)
        display(Image(data=png.getvalue()))
        print("\n".join(f"  {k} : {CAUSES[c]}" for k, c in choix.items()))
        reponse = input("Cause (numéro), ou q pour arrêter : ").strip().lower()
        if reponse == "q":
            break
        if reponse.isdigit() and int(reponse) in choix:
            etiqueter(fichier, numero, choix[int(reponse)])
    restantes = sum(not l["cause"] for l in lire_etiquetage(fichier))
    print(f"Arrêt. Reste {restantes} Fausse(s) alerte(s) sans cause." if restantes else "Tout est étiqueté.")
