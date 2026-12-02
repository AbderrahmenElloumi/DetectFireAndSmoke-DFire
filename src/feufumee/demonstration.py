"""Démonstration Gradio avec Alerte expérimentale.

Lancement depuis la racine du dépôt : uv run python -m feufumee.demonstration
"""
import json
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

from feufumee.rapport import NOMS as NOMS_MODELES, lire_csv
from feufumee.yolo import IOU_NMS, TAILLE_IMAGE

AVERTISSEMENT = (
    "Ceci est un prototype de recherche, pas un système de sécurité certifié. "
    "Il ne remplace ni un détecteur homologué ni une surveillance humaine."
)
NOMS = {0: "fumée", 1: "feu"}  # identifiants des classes D-Fire (feufumee.donnees.CLASSES)
COULEURS = {0: (30, 120, 255), 1: (255, 60, 0)}

# Métriques affichées : mesures de l'Ensemble de test officiel pour les poids chargés (graine retenue).
METRIQUES = {
    "mAP@0,5": ("sans_seuil", "mAP50"),
    "mAP@0,5:0,95": ("sans_seuil", "mAP50-95"),
    "Rappel au niveau de l'image (seuil calibré)": ("calibre", "rappel_image"),
    "Taux de Fausses alertes sur les Images négatives (seuil calibré)": ("calibre", "taux_fausses_alertes"),
    "Rappel des Petits foyers (seuil calibré)": ("calibre", "rappel_petits_foyers"),
}
LATENCES = {"Latence GPU (ms)": "cuda:0", "Latence CPU (ms)": "cpu"}


def _nombre(valeur, decimales):
    return f"{valeur:.{decimales}f}".replace(".", ",")


def lire_resultats(dossier):
    """Modèle retenu (`modele_retenu.json`) et ses métriques mesurées, en texte prêt à afficher.

    Renvoie (retenu, [(libellé, valeur), ...]) : mesures du test pour le modèle et la graine retenus
    (`executions.csv`), puis latences moyennes du modèle (`latence.csv`).
    """
    dossier = Path(dossier)
    retenu = json.loads((dossier / "modele_retenu.json").read_text(encoding="utf-8"))
    valeurs = {
        (ligne["choix_seuil"], ligne["mesure"]): ligne["valeur"]
        for ligne in lire_csv(dossier / "executions.csv")
        if (ligne["modele"], ligne["graine"], ligne["partie"], ligne["classe"])
        == (retenu["modele"], retenu["graine"], "test", "toutes")
    }
    latences = {
        ligne["appareil"]: ligne["moyenne_ms"]
        for ligne in lire_csv(dossier / "latence.csv") if ligne["modele"] == retenu["modele"]
    }
    metriques = [(libelle, _nombre(valeurs[cle], 3)) for libelle, cle in METRIQUES.items()]
    metriques += [(libelle, _nombre(latences[appareil], 1)) for libelle, appareil in LATENCES.items()]
    return retenu, metriques


def chemin_poids(dossier, retenu):
    """Chemin des poids du modèle retenu dans `dossier` ; erreur claire s'ils n'y sont pas."""
    chemin = Path(dossier) / retenu["fichier_poids"]
    if not chemin.exists():
        raise FileNotFoundError(
            f"Poids introuvables : {chemin}. Télécharger {retenu['fichier_poids']} depuis la release GitHub "
            f"du dépôt et le placer dans {dossier}/."
        )
    return chemin


def _comptes(classes):
    comptes = Counter(classes)
    return ", ".join(f"{NOMS[c]} ({comptes[c]})" for c in sorted(comptes, key=NOMS.get))


def bandeau_alerte(classes):
    """Texte d'alerte pour une image : `classes` = classes des détections au-dessus du seuil."""
    if not classes:
        return "Aucune détection au-dessus du seuil : pas d'alerte."
    return f"**ALERTE EXPÉRIMENTALE** (non certifiée) : {_comptes(classes)}."


def bandeau_alerte_video(classes_par_image, images_par_seconde):
    """Texte d'alerte pour une vidéo : `classes_par_image` = une liste de classes par image de la vidéo."""
    total = len(classes_par_image)
    en_alerte = [i for i, classes in enumerate(classes_par_image) if classes]
    if not en_alerte:
        return f"Aucune détection au-dessus du seuil sur les {total} images de la vidéo : pas d'alerte."
    premiere = _nombre(en_alerte[0] / images_par_seconde, 1)
    toutes = [c for classes in classes_par_image for c in classes]
    return (
        f"**ALERTE EXPÉRIMENTALE** (non certifiée) sur {len(en_alerte)} images de la vidéo sur {total}, "
        f"première à {premiere} s : {_comptes(toutes)}."
    )


def dessiner(image, classes, confiances, boites):
    """Copie de `image` (RGB) avec les boîtes (x1, y1, x2, y2 en pixels), la classe et la confiance."""
    dessin = Image.fromarray(image)
    crayon = ImageDraw.Draw(dessin)
    cote = max(dessin.size)
    epaisseur = max(2, cote // 300)
    # Police DejaVu Sans fournie avec matplotlib : la police par défaut de Pillow n'a pas les accents.
    police = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), max(12, cote // 40))
    for classe, confiance, (x1, y1, x2, y2) in zip(classes, confiances, boites):
        couleur = COULEURS[classe]
        crayon.rectangle((x1, y1, x2, y2), outline=couleur, width=epaisseur)
        texte = f"{NOMS[classe]} {_nombre(confiance, 2)}"
        gauche, haut, droite, bas = crayon.textbbox((x1, y1), texte, font=police)
        y = max(0, y1 - (bas - haut) - 2 * epaisseur)
        crayon.rectangle((x1, y, x1 + droite - gauche + 2 * epaisseur, y + bas - haut + 2 * epaisseur), fill=couleur)
        crayon.text((x1 + epaisseur, y + epaisseur - (haut - y1)), texte, fill=(255, 255, 255), font=police)
    return np.asarray(dessin)


def predire(modele, image, seuil):
    """Détections au-dessus de `seuil` sur `image` (RGB) : (classes, confiances, boîtes en pixels)."""
    # Ultralytics lit un tableau NumPy comme du BGR (convention d'OpenCV) : on inverse les canaux.
    resultat = modele.predict(
        np.ascontiguousarray(image[..., ::-1]), conf=seuil, iou=IOU_NMS, imgsz=TAILLE_IMAGE, verbose=False
    )[0]
    return resultat.boxes.cls.int().tolist(), resultat.boxes.conf.tolist(), resultat.boxes.xyxy.tolist()


def creer_interface(dossier_resultats="resultats", dossier_poids="weights"):
    """Interface Gradio : image ou vidéo, curseur de seuil, Alerte expérimentale, métriques, avertissement."""
    import cv2
    import gradio as gr
    from ultralytics import YOLO

    retenu, metriques = lire_resultats(dossier_resultats)
    modele = YOLO(chemin_poids(dossier_poids, retenu))
    seuil_calibre = retenu["seuil_calibre"]

    def analyser_image(image, seuil):
        if image is None:
            return None, ""
        classes, confiances, boites = predire(modele, image, seuil)
        return dessiner(image, classes, confiances, boites), bandeau_alerte(classes)

    def analyser_video(video, seuil, progression=gr.Progress()):
        if video is None:
            return None, ""
        lecture = cv2.VideoCapture(video)
        images_par_seconde = lecture.get(cv2.CAP_PROP_FPS) or 25
        nombre = int(lecture.get(cv2.CAP_PROP_FRAME_COUNT)) or None
        sortie = str(Path(tempfile.mkdtemp()) / "detections.webm")
        ecriture = None
        classes_par_image = []
        while True:
            lue, image = lecture.read()
            if not lue:
                break
            image = image[..., ::-1]  # BGR (OpenCV) vers RGB
            classes, confiances, boites = predire(modele, image, seuil)
            classes_par_image.append(classes)
            dessin = dessiner(np.ascontiguousarray(image), classes, confiances, boites)
            if ecriture is None:
                hauteur, largeur = dessin.shape[:2]
                # VP8 dans un fichier WebM : lisible par les navigateurs, encodeur présent dans opencv-python.
                ecriture = cv2.VideoWriter(sortie, cv2.VideoWriter_fourcc(*"VP80"), images_par_seconde, (largeur, hauteur))
                if not ecriture.isOpened():
                    raise RuntimeError("Encodeur VP8 indisponible dans OpenCV : impossible d'écrire la vidéo.")
            ecriture.write(np.ascontiguousarray(dessin[..., ::-1]))
            progression((len(classes_par_image), nombre), desc="Analyse image par image", unit="images")
        lecture.release()
        if ecriture is None:
            return None, "Vidéo illisible : aucune image lue."
        ecriture.release()
        return sortie, bandeau_alerte_video(classes_par_image, images_par_seconde)

    nom = f"{NOMS_MODELES[retenu['modele']]} (graine {retenu['graine']})"
    tableau = "\n".join(
        ["| Mesure (Ensemble de test officiel de D-Fire) | Valeur |", "|---|---|"]
        + [f"| {libelle} | {valeur} |" for libelle, valeur in metriques]
    )
    with gr.Blocks(title="Détection précoce de feu et de fumée") as interface:
        gr.Markdown(f"**Avertissement.** {AVERTISSEMENT}", elem_id="avertissement")
        gr.Markdown("# Détection précoce de feu et de fumée")
        seuil = gr.Slider(
            0.05, 0.95, value=seuil_calibre, step=0.0025, label="Seuil de confiance",
            info=f"Seuil calibré : {_nombre(seuil_calibre, 4)} (rappel visé de 90 % sur la validation). "
                 "Plus bas : moins de feux manqués, plus de Fausses alertes.",
        )
        with gr.Tab("Image"):
            with gr.Row():
                image = gr.Image(type="numpy", label="Image à analyser", sources=["upload", "clipboard"])
                image_sortie = gr.Image(type="numpy", label="Détections", interactive=False)
            alerte_image = gr.Markdown()
        with gr.Tab("Vidéo"):
            with gr.Row():
                video = gr.Video(label="Vidéo courte à analyser", sources=["upload"])
                video_sortie = gr.Video(label="Détections, image par image", interactive=False)
            bouton = gr.Button("Analyser la vidéo", variant="primary")
            alerte_video = gr.Markdown()
        gr.Markdown(
            f"## Modèle chargé : {nom}\n\nMesures faites hors de cette interface, au seuil calibré "
            f"pour les mesures qui en dépendent (le curseur ne les change pas).\n\n{tableau}"
        )
        image.change(analyser_image, [image, seuil], [image_sortie, alerte_image])
        seuil.release(analyser_image, [image, seuil], [image_sortie, alerte_image])
        bouton.click(analyser_video, [video, seuil], [video_sortie, alerte_video])
    return interface


# L'avertissement reste en haut de la fenêtre pendant le défilement.
CSS = (
    "#avertissement {position: sticky; top: 0; z-index: 10; background: #fff3cd; padding: 0.5em 1em;}"
    "#avertissement * {color: #664d03 !important;}"
)

if __name__ == "__main__":
    creer_interface().launch(css=CSS)
