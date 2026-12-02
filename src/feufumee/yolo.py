"""Fonctions autour d'Ultralytics : entraînement, prédictions, latence."""
import json
import platform
import shutil
from pathlib import Path

from feufumee.donnees import CLASSES, chemin_image, ecrire_description_ultralytics

# Les 12 exécutions : 4 modèles x 3 graines, mêmes réglages pour toutes.
MODELES = ("yolov8n", "yolov8s", "yolo11n", "yolo11s")  # noms des poids Ultralytics : « yolo11 » sans « v »
EXECUTIONS = [(modele, graine) for modele in MODELES for graine in (0, 1, 2)]
EPOQUES = 30
TAILLE_IMAGE = 640

# On garde toutes les boîtes jusqu'à une confiance de 0,001 : les seuils de décision
# s'appliquent ensuite aux fichiers de prédictions, sans relancer le modèle.
PLANCHER_CONFIANCE = 0.001
IOU_NMS = 0.7  # même suppression des doublons que la validation d'Ultralytics (predict utilise 0,5 par défaut)


def nom_execution(modele, graine):
    return f"{modele}_graine{graine}"


def ecrire_predictions(fichier, predictions):
    """Écrit un fichier JSON Lines : une ligne par image.

    `predictions` : suite de (image, classes, confiances, boites), avec `image` le chemin
    relatif des listes de `decoupage/` et `boites` en coordonnées normalisées
    (x_centre, y_centre, largeur, hauteur). Chaque ligne du fichier :
    {"image": "test/images/x.jpg", "boites": [[classe, confiance, x, y, largeur, hauteur], ...]}.
    Une image sans détection a une liste de boîtes vide.
    """
    with open(fichier, "w", encoding="utf-8") as sortie:
        for image, classes, confiances, boites in predictions:
            gardees = [
                [int(classe), round(confiance, 4), *(round(v, 4) for v in boite)]
                for classe, confiance, boite in zip(classes, confiances, boites)
                if confiance >= PLANCHER_CONFIANCE
            ]
            sortie.write(json.dumps({"image": image, "boites": gardees}) + "\n")


def exporter_predictions(modele, racine, images, fichier):
    """Prédit chaque image de `images` (chemins relatifs) et écrit `fichier` (voir ecrire_predictions)."""
    relatif_de = {chemin_image(racine, image).resolve(): image for image in images}
    # Source = fichier texte, pas une liste Python : avec une liste, Ultralytics charge toutes
    # les images en mémoire avant la première prédiction (environ 26 Go pour le test).
    source = Path(fichier).with_suffix(".images.txt")
    source.write_text("".join(f"{c.as_posix()}\n" for c in relatif_de), encoding="utf-8")
    trouvees = {}
    for resultat in modele.predict(
        str(source), conf=PLANCHER_CONFIANCE, iou=IOU_NMS, imgsz=TAILLE_IMAGE, stream=True, verbose=False
    ):
        boites = resultat.boxes
        trouvees[relatif_de[Path(resultat.path).resolve()]] = (
            boites.cls.tolist(), boites.conf.tolist(), boites.xywhn.tolist()
        )
    # Ultralytics saute sans erreur une image illisible : une image sans enregistrement
    # serait comptée à tort comme « aucune détection » dans l'évaluation.
    manquantes = [image for image in images if image not in trouvees]
    if manquantes:
        raise RuntimeError(f"{len(manquantes)} image(s) non lue(s) par Ultralytics, dont {manquantes[:5]}")
    ecrire_predictions(fichier, ((image, *trouvees[image]) for image in images))


def _map(modele, description, partie, dossier):
    """mAP calculé par Ultralytics (non réimplémenté), global et par classe."""
    m = modele.val(data=str(description), split=partie, imgsz=TAILLE_IMAGE, project=str(dossier), name=f"val_{partie}", exist_ok=True)
    return {
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
        "par_classe": {
            CLASSES[int(c)]: {"mAP50": float(m.box.ap50[i]), "mAP50-95": float(m.box.ap[i])}
            for i, c in enumerate(m.box.ap_class_index)
        },
    }


def executer(modele, graine, racine, dossier_listes, sortie, epoques=EPOQUES, nb_images=None):
    """Une exécution complète : entraînement, mAP, prédictions sur validation et test, archive.

    `racine` : dossier D-Fire de cette machine. `dossier_listes` : listes versionnées (`decoupage/`).
    `nb_images` : mode démo, ne garde que `nb_images` images de chaque liste, espacées régulièrement.
    Renvoie le chemin de l'archive `<sortie>/<modele>_graine<graine>.zip`.
    """
    if modele not in MODELES:
        raise ValueError(f"Modèle {modele!r} inconnu. Modèles possibles : {', '.join(MODELES)}.")
    import torch
    import ultralytics
    from ultralytics import YOLO

    nom = nom_execution(modele, graine)
    dossier = (Path(sortie) / nom).resolve()
    listes = dossier / "listes"
    listes.mkdir(parents=True, exist_ok=True)
    images = {}
    for partie in ("train", "val", "test"):
        lignes = (Path(dossier_listes) / f"{partie}.txt").read_text(encoding="utf-8").splitlines()
        if nb_images:  # images espacées régulièrement : les premières de la liste sont souvent toutes négatives
            lignes = lignes[:: max(1, len(lignes) // nb_images)][:nb_images]
        images[partie] = lignes
        (listes / f"{partie}.txt").write_text("".join(f"{i}\n" for i in images[partie]), encoding="utf-8")
    description = ecrire_description_ultralytics(racine, listes, dossier / "ultralytics")

    YOLO(f"{modele}.pt").train(
        data=str(description), epochs=epoques, imgsz=TAILLE_IMAGE, seed=graine, deterministic=True,
        project=str(dossier), name="entrainement", exist_ok=True,
    )
    meilleur = YOLO(dossier / "entrainement" / "weights" / "best.pt")

    metriques = {
        "modele": modele, "graine": graine, "epoques": epoques, "taille_image": TAILLE_IMAGE, "nb_images": nb_images,
        "plancher_confiance": PLANCHER_CONFIANCE, "iou_nms": IOU_NMS,
        "val": _map(meilleur, description, "val", dossier),
        # Ultralytics ignore les boîtes de largeur > 1,01 : 4 images de test sont écartées de ce
        # mAP. Les autres métriques viennent des prédictions et les gardent.
        "test": _map(meilleur, description, "test", dossier),
        "environnement": {
            "python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
    }
    (dossier / "metriques.json").write_text(json.dumps(metriques, indent=1, ensure_ascii=False), encoding="utf-8")
    for partie in ("val", "test"):
        exporter_predictions(meilleur, racine, images[partie], dossier / f"predictions_{partie}.jsonl")
    return Path(shutil.make_archive(str(Path(sortie) / nom), "zip", dossier))


def mesurer_latence(poids, image, appareil, echauffement=50, passages=500):
    """Latence de bout en bout d'une prédiction : lot de 1, 640 px, prétraitement, réseau et NMS.

    `image` : chemin d'une image, lue une seule fois (la lecture du disque n'est pas mesurée).
    `appareil` : "cpu" ou "cuda:0". Le GPU est synchronisé avant chaque fin de mesure.
    Renvoie la moyenne et l'écart-type en ms, avec l'appareil et les versions.
    """
    import statistics
    import time

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO

    modele = YOLO(poids)
    tableau = cv2.imread(str(image))

    def passe():
        modele.predict(tableau, imgsz=TAILLE_IMAGE, device=appareil, verbose=False)
        if appareil != "cpu":
            torch.cuda.synchronize()

    for _ in range(echauffement):
        passe()
    durees = []
    for _ in range(passages):
        debut = time.perf_counter()
        passe()
        durees.append((time.perf_counter() - debut) * 1000)
    return {
        "poids": Path(poids).as_posix(), "image": Path(image).name, "appareil": appareil,
        "nom_appareil": torch.cuda.get_device_name(0) if appareil != "cpu" else platform.processor(),
        "fils_cpu": torch.get_num_threads(), "echauffement": echauffement, "passages": passages,
        "moyenne_ms": statistics.mean(durees), "ecart_type_ms": statistics.stdev(durees),
        "python": platform.python_version(), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
    }
