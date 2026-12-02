"""Tableau de comparaison et figures de l'article, à partir des fichiers de résultats."""
import csv

from feufumee.yolo import MODELES

NOMS = {"yolov8n": "YOLOv8n", "yolov8s": "YOLOv8s", "yolo11n": "YOLO11n", "yolo11s": "YOLO11s"}
LIGNE_DE_BASE = "yolov8n"  # YOLOv8n avec les paramètres par défaut


def lire_csv(fichier):
    """Relit un fichier CSV de `resultats/` : les colonnes numériques redeviennent des nombres ("nan" compris)."""
    def convertir(valeur):
        try:
            return int(valeur)
        except ValueError:
            try:
                return float(valeur)
            except ValueError:
                return valeur

    with open(fichier, encoding="utf-8", newline="") as entree:
        return [{cle: convertir(v) for cle, v in ligne.items()} for ligne in csv.DictReader(entree)]


def _nombre(valeur, decimales):
    return f"{valeur:.{decimales}f}".replace(".", ",")


def tableau_comparaison(resume, colonnes, latences):
    """Tableau Markdown : une ligne par modèle, « moyenne ± écart-type » sur les graines.

    `colonnes` : {titre: (partie, choix_seuil, mesure, classe)}, lu dans `resume` (resume.csv).
    `latences` : {modele: {"gpu": (moyenne, écart-type), "cpu": ...}} en ms, ajoutées en dernières colonnes.
    """
    valeurs = {(r["modele"], r["partie"], r["choix_seuil"], r["mesure"], r["classe"]): r for r in resume}
    appareils = [a for a in ("gpu", "cpu") if any(a in l for l in latences.values())]
    titres = ["Modèle", *colonnes, *(f"Latence {a.upper()} (ms)" for a in appareils)]
    lignes = ["| " + " | ".join(titres) + " |", "|" + "---|" * len(titres)]
    for modele in (m for m in MODELES if any(r["modele"] == m for r in resume)):
        cellules = [NOMS[modele] + (" (référence)" if modele == LIGNE_DE_BASE else "")]
        for cle in colonnes.values():
            r = valeurs[(modele, *cle)]
            cellules.append(f"{_nombre(r['moyenne'], 3)} ± {_nombre(r['ecart_type'], 3)}")
        for appareil in appareils:
            moyenne, ecart_type = latences[modele][appareil]
            cellules.append(f"{_nombre(moyenne, 1)} ± {_nombre(ecart_type, 1)}")
        lignes.append("| " + " | ".join(cellules) + " |")
    return "\n".join(lignes)


# Figures : largeur d'une colonne IEEE (3,5 pouces), police lisible à l'impression, PDF pour l'article
# et PNG pour le Carnet. Couleurs : bleu et orange, paire testée pour le daltonisme ; hachures en plus.
BLEU, ORANGE, GRIS = "#257de0", "#f47230", "#5c5c5c"


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#dddddd", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "pdf.fonttype": 42,
    })
    return plt


def _virgule(axe, decimales, pourcent=False):
    from matplotlib.ticker import FuncFormatter

    facteur = 100 if pourcent else 1
    axe.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _nombre(v * facteur, decimales)))


def _enregistrer(plt, figure, fichier):
    figure.tight_layout()
    # Sans date de création dans le PDF : une figure inchangée redonne un fichier identique.
    figure.savefig(str(fichier) + ".pdf", bbox_inches="tight", metadata={"CreationDate": None})
    figure.savefig(str(fichier) + ".png", dpi=200, bbox_inches="tight")
    plt.close(figure)


def _barres_groupees(resume, series, titre_y, fichier, pourcent=False, decimales=0):
    """Barres groupées par modèle. `series` : [(légende, (partie, choix_seuil, mesure, classe)), ...]."""
    plt = _style()
    valeurs = {(r["modele"], r["partie"], r["choix_seuil"], r["mesure"], r["classe"]): r for r in resume}
    modeles = [m for m in MODELES if any(r["modele"] == m for r in resume)]
    figure, axe = plt.subplots(figsize=(3.5, 2.3))
    largeur = 0.38
    for i, ((legende, cle), couleur, hachure) in enumerate(zip(series, (BLEU, ORANGE), ("", "//"))):
        r = [valeurs[(m, *cle)] for m in modeles]
        positions = [x + (i - 0.5) * largeur for x in range(len(modeles))]
        axe.bar(positions, [v["moyenne"] for v in r], largeur * 0.92, yerr=[v["ecart_type"] for v in r],
                color=couleur, hatch=hachure, edgecolor="white", linewidth=0, capsize=2,
                error_kw={"elinewidth": 0.8, "ecolor": GRIS}, label=legende)
    axe.set_xticks(range(len(modeles)), [NOMS[m] for m in modeles])
    axe.set_ylabel(titre_y)
    _virgule(axe, decimales, pourcent)
    axe.legend(frameon=False, loc="upper left", ncols=2, bbox_to_anchor=(0, 1.18))
    _enregistrer(plt, figure, fichier)


def figure_fausses_alertes(resume, fichier):
    """Taux de Fausses alertes sur le test, seuil par défaut contre seuil calibré, par modèle."""
    _barres_groupees(resume, [
        ("Seuil par défaut (0,25)", ("test", "defaut", "taux_fausses_alertes", "toutes")),
        ("Seuil calibré", ("test", "calibre", "taux_fausses_alertes", "toutes")),
    ], "Fausses alertes (% des\nimages négatives)", fichier, pourcent=True)


def figure_rappel_par_taille(resume, fichier):
    """Rappel des boîtes sur le test au seuil calibré : Petits foyers contre autres boîtes."""
    _barres_groupees(resume, [
        ("Petits foyers (< 32 × 32 px)", ("test", "calibre", "rappel_petits_foyers", "toutes")),
        ("Autres boîtes", ("test", "calibre", "rappel_autres_boites", "toutes")),
    ], "Rappel des boîtes (%)", fichier, pourcent=True)


def figure_precision_latence(resume, latences, fichier):
    """mAP@0,5 sur le test (moyenne ± écart-type sur les graines) contre latence GPU de bout en bout."""
    plt = _style()
    valeurs = {r["modele"]: r for r in resume if (r["partie"], r["choix_seuil"], r["mesure"], r["classe"]) == ("test", "sans_seuil", "mAP50", "toutes")}
    figure, axe = plt.subplots(figsize=(3.5, 2.3))
    axe.grid(True, axis="both")
    for modele in (m for m in MODELES if m in valeurs):
        (x, dx), r = latences[modele]["gpu"], valeurs[modele]
        couleur = BLEU if modele.startswith("yolov8") else ORANGE
        axe.errorbar(x, r["moyenne"], xerr=dx, yerr=r["ecart_type"], fmt="o", markersize=5, color=couleur,
                     ecolor=GRIS, elinewidth=0.8, capsize=2)
        axe.annotate(NOMS[modele], (x, r["moyenne"]), textcoords="offset points", xytext=(4, 4), fontsize=8, va="bottom")
    axe.set_xlabel("Latence GPU par image (ms)")
    axe.set_ylabel("mAP@0,5 (test)")
    _virgule(axe, 3)
    axe.margins(x=0.25, y=0.3)
    _enregistrer(plt, figure, fichier)


def figure_petits_foyers_manques(racine, manques, fichier, nombre=6):
    """Exemples de Petits foyers manqués : zone agrandie autour de la boîte, boîte tracée en rouge.

    `manques` : sortie de `evaluation.petits_foyers_manques` ; `nombre` // 2 exemples par classe,
    espacés régulièrement dans la liste de chaque classe. Les boîtes d'aire nulle (défaut d'étiquetage de
    D-Fire : rien à montrer) sont écartées des exemples, pas des mesures.
    """
    from PIL import Image

    from feufumee.donnees import CLASSES, chemin_image

    plt = _style()
    exemples = []
    for classe in CLASSES:
        de_la_classe = [m for m in manques if m[1] == classe and m[4] * m[5] > 0]
        exemples += de_la_classe[:: max(1, len(de_la_classe) // (nombre // 2))][: nombre // 2]
    figure, axes = plt.subplots(2, (nombre + 1) // 2, figsize=(3.5, 2.6))
    for axe, (image, classe, x, y, l, h) in zip(axes.flat, exemples):
        with Image.open(chemin_image(racine, image)) as fichier_image:
            img = fichier_image.convert("RGB")
        L, H = img.size
        cote = max(4 * l * L, 4 * h * H, 0.15 * max(L, H))  # zone carrée autour de la boîte
        x0, y0 = x * L - cote / 2, y * H - cote / 2
        axe.imshow(img.crop((int(x0), int(y0), int(x0 + cote), int(y0 + cote))))
        axe.add_patch(plt.Rectangle(((x - l / 2) * L - int(x0), (y - h / 2) * H - int(y0)), l * L, h * H,
                                    fill=False, edgecolor="red", linewidth=1.2))
        axe.set_title({"smoke": "fumée", "fire": "feu"}[CLASSES[classe]], fontsize=8, pad=2)
        axe.set_axis_off()
    for axe in list(axes.flat)[len(exemples):]:
        axe.set_axis_off()
    _enregistrer(plt, figure, fichier)


def _zone(axe, racine, image, x, y, largeur, hauteur, entiere=False):
    """Affiche dans `axe` l'image `image` (entière, ou zone carrée agrandie autour de la boîte) et trace
    la boîte (coordonnées normalisées) en rouge."""
    from matplotlib.patches import Rectangle
    from PIL import Image

    from feufumee.donnees import chemin_image

    with Image.open(chemin_image(racine, image)) as fichier_image:
        img = fichier_image.convert("RGB")
    L, H = img.size
    if entiere:
        x0 = y0 = 0
    else:
        cote = max(2 * largeur * L, 2 * hauteur * H, 0.25 * max(L, H))
        # zone centrée sur la boîte, décalée pour rester dans l'image quand c'est possible
        x0 = int(min(max(x * L - cote / 2, 0), max(L - cote, 0)))
        y0 = int(min(max(y * H - cote / 2, 0), max(H - cote, 0)))
        img = img.crop((x0, y0, min(int(x0 + cote), L), min(int(y0 + cote), H)))  # sans marge noire
    axe.imshow(img)
    axe.add_patch(Rectangle(((x - largeur / 2) * L - x0, (y - hauteur / 2) * H - y0), largeur * L, hauteur * H,
                            fill=False, edgecolor="red", linewidth=1.2))
    axe.set_axis_off()


def figure_typologie(racine, etiquetage, comptes, fichier, par_cause=2):
    """Exemples de Fausses alertes par cause : une colonne par cause (titre : libellé et nombre),
    `par_cause` zones agrandies par colonne, détection en rouge. Les causes sans exemple sont omises.

    `etiquetage` : `typologie.lire_etiquetage` ; `comptes` : `typologie.compter_causes`. Les exemples sont
    les premiers numéros de chaque cause : l'ordre des numéros est déjà celui d'un tirage aléatoire.
    Largeur d'une figure sur deux colonnes IEEE (7,16 pouces).
    """
    plt = _style()
    colonnes = [c for c in comptes if c["nombre"]]
    figure, axes = plt.subplots(par_cause, len(colonnes), figsize=(7.16, 1.25 * par_cause + 0.4), squeeze=False)
    for j, compte in enumerate(colonnes):
        exemples = sorted((l for l in etiquetage if l["cause"] == compte["cause"]), key=lambda l: l["numero"])
        for i in range(par_cause):
            axe = axes[i][j]
            axe.set_axis_off()
            if i < len(exemples):
                l = exemples[i]
                _zone(axe, racine, l["image"], l["x"], l["y"], l["largeur"], l["hauteur"])
        axes[0][j].set_title(f"{compte['libelle']}\n(n = {compte['nombre']})", fontsize=7, pad=2)
    _enregistrer(plt, figure, fichier)
