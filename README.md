# Détection précoce de feu et de fumée

Détection d'objets (feu, fumée) sur le jeu de données D-Fire avec YOLOv8 et YOLO11, avec une étude des fausses alertes et des petits foyers.

> Prototype de recherche. Ce n'est pas un système de sécurité certifié.

## Installation

Prérequis : [uv](https://docs.astral.sh/uv/) installé. Sous Windows (PowerShell) :

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

`uv` télécharge lui-même Python 3.12 si besoin.

```bash
git clone https://github.com/AbderrahmenElloumi/DetectFireAndSmoke-DFire.git
cd DetectFireAndSmoke-DFire
uv sync
```

`uv sync` crée l'environnement virtuel `.venv` dans le dossier du projet et installe les versions exactes de `uv.lock` (PyTorch avec CUDA 12.6 compris).

Vérifier l'installation :

```bash
uv run pytest
```

## Données

Télécharger D-Fire depuis le [dépôt officiel](https://github.com/gaia-solutions-on-demand/DFireDataset) (lien « D-Fire dataset (only images and labels) ») et décompresser l'archive dans `data/D-Fire/`, qui doit contenir `train/images`, `train/labels`, `test/images` et `test/labels`.

Le découpage entraînement / validation est versionné dans `decoupage/` (chemins relatifs à `data/D-Fire/`). Pour le refaire :

```python
from feufumee.donnees import preparer_decoupage
preparer_decoupage("data/D-Fire", "decoupage", fraction_validation=0.1, graine=0, seuil_hachage=8)
```

La validation (10 % de l'entraînement) est tirée par groupes de quasi-doublons : deux images presque identiques, comme deux images successives d'une même vidéo, ne sont jamais séparées entre entraînement et validation. Les quasi-doublons sont détectés par hachage perceptuel (pHash, 64 bits) : `seuil_hachage=8` signifie que deux images dont les hachages diffèrent d'au plus 8 bits sont des quasi-doublons. L'ensemble de test officiel n'est pas modifié.

Ensuite, pour écrire la description du jeu de données lue par Ultralytics :

```python
from feufumee.donnees import ecrire_description_ultralytics
ecrire_description_ultralytics("data/D-Fire", "decoupage", "data/ultralytics")
```

## Entraînement

Douze exécutions : YOLOv8n, YOLOv8s, YOLO11n et YOLO11s, graines 0, 1 et 2, 30 époques, images de 640 px, mode déterministe. Une exécution entraîne le modèle, calcule le mAP (Ultralytics) sur la validation et l'ensemble de test officiel, exporte les prédictions (une ligne JSON par image, toutes les boîtes de confiance au moins 0,001) et range le tout dans `runs/<modele>_graine<graine>.zip`.

En local, par exemple pour les six exécutions des modèles n :

```bash
uv run python -c "from feufumee.yolo import executer; [executer(m, g, 'data/D-Fire', 'decoupage', 'runs') for m in ('yolov8n', 'yolo11n') for g in (0, 1, 2)]"
```

Sur Kaggle : `notebooks/entrainement_kaggle.ipynb` (GPU T4, accès Internet, jeu de données `sayedgamal99/smoke-fire-detection-yolo`).

Attention : Ultralytics réécrit sur place les quelques JPEG de D-Fire dont la fin est tronquée, pour les réparer.

Décompresser ensuite chaque archive dans un dossier du même nom : `runs/yolov8n_graine0/`, etc. Le dossier doit contenir `predictions_val.jsonl`, `predictions_test.jsonl`, `metriques.json`, `listes/` et `entrainement/weights/best.pt`.

## Résultats

Les fichiers de résultats de l'article sont versionnés dans `resultats/` : `executions.csv` (une ligne par exécution et par mesure), `resume.csv` (moyenne et écart-type sur les 3 graines), `latence.csv`, `comparaison.md`, `alerte.md`, `typologie_fausses_alertes.csv`, `modele_retenu.json` et les figures (`figures/`, avec leurs légendes dans `figures/legendes.md`).

Toutes les mesures se calculent à partir des prédictions exportées, sans relancer le réseau. Pour refaire `executions.csv` et `resume.csv` à partir des 12 dossiers d'exécution (rappel cible de 90 % pour la calibration du seuil) :

```bash
uv run python -c "from feufumee.evaluation import evaluer_campagne; from feufumee.yolo import EXECUTIONS, nom_execution; evaluer_campagne(['runs/' + nom_execution(m, g) for m, g in EXECUTIONS], 'data/D-Fire', 0.9, 'resultats')"
```

Latence de bout en bout (lot de 1, 640 px, 50 passages d'échauffement puis 500 mesurés), à lancer dans un processus sans autre calcul en cours :

```bash
uv run python -c "from feufumee.yolo import mesurer_latence; print(mesurer_latence('runs/yolo11s_graine0/entrainement/weights/best.pt', 'data/D-Fire/test/images/AoF06978.jpg', 'cuda:0'))"
```

Remplacer `'cuda:0'` par `'cpu'` pour la mesure sur processeur. Les valeurs dépendent de la machine.

Les autres étapes utilisent les fonctions de `src/feufumee/` :

- choix du modèle retenu sur la validation : `feufumee.evaluation.choisir_modele` ;
- tableaux et figures : `feufumee.rapport` (`tableau_comparaison`, `figure_fausses_alertes`, `figure_rappel_par_taille`, `figure_precision_latence`, `figure_petits_foyers_manques`, `figure_typologie`) ;
- typologie des fausses alertes : `feufumee.evaluation.fausses_alertes`, puis `feufumee.typologie` (`echantillonner` avec 100 détections et la graine 0, `creer_fichier_etiquetage`, `etiqueter_en_boucle` pour l'étiquetage à la main, `compter_causes`).

Les graines sont fixées partout (entraînement, découpage, échantillon de la typologie) et les versions des bibliothèques sont figées dans `uv.lock`.

## Démonstration

> Prototype de recherche. Ce n'est pas un système de sécurité certifié.

Placer les poids du modèle retenu, `yolo11s_graine0.pt` ([release GitHub du dépôt](https://github.com/AbderrahmenElloumi/DetectFireAndSmoke-DFire/releases/latest)), dans `weights/`, puis lancer depuis la racine du dépôt :

```bash
uv run python -m feufumee.demonstration
```

Ouvrir ensuite http://127.0.0.1:7860 dans le navigateur. On dépose une image (onglet « Image ») ou une courte vidéo (onglet « Vidéo », analysée image par image). Les boîtes de feu et de fumée s'affichent avec leur confiance, et une Alerte expérimentale apparaît dès qu'une détection dépasse le seuil. Le curseur règle ce seuil ; sa valeur de départ est le seuil calibré (`resultats/modele_retenu.json`). Les métriques affichées sont lues dans `resultats/executions.csv` et `resultats/latence.csv`. Les textes propres à Gradio (zones de dépôt, pied de page) suivent la langue du navigateur.

## Article

L'article est dans `article/` ; sa version compilée est `article/article.pdf`. Pour le recompiler (LaTeX avec `latexmk`, par exemple MiKTeX ou TeX Live à jour), depuis le dossier `article/` :

```bash
latexmk -pdf -jobname=article main.tex
```

Les figures sont lues dans `resultats/figures/`.

## Utilisation

Ouvrir les notebooks dans VS Code (ou un autre éditeur Jupyter) et choisir comme noyau l'interpréteur `.venv` du projet.

## Structure

- `src/feufumee/` : code réutilisable (données, entraînement, évaluation, tableaux et figures, typologie, démonstration)
- `tests/` : tests `pytest`
- `decoupage/` : listes d'images d'entraînement, de validation et de test, rapport des quasi-doublons
- `notebooks/` : notebook d'entraînement pour Kaggle
- `resultats/` : mesures, tableaux et figures
- `article/` : source LaTeX et PDF de l'article
- `weights/` : poids du modèle retenu (non versionnés, à prendre dans la release GitHub)
