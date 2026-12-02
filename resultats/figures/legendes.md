# Légendes des figures

Chiffres : moyenne sur 3 graines, barres d'erreur = écart-type d'échantillon. Ensemble de test officiel de D-Fire (4 306 images). Seuil calibré : choisi sur la validation pour un rappel de 90 % au niveau de l'image.

## fausses_alertes

Taux de Fausses alertes sur l'Ensemble de test officiel, au seuil de confiance par défaut (0,25) et au seuil calibré, pour chaque modèle. Une Fausse alerte est une Image négative (sans feu ni fumée) qui reçoit au moins une détection au-dessus du seuil. Axe vertical : pourcentage des Images négatives. À 90 % de rappel cible, le seuil calibré moyen est plus bas que 0,25 pour les quatre modèles (0,14 à 0,24) et le taux de Fausses alertes augmente ; pour YOLO11s, dont le seuil calibré reste proche de 0,25, il ne change presque pas.

## rappel_par_taille

Rappel des boîtes sur l'Ensemble de test officiel au seuil calibré, feu et fumée confondus, selon la taille de la boîte. Petit foyer : aire inférieure à 32 × 32 pixels une fois l'image ramenée à 640 pixels de côté maximal. Une boîte est retrouvée si une détection de même classe la recouvre avec un IoU d'au moins 0,5. Axe vertical : pourcentage des boîtes retrouvées. Tous les modèles retrouvent moins de Petits foyers que de boîtes plus grandes.

## precision_latence

mAP@0,5 sur l'Ensemble de test officiel (calculé par Ultralytics, axe vertical) en fonction de la latence par image sur GPU (axe horizontal, en millisecondes). Latence de bout en bout (prétraitement, réseau, suppression des doublons), lot de 1, 640 pixels, moyenne et écart-type sur 500 passages après 50 passages d'échauffement, sur une NVIDIA GeForce RTX 4050 Laptop GPU (Python 3.12.16, PyTorch 2.14.1+cu126, Ultralytics 8.4.220). Bleu : YOLOv8 ; orange : YOLO11. Barres verticales : écart-type sur les graines ; barres horizontales : écart-type sur les passages. Les modèles s sont plus précis que les modèles n pour une latence GPU proche.

## petits_foyers_manques

Six exemples (trois de fumée, trois de feu) de Petits foyers manqués par le modèle retenu (YOLO11s, graine 0) sur l'Ensemble de test officiel, au seuil calibré (0,2625). Chaque vignette est une zone agrandie autour de la boîte ; le cadre rouge est la boîte annotée, le titre sa classe. Exemples pris à intervalles réguliers dans la liste de chaque classe, parmi les 699 Petits foyers manqués ; 4 d'entre eux sont des boîtes annotées de surface nulle (défaut des annotations), écartées des exemples.

## typologie_fausses_alertes

Causes de 100 Fausses alertes (des détections, pas des images) du modèle retenu (YOLO11s, graine 0) sur l'Ensemble de test officiel, au seuil calibré (0,2625), étiquetées à la main. Une Fausse alerte est ici une détection qui ne recouvre aucune boîte annotée (IoU nul avec toutes les boîtes de feu et de fumée) ; les 100 sont tirées au hasard (graine 0) parmi 134. Chaque colonne est une cause, avec son nombre de cas dans le titre ; « Autre » regroupe les cas qui ne relèvent d'aucune des cinq autres causes. Deux exemples par cause, les deux premiers dans l'ordre du tirage ; chaque vignette est une zone agrandie autour de la détection, encadrée en rouge. 26 des 100 détections sont sur des Images négatives, 74 sur des images qui contiennent du feu ou de la fumée ailleurs. Plus de la moitié (57) tombent sur un vrai feu ou une vraie fumée que les annotations de D-Fire n'encadrent pas ; parmi les autres, la lumière (19) et les nuages (11) dominent. Nombres par cause : `resultats/typologie_fausses_alertes.csv`.
