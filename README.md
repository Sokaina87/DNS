# DMS intelligent : surveillance de la fatigue du conducteur (Sujet 10)

Détection en temps réel, par webcam, des signes de fatigue (yeux, bâillements, tête)
avec un score combiné et des alertes graduées, visuelles puis sonores.

| Exigence | Où | Comment |
|---|---|---|
| 1. Visage + points clés | [dms/landmarks.py](dms/landmarks.py) | MediaPipe FaceLandmarker (Face Mesh, 478 points), mode VIDEO avec suivi |
| 2. EAR, PERCLOS | [dms/metrics.py](dms/metrics.py), [dms/fatigue.py](dms/fatigue.py) | EAR de Soukupová & Čech ; PERCLOS = part du temps yeux fermés sur 60 s glissantes |
| 2. MAR (bâillements) | idem | ouverture des lèvres internes / largeur ; bâillement = MAR > seuil pendant ≥ 1,2 s |
| 2. Pose de la tête | [dms/metrics.py](dms/metrics.py) | `cv2.solvePnP` sur 6 points → tangage / lacet / roulis ; hochement = écart > 15° pendant ≥ 0,4 s |
| 3. Score + alertes graduées | [dms/fatigue.py](dms/fatigue.py), [dms/alerts.py](dms/alerts.py) | fusion en « OU probabiliste », 4 niveaux avec hystérésis, son dans un thread séparé |
| 4. Calibration | [dms/calibration.py](dms/calibration.py) | 8 s yeux ouverts (+ 3 s yeux fermés en option) → seuils par conducteur, profil sauvegardé |
| 5. Temps réel ≥ 15 img/s | [tools/benchmark_fps.py](tools/benchmark_fps.py) | environ 40 img/s mesurés en 640×480 sur CPU (mode EAR) |
| Évaluation | [evaluation/](evaluation/) | précision, rappel, délai d'alerte, fausses alertes/h, ventilés par condition |
| Robustesse (oblig.) | [evaluation/robustness.py](evaluation/robustness.py) | lunettes (réel) + faible éclairage (réel et dégradations contrôlées), mode nuit off/auto |
| Extension : mode nuit / IR | [dms/preprocess.py](dms/preprocess.py) | gamma + CLAHE automatiques sous un seuil de luminance ; entrée IR monochrome (`--ir`) |
| Extension : CNN yeux | [cnn/](cnn/), [dms/eye_cnn.py](dms/eye_cnn.py) | petit CNN 64×64 (MRL Eye + vignettes du binôme), comparé à l'EAR image par image et sur le système complet |

## Installation

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt     # torch CPU : voir le commentaire dans le fichier
python -m pytest                     # 13 tests unitaires
```
Le modèle `models/face_landmarker.task` est téléchargé automatiquement au premier lancement.

## Utilisation temps réel

```powershell
python run_dms.py                                  # webcam 0, calibration de 8 s au démarrage
python run_dms.py --driver salma --calib-closed    # + phase yeux fermés, profil → profiles/salma.json
python run_dms.py --driver salma                   # réutilise le profil (pas de recalibration)
python run_dms.py --eye-model cnn                  # état des yeux donné par le CNN
python run_dms.py --night on --ir                  # caméra IR / mode nuit forcé
python run_dms.py --source video.mp4 --log out.csv --record annotee.mp4
```
Touches : `q` quitter · `c` recalibrer · `m` couper le son · `n` mode nuit auto/on/off.

## Méthode

**Indicateurs instantanés** (par image) : EAR moyen des deux yeux (non lissé, pour ne pas
gommer les clignements), MAR (lissé, τ = 0,1 s), angles de la tête (lissés). Les angles sont
toujours comparés à la **pose de référence** de la calibration, ce qui neutralise la position
de la caméra et l'approximation du modèle 3D générique.

**Calibration** (statistiques robustes, médiane / MAD) :
- seuil EAR = 0,72 × EAR ouvert, ou, avec la phase yeux fermés, fermé + 0,35 × (ouvert − fermé).
  La seconde forme corrige les EAR atypiques (lunettes, yeux bridés, caméra plongeante) ;
- seuil MAR = MAR au repos + max(0,30 ; 8 × MAD) ;
- tête : écart toléré de 15° en tangage et 18° en roulis (élargi si la référence est bruitée).

**Indicateurs temporels** (indexés par le temps, donc valables quelle que soit la cadence) :
PERCLOS sur 60 s, durée de la fermeture en cours, fréquence des clignements, nombre de
bâillements sur 3 min, nombre de hochements sur 60 s, durée de tête penchée.

**Score** : sous-notes normalisées s ∈ [0, 1]
- yeux = max(PERCLOS / 0,15 ; (fermeture − 0,5 s) / 1 s),
- bâillements = nombre / 3,
- tête = max(hochements / 3 ; tête penchée / 2 s),

fusionnées par `score = 100 · (1 − Π(1 − wᵢ·sᵢ))` avec w = 0,70 / 0,40 / 0,60. Un indicateur
saturé seul donne 70 (yeux), 60 (tête) ou 40 (bâillements) ; plusieurs indicateurs se
renforcent. Un micro-sommeil (≥ 1,5 s) ou une tête tombée (≥ 2 s) force le score à 85.
Le score monte vite (τ = 0,3 s) et redescend lentement (τ = 4 s).

**Niveaux** : 0 normal < 30 ≤ 1 vigilance (bandeau jaune) < 55 ≤ 2 alerte (bandeau orange
+ bip toutes les 1,5 s) < 75 ≤ 3 danger (cadre rouge + alarme rapide). Hystérésis de 6 points
et maintien minimal de 2 s pour éviter le clignotement.

## Données

Format commun : `data/metadata.csv` (une ligne par vidéo : `video, path, annotation, subject,
glasses, lighting, source, calib_video, video_label`) et un CSV d'annotations par vidéo
(`start_s, end_s, label`, avec label ∈ drowsy / microsleep / yawn / nod).

**Datasets publics** (à demander ou télécharger, puis importer) :
```powershell
python tools/import_dataset.py --format nthu  --root D:/datasets/NTHU-DDD   # labels image par image, lunettes/nuit IR
python tools/import_dataset.py --format rldd  --root D:/datasets/UTA-RLDD   # étiquette par vidéo 0/5/10
python tools/import_dataset.py --format yawdd --root D:/datasets/YawDD      # bâillements, lunettes
```
NTHU-DDD est le plus adapté : ses épisodes sont datés et ses scénarios (lunettes, lunettes de
soleil, nuit IR) servent directement l'étude de robustesse. Pour RLDD, la calibration se fait
sur la vidéo « 0 » (éveillé) du même sujet (colonne `calib_video`).

**Vidéos du binôme** : `python tools/record_session.py --subject S01 --glasses 1 --lighting low`
(l'opérateur annote en direct avec `f`/`e`/`y`/`h`) ; correction a posteriori avec
`python tools/annotate_video.py <video>`.

Protocole suggéré par session (environ 4 min, par personne × {avec, sans lunettes} ×
{éclairage normal, faible}) :
1. 0–15 s : regard route, neutre (sert à la calibration, ne pas annoter) ;
2. environ 60 s de conduite « éveillée » avec des **pièges à fausses alertes** : parler, rire,
   chanter, regarder les rétroviseurs ou le tableau de bord, se gratter le visage ;
3. épisodes simulés espacés d'au moins 20 s : clignements lents / PERCLOS élevé (30 s),
   3 bâillements, 2–3 hochements, 1 micro-sommeil de 2–3 s, une tête qui tombe ;
4. 30 s de retour à la normale (pour mesurer la descente de l'alerte).

## Évaluation

```powershell
python -m evaluation.evaluate --tag ear                         # tout le metadata.csv
python -m evaluation.evaluate --tag own --filter source=own     # vidéos du binôme seulement
python -m evaluation.evaluate --tag rldd --filter source=rldd --stride 2   # vidéos longues
```
Sorties dans `results/<tag>/` : `summary.md` (tableaux par niveau d'alerte et par groupe :
source, lunettes, éclairage), `per_video.csv`, `runs/*.csv` (mesures image par image,
réutilisées sans recalcul ; `--rerun` pour forcer) et `plots/*.png` (chronogrammes).

Définitions ([evaluation/event_metrics.py](evaluation/event_metrics.py)) : une alerte est un
intervalle de niveau ≥ L (L = 2 : première alerte sonore). Elle est *vraie* si elle **débute**
dans [début − 2 s ; fin + 5 s] d'un épisode annoté. Rappel = épisodes détectés / épisodes ;
précision = alertes vraies / alertes ; délai = début de l'alerte − début de l'épisode ;
fausses alertes / heure hors épisode, et part du temps normal passée en alerte (pénalise une
alerte qui ne retombe pas). Les métriques image par image sont fournies en complément.

## Robustesse (extension obligatoire)

```powershell
python -m evaluation.robustness --filter lighting=normal --stride 2
```
- **Conditions réelles** : les tableaux de `evaluate` sont déjà ventilés par `glasses` et par
  `lighting` (normal / low / night_ir).
- **Dégradations contrôlées** sur les vidéos bien éclairées : luminosité × 0,50 / 0,30 / 0,15
  (gamma + bruit capteur) et image monochrome assombrie de type IR, chacune avec le mode nuit
  **off** puis **auto**. Mesures : taux de détection du visage, séparabilité d′ de l'EAR
  ouvert/fermé, précision, rappel, délai, fausses alertes → `results/robustness/`
  (`robustness.md` + graphiques).

## Extension CNN

```powershell
python -m cnn.extract_eye_crops --filter source=own          # vignettes + étiquette faible EAR
python -m cnn.label_eyes                                     # vérité terrain MANUELLE (o/c/x)
python -m cnn.train_eye_cnn --mrl D:/datasets/mrlEyes_2018_01 --own data/eyes/index.csv
python -m evaluation.evaluate --tag cnn --eye-model cnn      # système complet avec CNN
python -m cnn.compare_eye_models --systems ear cnn           # tableau comparatif
```
- Le découpage entraînement / validation / test se fait **par sujet** (aucun sujet commun) ;
  les étiquettes faibles issues de l'EAR ne servent jamais au test, sinon la comparaison
  serait biaisée en faveur de l'EAR.
- Les augmentations (gamma, assombrissement, bruit, flou, rotation) visent la robustesse
  lumineuse ; MRL Eye apporte des images IR, avec et sans lunettes et reflets.
- Comparaison : F1 de la classe « fermé » par groupe (lunettes, éclairage), aire sous la
  courbe précision-rappel, coût en ms, puis métriques événementielles du système complet.

## Structure

```
run_dms.py               application temps réel
dms/                     cœur : landmarks, metrics, calibration, fatigue, alerts, preprocess, pipeline, eye_cnn
evaluation/              runner hors-ligne, métriques événementielles, evaluate, robustness, plots
cnn/                     extraction de vignettes, étiquetage, entraînement, comparaison
tools/                   enregistrement + annotation, import des datasets, benchmark fps
configs/default.yaml     exemple de surcharge des paramètres
tests/                   tests unitaires (EAR/MAR, signe de la pose, PERCLOS, niveaux, métriques)
```

## Limites connues

- L'EAR baisse quand le conducteur regarde vers le bas (téléphone) : cela peut compter comme
  des yeux fermés. Le système le signale comme fatigue, alors qu'il s'agit d'inattention.
- Le PERCLOS a besoin d'au moins 10 s d'historique ; sur 60 s, il réagit lentement par
  construction. Les alertes rapides viennent de la durée de fermeture et de la tête.
- La calibration suppose un conducteur éveillé pendant les 8 premières secondes (sinon,
  utiliser `calib_video` ou un profil sauvegardé).
- Les seuils par défaut viennent de la littérature (P80, PERCLOS 15 %, micro-sommeil
  1,5 s) : à ajuster sur l'ensemble de validation, jamais sur l'ensemble de test.
# DMS
# DNS
# DNS
# DNS
# DNS
