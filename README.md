# Vektor — vectorisation d'images (raster → SVG / PDF / DXF)

Application Windows **portable** (un `.exe` + un dossier), 100 % locale : aucune connexion Internet, aucun compte,
aucune image envoyée où que ce soit.

```
IMAGE (PNG JPG BMP TIFF WEBP) → prétraitement → détection → vectorisation → nettoyage géométrique
        → simplification (Bézier) → édition → export SVG / PDF vectoriel / DXF
```

Les sorties sont de **vrais objets vectoriels** (chemins, polylignes, cercles, arcs, ellipses, splines) : jamais l'image
raster encapsulée (des tests automatiques le vérifient).

## Sommaire
1. [Installation et lancement](#installation-et-lancement) · 2. [Utilisation](#utilisation) · 3. [Architecture](#architecture)
4. [Moteur de vectorisation](#moteur-de-vectorisation) · 5. [Formats](#formats) · 6. [Ligne de commande](#ligne-de-commande)
7. [Tests](#tests) · 8. [Construire l'exécutable](#construire-lexécutable-portable) · 9. [Plugins](#plugins)
10. [Limitations connues](#limitations-connues) · 11. [Licences](#licences)

## Installation et lancement

**Version portable** : copiez le dossier `Vektor/` (ou décompressez `Vektor-portable-x.y.z.zip`) sur la clé USB / le disque
et lancez `Vektor.exe`. Aucune installation.

```
Vektor/
  Vektor.exe              <- lanceur
  Vektor_Data/            <- tout le reste (ne pas deplacer l'exe sans ce dossier)
    portable.flag  config/  presets/  plugins/  logs/  docs/   (donnees, relatives)
    (+ Python, Qt, OpenCV... : bibliotheques)
```

*Mode portable* : tant que `portable.flag` est présent, réglages, profils, plugins et journaux restent dans ces dossiers
(chemins relatifs, aucun chemin du poste de développement). Si le dossier n'est pas inscriptible (clé en lecture
seule), Vektor bascule automatiquement sur `%APPDATA%\Vektor`. Supprimez `portable.flag` pour forcer ce comportement.

**Depuis les sources** (Python 3.11+ x64) :

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe main.py            # ou main.py image.png
```

## Utilisation

* **Ouvrir** : bouton/menu *Ouvrir*, **glisser-déposer** (une image, un projet `.vektor`, un dossier, plusieurs fichiers →
  proposition de traitement par lot), **Ctrl+V** (presse-papiers), ou `Vektor.exe image.png`.
* Le panneau *Informations* affiche résolution, nombre de couleurs estimé, canal alpha, DPI, taille du fichier.
* **Profil** → **Mode** → réglages → **Vectoriser (F5)**. Le calcul se fait dans un thread : l'interface ne se fige pas,
  la progression, l'étape et le temps écoulé sont affichés, **Annuler** n'altère jamais le projet.
* Cinq vues : *Original · Prétraitement · Vectorisé · Superposition · Comparaison* (curseur vertical à glisser).
  Molette = zoom, clic milieu / Espace / outil Main = déplacer, `0` = ajuster, `1` = 100 %.
* **Afficher les nœuds** (`N`) : angles (carrés rouges), nœuds lisses (ronds verts), anguleux (losanges violets), segments
  droits (bleu) / courbes (orange), poignées de Bézier (points orange), contours fermés (cercle turquoise au départ).
* **Édition** : `V` sélection (clic, Maj, cadre de sélection, glisser, flèches), `A` nœuds (glisser nœud/poignée —
  Alt = poignées symétriques —, double-clic sur un segment = ajouter un nœud, `Suppr` = supprimer le nœud sélectionné),
  fusionner/séparer, fermer/ouvrir un chemin, **Annuler/Rétablir** (Ctrl+Z / Ctrl+Y, historique par instantanés).
* **Calques** : afficher/masquer, verrouiller, renommer, supprimer, réordonner, « un calque par couleur ».
  Le mode Couleurs crée un calque par couleur.
* **Échelle** : unité px / mm / cm / in ; *Étalonner* : cliquez deux points, saisissez la distance réelle → échelle
  appliquée au SVG (taille réelle + `viewBox`), au PDF (taille réelle) et au DXF.
* **Redressement** : rotation (°, ±90°), recadrage (rectangle), correction de perspective (4 coins).
* **Export** : SVG (option *Optimiser*), PDF (A0–A4, Letter, personnalisé, portrait/paysage, adapter/taille réelle,
  centrer, marges), **DXF avec aperçu** (statistiques `Lines / Polylines / Circles / Arcs / Splines / Total entities`,
  versions R12→R2018, unités mm/cm/in, échelle 1:1…1:N, SPLINE ou polylignes avec tolérance).
  Un fichier existant n'est **jamais écrasé en silence** : *Renommer / Écraser / Ignorer / Annuler*.
* **Lot** (*Export → Traitement par lot*) : dossier source (sous-dossiers, arborescence conservée), destination, format,
  profil, conflits (*suffixe / numéro / ignorer / écraser tous*), barre de progression, annulation, rapport d'erreurs.
* **Projet** `.vektor` : image d'origine + paramètres + échelle + calques + modifications + réglages d'export (ZIP,
  écriture atomique).
* **Journal** : *Aide → Journal technique* (et `logs/vektor.log`). Seuls les *noms* de fichiers sont journalisés.

### Modes de vectorisation

| Mode | Principe | Usage |
|---|---|---|
| Noir et blanc | gris → seuil (Otsu / manuel / adaptatif) → contours → Bézier → simplification | logos, signatures, silhouettes |
| Couleurs | k-means en Lab (2–64 couleurs), fusion des teintes proches, couches empilées sans trous | images colorées |
| Contours | Canny → fermeture → squelette → traits (ouverts ou fermés) | arêtes, illustrations |
| Line art | aplatissement de l'éclairage → seuil → contours remplis (ou lignes centrales) | croquis, encre, crayon |
| Logo | couleurs + lissage fort + peu de points | logos, pictogrammes |
| Dessin technique / CAO | traits fins → lignes centrales ; surfaces → contours ; reconnaissance **ligne, polyligne, arc, cercle, ellipse** avec tolérance | export DXF |

Profils intégrés : LOGO, SIGNATURE, LINE ART, DESSIN TECHNIQUE, PHOTO COULEUR, ICONE, SILHOUETTE ; profils
utilisateur enregistrables (`presets/*.json`).


## Nouveautés V2

| Fonction | Où / comment | Détails et limites |
|---|---|---|
| **Jonctions exactes (CAO)** | automatique en mode *Dessin technique* (`snap_junctions`) | Les extrémités libres sont prolongées/raccourcies jusqu'à l'intersection exacte de la droite voisine (jonctions en T et en L, angle ≥ 12°, portée ≈ 4 × tolérance). Les croisements en X de traits alignés sont raccordés. Les arcs ne sont pas recalés. |
| **Pointillés / tirets** | automatique (`detect_dashes`) | ≥ 3 segments alignés, de longueurs et d'espacements réguliers → **une ligne** avec motif de trait (SVG `stroke-dasharray`, PDF `setDash`, DXF type de ligne `VK_…`). Droites uniquement (pas d'arcs/cercles pointillés). |
| **Cotes** | automatique (`detect_dimensions`) | Une ligne portant une **flèche pleine à chaque extrémité** devient une cote : ligne + 2 flèches dans le calque **« Cotes »**, longueur mesurée dans `meta["dimensions"]` (unité du document). Ce n'est **pas** une entité `DIMENSION` DXF ; le texte de la cote n'est pas lu (voir OCR) ; précision des pointes ≈ ±3 px. |
| **Dégradés vectoriels** | *Édition → Appliquer un dégradé…* ; import SVG | Dégradé linéaire (n arrêts) exporté en SVG `<linearGradient>`, PDF (ombrage vectoriel natif) et DXF (`HATCH` dégradé). La détection **automatique** de dégradés dans une image n'existe pas (le mode Couleurs posterise). Dégradés radiaux : non pris en charge (repli sur la 1ʳᵉ couleur). |
| **HATCH en DXF** | aperçu DXF → case *Remplissages (HATCH)* | Remplissage uni ou dégradé, trous gérés (parité paire-impaire), R2000+ (ignoré en R12). Les contours restent exportés. |
| **Import SVG / PDF** | *Fichier → Importer un SVG / PDF…*, glisser-déposer, `Vektor.exe --convert a.svg b.dxf` | SVG : chemins (M L H V C S Q T A Z), rect (arrondis), cercles/ellipses (primitives exactes si pas de rotation), polylignes, groupes/calques Inkscape, `transform`, `style=`, couleurs nommées/hex/rgb(), dégradés linéaires, unités mm/cm/in. PDF (1ʳᵉ page) : opérateurs `m l c v y h re f f* S s B b n w cm q Q rg g k`. **Ignorés (signalés)** : texte, images, masques/clips, motifs, dégradés radiaux, ombrages PDF, XObjects. |
| **Lot parallèle** | *Lot* → « Processus en parallèle », `--workers N` | Processus de travail (`ProcessPoolExecutor`) ; les noms de sortie sont décidés avant le calcul (aucune collision) ; annulable. Gain mesuré : ~×1,3 sur 4 images de 2400 px (le coût de démarrage des processus domine sur les petites images). |
| **Texte → vecteur** | *Plugins → Texte vers vecteur…* | Contours de glyphes (fontTools, polices TTF/OTF) → chemins de Bézier éditables. Pas de crénage ni de ligatures. |
| **OCR** | *Plugins → OCR…* | **Moteur OCR intégré à Windows 10/11** (hors ligne, rien à installer) ou **Tesseract** (à installer par vos soins : `tesseract.exe` dans le PATH ou dans `tesseract/` à côté de l'exe). Le texte reconnu est tracé en glyphes vectoriels dans le calque « Texte OCR ». Qualité dépendante du moteur ; pas de reconnaissance de la police d'origine. |
| **Reconnaissance de symboles** | *Plugins → Reconnaître des symboles…* | Appariement de gabarits (une bibliothèque d'images PNG/JPG), 4 rotations, seuil réglable ; **pas d'IA** : retrouve des symboles identiques (à l'échelle près). |
| **Vectorisation par IA** | *Vectorisation → Moteur → Masque IA (ONNX)* | Un modèle **ONNX fourni par l'utilisateur** (segmentation, détourage…) produit un masque que le moteur de contours vectorise. Nécessite `pip install onnxruntime` et un `.onnx` dans `plugins/models/` (ou `VEKTOR_ONNX_MODEL`). **Aucun modèle n'est livré** et le plugin n'a été testé qu'avec un modèle factice. |
| **Exe plus léger** | build | OpenCV 4.x (au lieu de 5.x), suppression de FFmpeg, OpenGL logiciel, Qt Network/Quick/QML/PDF, traductions Qt : voir *Taille* ci-dessous. |
| **Linux / macOS** | `build.sh`, `.github/workflows/build.yml` | Le code et le script de build sont portables (chemins, polices, OCR conditionnel). **Non testé ici** (poste Windows) : le workflow GitHub Actions exécute les tests et construit les paquets des 3 plateformes. |

### Taille de l'exécutable
Le dossier portable est passé de ~298 Mo à la valeur indiquée dans le résumé de build (`dist\Vektor`). Le reste est
incompressible sans compiler Qt/OpenCV soi-même : `cv2.pyd` (~40 Mo), Qt6 Core/Gui/Widgets (~25 Mo), NumPy + OpenBLAS (~25 Mo),
Python + OpenSSL (~15 Mo). Un « Qt réduit » **compilé sur mesure** (modules désactivés) n'a pas été réalisé : seuls les
fichiers inutiles sont exclus de l'empaquetage.

## Architecture

```
vektor/
  model/        document.py (Document › Layer › Path/Polyline/Polygon/Line/Circle/Ellipse/Arc + nœuds Bézier), history.py
  imaging/      loader.py, preprocess.py, transform.py (perspective / rotation / recadrage)
  vectorize/    base.py (interface VectorizerEngine + registre), tracing.py, contour_engine.py (6 modes)
  geometry/     simplify.py (Douglas-Peucker, Visvalingam-Whyatt), bezier.py (Schneider), skeleton.py, recognize.py,
                cadclean.py (jonctions exactes, pointillés, cotes)
  imports/      svg_import.py, pdf_import.py (SVG / PDF existants -> Document)
  plugins_builtin/  text_vector.py (texte→vecteur), ocr.py, symbols.py, ai_mask.py (ONNX)
  edit/         ops.py (opérations d'édition pures, testables sans Qt)
  export/       svg.py, pdf.py, dxf.py (entités CAO + écriture), fileio.py (conflits, écriture atomique)
  ui/           main_window.py, canvas.py, panels.py, dialogs.py, tasks.py (QThread + annulation)
  session.py    état d'un projet (sans Qt) · project.py (.vektor) · pipeline.py · batch.py · presets.py
  settings.py · paths.py (portable) · log.py · plugins.py · cli.py · selftest.py · testing/ (images de référence)
tests/          350 tests (modèle, géométrie, formes de référence, exports, import, CAO, plugins, lot parallèle, UI hors écran, non-régression)
```

Séparation stricte : tout ce qui n'est pas `ui/` fonctionne **sans Qt** (utilisé par la ligne de commande, le lot, les tests).
Le modèle vectoriel est indépendant du format de sortie ; les exporteurs ne font que le traduire.

## Moteur de vectorisation

`ContourEngine` (nom `contour`) implémente l'interface `VectorizerEngine` ; d'autres moteurs s'ajoutent par plugin.

1. **Masque « mou »** : le niveau de gris est converti en masque 0‥255 centré sur le seuil. Les images anticrénelées
   conservent ainsi l'information sous-pixel.
2. **Contours sous-pixel** : agrandissement bilinéaire (×1…×6 selon la taille), léger flou (curseur *Lissage*), seuil à 50 %,
   `findContours` (hiérarchie → trous) ; les coordonnées reviennent en pixels de l'image d'origine (bord de pixel).
3. **Simplification** : le curseur 0–100 % est converti en tolérance (0,15 px → ~1,2 % de la diagonale). Détection de coins
   (angle réglable), puis **ajustement de Bézier cubique de Schneider** par morceaux (ou polylignes Douglas-Peucker /
   Visvalingam-Whyatt). Un filet de sécurité bilatéral rejette tout ajustement qui s'écarte du contour.
   Les compteurs *avant / après / réduction* sont affichés.
4. **CAO** : seuillage → composantes ; largeur moyenne = aire / longueur du squelette → trait fin (squelette Zhang-Suen +
   suivi avec élagage des épines et **raccord des branches alignées aux croisements**, lissage, prolongation des extrémités
   de la demi-largeur) ou surface (contour). Chaque chaîne est analysée : cercle / ellipse globaux, sinon découpage en
   lignes et arcs (moindres carrés, optimisation des jonctions, intersections exactes des droites). La **tolérance
   géométrique** (unité du document) est bornée à ≥ 0,75 px, la précision réelle d'un raster.

## Formats

| Entrée | PNG, JPG/JPEG, BMP, TIFF, WEBP (alpha, palette, 16 bits, EXIF, chemins Unicode/espaces) |
|---|---|
| **SVG** | `path`, `line`, `polyline`, `polygon`, `circle`, `ellipse`, groupes = calques (Inkscape), couleurs, `viewBox`, dimensions physiques |
| **PDF** | opérateurs de tracé natifs (`m l c h f* S`), pages A0–A4/Letter/perso, échelle réelle ou ajustée |
| **DXF** | `LINE`, `LWPOLYLINE` (`POLYLINE` en R12), `CIRCLE`, `ARC`, `ELLIPSE`, `SPLINE` (B-spline cubique exacte), calques, couleurs (true color dès R2004), `$INSUNITS` |
| Projet | `.vektor` |

Le DXF ne contient que les contours (pas de `HATCH`) ; l'axe Y est inversé (image ↓ → CAO ↑).

## Ligne de commande

```powershell
Vektor.exe image.png                                       # ouvre l'interface
Vektor.exe --convert in.png out.dxf --preset "DESSIN TECHNIQUE" --unit mm --dpi 300 [--overwrite]
Vektor.exe --batch dossier_src dossier_dest --format svg --preset LOGO --policy number   # suffix|number|skip|overwrite
Vektor.exe --convert dessin.svg dessin.dxf                 # SVG / PDF → autre format (sans vectorisation)
Vektor.exe --batch src dst --format dxf --workers 4        # lot parallèle (0 = automatique)
Vektor.exe --selftest                                      # auto-test complet → logs\selftest_result.txt
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q          # 350 tests, ~65 s
.\.venv\Scripts\python.exe scripts\update_baseline.py   # accepter volontairement un nouveau comportement de référence
```

* **Formes de référence** (`vektor/testing/refimages.py`) : carré, rectangle, triangle, cercle, ellipse, lignes, arcs,
  anneau, plaque trouée… dessinés en sur-échantillonné (géométrie théorique connue) ; les tests vérifient sommets,
  centres, rayons, axes, angles dans des tolérances.
* **Non-régression** (`tests/regression_baseline.json`) : 15 images × 6 modes ; détecte explosion du nombre de nœuds,
  perte de contours, dimensions/aire modifiées, formes non fermées, exports invalides.
* **Exports** : SVG parsé en XML (aucun `<image>`), PDF sans image raster, DXF relu par `ezdxf` + audit, angles d'arcs,
  échelles, unités, versions.
* **Robustesse** : image vide, 1×1, minuscule, haute résolution, transparente, monochrome, fichier corrompu/tronqué/vide,
  noms Unicode, chemins avec espaces, interdiction d'écrasement silencieux, annulation.
* **UI** (Qt hors écran) : import, vectorisation asynchrone, souris (sélection, déplacement, nœuds), undo/redo, calques,
  curseur de comparaison, glisser-déposer, presse-papiers, profils, projet.

## Construire l'exécutable portable

```powershell
.\build.ps1            # crée .venv, installe, teste, construit, vérifie l'exe, crée dist\Vektor-portable-<version>.zip
# ou manuellement :
.\.venv\Scripts\python.exe scripts\build.py --zip
```

`scripts/build.py` : tests → PyInstaller (`vektor.spec`, mode *onedir*, bibliothèques dans `Vektor_Data/`) → création de
`Vektor_Data/{config,presets,plugins,logs,docs,portable.flag}` → **`Vektor.exe --selftest`** sur l'exécutable gelé. Résultat :
`dist\Vektor\Vektor.exe`. Linux/macOS : `./build.sh`.

## Plugins

Déposez un `*.py` dans `plugins/` exposant `register(api)` :

```python
from vektor.vectorize import VectorizerEngine
class MonMoteur(VectorizerEngine):
    name = "mon_moteur"; label = "Mon moteur"; modes = ("bw",)
    def vectorize(self, rgba, params, ctx): ...   # → vektor.model.document.Document
def register(api): api.register_engine(MonMoteur())
```

Le moteur apparaît dans *Vectorisation → Moteur*. L'architecture (moteurs, modèle, exporteurs séparés) permet d'ajouter
plus tard OCR, vectorisation par IA, reconnaissance de symboles ou de composants. **Un plugin est du code exécuté avec vos
droits** : n'installez que des plugins de confiance (Vektor n'en télécharge jamais).

## Limitations connues

* **Photographies et CAO** : vectoriser une photo n'est *pas* une mesure exacte. Sans étalonnage (et correction de
  perspective), les dimensions du DXF sont indicatives (96 DPI par défaut, signalé dans l'interface et le journal).
  La perspective et les déformations de l'objectif limitent la précision, même après étalonnage sur 2 points.
* Précision d'un raster ≈ 0,5–0,75 px : la tolérance géométrique est bornée à 0,75 px.
* Mode CAO : un trait épais (> ~0,6 % de la diagonale, réglable via `thin_limit`) est traité comme une surface
  (contours double) ; les extrémités de traits fins sont prolongées d'une demi-largeur estimée ; les jonctions en T/L sont
  ajustées mais pas celles qui impliquent des arcs ; courbes libres → SPLINE/Bézier plutôt que primitives.
* DXF : les remplissages ne sont exportés qu'avec l'option HATCH ; cotes = géométrie (pas d'entité `DIMENSION`).
* Pas de détection automatique de dégradés dans une image : le mode Couleurs les posterise (≤ 64 couleurs).
* Plateforme testée : Windows 10/11 x64. Linux/macOS : scripts de build et CI fournis, **non exécutés** par l'auteur.
* La commande `--convert` / `--batch` de l'exe fenêtré ne produit pas de sortie console ; utiliser le journal.

## Licences

Vektor est publié sous licence **MIT** (voir [LICENSE](LICENSE)). Composants tiers : voir [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (Qt/PySide6 LGPL-3, OpenCV Apache-2, NumPy BSD, Pillow MIT-CMU,
Shapely BSD + GEOS LGPL, ezdxf MIT, ReportLab BSD, pypdf BSD). Potrace (GPL) n'est volontairement pas utilisé.
