# Licences des composants tiers

Vektor est distribué avec les bibliothèques ci-dessous. Chacune reste soumise à sa propre licence ; les textes
complets figurent dans les dossiers `*.dist-info` / `licenses` des paquets (copiés dans `runtime/` de la version
portable) et sur les sites des projets. Toutes sont **redistribuables** avec une application fermée ou ouverte à
condition de respecter les obligations rappelées ici.

Les versions indiquées sont celles utilisées pour construire la version fournie.

| Composant | Version | Licence (identifiant SPDX) | Usage dans Vektor |
|---|---|---|---|
| **Qt for Python — PySide6 Essentials / Shiboken6** (Qt 6) | 6.12.0 | LGPL-3.0-only (ou GPL-2.0 / GPL-3.0) | Interface graphique |
| **OpenCV** (`opencv-python-headless`) | 4.14.0 | Apache-2.0 | Traitement d'image, contours, k-means, morphologie |
| **NumPy** | 2.5.5 | BSD-3-Clause (+ composants 0BSD, MIT, Zlib, CC0) | Calcul numérique |
| **Pillow** | 13.0.0 | MIT-CMU (HPND) | Lecture/écriture des images PNG, JPEG, BMP, TIFF, WebP |
| **Shapely** (+ GEOS) | 2.2.0 | BSD-3-Clause (GEOS : LGPL-2.1) | Géométrie (tests de non-régression, aires) |
| **ezdxf** | 1.4.5 | MIT | Écriture / lecture DXF |
| **ReportLab** | 5.1.2 | BSD-3-Clause | Écriture de PDF vectoriels |
| **pypdf** | 7.2.0 | BSD-3-Clause | Vérification des PDF (auto-test) |
| pyparsing | 3.3.3 | MIT | Dépendance d'ezdxf |
| typing_extensions | 4.16.0 | PSF-2.0 | Dépendance d'ezdxf |
| **fontTools** | 4.69.1 | MIT | Contours de glyphes (plugin Texte → vecteur) ; dépendance d'ezdxf |
| Python (interpréteur embarqué) | 3.14 | PSF-2.0 | Exécution |
| *onnxruntime* (**optionnel, non fourni**) | — | MIT | Plugin « Masque IA » (installé par l'utilisateur) |
| *Tesseract OCR* (**optionnel, non fourni**) | — | Apache-2.0 | Moteur OCR alternatif (installé par l'utilisateur) |
| *Windows.Media.Ocr* (composant Windows, **non redistribué**) | — | Licence Windows | OCR intégré appelé via PowerShell |
| *PyInstaller* (outil de build, **non redistribué**) | 6.22.3 | GPL-2.0-or-later avec exception « bootloader » | Construction de l'exécutable |
| *pytest* (tests, **non redistribué**) | 9.2.0 | MIT | Tests |

## Obligations à connaître

### Qt / PySide6 (LGPL-3.0)
* Qt est **lié dynamiquement** : les bibliothèques Qt (`Qt6*.dll`, `PySide6/`) sont des fichiers distincts dans le
  dossier `Vektor_Data/` ; l'utilisateur peut les remplacer par une autre version compatible.
* Le texte de la LGPL-3.0 et de la GPL-3.0 est disponible sur <https://www.gnu.org/licenses/lgpl-3.0.html>.
* Le code source de Qt / PySide6 est disponible sur <https://code.qt.io> et <https://pypi.org/project/PySide6/>.
* Vektor n'est pas modifié ni « forké » de Qt : aucune obligation de publier le code de Vektor.

### OpenCV (Apache-2.0)
Les roues Python d'OpenCV embarquent FFmpeg (LGPL-2.1) pour la lecture vidéo ; Vektor ne s'en sert pas et **l'exclut** de
l'empaquetage (`vektor.spec`).

### GEOS (LGPL-2.1, via Shapely)
Lié dynamiquement (`geos_c.dll`), remplaçable par l'utilisateur.

### Pillow
Les roues embarquent libjpeg-turbo (IJG/BSD/Zlib), libpng, zlib, libtiff, libwebp (BSD), FreeType (FTL/GPL — Pillow
l'utilise sous FTL), lcms2 (MIT), etc. Toutes sont permissives.

### Aucun moteur « Potrace »
Potrace est sous licence GPL-2.0 ; **il n'est volontairement pas utilisé** pour garder Vektor librement redistribuable.
Le moteur de vectorisation (contours sous-pixel + ajustement de Bézier de Schneider + reconnaissance de primitives) est
écrit pour Vektor. L'algorithme de Schneider (« An Algorithm for Automatically Fitting Digitized Curves », *Graphics
Gems*, 1990) est publié ; l'implémentation est originale.

## Vérifier les licences de votre installation

```powershell
.\.venv\Scripts\python.exe -m pip install pip-licenses
.\.venv\Scripts\pip-licenses --format=markdown --with-urls
```
