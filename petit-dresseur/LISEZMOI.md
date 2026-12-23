# Le petit dresseur de dragon

Film d'animation 3D de 30 s (1080×1920, 30 i/s), entièrement fabriqué par du code : personnages, décors, lumière, musique et bruitages.
Aucune photo, aucun son ni modèle 3D extérieur. Seule la police d'écriture (Baloo 2, licence libre OFL) vient d'ailleurs.

Film fini : `sortie/le_petit_dresseur_de_dragon.mp4`

## Changer le titre, le texte de fin ou les cheveux

1. Ouvrir `config.toml`, modifier la ligne voulue :

   ```toml
   titre           = "Le petit dresseur de dragon"
   texte_de_fin    = "Bravo champion !"
   couleur_cheveux = "châtain"      # châtain, blond, brun, noir, roux, ou "#6b4226"
   ```

2. Lancer `./faire_film.sh` (Linux, Python 3.13, ffmpeg installé).

| Modification | Ce qui est recalculé |
|---|---|
| titre, texte de fin | le montage seulement (environ 5 min) |
| couleur des cheveux | toutes les images où le garçon apparaît (750 sur 900, environ 6 h sur 4 cœurs) |
| durée, format, qualité | toutes les images |

Les 900 images intermédiaires (`images/`, environ 3,5 Go) ne sont pas dans le dépôt Git. Une version compacte sans texte (`sortie/images_sans_texte.mp4`) y est : elle évite de tout recalculer quand on ne change que les textes.
Le calcul peut être coupé à tout moment : relancer la même commande reprend à la première image manquante.

## Organisation

| Fichier | Rôle |
|---|---|
| `src/garcon.py`, `src/dragon.py` | les personnages et leur squelette |
| `src/decor.py` | arbres, herbe, roche, rivière, nuages, ciel |
| `src/plans.py` | les 9 plans : décor, caméra, jeu des personnages |
| `src/rendu.py` | calcule les images d'un plan (Blender Cycles) |
| `src/son.py` | musique, vent, ailes, flamme |
| `src/montage.py` | agrandissement, étalonnage, textes, MP4 |
| `src/film.py` | enchaîne le tout et reprend après une coupure |

Tester une image rapidement : `.venv/bin/python src/rendu.py 4c --secondes 23.5 --apercu --sortie essai`
