"""Calcule les images d'un plan. Les images déjà présentes sont conservées : on peut couper et relancer.
usage : python src/rendu.py PLAN [--images 10,20] [--apercu] [--sortie dossier]"""
import sys, os, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy
from outils import CONFIG, RACINE

a = argparse.ArgumentParser(); a.add_argument('plan'); a.add_argument('--images'); a.add_argument('--secondes'); a.add_argument('--apercu', action='store_true'); a.add_argument('--sortie', default=RACINE + '/images'); a.add_argument('--fils', type=int, default=0)
a.add_argument('--limite', type=float, default=1e9, help='arrêt propre après N secondes'); a = a.parse_args(); T0 = time.time()
import plans
cfg = dict(CONFIG)
if a.apercu: cfg.update(echelle_rendu=.34, echantillons=8)
i0, i1 = plans.bornes(a.plan, cfg); os.makedirs(a.sortie, exist_ok=True)
if a.images: fr = [int(x) for x in a.images.split(',')]
elif a.secondes: fr = [int(round(float(x) * cfg['images_par_seconde'] * cfg['duree_secondes'] / 30)) for x in a.secondes.split(',')]
else: fr = list(range(i0, i1))
nom = lambda i: f'{a.sortie}/{i:05d}.png'
fr = [i for i in fr if a.apercu or not os.path.exists(nom(i))]
if not fr: print('rien à faire'); sys.exit()
plans.construire(a.plan, cfg, fr); s = bpy.context.scene; print(f'construction {time.time() - T0:.1f}s, objets {len(bpy.data.objects)}', flush=True)
if a.fils: s.render.threads_mode = 'FIXED'; s.render.threads = a.fils
for i in fr:
    if not a.apercu and os.path.exists(nom(i)): continue
    if time.time() - T0 > a.limite: print('pause'); sys.exit(3)
    t = time.time(); s.frame_set(i); tmp = f'{a.sortie}/_{os.getpid()}.png'; s.render.filepath = tmp; bpy.ops.render.render(write_still=True); os.replace(tmp, nom(i)); print(f'image {i} plan {a.plan} : {time.time() - t:.1f}s', flush=True)
