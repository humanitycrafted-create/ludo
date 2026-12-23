"""Fabrique le film entier : images manquantes, son, montage, contrôle. Peut être coupé et relancé à tout moment.
usage : python src/film.py [--processus N] [--images-seulement]"""
import os, sys, json, time, subprocess, argparse, tomllib
from concurrent.futures import ThreadPoolExecutor
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SRC = RAC + '/src'; IMG = RAC + '/images'
PLANS = {'1': (0, 5), '2a': (5, 8.1), '2b': (8.1, 11), '3a': (11, 12.9), '3b': (12.9, 16), '4a': (16, 19.4), '4b': (19.4, 22.2), '4c': (22.2, 25), '5': (25, 30)}
LOT = 25
a = argparse.ArgumentParser(); a.add_argument('--processus', type=int, default=2 if (os.cpu_count() or 1) >= 4 else 1); a.add_argument('--images-seulement', action='store_true'); a.add_argument('--limite', type=float, default=1e9, help='ne lance plus de nouveau lot après N secondes'); a = a.parse_args()
C = tomllib.load(open(RAC + '/config.toml', 'rb')); os.makedirs(IMG, exist_ok=True); os.makedirs(RAC + '/sortie', exist_ok=True)
nom = lambda i: f'{IMG}/{i:05d}.png'
n = C['duree_secondes'] * C['images_par_seconde']; bornes = {p: (int(round(x / 30 * n)), int(round(y / 30 * n))) for p, (x, y) in PLANS.items()}

# un réglage qui touche l'image 3D a changé : on efface seulement les images des plans concernés
base = {k: C[k] for k in ('duree_secondes', 'images_par_seconde', 'largeur', 'hauteur', 'echelle_rendu', 'echantillons')}
voulu = {p: {**base, **({} if p == '1' else {'cheveux': C['couleur_cheveux']})} for p in PLANS}; J = IMG + '/reglages.json'
if os.path.exists(J):
    avant = json.load(open(J)); change = [p for p in PLANS if avant.get(p) != voulu[p]]
    toutes = any({k: v for k, v in avant.get(p, {}).items() if k != 'cheveux'} != base for p in PLANS)
    vieux = [f for f in os.listdir(IMG) if f[:5].isdigit() and f.endswith('.png') and (toutes or any(bornes[p][0] <= int(f[:5]) < bornes[p][1] for p in change))]
    if vieux: print(f'réglages modifiés : {len(vieux)} images à recalculer (plans {", ".join(change)})', flush=True)
    for f in vieux: os.remove(f'{IMG}/{f}')
json.dump(voulu, open(J, 'w'), indent=1)

# l'archive (film sans texte, dans le dépôt) remplace les images absentes des plans dont les réglages n'ont pas changé
AR = RAC + '/sortie/images_sans_texte.mp4'; AJ = RAC + '/sortie/images_sans_texte.json'
if os.path.exists(AR) and os.path.exists(AJ):
    ok = json.load(open(AJ)); vides = {i for p, (x, y) in bornes.items() if ok.get(p) == voulu[p] for i in range(x, y) if not os.path.exists(nom(i))}
    if vides:
        print(f'{len(vides)} images reprises de l\'archive', flush=True); tmp = IMG + '/_archive'; os.makedirs(tmp, exist_ok=True)
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', AR, '-start_number', '0', '-pix_fmt', 'rgb24', tmp + '/%05d.png'], check=True)
        for f in os.listdir(tmp): (os.replace if int(f[:5]) in vides else lambda x, _: os.remove(x))(f'{tmp}/{f}', f'{IMG}/{f}')
        os.rmdir(tmp)

lots = []
for p, (x, y) in bornes.items():
    F = [i for i in range(x, y) if not os.path.exists(nom(i))]; lots += [(p, F[k:k + LOT]) for k in range(0, len(F), LOT)]
total = sum(len(f) for _, f in lots); T0 = time.time(); fait = 0; print(f'{total} images à calculer sur {n}', flush=True)
def lot(q):
    global fait
    p, F = q
    if time.time() - T0 > a.limite: return
    for essai in range(3):
        r = subprocess.run([sys.executable, SRC + '/rendu.py', p, '--images', ','.join(map(str, F)), '--fils', str(max(1, (os.cpu_count() or 1) // a.processus))], capture_output=True, text=True)
        F = [i for i in F if not os.path.exists(nom(i))]
        if not F: break
        print(f'plan {p} : essai {essai + 1} incomplet\n' + (r.stdout + r.stderr)[-1500:], flush=True)
    fait += len(q[1]) - len(F); d = time.time() - T0; print(f'plan {p} jusqu\'à {q[1][-1]} : {fait}/{total}, {d / max(1, fait):.1f} s/image, reste environ {d / max(1, fait) * (total - fait) / 3600:.1f} h', flush=True)
with ThreadPoolExecutor(a.processus) as ex: list(ex.map(lot, lots))
if any(not os.path.exists(nom(i)) for i in range(n)): sys.exit('des images manquent : relancer ./faire_film.sh')
if a.images_seulement: sys.exit()
if not os.path.exists(RAC + '/sortie/bande_son.wav') or os.path.getmtime(RAC + '/sortie/bande_son.wav') < os.path.getmtime(SRC + '/son.py') or subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', RAC + '/sortie/bande_son.wav'], capture_output=True, text=True).stdout.strip()[:5] != f"{C['duree_secondes']:.3f}"[:5]:
    subprocess.run([sys.executable, SRC + '/son.py'], check=True)
subprocess.run([sys.executable, SRC + '/montage.py'], check=True)
if not os.path.exists(AJ) or json.load(open(AJ)) != voulu:
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-framerate', str(C['images_par_seconde']), '-start_number', '0', '-i', IMG + '/%05d.png', '-c:v', 'libx264', '-preset', 'slow', '-crf', '14', '-pix_fmt', 'yuv444p', AR], check=True); json.dump(voulu, open(AJ, 'w'), indent=1)
print(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'stream=codec_name,width,height,r_frame_rate,channels,duration', '-of', 'compact', RAC + '/sortie/le_petit_dresseur_de_dragon.mp4'], capture_output=True, text=True).stdout)
