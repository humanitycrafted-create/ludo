"""Finition : agrandissement, étalonnage, rayons du soleil, textes, son -> MP4.
usage : python src/montage.py [--image N sortie.png]"""
import os, sys, subprocess, numpy as np, tomllib
from multiprocessing import Pool
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import imageio.v3 as iio
from scipy.ndimage import gaussian_filter, zoom
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = tomllib.load(open(RAC + '/config.toml', 'rb'))
W, H, FPS, DUR = C['largeur'], C['hauteur'], C['images_par_seconde'], C['duree_secondes']; N = int(DUR * FPS); IMG = RAC + '/images'
COUPES = [5, 8.1, 11, 12.9, 16, 19.4, 22.2, 25]
lisse = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

def police(t):
    f = ImageFont.truetype(RAC + '/polices/Baloo2_wght.ttf', t); f.set_variation_by_axes([800]); return f

def composer(txt, lmax):
    """Coupe en lignes équilibrées et choisit la plus grande taille qui tient dans la zone sûre."""
    import re
    mots = re.sub(r'\s+([!?:;»])', '\u00a0\\1', txt).split(' '); mots = [m for m in mots if m]; best = None      # la ponctuation reste collée au mot
    for nl in (1, 2, 3):
        if nl > len(mots): break
        from itertools import combinations
        for c in combinations(range(1, len(mots)), nl - 1):
            b = [0, *c, len(mots)]; L = [' '.join(mots[b[i]:b[i + 1]]) for i in range(nl)]
            if len(mots) > 2 and nl > 1 and any(l.split()[-1].lower() in ('de', 'le', 'la', 'du', 'des', 'un', 'une', 'et', 'à') for l in L[:-1]): continue
            t = int(W * .22)
            while max(police(t).getlength(l) for l in L) > lmax and t > 40: t -= 3
            if nl * t * .98 > H * .285: t = int(H * .285 / nl / .98)
            if best is None or t > best[0]: best = (t, L)
    return best

_cache = {}
def texte(txt, cle, age, sortie, haut):
    """Calque RVBA : lettres qui apparaissent une à une avec un petit rebond, puis fondu."""
    if cle not in _cache:
        t, L = composer(txt, W * .84); f = police(t); lettres = []; y = haut
        for l in L:
            x = (W - f.getlength(l)) / 2
            for i, ch in enumerate(l):
                if ch != ' ': lettres.append((ch, x + f.getlength(l[:i + 1]) - f.getlength(ch), y))
            y += int(t * .98)
        cal = []
        for ch, x, y in lettres:
            m = int(t * .45); w = int(f.getlength(ch)) + 2 * m; h = int(t * 1.7) + 2 * m; g = Image.new('L', (w, h)); ImageDraw.Draw(g).text((m, m), ch, font=f, fill=255); a = np.asarray(g, np.float32) / 255
            ep = np.asarray(g.filter(ImageFilter.MaxFilter(2 * (t // 15) + 1)).filter(ImageFilter.GaussianBlur(t / 55)), np.float32) / 255; om = gaussian_filter(np.pad(ep, ((t // 16, 0), (0, 0)))[:h], t / 14)
            yy = np.linspace(0, 1, h)[:, None, None]; fond = np.array([1, .97, .84]) * (1 - yy) + np.array([1, .74, .25]) * yy; fond = np.clip(np.broadcast_to(fond, (h, w, 3)), 0, 1)
            al = np.maximum(np.maximum(a, ep * .96), om * .72); rgb = fond * a[..., None] + np.array([.36, .13, .05]) * (1 - a[..., None]); cal.append((np.dstack([rgb * 1, al]), x - m, y - m))
        _cache[cle] = cal
    L = np.zeros((H, W, 4), np.float32); cal = _cache[cle]; pas = min(.045, .9 / max(1, len(cal)))
    for i, (im, x, y) in enumerate(cal):
        q = (age - i * pas) / .42
        if q <= 0: continue
        q = min(q, 1.); o = min(1, q * 2.2) * (1 - sortie); e = 1 + 2.2 * (q - 1) ** 3 + 1.2 * (q - 1) ** 2; e = max(.05, e); h, w = im.shape[:2]; flot = 3.5 * np.sin(age * 2.0 + i * .45)
        if abs(e - 1) > .004:
            pi_ = Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8), 'RGBA').resize((max(2, int(w * e)), max(2, int(h * e))), Image.BICUBIC); im = np.asarray(pi_, np.float32) / 255
        hh, ww = im.shape[:2]; fy = y + h / 2 - hh / 2 + flot; y0 = int(np.floor(fy)); x0 = int(round(x + w / 2 - ww / 2)); fr = fy - y0
        im = np.concatenate([im, np.zeros((1, ww, 4), np.float32)]) * (1 - fr) + np.concatenate([np.zeros((1, ww, 4), np.float32), im]) * fr; hh += 1
        ya, yb, xa, xb = max(0, y0), min(H, y0 + hh), max(0, x0), min(W, x0 + ww); s = im[ya - y0:yb - y0, xa - x0:xb - x0]; a = s[..., 3:] * o; d = L[ya:yb, xa:xb]; d[..., :3] = d[..., :3] * (1 - a) + s[..., :3] * a; d[..., 3:] = 1 - (1 - d[..., 3:]) * (1 - a)
    return L

def rayons(im):
    """Lumière diffusée depuis les zones très claires et chaudes proches du soleil (flou radial)."""
    p = np.asarray(Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((W // 6, H // 6), Image.BOX), np.float32) / 255; lum = p @ np.array([.4, .45, .15]); m = np.clip((lum - .90) / .10, 0, 1); hb = int(m.shape[0] * .55); m[hb:] = 0
    sm = gaussian_filter(m, 7)
    if m.sum() < 25: return 0., 0.
    k = sm ** 4; yy, xx = np.mgrid[:m.shape[0], :m.shape[1]]; cy, cx = (k * yy).sum() / k.sum(), (k * xx).sum() / k.sum(); force = np.clip(m.sum() / 260, 0, 1)
    from scipy.ndimage import map_coordinates
    src = np.clip((lum - .62) / .38, 0, 1) ** 1.5 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 62. ** 2)); acc = 0; n = 40
    for i in range(n): z = 1 - i / n * .80; acc = acc + map_coordinates(src, [cy + (yy - cy) * z, cx + (xx - cx) * z], order=1, mode='constant') * (.965 ** i)
    acc = gaussian_filter(acc / n, 1.2); g = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((W, H), Image.BICUBIC)); return g(acc) * force, g(gaussian_filter(np.clip((lum - .80) / .2, 0, 1), 9))

def finir(i):
    p = f'{IMG}/{i:05d}.png'; a = iio.imread(p).astype(np.float32); a = a / (65535. if a.max() > 255 else 255.); t = i / FPS * 30 / DUR
    if a.shape[1] != W: a = np.dstack([np.asarray(Image.fromarray(a[..., c]).resize((W, H), Image.LANCZOS)) for c in range(3)])
    a = np.clip(a, 0, 1); fl = np.dstack([gaussian_filter(a[..., c], 1.6) for c in range(3)]); a = np.clip(a + (a - fl) * .45, 0, 1)      # netteté après agrandissement
    r, h = rayons(a)
    if not np.isscalar(r): a = 1 - (1 - a) * (1 - np.clip(r[..., None] * np.array([1., .70, .36]) * .75, 0, .8)) * (1 - np.clip(h[..., None] * np.array([1., .80, .55]) * .16, 0, .5))
    L = (a @ np.array([.30, .59, .11]))[..., None]; a = L + (a - L) * 1.10; a = np.clip(a, 0, 1); a = a * (1 - .16) + (a * a * (3 - 2 * a)) * .16
    if t < 5: a = a ** (1 - .10 * lisse(t, 2.5, 4.5))
    yy, xx = np.mgrid[:H, :W]; v = ((xx / W - .5) ** 2 * 1.1 + (yy / H - .5) ** 2 * .9); a = a * (1 - .42 * v[..., None])
    g = np.random.default_rng(i).normal(0, 1, (H // 2, W // 2)); a = a + np.kron(g, np.ones((2, 2)))[..., None] * .0045                                                 # grain très léger, évite les bandes dans le ciel
    for txt, cl, d, f, y in ((C['titre'], 't', 1.1, 4.5, .085), (C['texte_de_fin'], 'f', 28.15, 99, .075)):
        if d <= t < f + .4: c = texte(txt, cl, (t - d) * DUR / 30, float(lisse(t, f, f + .38)), int(H * y)); a = a * (1 - c[..., 3:]) + c[..., :3] * c[..., 3:] if False else a * (1 - c[..., 3:]) + c[..., :3]
    a = a * lisse(t, -.05, .55) if t < .6 else a; a = a * (1 - lisse(t, 29.72, 30.02))
    return (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)

if __name__ == '__main__':
    if '--image' in sys.argv:
        for n, o in zip(sys.argv[2::2], sys.argv[3::2]): Image.fromarray(finir(int(n))).save(o)
        sys.exit()
    abs_ = [i for i in range(N) if not os.path.exists(f'{IMG}/{i:05d}.png')]
    if abs_: sys.exit(f'il manque {len(abs_)} images, par exemple {abs_[:5]} : relancer le rendu')
    os.makedirs(RAC + '/sortie', exist_ok=True); out = RAC + '/sortie/le_petit_dresseur_de_dragon.mp4'
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-i', RAC + '/sortie/bande_son.wav', '-af', 'loudnorm=I=-15:TP=-1.5:LRA=11,aresample=48000', '-vf', 'scale=out_color_matrix=bt709:out_range=tv', '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-maxrate', '14M', '-bufsize', '28M', '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:a', 'aac', '-b:a', '256k', '-t', str(DUR), '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    with Pool(4) as p:
        for k, im in enumerate(p.imap(finir, range(N), chunksize=4)):
            ff.stdin.write(im.tobytes())
            if k % 150 == 0: print('montage', k, '/', N, flush=True)
    ff.stdin.close(); sys.exit(ff.wait())
