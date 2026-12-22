"""Les plans du film : décor, lumière, jeu des personnages et caméra. Temps en secondes d'histoire (0-30)."""
import os, numpy as np, bpy
from outils import *
import noeuds
from noeuds import BRUME, materiau
import decor as dc
from decor import *
from dragon import Dragon, rondeur
from garcon import Garcon

PLANS = {'1': (0, 5), '2a': (5, 8.1), '2b': (8.1, 11), '3a': (11, 12.9), '3b': (12.9, 16), '4a': (16, 19.4), '4b': (19.4, 22.2), '4c': (22.2, 25), '5': (25, 30)}
AVEC_GARCON = [p for p in PLANS if p != '1']
EXPO = {'1': .7, '4a': .6}
sin, cos, pi = np.sin, np.cos, np.pi


def cle(t, *pts):
    """Interpolation douce entre (temps, valeur)."""
    ts = [p[0] for p in pts]; vs = [np.asarray(p[1], float) for p in pts]
    if t <= ts[0]: return vs[0]
    for i in range(len(ts) - 1):
        if t <= ts[i + 1]:
            u = (t - ts[i]) / (ts[i + 1] - ts[i]); u = u * u * u * (u * (6 * u - 15) + 10); return vs[i] * (1 - u) + vs[i + 1] * u
    return vs[-1]

def spline(t, *pts):
    """Trajectoire lisse passant par des points (Catmull-Rom non uniforme)."""
    from scipy.interpolate import CubicSpline
    ts = [p[0] for p in pts]; return CubicSpline(ts, np.array([p[1] for p in pts], float), bc_type='natural')(np.clip(t, ts[0] - .2, ts[-1] + .2))

def clin(t, *quand):
    return max([0.] + [float(np.exp(-((t - q) / .055) ** 2 * 1.0)) if t < q else float(np.exp(-((t - q) / .085) ** 2)) for q in quand])

def secousse(t, a=1., f=.35, g=0.):
    return a * np.array([sin(2 * pi * f * t + g) + .5 * sin(2 * pi * f * 2.3 * t + 1 + g), sin(2 * pi * f * 1.3 * t + 2 + g) + .4 * sin(2 * pi * f * 2.9 * t + g), sin(2 * pi * f * .8 * t + 4 + g)])


class Camera:
    def __init__(s, foc=40, f=2.8):
        c = bpy.data.cameras.new('Cam'); c.lens = foc; c.sensor_fit = 'VERTICAL'; c.sensor_height = 36; c.clip_end = 6000; c.clip_start = .02
        c.dof.use_dof = True; c.dof.aperture_fstop = f; c.dof.aperture_blades = 0
        s.ob = bpy.data.objects.new('Cam', c); bpy.context.scene.collection.objects.link(s.ob); bpy.context.scene.camera = s.ob; s.fr, s.M, s.d, s.l = [], [], [], []
    def cle(s, fr, pos, cible, net=None, roulis=0., foc=None):
        pos, cible = np.asarray(pos, float), np.asarray(cible, float); q = Vector(cible - pos).to_track_quat('-Z', 'Y').to_matrix(); m = np.eye(4); m[:3, :3] = np.array(q) @ rot(0, 0, roulis); m[:3, 3] = pos
        s.fr.append(fr); s.M.append(m); v = np.asarray(cible if net is None else net, float) - pos; s.d.append(abs(v @ -m[:3, 2])); s.l.append(foc or s.ob.data.lens)
    def graver(s):
        graver_objet(s.ob, s.fr, s.M); graver(s.ob.data, s.fr, [('dof.focus_distance', np.array(s.d)), ('lens', np.array(s.l))])


def appoint(pos, cible, W, taille=4., coul=(1, .86, .70)):
    l = bpy.data.lights.new('Appoint', 'AREA'); l.energy = W; l.shape = 'DISK'; l.size = taille; l.color = coul; o = bpy.data.objects.new('Appoint', l); o.location = pos
    o.rotation_euler = (Vector(cible) - Vector(pos)).to_track_quat('-Z', 'Y').to_euler(); bpy.context.scene.collection.objects.link(o); return o


def reglages(cfg, plan):
    s = bpy.context.scene; r = s.render; r.engine = 'CYCLES'; r.resolution_x, r.resolution_y = int(round(cfg['largeur'] * cfg['echelle_rendu'] / 2) * 2), int(round(cfg['hauteur'] * cfg['echelle_rendu'] / 2) * 2); r.fps = cfg['images_par_seconde']
    c = s.cycles; c.samples = cfg['echantillons']; c.use_adaptive_sampling = True; c.adaptive_threshold = .03; c.adaptive_min_samples = 8
    c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'; c.denoising_prefilter = 'FAST'
    c.max_bounces = 4; c.diffuse_bounces = 2; c.glossy_bounces = 2; c.transmission_bounces = 2; c.transparent_max_bounces = 12; c.volume_bounces = 0; c.caustics_reflective = c.caustics_refractive = False
    c.sample_clamp_indirect = 4.; c.sample_clamp_direct = 12.; c.use_light_tree = False; c.blur_glossy = 1.
    r.use_motion_blur = True; r.motion_blur_shutter = .42; r.use_persistent_data = True; c.filter_width = 1.35
    r.hair_type = 'STRIP' if 'STRIP' in r.bl_rna.properties['hair_type'].enum_items else r.hair_type
    s.view_settings.view_transform = os.environ.get('VUE', 'Khronos PBR Neutral'); s.view_settings.exposure = EXPO.get(plan, .4)
    r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGB'; r.image_settings.color_depth = '16'; r.image_settings.compression = 20


def temps_anime(frames, fps_h):
    for m in bpy.data.materials:
        n = m.node_tree.nodes.get('TEMPS') if m.node_tree else None
        if n: graver(m.node_tree, frames, [('nodes["TEMPS"].outputs[0].default_value', np.array([fps_h(f) for f in frames]))])


# ───────── jeu ─────────
def vol(t, f=.95, A=30., moy=10., B=.15, dephase=0., plane=0.):
    """Battement avec du poids : le corps monte quand l'aile appuie, les doigts traînent."""
    ph = 2 * pi * f * t + dephase; a = A * (1 - plane)
    return dict(aile=moy + a * (sin(ph) + .16 * sin(2 * ph)), avant=.62 * a * sin(ph - .75) + 4, doigts=.55 * a * sin(ph - 1.35) + 2, gonfle=float(np.clip(-cos(ph - .2) * .75 * (1 - plane) + .45 + .1 * plane, -.4, 1.2))), B * (1 - plane) * cos(ph), ph

SIEGE = np.array([0, -.13, .655]); ECH = 1.24

def assis(D, dy=0.):
    return D['poitrine'] @ T(SIEGE + (0, dy, 0)) @ np.diag([ECH, ECH, ECH, 1])

JAMBES = {}
for _s, _x in (('G', 1), ('D', -1)):
    JAMBES[f'cuisse{_s}'] = rot(0, -_x * 50, 0) @ rot(-42, 0, 0); JAMBES[f'genou{_s}'] = rot(0, _x * 26, 0) @ rot(58, 0, 0); JAMBES[f'pied{_s}'] = rot(-18, 0, 0)

PRISE = {'G': rondeur((.135, -.47, 1.235)), 'D': rondeur((-.135, -.47, 1.235))}

def cavalier(g, D, R=None, mains='cou', penche=16., tete=(0, 0, 0), **kw):
    """Garçon assis sur le dragon ; mains='cou' ou dict de points monde."""
    rac = assis(D); R = dict(R or {}); R = {**JAMBES, **{'bassin': rot(4, 0, 0), 'buste': rot(penche, 0, 0)}, **R}
    R['tete'] = rot(*tete)
    pre = g.pose(rac, R)
    pts = {k: (D['cou1'] @ np.append(p, 1))[:3] for k, p in PRISE.items()}
    if mains != 'cou':
        for k, (p, w) in mains.items(): pts[k] = pts[k] * (1 - w) + (pre['buste'] @ np.append(p, 1))[:3] * w
    R.update(g.bras(pre['buste'], pts))
    return g.pose(rac, R, **kw)


# ───────── plan 1 : lever de soleil sur la forêt ─────────
def plan1(ts):
    BRUME.update(etal=9., dens=.024, z0=0., H=7., soleil=norme((.10, 1, .150)), froid=(.36, .47, .72), chaud=(1.32, .66, .25), bancs=.85, ech=.045, loin=75.)
    rng = np.random.default_rng(3); b = Bibliotheque()
    h = lambda x, y: 1.6 * fbm2(x, y, .018, 4) + .22 * fbm2(x, y, .3, 2) - .35 * np.exp(-((x - 1.2 * sin(y * .12)) / 1.6) ** 2)
    grille('Sol', -30, 30, -12, 70, .35, h, materiau('Sol', sol)); grille('SolLoin', -190, 190, 70, 420, 4., h, materiau('Sol', sol))
    def g(x, y):
        d = abs(x - 1.2 * sin(y * .12)); cone_ = abs(x) < 9 + .50 * np.clip(y, 0, 1e9); lib = (d > 3.1) | (y > 42); tete = np.hypot(x, y + 5) > 4.2; return (cone_ & lib & tete) * .93
    X, Y = semis(rng, -190, 190, -10, 400, 4.3, g); Z = h(X, Y); u = rng.random(len(X)); pres = Y < 40
    k = np.where(u < .52, 0, np.where(u < .83, 1, 2)); k[(abs(X) < 5.4) & (Y < 9)] = 0; loin_ = ~((abs(X) < 3.6) & (Y < 4)); P = np.stack([X, Y, Z], 1); P, k = P[loin_], k[loin_]
    for i, (c, e0, e1) in enumerate((('sapin', .75, 1.2), ('chene', .85, 1.25), ('dore', .8, 1.2))): q = k == i; b.seme(c, P[q], rng.uniform(e0, e1, q.sum()), rng)
    gb = lambda dm: lambda x, y: (np.clip((abs(x - 1.2 * sin(y * .12)) - dm) / 1.2, 0, 1)) * (abs(x) < 5 + .42 * np.clip(y, 0, 99) + 2)
    for c, dmin, dm, y1, e, pr in (('fougere', 1.15, .7, 34, 1., .62), ('herbe', .48, .25, 20, 1.1, .75), ('buisson', 3.2, 1.6, 45, .9, .5), ('fleur', .95, .4, 18, 1.1, .35), ('caillou', 2.2, .5, 30, .33, .35)):
        X, Y = semis(rng, -20, 20, -6, y1, dmin, lambda x, y, dm=dm, pr=pr: gb(dm)(x, y) * pr); b.seme(c, np.stack([X, Y, h(X, Y)], 1), e * rng.uniform(.65, 1.25, len(X)), rng)
    ciel(1.6, .7); soleil(7., angle=2.); cam = Camera(30, 2.2)
    def f(fr, t):
        z = cle(t, (-.4, 23.5), (4.9, 1.75)); y = cle(t, (-.4, -9.), (5.2, 1.5)); x = cle(t, (0, -.5), (5, .35))
        cz = cle(t, (-.4, 17.5), (4.9, 3.4)); p = np.array([x, y, z]) + secousse(t, .025)
        cam.cle(fr, p, (x * .3 + .8, y + 30, cz), net=p + (0, cle(t, (0, 30.), (5, 9.)), 0))
    return f, [cam]

def norme(v): v = np.array(v, float); return tuple(v / np.linalg.norm(v))


# ───────── décor de la falaise ─────────
def bord0(x): return -1.12 + .40 * x ** 2 / (1 + .048 * x ** 2)      # proue rocheuse au-dessus du vide

def _falaise():
    def d(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; st = bruit3(np.stack([x * .05, y * .05, z * .42], -1)) * .5 + bruit3(np.stack([x * .22, y * .1, z * .10], -1)) * 1.6
        bl = bruit3(np.stack([np.floor(x * .7 + .35 * np.sin(z * 1.1)) * .37, x * 0, np.floor(z * .55 + .3 * np.sin(x * .9)) * .41], -1)); st = st + bl * .75
        col = bruit3(np.stack([x * .55 + .15 * np.sin(z * .5), y * .30, z * .035], -1)); bord = -1.12 + .40 * x ** 2 / (1 + .048 * x ** 2) + (st * .8 + col * 1.9 - np.abs(col) * .8 + .9) * np.clip(-z / 2.2, 0, 1) - .05 * np.clip(-z - 9, 0, 99)
        plat = np.clip(np.hypot(x, y - .8) / 2.6 - 1, 0, 1); haut = z - plat * .55 * bruit3(np.stack([x * .35, y * .35, x * 0], -1)) + .10 * np.clip(np.exp(-(y - bord) / .28), 0, 1.2)
        return smax(haut, (bord - y) / np.sqrt(1 + np.minimum(.8 * x, 2.) ** 2 / (1 + (.25 * x) ** 4)), .22) * .6
    f = Forme().plus(d, 'a'); f.moins(lambda P: 1e3 * np.ones(P.shape[:-1], np.float32), .01)
    V, F = f.maille((-15, -5.5, -46), (15, 14, 1.6), .17, 2); V = V + normales(V, F) * 0
    return V, oriente(V, F)

def falaise(rng, b, valle=True, foret=True):
    V, F = en_cache('falaise', _falaise); maillage('Falaise', V, F, [materiau('V_roche', roche)])
    h = lambda x, y: .25 * fbm2(x, y, .1, 3) * np.clip((y - 6) / 6, 0, 1) + .03 * (y - 12) * (y > 12) - .04
    if valle == 'nord': h0 = h; h = lambda x, y: np.where(x > 6 - .50 * (y + 22), h0(x, y), -70.)      # le plateau reste caché derrière la falaise vue d'en bas
    if foret:
        grille('Plateau', -60, 60, 11, 110, 1., h, materiau('Sol', sol))
        X, Y = semis(rng, -55, 55, 6.5, 100, 3.6, lambda x, y: (abs(x) < 14 + .6 * y) & (y > 13.5) & ((valle != 'nord') | (x > 8.5 - .47 * (y + 22))) & ~((abs(x + .55 * y) < 5) & (y < 45))); u = rng.random(len(X)); P = np.stack([X, Y, h(X, Y)], 1); k = np.where(u < .5, 0, np.where(u < .8, 1, 2))
        for i, c in enumerate(('sapin', 'chene', 'dore')): q = k == i; b.seme(c, P[q], rng.uniform(.42, .72, q.sum()), rng)
    def pied(x, y): return (np.hypot(x, (y - 1.0) * .8) > 1.9) & (y > bord0(x) + .17)
    from scipy.spatial import cKDTree
    n = np.stack([V[:, 0], V[:, 1]], 1); hautS = V[:, 2] > -.7; tr = cKDTree(n[hautS]); vz = V[hautS, 2]
    zsol = lambda x, y: np.array([vz[j].max() if len(j) else -99 for j in tr.query_ball_point(np.stack([x, y], 1), .22)])
    for c, dm, e, pr in (('herbe', .34, .75, .85), ('fleur', .8, .85, .45), ('fougere', 1.3, .7, .35), ('caillou', 1.7, .16, .5), ('buisson', 3., .6, .4)):
        X, Y = semis(rng, -9, 9, -1.1, 9, dm, lambda x, y, pr=pr, c=c: (pied(x, y) & ((y > 2.5) | (c in ('herbe', 'fleur', 'caillou'))) & ((c not in ('buisson', 'fougere')) | (abs(x) > 3.2))) * pr); Z = zsol(X, Y); q = Z > -.6; b.seme(c, np.stack([X, Y, Z - .02], 1)[q], e * rng.uniform(.6, 1.2, q.sum()), rng)
    X, Y = semis(rng, -6, 6, -1.0, 9, .155, lambda x, y: (y > bord0(x) + .19) * .8); Z = zsol(X, Y); q = Z > -.5; b.seme('herbe', np.stack([X, Y, Z - .015], 1)[q], .26 * rng.uniform(.5, 1.25, q.sum()), rng)
    if not valle:                                                                            # arête vue de face : touffes et fougères qui débordent
        th = rng.uniform(-3.4, 3.4, 260); y = bord0(th) + rng.uniform(.02, .30, 260); Z = zsol(th, y); q = (Z > -.7) & (abs(th + .2) > .3 * rng.random(260)); P = np.stack([th, y, Z - .05], 1)[q]
        b.seme('herbe', P, .30 * rng.uniform(.6, 1.5, len(P)), rng); q = (np.arange(len(P)) % 9 == 0) & (abs(P[:, 0]) > 1.5); b.seme('fougere', P[q], .42 * rng.uniform(.7, 1.2, q.sum()), rng)
        q = (np.arange(len(P)) % 11 == 3) & (abs(P[:, 0]) > .9); b.seme('caillou', P[q], .20 * rng.uniform(.6, 1.6, q.sum()), rng)
    if valle:
        sg = -1 if valle in ('nord', 'ouest', 'face') else 1
        hv = lambda x, y: (-44 if sg > 0 else -40.5) + (7 if sg > 0 else 4) * fbm2(x, y, .008, 4) - 9 * np.exp(-((x - 26 * sin(y * .018 + .6) - 6) / 15) ** 2)
        grille('Vallee', -260, 260, *((-520, -3) if sg > 0 else (-140, 460)), 5., hv, materiau('Sol', sol)); maillage('Eau', [(-300, -520, -49.), (300, -520, -49.), (300, 500, -49.), (-300, 500, -49.)], [(0, 1, 2, 3)], [materiau('Eau', eau)])
        X, Y = semis(rng, *((-230, -9) if valle == 'ouest' else (-240, 240)), *((-130, 60) if valle == 'ouest' else (-430, -14) if sg > 0 else (-70, 400)), 5.6, lambda x, y: (hv(x, y) > -47.4) if valle == 'ouest' else (hv(x, y) > -47.4) & ((abs(x) < 26 + .55 * -y) if sg > 0 else ((x < 8) & (x > -48 - .8 * (y + 70)) & (y < bord0(x) - 3)))); u = rng.random(len(X)); P = np.stack([X, Y, hv(X, Y)], 1); k = np.where(u < .5, 0, np.where(u < .82, 1, 2))
        for i, c in enumerate(('sapin', 'chene', 'dore')): q = k == i; b.seme(c, P[q], rng.uniform(.75, 1.25, q.sum()), rng)


def plan2(ts, sous):
    BRUME.update(dens=.015 if sous == 'a' else .0085, z0=-6. if sous == 'a' else -32., H=8. if sous == 'a' else 17., soleil=norme((-.50, .80, .34)), froid=(.36, .47, .72) if sous == 'a' else (.68, .54, .60), chaud=(1.32, .66, .25), bancs=.7, ech=.04, loin=70.)
    rng = np.random.default_rng(8); b = Bibliotheque(); falaise(rng, b, valle='ouest' if sous == 'b' else False); montagnes(0, 0, 330, 75, 3, (0, 362), -35)
    ciel(.95, .6); soleil(5.0, angle=3.); appoint((5, -6.5, 3.5), (0, 0, 1), 420, 5.); d, g = Dragon(), Garcon(); g.sk.g = ECH; cam = Camera(56 if sous == 'a' else 42, 7.0 if sous == 'a' else 2.4)
    def f(fr, t):
        resp = sin(2 * pi * t * (.42 if t < 9.6 else .36)); vent = np.array([.012, .030, .0]) * (1 + .5 * sin(t * 2.1))
        if sous == 'a':
            # il s'avance, regarde en bas, recule un peu
            av = cle(t, (5., .10), (6.0, -.10), (6.55, -.10), (7.3, .16)); bas = cle(t, (5.1, 0), (6.0, 1), (6.6, 1), (7.2, 0)); peur = cle(t, (6.2, 0), (6.7, 1)); vers = cle(t, (6.9, 0), (7.6, 1))
            D = d.pose(T((0, av + .55, -.0)), pli=1 - .04 * (1 + sin(t * 1.9)) * .5, aile=8, cou=18 * bas - 7 * peur + 10 * vers, tete=(20 * bas - 6 * peur, 0, 0), coury=-26 * vers, corps=(2.5 * peur, 0, 0), regard=(-16 * vers, -10 * bas - 6 * vers), souffle=resp * (1 + .5 * peur),
                       clin=clin(t, 5.5, 6.75, 7.9), paup=-.18 * peur, oreilles=22 * peur + 4 * sin(t * 2), queue=(-3 - 3 * peur, 7 * sin(t * 1.6)), machoire=2 + 3 * peur * (1 - vers), bras=0., cuisse=-2.5 * peur)
            # le garçon, debout, pose une main sur son cou
            ap = cle(t, (6.5, 0), (7.3, 1)); x0 = np.array([-1.04, -.16, 0]); lacet = 34 + 22 * ap; rac = T(x0) @ M(rot(0, 0, lacet)) @ np.diag([ECH, ECH, ECH, 1])
            m = (D['tete'] @ np.append(rondeur((-.20, -1.16, 1.35)), 1))[:3]
            R = {'buste': (4 + 5 * ap, 0, 0), 'tete': (-9, 0, -14 + 26 * ap), 'cuisseG': (0, -3, 0), 'cuisseD': (0, 3, 0)}; pre = g.pose(rac, {k: rot(*v) for k, v in R.items()})
            repos = {'G': (pre['buste'] @ (.20, -.05, .46, 1))[:3], 'D': (pre['buste'] @ (-.20, -.06, .46, 1))[:3]}; repos['G'] = repos['G'] * (1 - ap) + m * ap + np.array([0, 0, .02 * sin(t * 5)]) * ap
            R = {k: rot(*v) for k, v in R.items()}; R.update(g.bras(pre['buste'], repos)); G = g.pose(rac, R, regard=(0, -4), clin=clin(t, 5.8, 7.4), sourcil=.5 + .5 * ap, bouche=.35 + .55 * ap, vent=vent, turb=.03, phase=t, pan=(-52 + 6 * sin(t * 2.2), 14), onde=9, tphase=t * 5)
            p = cle(t, (4.9, (2.5, -9.0, .15)), (8.2, (1.7, -7.5, .60))) + secousse(t, .012); cam.cle(fr, p, cle(t, (4.9, (-.10, .1, 1.72)), (8.2, (-.16, .0, 1.66))), net=(-.4, -.6, 1.1))
        else:
            # sur son dos : il se penche et le rassure ; le dragon se tourne vers lui puis se décide
            v = cle(t, (8., 1), (9.75, 1), (10.4, .42)); de = cle(t, (9.8, 0), (10.5, 1)); car = cle(t, (8.1, .4), (8.7, 1), (9.7, 1), (10.3, 0))
            D = d.pose(T((0, .55, -.05 * de)), pli=1 - .10 * de, aile=8, cou=9 + 3 * de, tete=(4 * de - 5, 0, 12 * v), coury=44 * v, regard=(9 * v, 12 * v), souffle=resp, clin=clin(t, 8.55, 9.9), paup=.10 * v - .10 * de, oreilles=14 * v - 4, machoire=2 + 2 * v, queue=(-3, 7 * sin(t * 1.6)))
            G = cavalier(g, D, penche=13 - 4 * de, tete=(-8 - 6 * de, -8 * v, 18 * v), mains={'G': ((.17, -.20 + .02 * sin(t * 6), .57), car), 'D': ((-.2, -.2, .5), 0)}, regard=(10 * v, -10 * v), clin=clin(t, 9.05, 10.5), sourcil=.55 + .4 * de, bouche=.55 + .4 * de, vent=vent * 1.2, turb=.03, phase=t, pan=(-40 + 6 * sin(t * 2.2), 10), onde=9, tphase=t * 5)
            p = cle(t, (8., (4.0, .15, 2.0)), (11.1, (3.55, -.25, 1.95))) + secousse(t, .008); cam.cle(fr, p, cle(t, (8., (0, -.34, 1.40)), (11.1, (0, -.30, 1.50))), net=(G['tete'] @ (0, -.1, .9, 1))[:3] * .55 + (D['tete'] @ np.append(rondeur((.2, -1.3, 1.7)), 1))[:3] * .45)
        d.cle(fr, D); g.cle(fr, G)
    return f, [d, g, cam]


def plan3a(ts):
    BRUME.update(dens=.024, z0=-36., H=13., soleil=norme((.42, -.90, .24)), froid=(.36, .47, .72), chaud=(1.32, .66, .25), bancs=.75, ech=.028, loin=110.)
    rng = np.random.default_rng(8); b = Bibliotheque(); falaise(rng, b, foret=False); montagnes(0, 0, 480, 95, 3, (0, 362), -50); ciel(.95, .7); soleil(5.0, angle=3.); appoint((4, 6, 4), (0, 0, 1), 380, 5.)
    d, g = Dragon(), Garcon(); g.sk.g = ECH; cam = Camera(32, 2.8)
    def f(fr, t):
        T0 = 11.75; acc = cle(t, (11., 0), (11.55, 1), (T0 + .02, 0)); u = max(0, t - T0); pos = np.array([0, .55 - 5.0 * u, -.20 * acc + 2.7 * u - 4.4 * u * u]); a = float(ss(u, 0, .18)); piq = cle(t, (T0, -10), (T0 + .5, 6), (12.9, 26))
        D = d.pose(T(pos) @ M(rot(piq * a + 7 * acc, 0, 0)), pli=1 - .30 * a, aile=8 + 20 * a, cou=10 - 16 * acc + 12 * a, tete=(-4 - 8 * a, 0, 0), bras=(-14 * acc - 34 * a), cuisse=(18 * acc - 48 * a), pattes=0, queue=(-3 - 7 * a + 3 * acc, 3 * sin(t * 3)), souffle=sin(t * 3), oreilles=-10 * a, machoire=3 + 6 * a)
        G = cavalier(g, D, penche=18 + 10 * acc + 4 * a, tete=(-12, 0, 0), bouche=.6, sourcil=.6, vent=np.array([0, .035 + .10 * a, .10 * min(1, u * 1.6)]), turb=.03 + .04 * a, phase=t * (1.5), pan=(-50 + 55 * min(1, u * 2), 8), onde=9 + 12 * a, tphase=t * 8)
        d.cle(fr, D); g.cle(fr, G); p = cle(t, (10.9, (.9, 5.6, 2.75)), (13., (.55, .9, 2.55))) + secousse(t, .012); c = cle(t, (11., (0, -.5, .85)), (T0, (0, -.9, .75)), (12.9, (0, -5.4, -2.1))); cam.cle(fr, p, c, net=pos + (0, 0, 1.1))
    return f, [d, g, cam]


def plan3b(ts):
    BRUME.update(dens=.0062, z0=-34., H=9., soleil=norme((-.62, .78, .20)), froid=(.36, .47, .72), chaud=(1.32, .66, .25), bancs=.6, ech=.03, loin=90.)
    rng = np.random.default_rng(8); b = Bibliotheque(); falaise(rng, b, valle='nord'); montagnes(0, 0, 420, 64, 3, (0, 362), -45); ciel(1., .9); soleil(5.5, angle=3.); app = appoint((7, -26, -2), (0, -15, -5), 1500, 7.)
    d, g = Dragon(), Garcon(); g.sk.g = ECH; cam = Camera(48, 2.8); O = 13.55
    def f(fr, t):
        ouv = float(cle(t, (O - .12, 0), (O + .42, 1))); reb = np.exp(-max(0, t - O - .30) * 3.2) * sin(max(0, t - O - .30) * 9.) if t > O + .3 else 0.
        pos = spline(t, (12.7, (0.9, -6.6, -.4)), (13.3, (0.8, -9.3, -3.7)), (13.9, (.55, -12.7, -5.9)), (14.6, (.25, -16.0, -5.5)), (15.3, (-.1, -19.0, -4.2)), (16.1, (-.6, -22.4, -2.6)))
        piq = cle(t, (12.8, 30), (13.35, 26), (14.1, -16), (15.0, -9), (16., -6)); fl = float(ss(t, 14.45, 14.9)); v, dz, ph = vol(t - 14.45, .92, 27, 12, .15, pi / 2 * 0); ail = 13 + 12 * reb + 4 * (1 - ouv)
        D = d.pose(T(pos + (0, 0, dz * fl)) @ M(rot(piq, 0, 5 * sin(t))), pli=.70 * (1 - ouv), fleche=0, aile=ail * (1 - fl) + v['aile'] * fl, avant=(-6 + 12 * reb) * (1 - fl) + v['avant'] * fl, doigts=(16 * ouv + 14 * reb) * (1 - fl) + v['doigts'] * fl, gonfle=ouv * (1.05 + .3 * reb) * (1 - fl) + v['gonfle'] * fl,
                   pattes=float(cle(t, (13.2, .35), (14.6, 1))), cou=25, tete=(-19 + 3 * reb, 0, 0), queue=(-5 + 6 * ouv, 5 * sin(t * 2.4)), regard=(0, 4), paup=-.2 * (1 - ouv), clin=clin(t, 14.25, 15.4), machoire=8 * (1 - ouv) + 5 * fl + 2, oreilles=-16 + 8 * sin(t * 6), souffle=sin(t * 3))
        joie = float(cle(t, (13.7, 0), (14.4, 1))); G = cavalier(g, D, penche=26 - 14 * joie, tete=(-14, 0, 5 * joie * sin(t * 2)), bouche=.35 + .65 * joie, sourcil=.6 + .4 * joie, clin=clin(t, 13.45, 14.9), vent=np.array([0, .09, .10 * (1 - ouv) + .02]), turb=.06, phase=t * 1.8, pan=(-8, 6), onde=15, tphase=t * 10)
        d.cle(fr, D); g.cle(fr, G); p = cle(t, (12.8, (6.4, -20.6, -2.4)), (14.4, (6.0, -22.6, -2.2)), (16.1, (5.0, -28.2, 1.2))) + secousse(t, .02); cam.cle(fr, p, pos + np.array([.0, 0, cle(t, (12.9, .5), (14.2, 1.1))]), net=pos + (0, -.6, 1.2), roulis=2 * sin(t * .8))
    return f, [d, g, cam]


# ───────── survol ─────────
RIV = dict(a=26, f=.016, b=10, g=.037, p=1., l=1.)
def riviere(y): r = RIV; return r['a'] * sin(y * r['f']) + r['b'] * sin(y * r['g'] + r['p'])

def paysage(rng, b, y0, y1, xl, dmin=5.2, bord=None, berge=False):
    def h(x, y):
        d = abs(x - riviere(y)) / RIV['l']; return 5.5 * fbm2(x, y, .010, 4) * np.clip((d - 9) / 30, 0, 1) + 1.0 + np.clip((d - 10) / 60, 0, 1) * 10 - 4.2 * np.exp(-(d / 9.5) ** 4)
    grille('Terre', -xl, xl, y0, y1, 1.5 if berge else 2.5, h, materiau('Sol', sol)); maillage('Eau', [(-xl, y0, 0), (xl, y0, 0), (xl, y1, 0), (-xl, y1, 0)], [(0, 1, 2, 3)], [materiau('Eau', eau)])
    X, Y = semis(rng, -xl, xl, y0, y1, dmin, lambda x, y: (abs(x - riviere(y)) > 12.0 * RIV['l']) & (bord(x, y) if bord else True)); u = rng.random(len(X)); P = np.stack([X, Y, h(X, Y)], 1); k = np.where(u < .46, 0, np.where(u < .80, 1, 2))
    for i, c in enumerate(('sapin', 'chene', 'dore')): q = k == i; b.seme(c, P[q], rng.uniform(.7, 1.2, q.sum()), rng)
    return h


def plan4a(ts):
    RIV.update(a=17, f=.024, b=4, g=.06, p=.6, l=1.25)
    BRUME.update(dens=.0105, z0=0., H=12., soleil=norme((.20, -1., .20)), froid=(.36, .47, .72), chaud=(1.32, .66, .25), bancs=.8, ech=.020, loin=190.)
    rng = np.random.default_rng(21); b = Bibliotheque(); paysage(rng, b, -560, 30, 260, 5.4, lambda x, y: abs(x) < 40 - .50 * y); montagnes(0, -200, 620, 100, 3, (0, 362), -10)
    ciel(.95, .85); soleil(5.5, angle=2.5); d, g = Dragon(), Garcon(); g.sk.g = ECH; cam = Camera(31, 3.5); app = appoint((0, 0, 0), (0, -1, 0), 700, 6.); app.data.energy = 700
    AP = []
    def f(fr, t):
        u = t - 16; v, dz, ph = vol(t, .95, 31, 11, .17); y = -11.5 * u; x = 2 + 2.6 * sin(u * .75); pos = np.array([x, y, 33 + 1.2 * sin(u * .9)])
        roul = -9 * sin(u * .75 + .5); D = d.pose(T(pos + (0, 0, dz)) @ M(rot(-4 + 2.5 * sin(ph + .5), 0, 0) @ rot(0, roul, 8 * cos(u * .75))), pattes=1, cou=23 - 4 * cos(ph), tete=(-15 + 3 * cos(ph - .5), 0, 0), queue=(-1 + 4 * cos(ph - 1.2), 5 * sin(t * 1.8)), oreilles=-14 + 6 * sin(t * 8), souffle=sin(t * 3), **v)
        G = cavalier(g, D, penche=14 + 3 * cos(ph - .8), tete=(-8 + 2 * cos(ph - 1.2), 0, cle(t, (17., 0), (17.8, -32), (18.8, -28), (19.4, 0))), bouche=.9, sourcil=.8, vent=np.array([0, .10, .035]), turb=.06, phase=t * 1.8, pan=(-6, 5), onde=16, tphase=t * 10)
        d.cle(fr, D); g.cle(fr, G); o = cle(t, (15.9, (3.4, 7.4, 3.3)), (19.5, (-2.2, 6.7, 3.9))); p = np.array([x * .7 + .6, y, 33.4]) + o + secousse(t, .03); cam.cle(fr, p, np.array([x * .85 + .5, y - 1.8, 33 + .3 + .3 * dz]), net=pos + (0, 0, 1.2), roulis=roul * .25)
        AP.append((fr, p + (0, 1, 1.5)))
    def fin():
        graver(app, [a[0] for a in AP], [('location', np.array([a[1] for a in AP]))])
    return f, [d, g, cam], fin


def plan4b(ts):
    BRUME.update(dens=.0065, z0=0., H=6., soleil=norme((.42, .90, .17)), froid=(.36, .47, .72), chaud=(1.32, .66, .25), bancs=.8, ech=.030, loin=110.)
    rng = np.random.default_rng(22); b = Bibliotheque(); y0 = -120
    h = paysage(rng, b, y0 - 60, 260, 130, 4.8, lambda x, y: abs(x - riviere(y)) < 75, True)
    for c, dm, e, pr in (('buisson', 2.6, 1.1, .5), ('fougere', 1.7, 1.2, .5), ('caillou', 2.2, .7, .4), ('herbe', .9, 2., .6)):
        X, Y = semis(rng, -60, 60, y0 - 20, 70, dm, lambda x, y, pr=pr: ((abs(x - riviere(y)) > 8.6) & (abs(x - riviere(y)) < 13.5)) * pr); b.seme(c, np.stack([X, Y, h(X, Y)], 1), e * rng.uniform(.6, 1.2, len(X)), rng)
    ciel(.95, .8); soleil(5.5, angle=2.5); d, g = Dragon(), Garcon(); g.sk.g = ECH; cam = Camera(36, 2.4); app = appoint((0, 0, 0), (0, 1, .15), 520, 5.); AP = []
    def f(fr, t):
        u = t - 19.4; v, dz, ph = vol(t, .98, 26, 17, .15, 1.2); y = -9.5 * u; pos = np.array([riviere(y), y, cle(t, (19.3, 3.0), (20.8, 1.75), (22.3, 2.7))]); cap = np.degrees(np.arctan((riviere(y - .5) - riviere(y + .5)) / -1.)); rl = 7 * sin(u * 1.3)
        D = d.pose(T(pos + (0, 0, dz)) @ M(rot(0, 0, -cap * 0 + np.degrees(np.arctan2(riviere(y - 1) - riviere(y), 1.)))) @ M(rot(-5 + 2.5 * sin(ph + .5), rl, -20)), pattes=.9, cou=23 - 4 * cos(ph), tete=(-15 + 3 * cos(ph - .5), 0, cle(t, (19.8, 0), (20.5, -14), (21.5, 0))), regard=(cle(t, (19.8, 0), (20.5, -10), (21.5, 0)), 0), clin=clin(t, 20.0, 21.6), queue=(-1 + 4 * cos(ph - 1.2), 5 * sin(t * 1.8)), oreilles=-12 + 6 * sin(t * 8), machoire=7, souffle=sin(t * 3), **v)
        G = cavalier(g, D, penche=13 + 3 * cos(ph - .8), tete=(cle(t, (19.6, -8), (20.4, 6), (21.3, -8)) + 2 * cos(ph - 1.2), 0, cle(t, (19.6, -10), (20.4, -34), (21.3, -22))), bouche=.95, sourcil=.9, clin=clin(t, 20.9), vent=np.array([0, .09, .03]), turb=.05, phase=t * 1.8, pan=(-6, 6), onde=15, tphase=t * 10)
        d.cle(fr, D); g.cle(fr, G); o = cle(t, (19.3, (-4.6, -6.6, 0)), (22.3, (-3.7, -7.0, 0))); p = np.array([riviere(y), y, cle(t, (19.3, 3.3), (22.3, 4.1))]) + o + secousse(t, .015); p[2] = max(p[2], .7); cam.cle(fr, p, pos * [1, 1, 0] + [.1, 0, pos[2] * .62 + .45], net=pos + (0, -.7, 1.2)); AP.append((fr, p + (-1, -1., 2.2)))
    def fin(): graver(app, [a[0] for a in AP], [('location', np.array([a[1] for a in AP]))])
    return f, [d, g, cam], fin


def plan4c(ts):
    BRUME.update(dens=.040, z0=0., H=1.3, soleil=norme((-.55, .80, .17)), froid=(.36, .47, .72), chaud=(1.32, .66, .25), bancs=.3, ech=.02, loin=150.)
    rng = np.random.default_rng(23); mt = materiau('Nuage', nuage); mes = []
    for i in range(5):
        V, F = en_cache(f'nuage{i}', NUAGES[i]); mes.append(maillage('Nuage', V, F, [mt], objet=False))
    def met(p, e):
        o = bpy.data.objects.new('Nuage', mes[rng.integers(5)]); o.location = p; o.scale = np.array([1, 1, .62]) * e; o.rotation_euler = (0, 0, rng.uniform(0, 6.28)); bpy.context.scene.collection.objects.link(o)
    X, Y = semis(rng, -130, 130, -60, 330, 8.5, lambda x, y: abs(x) < 22 + .5 * np.clip(y + 40, 0, 999))
    for x, y in zip(X, Y): met((x, y, rng.uniform(-3.0, -.6) + 1.2 * bruit3(np.array([[x, y, 0]]), .02)[0]), rng.uniform(1.1, 1.9))
    for x, y, z, e in ((-9, 26, 5, .8), (12, 40, 9, 1.1), (-20, 80, 14, 1.8), (26, 120, 20, 2.4), (3, 170, 30, 2.6), (-40, 190, 34, 3.4)): met((x, y, z), e)
    maillage('Fond', [(-900, -900, -5.5), (900, -900, -5.5), (900, 900, -5.5), (-900, 900, -5.5)], [(0, 1, 2, 3)], [materiau('Fond', lambda N: N.principled(Base_Color=(.8, .62, .55, 1), Roughness=1.))])
    ciel(1., 1., '#6a86c0', '#c9b3c0'); soleil(5.0, angle=3.); d, g = Dragon(), Garcon(); g.sk.g = ECH; cam = Camera(40, 2.0); app = appoint((0, 0, 0), (-.25, 1, .0), 420, 5.); AP = []
    def f(fr, t):
        u = t - 22.2; pl = float(cle(t, (22.9, 0), (23.6, .72))); v, dz, ph = vol(t, .92, 28, 14, .15, 2.2, pl); v['aile'] += 6 * pl; y = -7.5 * u; pos = np.array([.0, y, 4.1 + .35 * sin(u * 1.2)])
        D = d.pose(T(pos + (0, 0, dz)) @ M(rot(-6 + 2 * sin(ph + .5) * (1 - pl), 4 * sin(u * .9), 0)), pattes=1, cou=27 - 3 * cos(ph), tete=(-15, 0, 6 * sin(u * .8)), queue=(-1 + 3 * cos(ph - 1.2), 5 * sin(t * 1.8)), regard=(4, 6), clin=clin(t, 23.0, 24.4), paup=-.12, oreilles=-10 + 5 * sin(t * 7), machoire=5, souffle=sin(t * 3), **v)
        br = float(cle(t, (22.9, 0), (23.7, 1))); os_ = np.array([0, 0, .015 * sin(t * 5)])
        G = cavalier(g, D, penche=12 - 10 * br, tete=(-6 - 6 * br, 5 * sin(u), cle(t, (22.4, 20), (23.4, 14), (24.8, 26))), mains={'G': (np.array([.345, -.06, .705]) + os_, br), 'D': (np.array([-.345, -.06, .705]) - os_, br)}, bouche=.8 + .2 * br, sourcil=1., regard=(2, 6), clin=clin(t, 22.75, 24.6), vent=np.array([0, .085, .03]), turb=.05, phase=t * 1.7, pan=(-6, 4), onde=14, tphase=t * 9)
        d.cle(fr, D); g.cle(fr, G); o = cle(t, (22.1, (3.9, -5.4, 2.5)), (25.1, (2.9, -3.7, 2.35))); p = np.array([0, y, 4.1]) + o + secousse(t, .015); cam.cle(fr, p, pos + np.array([.08, -.30, cle(t, (22.1, .95), (25, 1.20))]), net=(G['tete'] @ (0, -.1, .9, 1))[:3]); AP.append((fr, p + (.8, -1, 1.6)))
    def fin(): graver(app, [a[0] for a in AP], [('location', np.array([a[1] for a in AP]))])
    return f, [d, g, cam], fin

NUAGES = [lambda i=i: cumulus(i) for i in range(5)]


# ───────── plan 5 : atterrissage et cœur ─────────
def mat_coeur(N):
    """Flamme en volume : fonction implicite d'un cœur + turbulence, émission seule (donc sans grain)."""
    P = N.coord('Object'); t = N.new('ShaderNodeValue'); t.name = 'TEMPS'; T_ = So(N, t.outputs[0]); x, y, z = N.xyz(P)
    lech = N.bruit(N.vmath('ADD', N.ech(P, (1.6, 1.6, 1.2)), N.vec(0., 0., T_ * -1.7)), 1.6, 3., .55) - .5
    lech2 = N.bruit(N.vmath('ADD', N.ech(P, (1., 1., .8)), N.vec(5., 0., T_ * -2.4)), 3.4, 2., .55) - .5
    X = (x + lech * .12) * 1.12; Y = y * 2.2; Z = z * 1.12 - (lech * .34 + lech2 * .22) * (z + 1.1).max(0.) * .55 + .08
    g = X * X + Y * Y + Z * Z - 1. - ((X * X + Y * Y * .11) ** .3333) * Z                 # < 0 : dans le cœur
    dens = g.lisse(.10, -.22); coeur = g.lisse(-.15, -.95)
    c = N.mix(g.lisse(.05, -.45), hexa('#ff2a04'), hexa('#ff7a0c')); c = N.mix(coeur, c, hexa('#ffd23c'))
    op = N.new('ShaderNodeValue'); op.name = 'FORCE'; op.outputs[0].default_value = 1.; K = So(N, op.outputs[0])
    bord = g.lisse(.55, .0) * .10
    em = N.shader('Emission', Color=c, Strength=(dens * 5.0 + coeur * 3.5 + bord) * K)
    return N.ajoute(em, N.shader('VolumeAbsorption', Color=(0, 0, 0, 1), Density=dens * 6.5 * K))

def plan5(ts):
    BRUME.update(dens=.0075, z0=0., H=6., soleil=norme((-.80, .62, .34)), froid=(.36, .47, .72), chaud=(1.32, .66, .25), bancs=.75, ech=.05, loin=60.)
    rng = np.random.default_rng(31); b = Bibliotheque(); h = lambda x, y: .9 * fbm2(x, y, .035, 4) * np.clip((np.hypot(x, y) - 3) / 9, 0, 1) + .05 * np.clip(y - 6, 0, 99)
    grille('Sol', -26, 26, -14, 40, .3, h, materiau('Sol', sol)); grille('SolLoin', -120, 120, 40, 190, 3., h, materiau('Sol', sol))
    X, Y = semis(rng, -110, 110, 2, 185, 4.3, lambda x, y: ((np.hypot(x * .9, y + 1) > 17.5) & (abs(x) < 12 + .5 * y)) * .95); u = rng.random(len(X)); P = np.stack([X, Y, h(X, Y)], 1); k = np.where(u < .45, 0, np.where(u < .8, 1, 2))
    for i, c in enumerate(('sapin', 'chene', 'dore')): q = k == i; b.seme(c, P[q], rng.uniform(.5, .85, q.sum()), rng)
    zone = lambda x, y: np.clip((np.hypot(x * 1.1, (y + .1) * .85) - .9) / .8, 0, 1) * (abs(x) < 4.5 + .4 * (y + 9))
    for c, dm, y1, e, pr in (('herbe', .27, 15, .78, .9), ('fleur', .62, 15, .95, .42), ('fougere', 1.7, 16, .8, .3), ('buisson', 3., 18, .9, .35), ('caillou', 2.4, 12, .2, .4)):
        X, Y = semis(rng, -11, 11, -7.5, y1, dm, lambda x, y, pr=pr, c=c: zone(x, y) * pr * ((np.hypot(x, y) > 5) * (y > 1.5) if c in ('fougere', 'buisson') else 1) * (np.hypot(x - 2.2, y + 5.8) > .9)); b.seme(c, np.stack([X, Y, h(X, Y) - .01], 1), e * rng.uniform(.55, 1.2, len(X)), rng)
    X, Y = semis(rng, -1.8, 1.8, -2.6, 2.2, .20, lambda x, y: .8 * (zone(x, y) < .7)); b.seme('herbe', np.stack([X, Y, h(X, Y) - .02], 1), .30 * rng.uniform(.5, 1.2, len(X)), rng)
    montagnes(0, 0, 330, 70, 2, (0, 362), -6); ciel(.95, .8); soleil(5.5, angle=3.); appoint((4.5, -7, 3.2), (0, 0, 1), 520, 5.); d, g = Dragon(), Garcon(); g.sk.g = ECH; cam = Camera(40, 2.4)
    mc = materiau('Coeur', lambda N: N.principled(), brume=False); nt = mc.node_tree; nt.nodes.clear(); N = Noeuds(nt); s = mat_coeur(N); o = N.new('ShaderNodeOutputMaterial'); nt.links.new(s.k, o.inputs['Volume']); pass
    q = 1.45; V = np.array([(a * q, bb * .8, c * q) for a in (-1, 1) for bb in (-1, 1) for c in (-1, 1)]); coeur = maillage('Coeur', V, np.array([(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]), [mc], lisse=False)
    lf = bpy.data.lights.new('LueurFlamme', 'POINT'); lf.color = (1, .42, .14); lf.shadow_soft_size = .4; lo = bpy.data.objects.new('LueurFlamme', lf); bpy.context.scene.collection.objects.link(lo)
    # petites braises
    nb = 26; be = [maillage(f'Braise{i}', *dc._boule(1., 8, 6), [materiau('Braise', lambda N: N.shader('Emission', Color=(1, .32, .05, 1), Strength=1.6), brume=False)]) for i in range(nb)]; rb = np.random.default_rng(4); vb = rb.normal(0, 1, (nb, 3)); tb = rb.uniform(27.75, 29.2, nb)
    KF = dict(fr=[], M=[], e=[], l=[], B=[[] for _ in range(nb)], Be=[[] for _ in range(nb)]); TF = 27.72
    def f(fr, t):
        A = 26.05; u = max(0, A - t); sol_ = float(ss(t, A - .12, A + .12)); amort = np.exp(-max(0, t - A) * 4.2) * sin(max(0, t - A) * 8.5) if t > A else 0.
        v, dz, ph = vol(t - 25, 1.35, 30, 24, .10, .4); pos = np.array([0, 2.5 * u ** 1.25, 1.75 * u ** 1.35 + dz * (1 - sol_) * min(1, u * 3) - .11 * amort])
        ins = float(cle(t, (26.95, 0), (27.6, 1), (27.78, 0))); feu = float(cle(t, (27.6, 0), (27.76, 1), (28.15, 1), (28.55, 0))); pli = float(cle(t, (A + .15, 0), (A + 1.05, 1))); fier = float(cle(t, (28.3, 0), (29., 1)))
        D = d.pose(T(pos) @ M(rot(-16 * min(1, u * 1.4) + 3 * amort - 3 * ins + 2.5 * feu, 0, 6)), pli=pli, aile=v['aile'] * (1 - pli) + 8 * pli, avant=v['avant'], doigts=v['doigts'], gonfle=v['gonfle'] * (1 - pli) * (1 - sol_ * .6), pattes=.55 * (1 - sol_) if t < A + .12 else 0., cou=15 - 14 * ins + 5 * feu, coury=9 + 13 * fier,
                   tete=(-13 - 7 * ins - 2 * feu, 5 * fier * sin(t * 2.2), 0), machoire=2 + 20 * feu + 3 * fier, souffle=sin(t * 2.6) * (1 - ins) * (1 - feu) + 2.3 * ins - .8 * feu, clin=max(clin(t, 26.35, 27.35, 29.1), .25 * feu), paup=.12 * fier, regard=(4 + 4 * fier, 8 * feu + 8 * fier), oreilles=8 * sin(t * 2) - 10 * ins, queue=(-2 + 2 * amort, 10 * sin(t * 3.0) * sol_))
        br = float(cle(t, (28.05, 0), (28.55, 1))); G = cavalier(g, D, penche=14 + 6 * amort - 9 * br, tete=(-8 - 5 * br, 6 * br * sin(t * 4), 10 + 6 * br), mains={'G': (np.array([.215 + .02 * sin(t * 9), -.10, .875 + .02 * sin(t * 9)]), br), 'D': (np.array([-.215, -.10, .875 - .02 * sin(t * 9)]), br)}, bouche=.7 + .3 * br, sourcil=.7 + .3 * br, clin=clin(t, 26.6, 28.0, 29.4), regard=(0, 2 + 3 * feu), vent=np.array([0, .02 + .06 * (1 - sol_), .01]), turb=.03, phase=t, pan=(-10 - 45 * sol_, 10), onde=14 - 6 * sol_, tphase=t * 7)
        d.cle(fr, D); g.cle(fr, G)
        p = cle(t, (24.9, (4.9, -6.6, 1.75)), (30., (3.9, -5.5, 1.75))) + secousse(t, .012); c = cle(t, (24.9, (.3, .6, 1.95)), (26.6, (0, -.35, 1.30)), (28.2, (0, -.55, 1.72)), (30, (0, -.55, 1.80))); cam.cle(fr, p, c, net=(G['tete'] @ (0, -.1, .9, 1))[:3] * .5 + (D['tete'] @ np.append(rondeur((0, -1.3, 1.7)), 1))[:3] * .5)
        gu = (D['tete'] @ np.append(rondeur((0, -1.60, 1.42)), 1))[:3]; w = float(np.clip((t - TF) / 1.0, 0, 1)); w = 1 - (1 - w) ** 3; but = np.array([.62, -2.05, 2.62]); c = gu * (1 - w) + but * w + np.array([0, 0, .25 * sin(pi * w)]) + np.array([.02 * sin(t * 2), 0, .03 * sin(t * 2.4)]) * w
        e = .37 * (.12 + .88 * w) * (1 + .05 * sin(t * 6.5) * w) * float(ss(t, TF - .03, TF + .05)) + 1e-4; r = (p - c) * [1, 1, .25]; a = np.arctan2(r[0], -r[1]); m = T(c) @ M(rot(0, 6 * sin(t * 2) * w, np.degrees(a)))
        KF['fr'].append(fr); KF['M'].append(m); KF['e'].append(e); KF['l'].append(55 * float(ss(t, TF, TF + .35)) * (1 + .12 * sin(t * 23) + .08 * sin(t * 37)))
        for i in range(nb):
            q = t - tb[i]; o = c if q < 0 else but * .8 + gu * .2 + vb[i] * [.30, .18, .25] + vb[(i + 3) % nb] * [.18, .1, .1] * q + np.array([.05 * sin(5 * q + i), 0, .35 * q]); KF['B'][i].append(o); KF['Be'][i].append(.0095 * max(0, 1 - q / 1.5) * float(q > 0) * float(ss(q, 0, .12)) + 1e-5)
    def fin():
        fr = KF['fr']; graver_objet(coeur, fr, KF['M']); graver(coeur, fr, [('scale', np.repeat(np.array(KF['e'])[:, None], 3, 1))]); graver(lo, fr, [('location', np.array([m[:3, 3] - (0, 0, .05) for m in KF['M']]))]); graver(lf, fr, [('energy', np.array(KF['l']))])
        for i in range(nb): graver(be[i], fr, [('location', np.array(KF['B'][i])), ('scale', np.repeat(np.array(KF['Be'][i])[:, None], 3, 1))])
    return f, [d, g, cam], fin


def construire(plan, cfg, frames):
    """Construit le plan et grave l'animation pour les images demandées (± 1 pour le flou de mouvement)."""
    bpy.ops.wm.read_factory_settings(use_empty=True); bpy.context.scene.render.fps = cfg['images_par_seconde']
    F = {'1': plan1, '2a': lambda t: plan2(t, 'a'), '2b': lambda t: plan2(t, 'b'), '3a': plan3a, '3b': plan3b, '4a': plan4a, '4b': plan4b, '4c': plan4c, '5': plan5}[plan]
    r = F(None); f, objs = r[0], r[1]; k = 30. / cfg['duree_secondes'] / cfg['images_par_seconde']; fr = list(range(min(frames) - 1, max(frames) + 2))
    for i in fr: f(i, i * k)
    for o in objs: o.graver()
    if len(r) > 2: r[2]()
    temps_anime(fr, lambda i: i * k); reglages(cfg, plan)


def bornes(plan, cfg):
    n = cfg['duree_secondes'] * cfg['images_par_seconde']; a, b = PLANS[plan]; return int(round(a / 30 * n)), int(round(b / 30 * n))
