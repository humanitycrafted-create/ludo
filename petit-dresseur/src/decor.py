"""Forêt, falaise, rivière, nuages et ciel, entièrement générés."""
import numpy as np, bpy
from scipy.ndimage import map_coordinates
from sdf import *
from outils import *
from noeuds import *

# ───────── bruit 3D numpy ─────────
_G = np.random.default_rng(11).random((48, 48, 48)).astype(np.float32)
def bruit3(P, e=1.):
    q = np.moveaxis(np.asarray(P, np.float32) * e, -1, 0); return map_coordinates(_G, q, order=1 if q[0].size > 3e6 else 2, mode='grid-wrap') * 2 - 1
def fbm(P, e=1., o=4):
    s = 0; a = 1
    for i in range(o): s = s + a * bruit3(np.asarray(P) + i * 7.3, e * 2 ** i); a *= .5
    return s
def fbm2(x, y, e=1., o=4, z=3.3): return fbm(np.stack([x, y, np.full_like(x, z)], -1), e, o)


# ───────── matériaux végétaux ─────────
def feuillage(c1, c2, c3, transl=.45):
    def f(N):
        t = N.attr('teinte', 'Fac'); al = N.objet('Random')
        c = N.mix(t, c1, c2); c = N.mix((al - .35) * .9, c, c3)
        c = N.mix(N.attr('fond', 'Fac') * .75, c, tuple(v * .25 for v in c1))
        d = N.principled(Base_Color=c, Roughness=.55, Specular=.3)
        return N.melange(transl, d, N.shader('BsdfTranslucent', Color=N.mix(.55, c, hexa('#c9d23a'))))
    return f

def ecorce(c1, c2, blanc=False):
    def f(N):
        P = N.coord('Object'); q = N.ech(P, (1., 1., .16))
        n = N.bruit(q, 9., 5., .65); v = N.voronoi(q, 7., 'DISTANCE_TO_EDGE').lisse(0., .22)
        h = n * .7 + v
        c = N.mix(h.lisse(.35, 1.3), c1, c2)
        if blanc: c = N.mix(N.bruit(N.ech(P, (1.2, 1.2, 9.)), 2.2, 3.).lisse(.60, .68), hexa('#ddd3c2'), hexa('#3a2f28'))
        mousse = N.bruit(P, 1.6, 4.).lisse(.48, .66) * (0. if blanc else .75)
        c = N.mix(mousse, c, hexa('#5d7a25'))
        return N.principled(Base_Color=c, Roughness=.9, Specular=.15, Normal=N.bosse(h, .9, .05 if not blanc else .01))
    return f

def mats_veg():
    return dict(
        sapin=materiau('V_sapin', feuillage(hexa('#1f4a2c'), hexa('#3f7a3a'), hexa('#6b8f3c'), .30)),
        chene=materiau('V_chene', feuillage(hexa('#3b6b22'), hexa('#7ba52f'), hexa('#c49a2c'), .5)),
        dore=materiau('V_dore', feuillage(hexa('#a8821f'), hexa('#e0ab34'), hexa('#d9722a'), .5)),
        herbe=materiau('V_herbe', feuillage(hexa('#3f6f22'), hexa('#8fb53a'), hexa('#c0b54a'), .45)),
        fougere=materiau('V_fougere', feuillage(hexa('#2f6b2a'), hexa('#6ea63a'), hexa('#a3b440'), .5)),
        ecorce=materiau('V_ecorce', ecorce(hexa('#2c1e15'), hexa('#7a5a40'))), bouleau=materiau('V_bouleau', ecorce(hexa('#8a7d6c'), hexa('#e2d8c8'), True)),
        fleurB=materiau('V_fleurB', simple_(hexa('#f3f0ff'))), fleurR=materiau('V_fleurR', simple_(hexa('#ff7d6b'))), fleurJ=materiau('V_fleurJ', simple_(hexa('#ffcf3f'))), fleurV=materiau('V_fleurV', simple_(hexa('#9a86f0'))),
        roche=materiau('V_roche', roche))

def simple_(c): return lambda N: N.melange(.35, N.principled(Base_Color=c, Roughness=.6), N.shader('BsdfTranslucent', Color=c))

def roche(N):
    P = N.geo('Position'); nz = N.xyz(N.geo('Normal'))[2]
    n = N.bruit(P, .8, 6., .62); st = N.bruit(N.ech(P, (.22, .22, 1.9)), 1.0, 5., .62, dist=.6); gr = N.bruit(P, 5., 4., .65)
    c = N.mix(st.lisse(.34, .66), hexa('#75604f'), hexa('#c4a583')); c = N.mix(n.lisse(.40, .72) * .55, c, hexa('#5d5560')); c = N.mix(gr.lisse(.42, .30) * .5, c, hexa('#3d322d'))
    fi = N.bruit(N.ech(P, (.5, .5, 3.2)), 3.2, 5., .68, dist=1.1); c = N.mix((fi.lisse(.47, .40) - fi.lisse(.40, .30)) * .6, c, hexa('#4a3c38')); c = N.mix(fi.lisse(.55, .72) * .45, c, hexa('#dcc4a2'))      # strates fines et fissures
    m = (nz + (n - .5) * .9).lisse(.52, .74)
    c = N.mix(m, c, N.mix(N.bruit(P, 3.5, 3.).lisse(.3, .7), hexa('#46691f'), hexa('#8a9f38')))
    return N.principled(Base_Color=c, Roughness=.9, Specular=.2, Normal=N.bosse(n + st * 1.0 + gr * .22 + fi * .55, .9, .16))

def sol(N):
    P = N.geo('Position'); a = N.bruit(P, .35, 5., .6); b = N.bruit(P, 4., 5., .65)
    c = N.mix(a.lisse(.38, .62), hexa('#4c6b22'), hexa('#6d5a34')); c = N.mix(b.lisse(.4, .75) * .55, c, hexa('#a58a45'))
    return N.principled(Base_Color=c, Roughness=.95, Specular=.1, Normal=N.bosse(b, .8, .05))

def eau(N):
    P = N.geo('Position'); t = N.new('ShaderNodeValue'); t.name = 'TEMPS'; T_ = So(N, t.outputs[0])
    v1 = N.bruit(N.vmath('ADD', N.ech(P, (1., .55, 1.)), N.vec(T_ * .15, T_ * .9, T_ * .35)), .9, 3., .55)
    v2 = N.bruit(N.vmath('ADD', N.ech(P, (1., .6, 1.)), N.vec(T_ * -.3, T_ * .7, T_ * .6)), 4.2, 2., .5)
    return N.principled(Base_Color=hexa('#1c6673'), Roughness=.05, Specular=.9, Normal=N.bosse(v1 * 1. + v2 * .16, .22, .5))


# ───────── géométries ─────────
class Bati:
    def __init__(s): s.V, s.F, s.M, s.t, s.f, s.n = [], [], [], [], [], 0
    def ajoute(s, V, F, m, teinte=0., fond=0.):
        s.V.append(V); s.F.append(F + s.n); s.M.append(np.full(len(F), m)); s.n += len(V)
        s.t.append(np.broadcast_to(teinte, len(V)).astype(np.float32)); s.f.append(np.broadcast_to(fond, len(V)).astype(np.float32))
    def tige(s, C, r, m=0, k=8):
        C = np.asarray(C, float); r = np.broadcast_to(r, len(C)); an = np.linspace(0, 2 * np.pi, k, endpoint=False)
        tg = np.gradient(C, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
        ref = np.where(abs(tg[:, 2:3]) < .8, [[0, 0, 1.]], [[1., 0, 0]]); n1 = np.cross(tg, ref); n1 /= np.linalg.norm(n1, axis=1, keepdims=True); n2 = np.cross(tg, n1)
        P = C[:, None] + r[:, None, None] * (np.cos(an)[None, :, None] * n1[:, None] + np.sin(an)[None, :, None] * n2[:, None])
        q = len(C); I = np.arange(q * k).reshape(q, k); J = np.roll(I, -1, 1)
        s.ajoute(P.reshape(-1, 3), np.stack([I[:-1], I[1:], J[1:], J[:-1]], -1).reshape(-1, 4), m)
    def feuilles(s, P, D, U, L, W, m, teinte, fond=0., pli=.18):
        """Feuilles en losange pliées : base P, direction D, travers U."""
        D = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9); U = np.cross(np.cross(D, U), D); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9; Nn = np.cross(D, U)
        L = np.broadcast_to(L, len(P))[:, None]; W = np.broadcast_to(W, len(P))[:, None]
        V = np.stack([P, P + D * L * .45 + U * W * .5 + Nn * W * pli, P + D * L - Nn * L * .08, P + D * L * .45 - U * W * .5 + Nn * W * pli], 1).reshape(-1, 3)
        F = np.arange(len(V)).reshape(-1, 4); s.ajoute(V, F, m, np.repeat(np.broadcast_to(teinte, len(P)), 4), np.repeat(np.broadcast_to(fond, len(P)), 4))
    def mesh(s, nom, mats, lisse=False):
        return maillage(nom, np.concatenate(s.V), np.concatenate(s.F), mats, dict(teinte=np.concatenate(s.t), fond=np.concatenate(s.f)), mat_idx=np.concatenate(s.M), lisse=True, objet=False)

def tronc(b, H, r, rng, courbe=.3, k=12, racines=True):
    z = np.r_[-.5, 0, .25, .7, np.linspace(1.5, H, 10)]; ph = rng.uniform(0, 6, 2)
    C = np.stack([courbe * np.sin(z * .25 + ph[0]) - courbe * np.sin(ph[0]), courbe * np.sin(z * .2 + ph[1]) - courbe * np.sin(ph[1]), z], 1)
    R = r * np.clip(1 - z / H, .03, 1) ** .8 * (1 + (.9 if racines else .3) * np.exp(-np.clip(z, 0, None) / .35)); b.tige(C, R, 0, k)
    return lambda h: np.array([np.interp(h, z, C[:, i]) for i in range(3)]).T

def sapin(sd, H=17., m=1):
    rng = np.random.default_rng(sd); b = Bati(); axe = tronc(b, H, .24, rng, .12)
    z = H * .16; P, D, U, L, W, T_, Fo = [], [], [], [], [], [], []
    while z < H * .985:
        f = (z - H * .16) / (H * .84); R = (3.2 * (1 - f) ** .9 + .03) * rng.uniform(.85, 1.1); nb = int(7 + 4 * (1 - f)); a0 = rng.uniform(0, 6.28)
        for i in range(nb):
            a = a0 + 2 * np.pi * i / nb + rng.normal(0, .15); d = np.array([np.cos(a), np.sin(a), 0]); lg = R * rng.uniform(.8, 1.1)
            s = np.linspace(0, 1, 5)[:, None]; dr = rng.uniform(.22, .44) * (1 - f * 1.5)
            zb = z + rng.uniform(-.28, .28) * (1.1 - f); C = axe(zb) + d * lg * s + np.array([0, 0, 1]) * (lg * (.10 * s - dr * s ** 1.6 + .10 * s ** 4))
            if lg > .8: b.tige(C, .035 * (1 - s[:, 0] * .8) * (1.2 - f), 0, 4)
            n = int(6 + 17 * lg / 3.2); u = np.linspace(.10, 1, n); B = np.stack([np.interp(u, s[:, 0], C[:, j]) for j in range(3)], 1); cote = np.cross(d, (0, 0, 1))
            for sg in (-1, 1):
                q = d * .75 + sg * cote * .8 + np.array([0, 0, -.12]) + rng.normal(0, .12, (n, 3)); ll = (.30 + .62 * np.sin(np.pi * np.clip(u * .82 + .12, 0, 1))) * (.20 + .31 * lg)
                P.append(B); D.append(q); U.append(np.tile(np.cross(d, (0, 0, 1)), (n, 1)) + rng.normal(0, .25, (n, 3))); L.append(ll); W.append(ll * .34); T_.append(np.clip(u * .7 + rng.normal(0, .18, n), 0, 1)); Fo.append(np.clip(.75 - u, 0, 1))
        z += (.56 - .36 * f) * H / 17
    n = 14; hz_ = np.linspace(H * .955, H * 1.0, n); an_ = np.arange(n) * 2.4; P.append(axe(hz_)); D.append(np.stack([np.cos(an_) * .35, np.sin(an_) * .35, np.ones(n)], 1)); U.append(rng.normal(size=(n, 3))); L.append(np.full(n, .55)); W.append(np.full(n, .10)); T_.append(np.full(n, .8)); Fo.append(np.zeros(n))
    b.feuilles(*[np.concatenate(k) for k in (P, D, U, L, W)], m, np.concatenate(T_), np.concatenate(Fo)); return b

def feuillu(sd, H=14., nf=15000, taille=.24, large=1., mince=False):
    rng = np.random.default_rng(sd); b = Bati(); axe = tronc(b, H * .8, .30 if not mince else .13, rng, .45)
    n = 11; bl = []
    for i in range(n):
        h = H * (.42 + .5 * (i + .5) / n); a = i * 2.4 + rng.uniform(-.4, .4); q = np.sin(np.pi * np.clip((h / H - .36) / .68, 0, 1)); d = (1.0 + 2.1 * q) * large * rng.uniform(.6, 1.05)
        c = axe(min(h * .9, H * .78)) * [1, 1, 0] + np.array([np.cos(a) * d, np.sin(a) * d, h]); r = (1.05 + .95 * q) * rng.uniform(.8, 1.15) * large ** .5; bl.append((c, r))
        o = axe(h * .62); s = np.linspace(0, 1, 6)[:, None]; C = o + (c - o) * s + np.array([0, 0, .5]) * np.sin(np.pi * s); b.tige(C, (.11 if not mince else .045) * (1 - .8 * s[:, 0]), 0, 6)
    bl.append((axe(H * .78) + [0, 0, H * .12], 1.3 * large ** .5)); vol = np.array([r ** 2 for _, r in bl]); k = rng.choice(len(bl), nf, p=vol / vol.sum())
    c = np.array([q[0] for q in bl])[k]; r = np.array([q[1] for q in bl])[k]; u = rng.normal(size=(nf, 3)); u /= np.linalg.norm(u, axis=1, keepdims=True)
    e = rng.random(nf) ** .35; P = c + u * (r * e * (1 + .25 * bruit3(u * 2 + c, 1.)))[:, None] * [1, 1, .82]
    D = u * .8 + rng.normal(0, .6, (nf, 3)) + [0, 0, -.35]; b.feuilles(P, D, rng.normal(size=(nf, 3)), taille * rng.uniform(.7, 1.25, nf), taille * .62, 1, np.clip(.5 + .35 * u[:, 2] + rng.normal(0, .2, nf), 0, 1), np.clip(1.05 - e, 0, 1) * 1.1)
    return b

def fougere(sd):
    rng = np.random.default_rng(sd); b = Bati(); P, D, U, L = [], [], [], []
    for i in range(11):
        a = i * 2 * np.pi / 11 + rng.normal(0, .2); d = np.array([np.cos(a), np.sin(a), 0]); lg = rng.uniform(.7, 1.05); s = np.linspace(0, 1, 26); C = d * (lg * s)[:, None] + np.array([0, 0, 1]) * (lg * (1.05 * s - 1.0 * s ** 2.2))[:, None]
        b.tige(C[::4], .008, 0, 4); ct = np.cross(d, (0, 0, 1))
        for sg in (-1, 1): P.append(C); D.append(np.tile(ct * sg + d * .35, (26, 1)) + [0, 0, -.1]); U.append(np.tile(d, (26, 1))); L.append(.26 * lg * np.sin(np.pi * np.clip(s * .86 + .10, 0, 1)))
    L = np.concatenate(L); b.feuilles(np.concatenate(P), np.concatenate(D), np.concatenate(U), L, .055, 0, rng.random(len(L)) * .5 + .3); return b

def herbe(sd, n=70, h=.34):
    rng = np.random.default_rng(sd); b = Bati(); a = rng.uniform(0, 6.28, n); r = .20 * np.sqrt(rng.random(n)); P0 = np.stack([r * np.cos(a), r * np.sin(a), 0 * r - .02], 1); L = h * rng.uniform(.5, 1.2, n); inc = np.stack([np.cos(a), np.sin(a), 0 * a], 1) * rng.uniform(.1, .55, n)[:, None]; ct = np.stack([-np.sin(a), np.cos(a), 0 * a], 1)
    s = np.array([0, .4, .75, 1.]); w = np.array([.010, .009, .006, .0008]); C = P0[:, None] + (np.array([0, 0, 1]) * s[None, :, None] + inc[:, None] * (s ** 2)[None, :, None]) * L[:, None, None]
    V = np.stack([C - ct[:, None] * w[None, :, None], C + ct[:, None] * w[None, :, None]], 2).reshape(-1, 3); I = np.arange(n * 8).reshape(n, 4, 2)
    b.ajoute(V, np.stack([I[:, :-1, 0], I[:, :-1, 1], I[:, 1:, 1], I[:, 1:, 0]], -1).reshape(-1, 4), 0, np.repeat(rng.random(n), 8), np.tile(np.repeat([.7, .2, 0, 0], 2), n)); return b

def fleur(sd):
    rng = np.random.default_rng(sd); b = Bati()
    for i in range(6):
        p = np.array([*rng.normal(0, .13, 2), 0]); h = rng.uniform(.22, .42); q = p + [*rng.normal(0, .05, 2), h]; b.tige([p, (p + q) / 2 + rng.normal(0, .01, 3), q], .004, 0, 4); n = 7; a = np.linspace(0, 6.28, n, endpoint=False) + rng.random(); D = np.stack([np.cos(a), np.sin(a), .35 + 0 * a], 1)
        b.feuilles(np.tile(q, (n, 1)), D, np.cross(D, (0, 0, 1)), .052, .040, 1, .5); V, F = _boule(.014, 8, 6); b.ajoute(V + q + [0, 0, .008], F, 2)
    b.feuilles(rng.normal(0, .05, (14, 3)) * [1, 1, 0], rng.normal(0, .5, (14, 3)) + [0, 0, .8], rng.normal(size=(14, 3)), .16, .03, 0, .5); return b

def _boule(r, nu=16, nv=10):
    from dragon import sphere
    V, F = sphere((0, 0, 0), r, nu, nv); return V, F

def caillou(sd):
    V, F = _boule(1., 40, 26); V = V * [1, .8, .62]; V = V * (1 + .30 * fbm(V + sd * 3.1, .9, 4))[:, None]; b = Bati(); b.ajoute(V, F, 0); return b


class Bibliotheque:
    def __init__(s, proche=True):
        m = mats_veg(); s.g = {}
        def f(cat, bati, mats): s.g.setdefault(cat, []).append(bati.mesh(cat, mats))
        for i in range(4): f('sapin', sapin(i, 15 + 1.6 * i), [m['ecorce'], m['sapin']])
        for i in range(3): f('chene', feuillu(20 + i, 12 + i), [m['ecorce'], m['chene']])
        for i in range(2): f('dore', feuillu(40 + i, 11 + i, 9000, .20, .72, True), [m['bouleau'], m['dore']])
        for i in range(2): f('buisson', feuillu(60 + i, 2.4, 3500, .13, .42, True), [m['ecorce'], m['chene']])
        for i in range(3): f('fougere', fougere(i), [m['fougere']])
        for i in range(3): f('herbe', herbe(i), [m['herbe']])
        for i in range(3): f('fleur', fleur(i), [m['herbe'], m[('fleurB', 'fleurR', 'fleurV')[i]], m['fleurJ']])
        for i in range(3): f('caillou', caillou(i), [m['roche']])

    def seme(s, cat, P, ech, rng, incl=.04, coll=None):
        for p, e in zip(P, np.broadcast_to(ech, len(P))):
            me = s.g[cat][rng.integers(len(s.g[cat]))]; o = bpy.data.objects.new(cat, me); o.location = p; o.scale = (e * rng.uniform(.9, 1.1),) * 2 + (e,); o.rotation_euler = (*rng.normal(0, incl, 2), rng.uniform(0, 6.28)); (coll or bpy.context.scene.collection).objects.link(o)


def semis(rng, x0, x1, y0, y1, dmin, garde, nmax=20000):
    """Positions sur grille perturbée, filtrées par garde(x, y) -> probabilité."""
    X, Y = np.meshgrid(np.arange(x0, x1, dmin), np.arange(y0, y1, dmin)); X = X.ravel() + rng.uniform(-.42, .42, X.size) * dmin; Y = Y.ravel() + rng.uniform(-.42, .42, Y.size) * dmin
    k = rng.random(X.size) < garde(X, Y); return X[k][:nmax], Y[k][:nmax]


def grille(nom, x0, x1, y0, y1, pas, h, mat):
    x = np.arange(x0, x1 + pas, pas); y = np.arange(y0, y1 + pas, pas); X, Y = np.meshgrid(x, y, indexing='ij'); V = np.stack([X, Y, h(X, Y)], -1).reshape(-1, 3); I = np.arange(X.size).reshape(X.shape)
    return maillage(nom, V, np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4), [mat])


def nuage(N):
    P = N.geo('Position'); al = N.objet('Random'); S = tuple(BRUME['soleil'])
    n = N.bruit(P, .55, 4., .55); nn = N.bosse(n, .35, .8)
    cote = N.vmath('DOT_PRODUCT', nn, S).lisse(-.9, .8)
    haut = N.xyz(nn)[2].lisse(-.5, .8)
    c = N.mix(cote, hexa('#c3a9cf'), hexa('#ffd39a')); c = N.mix(haut * .45, c, hexa('#fff0da'))
    dv = N.vmath('DOT_PRODUCT', N.ech(N.geo('Incoming'), -1.), S).max(0.)
    em = N.shader('Emission', Color=N.mix(dv ** 4., c, hexa('#ffc268')), Strength=cote * .50 + .42 + (dv ** 6.) * .4)
    d = N.principled(Base_Color=(.95, .93, .92, 1), Roughness=1., Specular=0., Normal=nn)
    corps = N.melange(.62, d, em)
    lw = N.new('ShaderNodeLayerWeight'); lw.inputs[0].default_value = .5; f = So(N, lw.outputs['Facing'])
    a = (f + (N.bruit(P, .45, 4., .65) - .5) * 1.1).lisse(.98, .50)
    return N.melange(a, N.shader('BsdfTransparent', Color=(1, 1, 1, 1)), corps)


def cumulus(sd):
    """Gros choux-fleurs : grandes boules couvertes de petites boules."""
    rng = np.random.default_rng(sd); C, R = [], []
    for i in range(13):
        a = rng.uniform(0, 6.28); d = rng.uniform(0, 1) ** .7; r = rng.uniform(1.2, 2.0) * (1.25 - .55 * d); C.append((np.cos(a) * d * 4.6, np.sin(a) * d * 2.8, r * .35 + (1 - d) * rng.uniform(0, 1.6))); R.append(r)
    for niveau, (n, k0, k1) in enumerate(((60, .38, .55), (150, .42, .60))):
        base = list(zip(C, R))[-60:] if niveau else list(zip(C, R))
        for i in range(n):
            c, r = base[rng.integers(len(base))]; u = rng.normal(size=3); u[2] = abs(u[2]) * .8 - .15; u /= np.linalg.norm(u); C.append(tuple(np.array(c) + u * r * .82)); R.append(r * rng.uniform(k0, k1))
    h = .13; lo, hi = np.array([-8.2, -6.2, -2.4]), np.array([8.2, 6.2, 6.]); n = np.ceil((hi - lo) / h).astype(int); g = [lo[i] + h * np.arange(n[i]) for i in range(3)]; D = np.full(n, 9., np.float32)
    for c, r in zip(C, R):
        s = tuple(slice(max(0, int((c[i] - r - 1 - lo[i]) / h)), min(n[i], int((c[i] + r + 1 - lo[i]) / h) + 1)) for i in range(3)); X, Y, Z = np.meshgrid(*[g[i][s[i]] for i in range(3)], indexing='ij')
        D[s] = smin(D[s], (np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) - r).astype(np.float32), .22)
    from skimage import measure
    V, F, _, _ = measure.marching_cubes(D, 0., spacing=(h,) * 3); V = lissage(V + lo, F, 3); return V, oriente(V, F)


# ───────── ciel ─────────
def ciel(force=1., nuages=.5, haut='#5b86c4', milieu='#a9b9cf', disque=1.):
    w = bpy.data.worlds.new('Ciel'); bpy.context.scene.world = w; w.use_nodes = True; w.cycles.sampling_method = 'NONE'; w.node_tree.nodes.clear(); N = Noeuds(w.node_tree)
    d = N.vmath('NORMALIZE', N.coord('Generated')); x, y, z = N.xyz(d); S = tuple(BRUME['soleil']); s = N.vmath('DOT_PRODUCT', d, S).max(0.)
    base = N.mix(z.lisse(.10, .75), hexa(milieu), hexa(haut))
    base = N.mix((s ** 5.) * .75, base, hexa('#ffb46a'))
    q = N.vec(x / (z.max(0.) + .16), y / (z.max(0.) + .16), 0.); n = N.bruit(N.ech(q, (1., .42, 1.)), 1.05, 6., .6, dist=.35)
    vo = n.lisse(.50, .72) * z.lisse(.02, .20) * nuages; coul = N.mix((s ** 2.).sat(), hexa('#f0b9b0'), (1.25, .82, .48))
    base = N.mix(vo, base, coul)
    br = (1. - z.lisse(-.02, .20)); c = N.mix(br, base, couleur_brume(N, d))
    dis = (s ** 2600.) * 14. * disque + (s ** 220.) * 1.1
    c2 = N.vmath('ADD', c, N.ech(N.vec(1., .74, .42), dis * N.rayon('Is Camera Ray').max(N.rayon('Is Glossy Ray') * .25)))
    b = N.new('ShaderNodeBackground'); N.lier(c2, b.inputs[0]); b.inputs[1].default_value = force; o = N.new('ShaderNodeOutputWorld'); w.node_tree.links.new(b.outputs[0], o.inputs[0]); return w


def soleil(force=4.5, coul=(1, .70, .40), angle=2.5):
    l = bpy.data.lights.new('Soleil', 'SUN'); l.energy = force; l.color = coul; l.angle = np.radians(angle); o = bpy.data.objects.new('Soleil', l); o.rotation_euler = Vector(BRUME['soleil']).to_track_quat('Z', 'Y').to_euler(); bpy.context.scene.collection.objects.link(o); return o


def montagnes(cx, cy, R, H, n=3, arc=(0, 360), z0=0., pas=1.2):
    """Chaînes lointaines, noyées dans la brume."""
    for k in range(n):
        r = R * (1 + .45 * k); a = np.radians(np.arange(arc[0], arc[1], pas)); u = np.linspace(0, 1, 26); A, U = np.meshgrid(a, u, indexing='ij'); X = cx + (r + (U - .5) * r * .5) * np.cos(A); Y = cy + (r + (U - .5) * r * .5) * np.sin(A)
        cr = H * (1 + .55 * k) * (.55 + .75 * np.clip(fbm2(np.cos(A) * 4 + k * 9, np.sin(A) * 4, .9, 4), -.6, 1)); Z = z0 + cr * np.exp(-((U - .5) / .22) ** 2) * (1 + .18 * fbm2(X, Y, 14 / R, 4)) - 6
        V = np.stack([X, Y, Z], -1).reshape(-1, 3); I = np.arange(A.size).reshape(A.shape); maillage(f'Mont{k}', V, np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4), [materiau('Mont', mont)])

def mont(N):
    P = N.geo('Position'); n = N.bruit(P, .05, 6., .65); nz = N.xyz(N.geo('Normal'))[2]
    c = N.mix((nz + n - .5).lisse(.55, .85), hexa('#6f6470'), hexa('#3f6040')); return N.principled(Base_Color=c, Roughness=1., Specular=0., Normal=N.bosse(n, .8, 4.))
