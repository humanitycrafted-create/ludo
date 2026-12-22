"""Le petit dragon : corps, tête, ailes. Au repos il regarde vers -Y. Unité : mètre."""
import numpy as np, bpy
from sdf import *
from outils import *
from noeuds import *

EPAULE = np.array([.25, .00, 1.12])
AILE = dict(S=EPAULE, E=(.80, -.20, 1.12), W=(1.42, -.44, 1.12), T1=(2.75, -.18, 1.12), T2=(2.62, .62, 1.12),
            T3=(1.95, 1.12, 1.12), T4=(1.08, 1.12, 1.12), B=(.22, .72, 1.12))
for _k in AILE: AILE[_k] = tuple(EPAULE + (np.array(AILE[_k]) - EPAULE) * (1.22 if _k != 'B' else 1.))
YEUX = {'G': np.array([.205, -1.235, 1.71]), 'D': np.array([-.205, -1.235, 1.71])}
R_OEIL = .142


def rondeur(P):
    """Proportions de bébé : pattes courtes, cou court, grosse tête, ventre large."""
    P = np.asarray(P, float); un = P.ndim == 1; P = np.atleast_2d(P); x, y, z = P.T
    a = np.array([0, -.5, 1.02]); b = np.array([0, -.88, 1.44]); ab = b - a
    t = ss(((P - a) @ ab) / (ab @ ab), 0, 1) * (1 - ss(abs(x), .62, .72))
    Q = P.copy()
    Q[:, 2] = np.where(z < .5, z * .70, z - .15)
    corps = ss(z, .30, .55) * (1 - ss(z, 1.10, 1.25)) * (1 - ss(y, .5, 1.0)) * (1 - ss(abs(x), .5, .75)) * (1 - t)
    Q[:, 0] *= 1 + .13 * corps
    tete = b + 1.08 * (P - b) + np.array([0, .11, -.36])
    Q = Q * (1 - t[:, None]) + tete * t[:, None]
    return Q[0] if un else Q


def mail(nom, V, *a, **k): return maillage(nom, rondeur(V), *a, **k)


def _os():
    o = dict(corps=(None, (0, .1, .80)), poitrine=('corps', (0, -.15, .85)), souffle=('corps', (0, -.02, .72)),
             cou1=('poitrine', (0, -.48, 1.02)), cou2=('cou1', (0, -.70, 1.24)), tete=('cou2', (0, -.88, 1.44)),
             machoire=('tete', (0, -1.08, 1.45)))
    p = 'corps'
    for i, h in enumerate([(0, .62, .76), (0, .95, .66), (0, 1.28, .57), (0, 1.60, .52), (0, 1.90, .51), (0, 2.12, .54)]):
        o[f'queue{i}'] = (p, h); p = f'queue{i}'
    for s, x in (('G', 1), ('D', -1)):
        o[f'cuisse{s}'] = ('corps', (x * .30, .42, .66)); o[f'pied{s}'] = (f'cuisse{s}', (x * .35, .44, .26))
        o[f'bras{s}'] = ('poitrine', (x * .28, -.30, .74)); o[f'main{s}'] = (f'bras{s}', (x * .34, -.37, .28))
        o[f'oeil{s}'] = ('tete', YEUX[s]); o[f'paup{s}'] = ('tete', YEUX[s]); o[f'paupb{s}'] = ('tete', YEUX[s])
        o[f'oreille{s}'] = ('tete', (x * .30, -.93, 1.66))
        q = lambda k: np.array(AILE[k]) * (x, 1, 1)
        o[f'a_bras{s}'] = ('poitrine', q('S')); o[f'a_avant{s}'] = (f'a_bras{s}', q('E'))
        for k in '123': o[f'a_d{k}{s}'] = (f'a_avant{s}', q('W'))
        o[f'a_d4{s}'] = (f'a_bras{s}', q('E')); o[f'a_flanc{s}'] = ('poitrine', q('S'))
    return {k: (p, rondeur(h)) for k, (p, h) in o.items()}


def _corps():
    f = Forme()
    f.ell((0, .08, .80), (.41, .56, .40), 'corps').ell((0, -.30, .88), (.34, .34, .36), 'poitrine', .12)
    f.ell((0, -.02, .66), (.36, .46, .32), 'souffle', .10).ell((0, .46, .76), (.36, .32, .33), 'corps', .12)
    f.cone((0, -.44, .98), (0, -.70, 1.24), .27, .215, 'cou1', .14).cone((0, -.70, 1.24), (0, -.90, 1.48), .215, .21, 'cou2', .08)
    pts = [(0, .62, .76), (0, .95, .66), (0, 1.28, .57), (0, 1.60, .52), (0, 1.90, .51), (0, 2.12, .54)]
    rr = [.27, .205, .15, .105, .072, .045]
    for i in range(5): f.cone(pts[i], pts[i + 1], rr[i], rr[i + 1], f'queue{i}', .10 if i == 0 else .03)
    # tête
    f.ell((0, -1.02, 1.64), (.345, .335, .315), 'tete', .10)
    f.ell((0, -1.34, 1.515), (.235, .27, .135), 'tete', .13)
    for x, s in ((1, 'G'), (-1, 'D')):
        f.ell((x * .20, -1.12, 1.50), (.165, .19, .135), 'tete', .09)
        f.ell((x * .085, -1.535, 1.575), (.052, .05, .042), 'tete', .05)
        f.ell((x * .205, -1.20, 1.735), .155, 'tete', .05)                     # arcade / orbite
        f.ell((x * .33, .44, .60), (.19, .27, .28), f'cuisse{s}', .08, rot(12, 0, 0))
        f.cone((x * .345, .50, .42), (x * .355, .44, .17), .145, .115, f'cuisse{s}', .07)
        f.ell((x * .36, .36, .085), (.135, .205, .095), f'pied{s}', .06)
        f.cone((x * .275, -.31, .72), (x * .335, -.36, .42), .165, .125, f'bras{s}', .09)
        f.cone((x * .335, -.36, .42), (x * .345, -.38, .18), .125, .105, f'bras{s}', .05)
        f.ell((x * .345, -.45, .080), (.125, .185, .088), f'main{s}', .06)
        for d in (-.075, 0, .075):
            f.ell((x * .345 + d, -.60 + abs(d) * .4, .062), (.048, .062, .056), f'main{s}', .025)
            f.ell((x * .36 + d, .185 + abs(d) * .4, .064), (.05, .065, .058), f'pied{s}', .025)
    f.ell((0, -1.30, 1.405), (.205, .255, .082), 'machoire', .035)
    # bouche : fente souriante, narines, orbites
    def fente(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]
        t = np.clip((y + 1.42) / .30, 0, 1)
        zs = 1.435 + .085 * t ** 2.2 + .10 * np.clip(np.abs(x) - .10, 0, 1)
        return np.maximum(np.maximum(np.abs(z - zs) - .0095, y + 1.105 - .0 * z), -1.7 - y)
    f.moins(fente, .012)
    for x in (1, -1):
        c = np.array([x * .092, -1.585, 1.59]); f.moins(lambda P, c=c: ell(P, c, (.020, .024, .016)), .015)
        s = 'G' if x > 0 else 'D'
        ce = YEUX[s]; ax = np.array([x * .42, -1, .10]); ax /= np.linalg.norm(ax)
        def ouverture(P, ce=ce, ax=ax, x=x):
            q = P - ce.astype(np.float32); u = np.cross(ax, (0, 0, 1)); u /= np.linalg.norm(u); w = np.cross(u, ax)
            a, b, c_ = q @ u.astype(np.float32), q @ w.astype(np.float32), q @ ax.astype(np.float32)
            e = (np.sqrt((a / .118) ** 2 + (b / .128) ** 2) - 1) * .118
            return np.maximum(e, -c_)
        f.moins(ouverture, .018)
        f.moins(lambda P, ce=ce: ell(P, ce, (R_OEIL + .002,) * 3), .004)
    V, F = f.maille((-.62, -1.72, -.03), (.62, 2.25, 2.0), .0125, 5)
    F = oriente(V, F); n = normales(V, F)
    W = f.poids(V, .035)
    # la mâchoire ne prend que ce qui est sous la fente
    x, y, z = V.T
    t = np.clip((y + 1.42) / .30, 0, 1); zs = 1.435 + .085 * t ** 2.2 + .10 * np.clip(abs(x) - .10, 0, 1)
    dev = ss(-y, 1.04, 1.16)
    wm = W['machoire']; avant = (y < -1.0) & (z > 1.2)
    bas = np.where(avant, ss(zs - z, -.002, .003) * dev * ss(z, 1.24, 1.34), 0)
    autres = 1 - bas
    tot = sum(w for k, w in W.items() if k != 'machoire')
    for k in W:
        if k != 'machoire': W[k] = np.where(tot > 1e-3, W[k] / np.maximum(tot, 1e-3), 0) * autres
    W['tete'] = W['tete'] + np.where(tot <= 1e-3, autres, 0); W['machoire'] = bas
    ventre = ss(n @ np.array([0, -.5, -.866]), .05, .55) * ss(-abs(x), -.33, -.20) * ss(-y, -2.2, -1.2)
    cou = ss(n @ np.array([0, -.9, -.43]), .15, .6) * ss(-abs(x), -.24, -.12) * ss(z, .55, .8) * ss(-z, -1.42, -1.30)
    ventre = np.maximum(ventre * ss(-y, -.75 - 1.5, -.5), cou)
    ventre[(abs(x) > .20) & (z < .55)] *= .0
    menton = ss(-z, -1.50, -1.42) * (y < -1.02) * (z > 1.25)
    ventre = np.maximum(ventre, menton * .9)
    bouche = np.where((abs(z - zs) < .016) & (y < -1.10) & (y > -1.6), ss(.016 - abs(z - zs), 0, .005), 0) * ss(abs(n[:, 2]), .35, .7)
    # à l'intérieur seulement : recul par rapport à la surface du museau
    ext = np.minimum(ell(V, (0, -1.34, 1.48), (.215, .25, .135)), 0)
    bouche *= ss(-ext, .010, .028)
    return dict(V=V, F=F, W=W, ventre=ventre, bouche=bouche)


def _pointes():
    """Cornes, crête dorsale, griffes, petites dents, bout de queue, oreilles."""
    S = []
    def seg(f, os, mat, lo, hi, h=.006):
        V, F = f.maille(lo, hi, h, 2); S.append((V, oriente(V, F), os, mat))
    for x, s in ((1, 'G'), (-1, 'D')):
        f = Forme(); u_ = np.linspace(0, 1, 9); C_ = np.stack([x * (.185 + .075 * np.sin(u_ * 1.5)), -.96 + .15 * u_ ** 1.25, 1.86 + .145 * np.sin(u_ * 1.35)], 1); r_ = .056 * (1 - .74 * u_ ** 1.3)
        for q_ in range(8): f.cone(C_[q_], C_[q_ + 1], r_[q_], r_[q_ + 1], 'a', .012)
        seg(f, 'tete', 0, (min(x * .10, x * .34), -1.06, 1.78), (max(x * .10, x * .34), -.70, 2.10))
        for k, c in ((f'main{s}', (.345, -.60)), (f'pied{s}', (.36, .185))):
            for d in (-.075, 0, .075):
                cx = x * c[0] + d; cy = c[1] + abs(d) * .4
                g = Forme().cone((cx, cy - .035, .052), (cx, cy - .085, .030), .026, .009, 'a')
                seg(g, k, 0, (cx - .04, cy - .11, 0), (cx + .04, cy + .01, .09), .005)
        g = Forme().cone((x * .115, -1.525, 1.445), (x * .117, -1.528, 1.420), .015, .009, 'a')
        seg(g, 'tete', 1, (x * .115 - .03, -1.57, 1.39), (x * .115 + .03, -1.49, 1.47), .003)
    crete = [(0, -.80, 1.90, .075, 'tete'), (0, -.70, 1.70, .070, 'cou2'), (0, -.62, 1.50, .062, 'cou2'), (0, .34, 1.20, .085, 'corps'), (0, .56, 1.09, .08, 'corps'),
             (0, .80, .945, .072, 'queue0'), (0, 1.03, .835, .062, 'queue1'), (0, 1.25, .735, .054, 'queue1'), (0, 1.46, .665, .046, 'queue2'), (0, 1.66, .615, .04, 'queue3'), (0, 1.84, .585, .032, 'queue3')]
    for (x, y, z, r, o) in crete:
        g = Forme().ell((0, y, z - r * .25), (r * .42, r * 1.15, r * .8), 'a').cone((0, y + r * .1, z), (0, y + r * 1.15, z + r * 1.35), r * .55, r * .16, 'a', r * .6)
        seg(g, o, 2, (-.09, y - r * 1.8, z - r * 1.6), (.09, y + r * 2, z + r * 2.2), .007)
    # feuille au bout de la queue
    g = Forme().ell((0, 2.27, .575), (.115, .15, .020), 'a', .02, rot(14, 0, 0)).cone((0, 2.32, .59), (0, 2.47, .635), .05, .008, 'a', .09)
    seg(g, 'queue5', 2, (-.16, 2.06, .48), (.16, 2.52, .70), .006)
    return S


def _aile(x):
    p = {k: np.array(v, float) for k, v in AILE.items()}
    nu, nv = 26, 14
    def cote(a, b, creux=0, lev=0):
        u = np.linspace(0, 1, nu)[:, None]; m = a + (b - a) * u
        m[:, 2] += lev * np.sin(np.pi * u[:, 0]); return m
    ribs = {'d1': cote(p['W'], p['T1']), 'd2': cote(p['W'], p['T2']), 'd3': cote(p['W'], p['T3']), 'd4': cote(p['E'], p['T4']), 'fl': cote(p['S'], p['B'])}
    # légère courbure des doigts
    for k, c in (('d1', (.02, -.10)), ('d2', (.06, -.04)), ('d3', (.07, .02)), ('d4', (.05, .02))):
        u = np.linspace(0, 1, nu); ribs[k][:, 0] += c[0] * np.sin(np.pi * u); ribs[k][:, 1] += c[1] * np.sin(np.pi * u)
    os_r = {'d1': 'a_d1', 'd2': 'a_d2', 'd3': 'a_d3', 'd4': 'a_d4', 'fl': 'a_flanc'}
    VV, FF, UV, W, B = [], [], [], {}, []
    base = 0
    panneaux = [('d1', 'd2', .20), ('d2', 'd3', .20), ('d3', 'd4', .16), ('d4', 'fl', .16)]
    noms = [f'a_d{k}' for k in '1234'] + ['a_flanc', 'a_bras', 'a_avant']
    Wl = {k: [] for k in noms}
    for a, b, cr in panneaux:
        u = np.linspace(0, 1, nu)[:, None, None]; v = np.linspace(0, 1, nv)[None, :, None]
        A, Bb = ribs[a][:, None], ribs[b][:, None]
        # bord de fuite festonné
        ret = 1 - cr * np.sin(np.pi * v) ** .8
        uu = u * ret
        def ech(R):
            t = np.clip(uu[..., 0], 0, 1) * (nu - 1); i = np.minimum(t.astype(int), nu - 2); fr = (t - i)[..., None]
            return R[i] * (1 - fr) + R[i + 1] * fr
        P = ech(ribs[a]) * (1 - v) + ech(ribs[b]) * v
        billow = (np.sin(np.pi * v) * np.sin(np.pi * np.clip(uu * .85 + .1, 0, 1)))[..., 0]
        VV.append(P.reshape(-1, 3)); B.append(billow.ravel()); UV.append(np.stack([uu[..., 0].ravel(), np.broadcast_to(v[..., 0], P.shape[:2]).ravel(), np.full(nu * nv, base)], 1))
        I = np.arange(nu * nv).reshape(nu, nv) + base * nu * nv
        FF.append(np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4))
        vv = np.broadcast_to(v[..., 0], P.shape[:2]).ravel(); uf = uu[..., 0].ravel()
        w = {k: np.zeros(nu * nv) for k in noms}
        w[os_r[a]] += 1 - vv; w[os_r[b]] += vv
        for k in noms: Wl[k].append(w[k])
        base += 1
    V = np.concatenate(VV); F = np.concatenate(FF); W = {k: np.concatenate(v) for k, v in Wl.items()}
    billow = np.concatenate(B); UV = np.concatenate(UV)
    # os de l'aile : tubes
    TV, TF, TW, n0 = [], [], {k: [] for k in noms}, 0
    def tube(C, r, os):
        nonlocal n0
        C = np.asarray(C); m = 10; an = np.linspace(0, 2 * np.pi, m, endpoint=False)
        tg = np.gradient(C, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
        n1 = np.cross(tg, (0, 0, 1)); n1 /= np.linalg.norm(n1, axis=1, keepdims=True); n2 = np.cross(tg, n1)
        r = np.asarray(r)[:, None, None]
        P = C[:, None] + r * (np.cos(an)[None, :, None] * n1[:, None] + np.sin(an)[None, :, None] * n2[:, None])
        q = len(C); I = n0 + np.arange(q * m).reshape(q, m); J = np.roll(I, -1, 1)
        TV.append(P.reshape(-1, 3)); TF.append(np.stack([I[:-1], J[:-1], J[1:], I[1:]], -1).reshape(-1, 4)); n0 += q * m
        for k in noms: TW[k].append(np.full(q * m, 1. if k == os else 0.))
    li = lambda a, b, n=14: np.array(a) + (np.array(b) - np.array(a)) * np.linspace(0, 1, n)[:, None]
    bosse = lambda n, a, b: a + (b - a) * np.linspace(0, 1, n)
    rond = lambda n: np.sqrt(np.clip(1 - (2 * np.linspace(0, 1, n) - 1) ** 8, 0.02, 1))
    u_ = lambda a, b: (p[b] - p[a]) / np.linalg.norm(p[b] - p[a])
    tube(li(p['S'] - (.10, .0, .04), p['E'] + u_('S', 'E') * .045), bosse(14, .085, .058) * rond(14), 'a_bras')
    tube(li(p['E'] - u_('E', 'W') * .050, p['W'] + u_('E', 'W') * .03), bosse(14, .060, .042) * rond(14), 'a_avant')
    for k in ('d1', 'd2', 'd3', 'd4'): tube(ribs[k], np.linspace(.031, .007, nu) * rond(nu), 'a_' + k)
    t = np.linspace(0, 1, 9)[:, None]
    tube(p['W'] + t * np.array([.02, -.16, .05]), (.030 * (1 - t[:, 0]) + .004), 'a_avant')     # petit pouce
    TV = np.concatenate(TV); TF = np.concatenate(TF)
    TW = {k: np.concatenate(v) for k, v in TW.items()}
    mir = np.array([x, 1, 1])
    if x < 0: F = F[:, ::-1]; TF = TF[:, ::-1]
    s = 'G' if x > 0 else 'D'
    nm = lambda W: {k + s: v for k, v in W.items() if v.max() > 0}
    return (V * mir, F, nm(W), billow, UV), (TV * mir, TF, nm(TW))


def sphere(c, r, nu=48, nv=32, calotte=None):
    """Sphère UV ; calotte=(angle0, angle1) en degrés mesurés depuis l'axe +Z local."""
    t0, t1 = (0, 180) if calotte is None else calotte
    t = np.radians(np.linspace(t0, t1, nv)); p = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    P = np.stack([np.outer(np.sin(t), np.cos(p)), np.outer(np.sin(t), np.sin(p)), np.outer(np.cos(t), np.ones(nu))], -1) * r
    I = np.arange(nu * nv).reshape(nv, nu); J = np.roll(I, -1, 1)
    return P.reshape(-1, 3) + np.asarray(c), np.stack([I[:-1], I[1:], J[1:], J[:-1]], -1).reshape(-1, 4)


def mat_peau(N):
    P = N.attr('repos'); ventre = N.attr('ventre', 'Fac'); bouche = N.attr('bouche', 'Fac')
    x, y, z = N.xyz(P)
    v = N.new('ShaderNodeTexVoronoi'); N.lier(N.ech(P, (1., .82, 1.)), v.inputs['Vector']); v.inputs['Scale'].default_value = 21; v.inputs['Randomness'].default_value = .55
    dist, coul, pos = [So(N, v.outputs[k]) for k in ('Distance', 'Color', 'Position')]
    v2 = N.new('ShaderNodeTexVoronoi'); v2.feature = 'DISTANCE_TO_EDGE'; N.lier(N.ech(P, (1., .82, 1.)), v2.inputs['Vector']); v2.inputs['Scale'].default_value = 21; v2.inputs['Randomness'].default_value = .55
    bord = So(N, v2.outputs['Distance'])
    alea = N.xyz(coul)[0]
    ec = bord.lisse(0., .16)                                        # profil bombé d'une écaille
    tuile = N.vmath('DOT_PRODUCT', N.vmath('SUBTRACT', N.ech(P, (1., .82, 1.)), pos), (0., .7, .5))
    museau = (-y).lisse(1.28, 1.5) * z.lisse(1.3, 1.4)
    dos = z.lisse(.55, 1.25)
    grand = N.bruit(P, 3.2, 3.)
    base = N.mix(grand.lisse(.35, .65), hexa('#0f8f86'), hexa('#1fb58f'))
    base = N.mix(dos * .55, base, hexa('#0b5f7a'))
    base = N.mix((alea - .5) * .55 + .12, base, hexa('#7fe0b0'))
    base = N.mix((1. - ec) * .55, base, hexa('#063f49'))
    corps_ = 1. - (-y).lisse(.98, 1.08) * z.lisse(1.28, 1.36)
    bande = 1. - (1. - ((y * .55 - z) * 44.).sin().abs()) * corps_
    ivoire = N.mix(bande.lisse(0., .35), hexa('#c98f4e'), hexa('#f6dfa8'))
    c = N.mix(ventre, base, ivoire)
    joue = N.vmath('DISTANCE', N.vmath('ABSOLUTE', P), (.30, 1.19, 1.52))
    c = N.mix((1. - joue.lisse(.02, .13)) * .55, c, hexa('#ff8f7a'))
    c = N.mix(bouche, c, hexa('#c2434e'))
    lisse_ = (1. - ventre) * (1. - bouche)
    h = (ec * .8 + tuile * 9.) * lisse_ * (1. - museau * .55) + bande.lisse(0., .4) * ventre * .7
    nrm = N.bosse(h, .55, .012)
    n = N.new('ShaderNodeBsdfPrincipled')
    for k, val in {'Base Color': c, 'Roughness': .34 + ventre * .18, 'Normal': nrm, 'Subsurface Weight': .12, 'Subsurface Scale': .03,
                   'Coat Weight': .25, 'Coat Roughness': .25, 'Specular IOR Level': .5}.items(): N.lier(val, n.inputs[k])
    n.inputs['Subsurface Radius'].default_value = (1., .6, .4)
    return So(N, n.outputs[0])


def mat_membrane(N):
    P = N.attr('repos'); u, v, k = N.xyz(N.attr('uvm'))
    vei = N.voronoi(N.vec(u * 5., v * 3. + k * 7., 0.), 1.6, 'DISTANCE_TO_EDGE').lisse(0., .09)
    fin = N.voronoi(N.vec(u * 14., v * 9. + k * 7., 0.), 1.4, 'DISTANCE_TO_EDGE').lisse(0., .10)
    nerv = vei * (fin * .35 + .65)
    c = N.mix(u.lisse(.1, 1.), hexa('#f58a3c'), hexa('#ffc65a'))
    c = N.mix(nerv, hexa('#a3341f'), c)
    tr = N.shader('BsdfTranslucent', Color=c)
    df = N.principled(Base_Color=N.mix(.25, c, hexa('#d85a35')), Roughness=.62, Specular=.12, Normal=N.bosse(nerv, .4, .01))
    return N.melange(.62, df, tr)


def mat_oeil(axe, centre, iris, bord, clair, pupille=.36, r_iris=.74):
    """axe : direction du regard au repos."""
    def f(N):
        d = N.vmath('NORMALIZE', N.vmath('SUBTRACT', N.attr('repos'), tuple(centre)))
        a = N.vmath('DOT_PRODUCT', d, tuple(axe)); r = (1. - a * a).max(0.).sqrt() + a.lisse(.2, 0.) * 5.
        haut = N.xyz(d)[2]
        fib = N.bruit(N.ech(d, 9.), 2.2, 3.)
        t = r / r_iris
        c = N.mix((t.lisse(.35, 1.) + (fib - .5) * .5).sat(), clair, iris)
        c = N.mix(haut.lisse(.25, -.55) * .45, c, clair)
        c = N.mix(t.lisse(.80, 1.0), c, bord)
        c = N.mix(r.lisse(pupille + .03, pupille - .03), c, (.006, .005, .008))
        c = N.mix(r.lisse(r_iris - .02, r_iris + .03), c, (.86, .84, .80))
        return N.principled(Base_Color=c, Roughness=.06, Specular=.6, Coat_Weight=1., Coat_Roughness=.02, Emission_Color=c, Emission_Strength=.10)
    return f


def simple(c, r=.5, sss=0., **kw):
    return lambda N: N.principled(Base_Color=c, Roughness=r, SSS=sss, Subsurface_Scale=.02, **kw)


class Dragon:
    def __init__(s, coll=None):
        sk = s.sk = Squelette('Dragon', _os(), coll)
        c = en_cache('dragon_corps', _corps)
        peau = materiau('D_peau', mat_peau)
        mail('D_corps', c['V'], c['F'], [peau], dict(repos=c['V'], ventre=c['ventre'], bouche=c['bouche']), c['W'], sk.ob, coll=coll)
        mats = [materiau('D_corne', simple(hexa('#f3dcae'), .4, .1)), materiau('D_dent', simple((.9, .87, .8), .25)), materiau('D_crete', simple(hexa('#f0753a'), .42, .15))]
        for i, (V, F, o, m) in enumerate(en_cache('dragon_pointes', _pointes)):
            mail(f'D_p{i}', V, F, [mats[m]], None, {o: np.ones(len(V))}, sk.ob, coll=coll)
        s.membranes = []
        for x, sd in ((1, 'G'), (-1, 'D')):
            (V, F, W, B, UV), (TV, TF, TW) = _aile(x)
            ob = mail(f'D_aile{sd}', V, F, [materiau('D_membrane', mat_membrane)], dict(repos=V, uvm=UV), W, sk.ob, coll=coll)
            ob.shape_key_add(name='Base'); k = ob.shape_key_add(name='gonfle')
            V2 = rondeur(V); V2[:, 2] += B * .26; k.data.foreach_set('co', V2.astype(np.float32).ravel()); k.slider_min = -1.5; k.slider_max = 1.5
            s.membranes.append(ob)
            Z = np.zeros(len(TV)); mail(f'D_doigts{sd}', TV, TF, [peau], dict(repos=TV * (.3, .3, 1), ventre=Z, bouche=Z), TW, sk.ob, coll=coll)
            ce = YEUX[sd]; ax = np.array([x * .13, -1, .0]); ax /= np.linalg.norm(ax)
            V, F = sphere(ce, R_OEIL); mail(f'D_oeil{sd}', V, F, [materiau('D_iris' + sd, mat_oeil(ax, ce, hexa('#d9780f'), hexa('#4a1f05'), hexa('#ffd84a'), .43, .80))], dict(repos=V), {f'oeil{sd}': np.ones(len(V))}, sk.ob, coll=coll)
            # paupières : calottes qui pivotent autour de l'axe horizontal
            for nom, cal, sg in ((f'paup{sd}', (0, 88), 1), (f'paupb{sd}', (0, 88), -1)):
                V, F = sphere((0, 0, 0), R_OEIL + .0055, 48, 20, cal); V = V * (1, 1, sg) + ce
                if sg < 0: F = F[:, ::-1]
                Z = np.zeros(len(V)); mail(f'D_{nom}', V, F, [peau], dict(repos=V, ventre=Z, bouche=Z), {nom: np.ones(len(V))}, sk.ob, coll=coll)
            # reflets doux fixes : regard vivant quelle que soit la lumière
            q = np.array([x * .10, -.80, .62]); q /= np.linalg.norm(q)
            for j, (dq, r) in enumerate((((0, 0, 0), .026), ((-.22 * 1, .0, -.52), .012))):
                w = q + np.array(dq); w /= np.linalg.norm(w)
                V, F = sphere(ce + w * (R_OEIL + .001), r, 20, 12); V = ce + w * R_OEIL + (V - ce - w * R_OEIL) - np.outer((V - ce - w * R_OEIL) @ w, w) * .85
                mail(f'D_reflet{sd}{j}', V, F, [materiau('Reflet', lambda N: N.shader('Emission', Color=(1, .97, .9, 1), Strength=1.6), brume=False)], None, {'tete': np.ones(len(V))}, sk.ob, coll=coll)
            # oreille-nageoire
            g = Forme().ell((x * .44, -.86, 1.70), (.15, .035, .085), 'a', .02, rot(0, -x * 24, x * 32)).ell((x * .33, -.93, 1.655), (.07, .045, .055), 'a', .06)
            V, F = g.maille((min(x * .24, x * .66), -1.05, 1.52), (max(x * .24, x * .66), -.68, 1.90), .008, 2); F = oriente(V, F)
            Z = np.zeros(len(V)); mail(f'D_oreille{sd}', V, F, [mats[2]], None, {f'oreille{sd}': np.ones(len(V))}, sk.ob, coll=coll)
        s.gonfle = []

    # ── pose ──
    def pose(s, racine, aile=0., avant=None, doigts=None, pli=0., fleche=0., cou=0., tete=(0, 0, 0), machoire=0., queue=(0, 0), souffle=0.,
             regard=(0, 0), clin=0., paup=0., pattes=0., bras=None, oreilles=0., gonfle=0., coury=0., cuisse=None, corps=(0, 0, 0)):
        """Angles en degrés. aile>0 : aile levée ; pli : 0 déployée, 1 repliée ; pattes : 0 debout, 1 repliées en vol."""
        avant = aile * .5 if avant is None else avant; doigts = aile * .35 if doigts is None else doigts
        R = {'corps': rot(*corps), 'cou1': rot(cou, 0, coury * .5), 'cou2': rot(-cou * .3, 0, coury * .5), 'tete': rot(*tete), 'machoire': rot(machoire, 0, 0)}
        for i in range(6): R[f'queue{i}'] = rot(queue[0] * (1 + .15 * i), 0, queue[1] * (1 + .25 * i))
        for sd, x in (('G', 1), ('D', -1)):
            cu = (55 * pattes if cuisse is None else cuisse)
            R[f'cuisse{sd}'] = rot(cu, 0, 0); R[f'pied{sd}'] = rot(-cu * .1 + 35 * pattes, 0, 0)
            br = 50 * pattes if bras is None else (bras if np.isscalar(bras) else bras[0 if x > 0 else 1])
            R[f'bras{sd}'] = rot(br, 0, 0); R[f'main{sd}'] = rot(35 * pattes if bras is None else -br, 0, 0)
            R[f'oeil{sd}'] = rot(regard[1], 0, regard[0])
            ferme = np.clip(paup + (1 - paup) * clin, -.35, 1)
            ax = np.radians(x * 17)
            Ry = rot(0, 0, np.degrees(ax))
            # calotte haute : bord incliné vers l'arrière (ouvert) -> vers l'avant (fermé)
            R[f'paup{sd}'] = Ry @ rot(-36 + 48 * ferme, 0, 0); R[f'paupb{sd}'] = Ry @ rot(56 - 48 * clin * (1 - paup * .3) - 6 * paup, 0, 0)
            R[f'oreille{sd}'] = rot(0, x * oreilles, 0)
            # aile
            p = pli
            Rl = lambda a: rot(0, -x * a, 0)          # battement autour de Y
            Rz = lambda a: rot(0, 0, x * a)           # repli dans le plan
            R[f'a_bras{sd}'] = Rl(aile * (1 - p) + 42 * p) @ Rz(fleche + 78 * p)
            R[f'a_avant{sd}'] = Rl(avant * (1 - p) - 0 * p) @ Rz(-98 * p)
            for k, a in (('1', 88), ('2', 65), ('3', 42)):
                R[f'a_d{k}{sd}'] = Rl(doigts * (1 - p)) @ Rz(a * p)
            R[f'a_d4{sd}'] = Rl(avant * .4 * (1 - p)) @ Rz(-56 * p)
            R[f'a_flanc{sd}'] = Rl((aile * .25) * (1 - p) - 40 * p)
        e = 1 + .035 * souffle
        D = s.sk.pose(R, racine, {'souffle': (0, 0, -.012 * souffle)}, {'souffle': (1 + .05 * souffle, 1 + .02 * souffle, e)})
        D['_gonfle'] = gonfle
        return D

    def cle(s, fr, D):
        s.gonfle.append(D['_gonfle']); s.sk.cle(fr, D)

    def graver(s):
        s.sk.graver()
        for ob in s.membranes:
            graver(ob.data.shape_keys, s.sk.fr, [('key_blocks["gonfle"].value', np.array(s.gonfle))])
