"""Le garçon : 5 ans, lunettes rondes, cheveux mi-longs, tunique, écharpe, bottes. Regarde vers -Y, taille 1,12 m."""
import numpy as np, bpy
from sdf import *
from outils import *
from noeuds import *
from dragon import sphere, mat_oeil, simple

CT = np.array([0, -.01, .905])                 # centre du crâne
OEIL = {'G': np.array([.074, -.1375, .900]), 'D': np.array([-.074, -.1375, .900])}
RO = .049
LUN = {'G': np.array([.076, -.2065, .896]), 'D': np.array([-.076, -.2065, .896])}
OS = dict(bassin=(None, (0, 0, .43)), buste=('bassin', (0, 0, .50)), cou=('buste', (0, .005, .69)), tete=('cou', (0, .005, .735)))
for _s, _x in (('G', 1), ('D', -1)):
    OS.update({f'epaule{_s}': ('buste', (_x * .105, 0, .650)), f'coude{_s}': (f'epaule{_s}', (_x * .205, 0, .560)), f'main{_s}': (f'coude{_s}', (_x * .300, 0, .475)),
               f'cuisse{_s}': ('bassin', (_x * .072, 0, .41)), f'genou{_s}': (f'cuisse{_s}', (_x * .080, 0, .235)), f'pied{_s}': (f'genou{_s}', (_x * .084, .01, .07)),
               f'oeil{_s}': ('tete', OEIL[_s]), f'paup{_s}': ('tete', OEIL[_s]), f'sourcil{_s}': ('tete', (_x * .075, -.19, .968))})
_p = 'cou'
for _i in range(6):
    OS[f'ech{_i}'] = (_p, (.045, .085 + .085 * _i, .700)); _p = f'ech{_i}'

BZ = .795                                       # hauteur de la bouche


def ligne_bouche(x): return BZ + 2.6 * x * x


def _tete():
    f = Forme()
    f.ell(CT, (.183, .185, .198), 'tete')
    f.ell((0, -.055, .835), (.150, .138, .115), 'tete', .05)
    for x in (1, -1): f.ell((x * .092, -.110, .828), (.074, .072, .064), 'tete', .045)
    f.ell((0, -.128, .765), (.058, .050, .042), 'tete', .05)
    f.ell((0, -.176, .800), (.052, .028, .040), 'tete', .04)
    f.ell((0, -.196, .858), (.0255, .026, .0215), 'tete', .022).ell((0, -.175, .885), (.014, .022, .035), 'tete', .03)
    for x in (1, -1): f.ell((x * .017, -.189, .853), (.013, .016, .012), 'tete', .014)
    f.cone((0, .005, .64), (0, .0, .76), .056, .058, 'cou', .03)
    for x, s in ((1, 'G'), (-1, 'D')):
        c = OEIL[s]; f.plus(lambda P, c=c: ell(P, c, (.0560,) * 3), 'tete', .020)
        def ouv(P, c=c, x=x):
            q = P - c.astype(np.float32); a = q[..., 0] - x * .002 ; b = q[..., 2] - .001
            b = b + x * a * .05
            return np.maximum((np.sqrt((a / .0430) ** 2 + (b / .0405) ** 2) - 1) * .041, q[..., 1])
        f.moins(ouv, .005); f.moins(lambda P, c=c: ell(P, c, (RO + .0008,) * 3), .002)
    # bouche : sourire ouvert
    def bouche(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; L = .048
        zz = z - (BZ + 5.2 * x * x); t = np.clip(1 - (x / L) ** 2, 0, 1)
        haut = zz - .0035; bas = -zz - .024 * np.sqrt(t)
        return np.maximum(np.maximum(np.maximum(haut, bas), np.abs(x) - L), y + .140)
    f.moins(bouche, .006)
    V, F = f.maille((-.215, -.245, .62), (.215, .205, 1.13), .0026, 6)
    F = oriente(V, F); n = normales(V, F); W = f.poids(V, .012)
    x, y, z = V.T
    lev = np.maximum(ell(V, (0, -.176, .800), (.052, .034, .045)), 0)
    prof = ss(y, -.196, -.180) * (abs(x) < .050) * (abs(z - BZ) < .036)
    # intérieur de la bouche : normales tournées vers l'intérieur ou points en retrait
    f0 = Forme(); f0.ops = [o for o in f.ops[:9]]
    ret = np.clip(-f0.d(V.astype(np.float32)), 0, None)
    inter = ss(ret, .0045, .009) * (abs(x) < .052) * (z < .835) * (z > .755) * (y < -.12)
    levres = ss(ret, .0006, .003) * (1 - inter) * (abs(x) < .058) * (z < .835) * (z > .755) * (y < -.12)
    return dict(V=V, F=F, W=W, inter=inter, levres=levres)


def fermeture(V, k):
    """Déplacement vertical qui referme la lèvre inférieure (forme-clé)."""
    x, y, z = V.T; zz = z - (BZ + 5.2 * x * x)
    w = np.exp(-(x / .055) ** 4) * ss(-y, .10, .16)
    D = np.zeros_like(V)
    D[:, 2] = .0165 * w * np.where(zz < -.004, ss(zz, -.085, -.016), ss(-zz, -.002, .004)) * np.sqrt(np.clip(1 - (x / .052) ** 2, 0, 1)) * k
    return D


def _vetements():
    out = []
    def seg(f, mat, lo, hi, h, tau=.02, lisse=3):
        V, F = f.maille(lo, hi, h, lisse); F = oriente(V, F); out.append((V, F, f.poids(V, tau), mat))
    # tunique évasée
    f = Forme()
    f.cone((0, .005, .50), (0, .0, .625), .118, .100, 'buste', .04).ell((0, .0, .645), (.108, .080, .050), 'buste', .04)
    f.cone((0, .005, .385), (0, .005, .50), .142, .114, 'bassin', .05)
    for x, s in ((1, 'G'), (-1, 'D')):
        f.cone((x * .075, .0, .325), (x * .072, .0, .42), .098, .088, f'cuisse{s}', .05)
        f.ell((x * .100, 0, .645), .053, f'epaule{s}', .035)
        f.cone((x * .105, 0, .645), (x * .205, 0, .558), .049, .045, f'epaule{s}', .02)
        f.cone((x * .205, 0, .558), (x * .272, 0, .500), .046, .050, f'coude{s}', .02)
        f.moins(lambda P, x=x: cone(P, (x * .262, 0, .5085), (x * .33, 0, .449), .036, .050), .006)
    f.moins(lambda P: np.maximum(P[..., 2] - .322 - .006 * np.sin(14 * np.arctan2(P[..., 1], P[..., 0])), -9), .012)
    f.moins(lambda P: cone(P, (0, 0, .690), (0, 0, .80), .062, .075), .012)
    seg(f, 0, (-.34, -.18, .28), (.34, .18, .72), .0045, .022, 4)
    # ceinture + boucle
    def anneau(P, z=.497, R=.119, r=.0135):
        q = np.sqrt((P[..., 0]) ** 2 + (P[..., 1] - .005) ** 2) - R
        return np.sqrt((q / .55) ** 2 + ((P[..., 2] - z) / 1.35) ** 2) * .7 - r * .75
    f = Forme().plus(anneau, 'buste'); seg(f, 1, (-.16, -.16, .45), (.16, .16, .545), .0035)
    def boucle(P):
        q = np.abs(P - np.array([0, -.1235, .497], np.float32)); d = np.maximum(q[..., 0] - .020, q[..., 2] - .018)
        return np.maximum(np.maximum(d, -(np.maximum(q[..., 0] - .012, q[..., 2] - .010))), q[..., 1] - .007)
    f = Forme().plus(boucle, 'buste'); seg(f, 2, (-.04, -.15, .46), (.04, -.10, .54), .002, .02, 3)
    # pantalon
    f = Forme()
    for x, s in ((1, 'G'), (-1, 'D')):
        f.cone((x * .070, 0, .42), (x * .079, 0, .24), .068, .054, f'cuisse{s}', .02); f.cone((x * .079, 0, .24), (x * .083, .005, .13), .054, .046, f'genou{s}', .012)
    f.ell((0, 0, .43), (.12, .095, .07), 'bassin', .05)
    seg(f, 3, (-.16, -.12, .10), (.16, .12, .52), .0045)
    # bottes
    for x, s in ((1, 'G'), (-1, 'D')):
        f = Forme().cone((x * .083, .008, .205), (x * .084, .012, .06), .061, .050, f'genou{s}', .02)
        f.ell((x * .086, -.040, .045), (.052, .090, .046), f'pied{s}', .035).ell((x * .084, .015, .045), (.048, .052, .046), f'pied{s}', .03)
        f.moins(lambda P: P[..., 2] - .004, .006)
        seg(f, 1, (x * .086 - .08, -.15, -.01), (x * .086 + .08, .09, .28), .004)
        f = Forme().plus(lambda P, x=x: np.sqrt((np.sqrt((P[..., 0] - x * .083) ** 2 + (P[..., 1] - .008) ** 2) - .056) ** 2 + ((P[..., 2] - .212) * .8) ** 2) - .0175, f'genou{s}')
        seg(f, 4, (x * .083 - .09, -.08, .17), (x * .083 + .09, .10, .255), .004)
    # mains
    for x, s in ((1, 'G'), (-1, 'D')):
        d = np.array([x * .745, 0, -.667]); u = np.array([0, -1, 0]); o = np.array([x * .268, 0, .503]); w = np.cross(d, u)
        q = lambda a, b=0, c=0: o + d * a + u * b + w * c
        f = Forme().cone(q(-.01), q(.05), .0265, .024, f'main{s}', .01).ell(q(.066), .030, f'main{s}', .02)
        for i, b in enumerate((-.024, -.008, .008, .024)):
            f.cone(q(.075, b), q(.112 - abs(i - 1.4) * .005, b * 1.12, .006 * x), .0118, .0100, f'main{s}', .008)
        f.cone(q(.052, .022), q(.082, .046), .0125, .0105, f'main{s}', .012)
        c = q(.05); seg(f, 5, c - .095, c + .095, .003, .02, 3)
    # écharpe : deux tours souples
    f = Forme()
    for z, R, r, t in ((.690, .078, .0290, .10), (.722, .073, .0265, -.14)):
        def tour(P, z=z, R=R, r=r, t=t):
            an = np.arctan2(P[..., 1], P[..., 0]); q = np.sqrt(P[..., 0] ** 2 + (P[..., 1] * .94) ** 2) - R - .008 * np.sin(2 * an + 5 * t)
            return (np.sqrt(q ** 2 + ((P[..., 2] - z - t * P[..., 0] - .10 * P[..., 1]) * .92) ** 2) - r - .0022 * np.sin(9 * an + 40 * P[..., 2])) * .9
        f.plus(tour, 'cou', .008)
    f.ell((.045, .085, .702), (.030, .030, .034), 'cou', .012)
    seg(f, 6, (-.14, -.14, .63), (.14, .14, .79), .0035)
    return out


def _echarpe():
    """Pan d'écharpe : ruban épais."""
    nu, nv = 56, 12; L = .52
    u = np.linspace(0, 1, nu); v = np.linspace(-1, 1, nv)
    U, Vv = np.meshgrid(u, v, indexing='ij')
    lar = .030 + .020 * ss(U, 0, .25)
    X = .045 + Vv * lar; Y = .085 + L * U; ep = .0065 * np.sqrt(np.clip(1 - Vv ** 6, .02, 1))
    Z = .700 + .004 * np.sin(Vv * 7)
    h = np.stack([X, Y, Z + ep], -1).reshape(-1, 3); b = np.stack([X, Y, Z - ep], -1).reshape(-1, 3)
    I = np.arange(nu * nv).reshape(nu, nv); Q = lambda A, B, C, D: np.stack([A, B, C, D], -1).reshape(-1, 4)
    F = [Q(I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:])]; N_ = nu * nv; J = I + N_; F.append(Q(J[:-1, :-1], J[:-1, 1:], J[1:, 1:], J[1:, :-1]))
    F.append(Q(I[:-1, 0], J[:-1, 0], J[1:, 0], I[1:, 0])); F.append(Q(I[:-1, -1], I[1:, -1], J[1:, -1], J[:-1, -1])); F.append(Q(I[-1, :-1], J[-1, :-1], J[-1, 1:], I[-1, 1:])); 
    V = np.concatenate([h, b]); F = np.concatenate(F); W = {}
    y = (V[:, 1] - .085) / .085
    for i in range(6):
        W[f'ech{i}'] = np.clip(1 - abs(y - i - .5), 0, 1) if 0 < i < 5 else (np.clip(1.5 - y, 0, 1) if i == 0 else np.clip(y - 4.5, 0, 1))
    W['ech5'] = np.clip(y - 4.5, 0, 1); s = sum(W.values()); W = {k: w / s for k, w in W.items()}
    return V, F, W


# ───────── Cheveux ─────────
def _cheveux():
    rng = np.random.default_rng(5)
    r0 = np.array([.186, .191, .201])
    pole = np.array([0, .30, 1.]); pole /= np.linalg.norm(pole)
    ex = np.array([1., 0, 0]); ey = np.cross(pole, ex)
    MECHES, NP = 620, 16
    courbes, rayons = [], []
    for m in range(MECHES):
        # azimut 0 = visage (-Y) ; ±180 = nuque
        az = np.radians(rng.uniform(-180, 180)); a = abs(np.degrees(az))
        couche = rng.random()
        po0 = np.radians(rng.uniform(2, 60) if a < 45 else rng.uniform(3, 88) if a < 100 else rng.uniform(3, 104))
        if a < 45: po0 = min(po0, np.radians(56))
        # altitude finale de la mèche
        f_ = ss(a, 40, 62)
        zf = (1 - f_) * (.962 + .024 * rng.random() - .00012 * (np.degrees(az) + 10)) + f_ * (.742 + .040 * rng.random() - .030 * ss(a, 90, 160) + .03 * (1 - ss(a, 55, 85)))
        zf += .06 * (1 - couche) * (a > 60) * rng.random()
        ep = .004 + .026 * couche + .006 * rng.random()
        n = NP; s = np.linspace(0, 1, n)
        balai = np.radians(20 + 8 * rng.random()) * (1 - ss(a, 40, 80)) * (1 if np.degrees(az) > -20 else -.45)   # raie sur le côté
        pts = np.zeros((n, 3)); po1 = np.radians(170)
        pol = np.linspace(po0, po1, 90); q = []
        for k, p in enumerate(pol):
            t = (p - po0) / (po1 - po0)
            aa = az + balai * ss(t, 0, .55)
            d = np.sin(p) * (np.cos(aa) * -ey * -1 * -1 + np.sin(aa) * ex) + np.cos(p) * pole
            lift = ep * ss(t, 0, .10) + .003
            P = CT + d * r0 * (1 + 0) + d * lift
            q.append(P)
        q = np.array(q)
        # sous l'équateur : la mèche tombe droit au lieu d'épouser le menton
        rad = np.linalg.norm(q[:, :2] - CT[:2], axis=1); km = np.argmax(rad)
        bas = np.arange(len(q)) > km
        if bas.any():
            dz = q[km, 2] - q[bas, 2]
            u = (q[km, :2] - CT[:2]) / rad[km]
            rr = rad[km] - .10 * dz - .9 * np.clip(dz - .07, 0, None) ** 2 + .004
            q[bas, :2] = CT[:2] + u * rr[:, None]
        k = np.argmax(q[:, 2] < zf) if (q[:, 2] < zf).any() else len(q) - 1
        k = max(k, 6); q = q[:k + 1]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
        if L[-1] < .02: continue
        g = np.stack([np.interp(s * L[-1], L, q[:, i]) for i in range(3)], 1)
        # pointe légèrement recourbée
        rayon = (g[-1, :2] - CT[:2]) / np.linalg.norm(g[-1, :2] - CT[:2])
        courbe = rng.normal(.004, .010) * L[-1] / .25
        g[:, :2] += rayon * (courbe * ss(s, .55, 1) ** 2)[:, None]
        tan = np.gradient(g, axis=0); tan /= np.linalg.norm(tan, axis=1, keepdims=True)
        nor = g - CT; nor -= (nor * tan).sum(1, keepdims=True) * tan; nor /= np.linalg.norm(nor, axis=1, keepdims=True)
        cot = np.cross(tan, nor)
        ns = 26; lg = rng.uniform(.011, .019)
        ph = rng.uniform(0, 6.28); am = rng.uniform(.0015, .004)
        for j in range(ns):
            u1, u2 = rng.normal(0, .52), rng.normal(0, .30)
            ser = 1 - .72 * ss(s, .25, 1.)
            lng = 1 - rng.random() ** 2 * .22
            c = g * 1.0
            c = c + cot * (u1 * lg * ser + am * np.sin(ph + 6 * s) * s)[:, None] + nor * (np.abs(u2) * lg * .8 * ser)[:, None]
            c = np.stack([np.interp(s * lng, s, c[:, i]) for i in range(3)], 1)
            courbes.append(c); rayons.append(np.interp(s, [0, .1, .6, 1], [.0009, .00105, .00095, .00025]))
    return np.array(courbes, np.float32), np.array(rayons, np.float32)


def noeuds_vent():
    g = bpy.data.node_groups.get('Vent')
    if g: return g
    g = bpy.data.node_groups.new('Vent', 'GeometryNodeTree'); g.is_modifier = True
    g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    N = Noeuds(g); E = N.new('NodeGroupInput'); O = N.new('NodeGroupOutput')
    vent = N.new('ShaderNodeCombineXYZ'); vent.name = 'VENT'                       # vent dans le repère de la tête (m)
    force = N.new('ShaderNodeValue'); force.name = 'TURB'
    phase = N.new('ShaderNodeValue'); phase.name = 'PHASE'
    pos = So(N, N.new('GeometryNodeInputPosition').outputs[0])
    sp = N.new('GeometryNodeSplineParameter'); t = So(N, sp.outputs[0])
    tomb = N.xyz(pos)[2].lisse(.975, .80)                                            # seules les longueurs volent
    ph = So(N, phase.outputs[0])
    b = N.new('ShaderNodeTexNoise'); b.inputs['Scale'].default_value = 7.; b.inputs['Detail'].default_value = 1.
    N.lier(N.vmath('ADD', pos, N.vec(ph * .2, ph * -.45, ph * .12)), b.inputs['Vector'])
    turb = N.vmath('SUBTRACT', So(N, b.outputs[1]), (.5, .5, .5))
    dep = N.vmath('ADD', So(N, vent.outputs[0]), N.ech(turb, So(N, force.outputs[0])))
    dep = N.ech(dep, t * t * (tomb * .94 + .06))
    # repousser hors du crâne
    p2 = N.vmath('ADD', pos, dep)
    q = N.vmath('DIVIDE', N.vmath('SUBTRACT', p2, tuple(CT)), (.186, .191, .203))
    lg = N.vmath('LENGTH', q)
    lg0 = N.vmath('LENGTH', N.vmath('DIVIDE', N.vmath('SUBTRACT', pos, tuple(CT)), (.186, .191, .203)))
    p3 = N.vmath('ADD', N.ech(N.vmath('SUBTRACT', p2, tuple(CT)), (lg0.min(1.25) / lg).max(1.)), tuple(CT))
    sp_ = N.new('GeometryNodeSetPosition'); g.links.new(E.outputs[0], sp_.inputs[0]); N.lier(p3, sp_.inputs['Position'])
    g.links.new(sp_.outputs[0], O.inputs[0])
    return g


def mat_peau(N):
    P = N.attr('repos'); x, y, z = N.xyz(P); inter = N.attr('inter', 'Fac'); lev = N.attr('levres', 'Fac')
    peau = N.mix(N.bruit(P, 14., 3.).lisse(.3, .7) * .35, hexa('#f3b48e'), hexa('#e99f7c'))
    A = N.vmath('ABSOLUTE', P)
    joue = 1. - N.vmath('DISTANCE', A, (.105, -.0, .835)).lisse(.0, .078) if False else 1. - N.vmath('LENGTH', N.vec(N.xyz(A)[0] - .100, (y + .165) * .6, z - .836)).lisse(.008, .062)
    nez = 1. - N.vmath('DISTANCE', P, (0, -.212, .858)).lisse(.008, .034)
    c = N.mix(joue * .62 + nez * .38, peau, hexa('#e8604f'))
    # quelques taches de rousseur
    tr = N.voronoi(N.vec(x, z, 0.), 105., 'F1', 'Distance').lisse(.24, .16) * (1. - N.vec(0, 0, 0).n.vmath('LENGTH', N.vec(N.xyz(A)[0] - .055, 0., z - .856)).lisse(.012, .040)) * (-y).lisse(.12, .16)
    c = N.mix(tr * .38, c, hexa('#a5542f'))
    c = N.mix(lev * .75, c, hexa('#cf5f55')); c = N.mix(inter, c, hexa('#7c2023'))
    # cuir chevelu
    front = z - (y + .19) * -.55
    ch = (z + y * .72).lisse(.868, .885)
    c = N.mix(ch, c, tuple(v * .55 for v in couleur_cheveux()))
    n = N.new('ShaderNodeBsdfPrincipled')
    for k, v in {'Base Color': c, 'Roughness': .48, 'Subsurface Weight': .30 * (1. - ch) * (1. - inter), 'Subsurface Scale': .012, 'Specular IOR Level': .35,
                 'Normal': N.bosse(N.bruit(P, 260., 2.), .05, .001)}.items(): N.lier(v, n.inputs[k])
    n.inputs['Subsurface Radius'].default_value = (1., .42, .25)
    return So(N, n.outputs[0])


def tissu(c1, c2, ech=520., rayures=None):
    def f(N):
        P = N.attr('repos'); x, y, z = N.xyz(P)
        tr = ((x * ech).sin() * (z * ech).sin()) + ((y * ech).sin() * .5)
        gr = N.bruit(P, 24., 4.)
        c = N.mix(gr.lisse(.3, .7), c1, c2)
        if rayures:
            axe, freq, coul, seuil = rayures; b = {'x': x, 'y': y, 'z': z}[axe]
            c = N.mix((b * freq).sin().lisse(seuil, seuil + .12), c, coul)
        return N.principled(Base_Color=c, Roughness=.88, Specular=.2, Sheen_Weight=.35, Sheen_Roughness=.4, Normal=N.bosse(tr * .5 + gr * 2., .35, .003))
    return f


def tunique(N):
    P = N.attr('repos'); x, y, z = N.xyz(P); c1, c2 = hexa('#efe0bf'), hexa('#e3cfa4')
    gr = N.bruit(P, 24., 4.); c = N.mix(gr.lisse(.3, .7), c1, c2)
    ourlet = z.lisse(.352, .348) * z.lisse(.334, .338); man = N.vmath('LENGTH', N.vec(N.xyz(N.vmath('ABSOLUTE', P))[0] - .262, y, z - .508)).lisse(.055, .050) * N.xyz(N.vmath('ABSOLUTE', P))[0].lisse(.235, .238)
    c = N.mix((ourlet + man).sat(), c, hexa('#2f62a8'))
    tr = ((x * 520.).sin() * (z * 520.).sin()) + ((y * 520.).sin() * .5)
    plis = N.bruit(N.ech(P, (1., 1., .35)), 26., 2.)
    return N.principled(Base_Color=c, Roughness=.86, Specular=.2, Sheen_Weight=.35, Sheen_Roughness=.4, Normal=N.bosse(tr * .25 + plis * 6., .5, .003))


def cuir(N):
    P = N.attr('repos'); g = N.bruit(P, 60., 4.)
    return N.principled(Base_Color=N.mix(N.bruit(P, 11., 3.).lisse(.3, .7), hexa('#6b3d1f'), hexa('#4a2813')), Roughness=.48, Normal=N.bosse(g, .3, .002))


def mat_cheveux(N):
    c = couleur_cheveux(); al = So(N, N.new('ShaderNodeHairInfo').outputs['Random']); it = So(N, N.new('ShaderNodeHairInfo').outputs['Intercept'])
    col = N.mix(al, tuple(v * .72 for v in c), tuple(min(1, v * 1.45 + .012) for v in c))
    col = N.mix(it.lisse(.35, 1.) * .5, col, tuple(min(1, v * 1.9 + .02) for v in c))
    return N.principled(Base_Color=col, Roughness=.42, Specular=.55, Anisotropic=.6, Sheen_Weight=.15)


class Garcon:
    def __init__(s, coll=None):
        sk = s.sk = Squelette('Garcon', OS, coll); un = lambda V, o: {o: np.ones(len(V))}
        t = en_cache('garcon_tete', _tete); V = t['V']
        peau = materiau('G_peau', mat_peau)
        ob = maillage('G_tete', V, t['F'], [peau], dict(repos=V, inter=t['inter'], levres=t['levres']), t['W'], sk.ob, coll=coll)
        ob.shape_key_add(name='Base'); k = ob.shape_key_add(name='bouche'); k.data.foreach_set('co', (V + fermeture(V, 1)).astype(np.float32).ravel()); s.tete = ob
        mats = [materiau('G_tunique', tunique), materiau('G_cuir', cuir), materiau('G_laiton', lambda N: N.principled(Base_Color=hexa('#d9a441'), Metallic=1., Roughness=.3)),
                materiau('G_pantalon', tissu(hexa('#3d567f'), hexa('#314669'))), materiau('G_fourrure', tissu(hexa('#ead9bb'), hexa('#c9b08a'), 200.)), peau,
                materiau('G_echarpe', tissu(hexa('#e2502c'), hexa('#cb3f22'), 330.))]
        for i, (V, F, W, m) in enumerate(en_cache('garcon_habits', _vetements)):
            Z = np.zeros(len(V)); rp = V if m != 5 else V * (.0, .0, .0) + np.array([0, .02, .80]) + V * .2 * (1, .0, .0)
            maillage(f'G_h{i}', V, F, [mats[m]], dict(repos=rp, inter=Z, levres=Z), W, sk.ob, coll=coll)
        V, F, W = _echarpe(); maillage('G_pan', V, oriente4(V, F), [mats[6]], dict(repos=V), W, sk.ob, coll=coll)
        noir = materiau('G_monture', simple(hexa('#3a1d12'), .25, 0, Coat_Weight=.6))
        verre = materiau('G_verre', mat_verre)
        for sd, x in (('G', 1), ('D', -1)):
            c = OEIL[sd]; ax = np.array([-x * .03, -1, .0]); ax /= np.linalg.norm(ax)
            V, F = sphere(c, RO); maillage(f'G_oeil{sd}', V, F, [materiau('G_iris' + sd, mat_oeil(ax, c, hexa('#7a4a1c'), hexa('#2a1408'), hexa('#d09040'), .36, .72))], dict(repos=V), un(V, f'oeil{sd}'), sk.ob, coll=coll)
            V, F = sphere((0, 0, 0), RO + .0022, 40, 18, (0, 88)); V = V + c
            maillage(f'G_paup{sd}', V, F, [materiau('G_paup', simple(hexa('#e6a07c'), .5, .2))], dict(repos=V * 0 + (0, .02, .80), inter=np.zeros(len(V)), levres=np.zeros(len(V))), un(V, f'paup{sd}'), sk.ob, coll=coll)
            for j, (q, r) in enumerate((((.20 , -.80, .42), .0085), ((-.24, -.90, -.26), .0042))):
                w = np.array(q); w /= np.linalg.norm(w); o = c + w * (RO + .0003); V, F = sphere(o, r, 18, 10); V = V - np.outer((V - o) @ w, w) * .85
                maillage(f'G_reflet{sd}{j}', V, F, [materiau('Reflet', lambda N: N.shader('Emission', Color=(1, .97, .9, 1), Strength=1.6), brume=False)], None, un(V, 'tete'), sk.ob, coll=coll)
            # cils : fin liseré sombre au bord haut
            an = np.radians(np.linspace(12, 168, 26)); C = np.stack([c[0] + x * .002 + .0432 * np.cos(an), c[1] - np.sqrt(np.clip(.0535 ** 2 - (.0432 * np.cos(an)) ** 2 - (.0408 * np.sin(an)) ** 2, 0, 1)) - .0005, c[2] + .001 + .0408 * np.sin(an)], 1)
            V, F = tube(C, .0013 + .0012 * np.sin(np.linspace(0, np.pi, 26))); maillage(f'G_cils{sd}', V, F, [noir], None, un(V, 'tete'), sk.ob, coll=coll)
            # sourcils
            f = Forme(); pts = [(x * .036, -.1905, .961), (x * .060, -.1865, .9715), (x * .086, -.1735, .972), (x * .110, -.1535, .962)]; rr = [.0062, .0072, .0064, .0035]
            for i in range(3): f.cone(pts[i], pts[i + 1], rr[i], rr[i + 1], 'a', .004)
            V, F = f.maille((min(x * .02, x * .125), -.21, .94), (max(x * .02, x * .125), -.13, .99), .0018, 3)
            maillage(f'G_sourcil{sd}', V, oriente(V, F), [materiau('G_sourcils', lambda N: N.principled(Base_Color=tuple(v * .8 for v in couleur_cheveux()), Roughness=.7, Normal=N.bosse(N.bruit(N.ech(N.coord('Object'), (1., 1., 6.)), 160., 2.), .6, .002)))], None, un(V, f'sourcil{sd}'), sk.ob, coll=coll)
            # lunettes rondes : cercle, verre, branche
            l = LUN[sd]; inc = rot(4, 0, x * 7); an = np.linspace(0, 2 * np.pi, 65)[:-1]; R = .0595
            C = l + (np.stack([R * np.cos(an), 0 * an, R * np.sin(an)], 1)) @ inc.T
            V, F = tube(C, np.full(64, .0043), ferme=True); maillage(f'G_cercle{sd}', V, F, [noir], None, un(V, 'tete'), sk.ob, coll=coll)
            rr_ = np.linspace(0, R - .001, 10); an2 = np.linspace(0, 2 * np.pi, 48, endpoint=False)
            P = np.stack([np.outer(rr_, np.cos(an2)), -.005 * (1 - (rr_ / R) ** 2)[:, None] * np.ones(48), np.outer(rr_, np.sin(an2))], -1).reshape(-1, 3) @ inc.T + l
            I = np.arange(480).reshape(10, 48); J = np.roll(I, -1, 1); maillage(f'G_verre{sd}', P, np.stack([I[:-1], J[:-1], J[1:], I[1:]], -1).reshape(-1, 4), [verre], None, un(P, 'tete'), sk.ob, coll=coll)
            dep = l + inc @ np.array([x * R, 0, .008])
            C = np.array([dep, dep + (x * .012, .014, .001), (x * .176, -.120, .905), (x * .193, -.03, .908), (x * .190, .045, .900)]); u = np.linspace(0, 4, 24); C = np.stack([np.interp(u, range(5), C[:, i]) for i in range(3)], 1)
            V, F = tube(C, np.full(24, .0034)); maillage(f'G_branche{sd}', V, F, [noir], None, un(V, 'tete'), sk.ob, coll=coll)
        # pont posé sur le nez
        a = LUN['G'] + np.array([-.058, .007, .010]); b = a * (-1, 1, 1); u = np.linspace(0, 1, 15)[:, None]; C = a + (b - a) * u; C[:, 2] += .006 * np.sin(np.pi * u[:, 0]); C[:, 1] -= .006 * np.sin(np.pi * u[:, 0])
        V, F = tube(C, np.full(15, .0042)); maillage('G_pont', V, F, [noir], None, un(V, 'tete'), sk.ob, coll=coll)
        # dents et langue
        f = Forme().plus(lambda P: np.maximum(np.maximum(np.abs(np.sqrt(P[..., 0] ** 2 + (P[..., 1] + .135) ** 2) - .043) - .004, np.abs(P[..., 2] - BZ - .0005 - 3.4 * P[..., 0] ** 2) - .0062), P[..., 1] + .148), 'a')
        V, F = f.maille((-.05, -.19, .775), (.05, -.14, .82), .0016, 3); maillage('G_dents', V, oriente(V, F), [materiau('G_dent', simple((.88, .85, .78), .25, .1))], None, un(V, 'tete'), sk.ob, coll=coll)
        f = Forme().ell((0, -.150, .7765), (.027, .024, .0085), 'a'); V, F = f.maille((-.04, -.19, .76), (.04, -.11, .795), .002, 2); lg = maillage('G_langue', V, oriente(V, F), [materiau('G_langue', simple(hexa('#d8636a'), .35, .2))], None, un(V, 'tete'), sk.ob, coll=coll)
        lg.shape_key_add(name='Base'); k = lg.shape_key_add(name='bouche'); k.data.foreach_set('co', (V + (0, .012, .002)).astype(np.float32).ravel()); s.langue = lg
        # cheveux
        C, R = en_cache('garcon_cheveux', _cheveux); n, p, _ = C.shape
        cu = bpy.data.hair_curves.new('G_cheveux'); cu.add_curves([p] * n)
        cu.points.foreach_set('position', C.ravel()); cu.points.foreach_set('radius', R.ravel()); cu.materials.append(materiau('G_chevelure', mat_cheveux))
        s.chev = bpy.data.objects.new('G_cheveux', cu); (coll or bpy.context.scene.collection).objects.link(s.chev)
        s.ng = noeuds_vent(); md = s.chev.modifiers.new('Vent', 'NODES'); md.node_group = s.ng
        s.k_bouche, s.M_tete, s.k_vent = [], [], []

    def bras(s, D_buste, cibles, pole=(0, .6, -1)):
        """Cinématique inverse : rotations épaule/coude pour amener les poignets aux points (monde)."""
        out = {}; inv = np.linalg.inv(D_buste)
        for sd, x in (('G', 1), ('D', -1)):
            if sd not in cibles: continue
            S, E, H = [OS[k + sd][1] for k in ('epaule', 'coude', 'main')]; S, E, H = map(np.array, (S, E, H)); c = (inv @ np.append(cibles[sd], 1))[:3]
            l1, l2 = np.linalg.norm(E - S), np.linalg.norm(H - E); v = c - S; d = min(np.linalg.norm(v), (l1 + l2) * .985); v = v / np.linalg.norm(v)
            a = (l1 ** 2 - l2 ** 2 + d * d) / (2 * d); h = np.sqrt(max(l1 ** 2 - a * a, 1e-9)); p = np.array(pole, float) * (1, 1, 1) + (x * .5, 0, 0); p -= (p @ v) * v; p /= np.linalg.norm(p)
            u1 = (v * a + p * h) / l1; v1 = (v * d - u1 * l1) / l2; n1 = np.cross(u1, v1); n1 /= np.linalg.norm(n1)
            u0, v0 = (E - S) / l1, (H - E) / l2; n0 = np.cross(v0, (0, -1, 0)); n0 /= np.linalg.norm(n0)
            rep = lambda a, n: np.stack([a, (n - (n @ a) * a) / np.linalg.norm(n - (n @ a) * a), np.cross(a, (n - (n @ a) * a) / np.linalg.norm(n - (n @ a) * a))], 1)
            G1 = rep(u1, n1) @ rep(u0, n0).T; G2 = rep(v1, n1) @ rep(v0, n0).T
            out[f'epaule{sd}'] = G1; out[f'coude{sd}'] = G1.T @ G2
        return out

    def pose(s, racine, R=None, regard=(0, 0), clin=0., sourcil=0., bouche=0., vent=(0, 0, 0), turb=.02, phase=0., pan=(-70, 0), onde=0., tphase=0.):
        """R : rotations (degrés ou matrices) par os. bouche : 0 fermée … 1 grand sourire ouvert. vent : dans le repère monde."""
        R = {k: (rot(*v) if np.ndim(v) == 1 else v) for k, v in (R or {}).items()}
        for sd, x in (('G', 1), ('D', -1)):
            R[f'oeil{sd}'] = rot(regard[1], 0, regard[0]); R[f'paup{sd}'] = rot(-31 - 7 * max(0, sourcil) * (1 - clin) + 51 * clin, 0, 0)
            R[f'sourcil{sd}'] = rot(0, x * 7 * sourcil, 0)
        for i in range(6):
            R[f'ech{i}'] = rot((pan[0] if i == 0 else 0) + onde * (.5 + .22 * i) * np.sin(tphase - i * 1.05), onde * .3 * np.sin(tphase * .7 - i * .8), (pan[1] if i == 0 else 0) + onde * .35 * np.sin(tphase * .8 - i * .9 + 1))
        tr = {f'sourcil{sd}': (0, 0, .0075 * sourcil) for sd in 'GD'}
        D = s.sk.pose(R, racine, tr)
        vl = D['tete'][:3, :3].T @ np.asarray(vent, float)
        D['_'] = (bouche, vl, turb, phase)
        return D

    def cle(s, fr, D):
        b, v, t, ph = D['_']; s.k_bouche.append(1 - b); s.M_tete.append(D['tete']); s.k_vent.append((*v, t, ph)); s.sk.cle(fr, D)

    def graver(s):
        s.sk.graver(); fr = s.sk.fr
        for o in (s.tete, s.langue): graver(o.data.shape_keys, fr, [('key_blocks["bouche"].value', np.array(s.k_bouche))])
        graver_objet(s.chev, fr, s.M_tete, s.sk.g)
        A = np.array(s.k_vent)
        graver(s.ng, fr, [(f'nodes["VENT"].inputs[{i}].default_value', A[:, i]) for i in range(3)] + [('nodes["TURB"].outputs[0].default_value', A[:, 3]), ('nodes["PHASE"].outputs[0].default_value', A[:, 4])])


def mat_verre(N):
    f = N.new('ShaderNodeFresnel'); f.inputs[0].default_value = 1.35
    return N.melange(So(N, f.outputs[0]) * .55, N.shader('BsdfTransparent', Color=(.985, .99, .99, 1)), N.shader('BsdfGlossy', Roughness=.03))


def oriente4(V, F):
    T_ = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); return F if (oriente(V, T_) is T_) else F[:, ::-1]


def tube(C, r, ferme=False, m=12):
    C = np.asarray(C, float); an = np.linspace(0, 2 * np.pi, m, endpoint=False)
    tg = (np.roll(C, -1, 0) - np.roll(C, 1, 0)) if ferme else np.gradient(C, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    ref = np.array([0, 1., 0]) if abs(tg[:, 1]).max() < .75 else np.array([0, 0, 1.])
    n1 = np.cross(tg, ref); n1 /= np.linalg.norm(n1, axis=1, keepdims=True); n2 = np.cross(tg, n1)
    P = C[:, None] + np.asarray(r)[:, None, None] * (np.cos(an)[None, :, None] * n1[:, None] + np.sin(an)[None, :, None] * n2[:, None])
    q = len(C); I = np.arange(q * m).reshape(q, m); J = np.roll(I, -1, 1)
    if ferme: I2, J2 = np.roll(I, -1, 0), np.roll(J, -1, 0); F = np.stack([I, I2, J2, J], -1).reshape(-1, 4)
    else: F = np.stack([I[:-1], I[1:], J[1:], J[:-1]], -1).reshape(-1, 4)
    return P.reshape(-1, 3), oriente4(P.reshape(-1, 3), F) if ferme else F
