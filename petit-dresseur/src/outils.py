import bpy, os, tomllib, hashlib, inspect, pickle
import numpy as np
from mathutils import Matrix, Quaternion, Vector

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(RACINE, 'cache'); os.makedirs(CACHE, exist_ok=True)
CONFIG = tomllib.load(open(os.path.join(RACINE, 'config.toml'), 'rb'))
TEINTES = {'châtain': '#6a4024', 'chatain': '#6a4024', 'blond': '#c99a54', 'brun': '#3b2417', 'noir': '#1b1614', 'roux': '#a8481b'}


def hexa(h):
    h = h.lstrip('#'); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c)


def couleur_cheveux():
    v = CONFIG['couleur_cheveux'].strip().lower()
    if v in TEINTES: return hexa(TEINTES[v])
    if v.startswith('#') and len(v) == 7: return hexa(v)
    raise SystemExit(f"couleur_cheveux inconnue : {v!r}. Choix : {', '.join(TEINTES)} ou un code comme #6b4226")


def en_cache(nom, f):
    """Mémorise un calcul de géométrie ; la clé dépend du code source de f."""
    cle = hashlib.md5(inspect.getsource(f).encode()).hexdigest()[:10]
    p = f'{CACHE}/{nom}_{cle}.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    r = f(); tmp = p + f'.{os.getpid()}'; pickle.dump(r, open(tmp, 'wb')); os.replace(tmp, p); return r


def maillage(nom, V, F, mats=(), attrs=None, poids=None, arma=None, lisse=True, coll=None, mat_idx=None, objet=True):
    V = np.asarray(V, np.float32); F = np.asarray(F, np.int32)
    me = bpy.data.meshes.new(nom)
    me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel())
    k = F.shape[1]
    me.loops.add(F.size); me.loops.foreach_set('vertex_index', F.ravel())
    me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.arange(0, F.size, k, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set('use_smooth', np.full(len(F), lisse))
    for m in mats: me.materials.append(m)
    if mat_idx is not None: me.polygons.foreach_set('material_index', np.asarray(mat_idx, np.int32))
    for n, a in (attrs or {}).items():
        a = np.asarray(a, np.float32)
        if a.ndim == 2:
            me.attributes.new(n, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', a.ravel())
        else:
            me.attributes.new(n, 'FLOAT', 'POINT').data.foreach_set('value', a)
    me.update()
    if not objet: return me
    ob = bpy.data.objects.new(nom, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    if poids:
        for o, w in poids.items():
            g = ob.vertex_groups.new(name=o)
            q = np.round(np.asarray(w), 2)
            for val in np.unique(q):
                if val > 0: g.add(np.nonzero(q == val)[0].tolist(), float(val), 'REPLACE')
        md = ob.modifiers.new('Os', 'ARMATURE'); md.object = arma
    return ob


def oriente(V, F):
    v = V[F]; s = np.einsum('ij,ij->i', v[:, 0], np.cross(v[:, 1], v[:, 2])).sum()
    return F if s > 0 else F[:, ::-1]


def normales(V, F):
    n = np.zeros_like(V); f = V[F]; c = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
    for i in range(3): np.add.at(n, F[:, i], c)
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)


def ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ───────── Squelette : chaque os porte une matrice de déformation D (repos -> pose) ─────────
def T(v): m = np.eye(4); m[:3, 3] = v; return m
def M(R): m = np.eye(4); m[:3, :3] = R; return m


class Squelette:
    def __init__(s, nom, os_, coll=None):
        s.nom, s.os = nom, {k: (p, np.array(h, float)) for k, (p, h) in os_.items()}
        a = bpy.data.armatures.new(nom); ob = bpy.data.objects.new(nom, a)
        (coll or bpy.context.scene.collection).objects.link(ob)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.mode_set(mode='EDIT')
        for k, (p, h) in s.os.items():
            b = a.edit_bones.new(k); b.head = h; b.tail = h + np.array([0, .1, 0]); b.roll = 0
        bpy.ops.object.mode_set(mode='OBJECT')
        ob.hide_render = True
        s.g = 1.; s.ob = ob; s.cles = {k: [] for k in s.os}; s.fr = []

    def pose(s, rots, racine=np.eye(4), trans={}, ech={}):
        D = {}
        for k, (p, h) in s.os.items():
            m = racine if p is None else D[p]
            m = m @ T(h + np.asarray(trans.get(k, (0, 0, 0)))) @ M(rots.get(k, np.eye(3))) @ T(-h)
            D[k] = m
        s.ech = ech
        return D

    def cle(s, fr, D):
        s.fr.append(fr)
        for k, (p, h) in s.os.items():
            loc = (D[k] @ np.append(h, 1))[:3] - h
            R = Matrix((D[k][:3, :3] / s.g).tolist()); q = R.to_quaternion()
            s.cles[k].append((*loc, *q, *(np.array(s.ech.get(k, (1, 1, 1))) * s.g)))

    def graver(s):
        for k, L in s.cles.items():
            A = np.array(L, float)
            for i in range(1, len(A)):
                if A[i, 3:7] @ A[i - 1, 3:7] < 0: A[i, 3:7] *= -1
            s.ob.pose.bones[k].rotation_mode = 'QUATERNION'
            base = f'pose.bones["{k}"].'
            graver(s.ob, s.fr, [(base + 'location', A[:, :3]), (base + 'rotation_quaternion', A[:, 3:7]), (base + 'scale', A[:, 7:])])


def graver(bloc, frames, pistes):
    """Écrit des courbes d'animation (une clé par image)."""
    if bloc.animation_data is None: bloc.animation_data_create()
    if bloc.animation_data.action is None: bloc.animation_data.action = bpy.data.actions.new(bloc.name + '_anim')
    act = bloc.animation_data.action
    for chemin, A in pistes:
        A = np.asarray(A, float)
        if A.ndim == 1: A = A[:, None]
        scal = A.shape[1] == 1
        for i in range(A.shape[1]):
            if np.ptp(A[:, i]) < 1e-9 and len(A) > 1: fr_, col = frames[:1], A[:1, i]
            else: fr_, col = frames, A[:, i]
            fc = act.fcurve_ensure_for_datablock(bloc, chemin, index=0 if scal else i)
            fc.keyframe_points.add(len(fr_))
            fc.keyframe_points.foreach_set('co', np.stack([fr_, col], 1).astype(np.float32).ravel())
            fc.keyframe_points.foreach_set('interpolation', np.full(len(fr_), 1, np.int32))
            fc.update()


def graver_objet(ob, frames, Ms, g=1.):
    ob.scale = (g,) * 3
    ob.rotation_mode = 'QUATERNION'
    L, Q = [], []
    for m in Ms:
        q = Matrix((np.asarray(m)[:3, :3] / g).tolist()).to_quaternion()
        q = np.array(q)
        if Q and q @ Q[-1] < 0: q = -q
        Q.append(q); L.append(np.asarray(m)[:3, 3])
    graver(ob, frames, [('location', np.array(L)), ('rotation_quaternion', np.array(Q))])
