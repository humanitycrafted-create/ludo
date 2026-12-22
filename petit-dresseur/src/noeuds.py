"""Mini-langage pour écrire des matériaux Cycles, et brume volumétrique calculée dans chaque matériau."""
import bpy


class So:
    def __init__(s, n, k): s.n, s.k = n, k
    def _m(s, op, b=None, c=None, clamp=False): return s.n.math(op, s, b, c, clamp)
    def __add__(s, o): return s._m('ADD', o)
    __radd__ = __add__
    def __mul__(s, o): return s._m('MULTIPLY', o)
    __rmul__ = __mul__
    def __sub__(s, o): return s._m('SUBTRACT', o)
    def __rsub__(s, o): return s.n.math('SUBTRACT', o, s)
    def __truediv__(s, o): return s._m('DIVIDE', o)
    def __rtruediv__(s, o): return s.n.math('DIVIDE', o, s)
    def __pow__(s, o): return s._m('POWER', o)
    def __neg__(s): return s._m('MULTIPLY', -1.)
    def abs(s): return s._m('ABSOLUTE')
    def max(s, o): return s._m('MAXIMUM', o)
    def min(s, o): return s._m('MINIMUM', o)
    def sat(s): return s._m('ADD', 0., clamp=True)
    def sqrt(s): return s._m('SQRT')
    def exp(s): return s._m('EXPONENT')
    def sin(s): return s._m('SINE')
    def lisse(s, a, b):
        m = s.n.new('ShaderNodeMapRange'); m.interpolation_type = 'SMOOTHSTEP'
        s.n.lier(s, m.inputs[0]); m.inputs[1].default_value = a; m.inputs[2].default_value = b
        return So(s.n, m.outputs[0])


class Noeuds:
    def __init__(s, tree): s.t = tree
    def new(s, k): return s.t.nodes.new(k)

    def lier(s, v, sock):
        if v is None: return
        if isinstance(v, So): s.t.links.new(v.k, sock)
        else:
            try: sock.default_value = v
            except (TypeError, ValueError):
                sock.default_value = tuple(v) + (1,) if len(v) == 3 else v

    def math(s, op, a, b=None, c=None, clamp=False):
        n = s.new('ShaderNodeMath'); n.operation = op; n.use_clamp = clamp
        for i, v in enumerate((a, b, c)): s.lier(v, n.inputs[i])
        return So(s, n.outputs[0])

    def vmath(s, op, a, b=None, scale=None):
        n = s.new('ShaderNodeVectorMath'); n.operation = op
        s.lier(a, n.inputs[0]); s.lier(b, n.inputs[1])
        if scale is not None: s.lier(scale, n.inputs['Scale'])
        return So(s, n.outputs['Value' if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else 'Vector'])

    def ech(s, v, k):
        return s.vmath('SCALE', v, scale=k) if not isinstance(k, tuple) else s.vmath('MULTIPLY', v, k)

    def xyz(s, v):
        n = s.new('ShaderNodeSeparateXYZ'); s.lier(v, n.inputs[0]); return [So(s, o) for o in n.outputs]

    def vec(s, x, y, z):
        n = s.new('ShaderNodeCombineXYZ')
        for i, v in enumerate((x, y, z)): s.lier(v, n.inputs[i])
        return So(s, n.outputs[0])

    def geo(s, k): return So(s, s.new('ShaderNodeNewGeometry').outputs[k])
    def coord(s, k): return So(s, s.new('ShaderNodeTexCoord').outputs[k])
    def rayon(s, k): return So(s, s.new('ShaderNodeLightPath').outputs[k])
    def objet(s, k): return So(s, s.new('ShaderNodeObjectInfo').outputs[k])

    def attr(s, nom, out='Vector'):
        n = s.new('ShaderNodeAttribute'); n.attribute_name = nom; return So(s, n.outputs[out])

    def bruit(s, v, echelle=1., detail=2., rough=.5, out='Fac', dist=0.):
        n = s.new('ShaderNodeTexNoise'); s.lier(v, n.inputs['Vector'])
        n.inputs['Scale'].default_value = echelle; n.inputs['Detail'].default_value = detail
        n.inputs['Roughness'].default_value = rough; n.inputs['Distortion'].default_value = dist
        return So(s, n.outputs[0 if out == 'Fac' else 1])

    def voronoi(s, v, echelle, feature='F1', out='Distance', alea=1.):
        n = s.new('ShaderNodeTexVoronoi'); n.feature = feature; s.lier(v, n.inputs['Vector'])
        n.inputs['Scale'].default_value = echelle; n.inputs['Randomness'].default_value = alea
        return So(s, n.outputs[out])

    def mix(s, f, a, b, mode='MIX'):
        n = s.new('ShaderNodeMix'); n.data_type = 'RGBA'; n.blend_type = mode
        n.clamp_factor = True
        i = [k for k in n.inputs if k.enabled]
        s.lier(f, i[0])
        for v, k in ((a, i[1]), (b, i[2])):
            s.lier(v if isinstance(v, So) else tuple(v)[:3] + (1,), k)
        return So(s, [o for o in n.outputs if o.enabled][0])

    def rampe(s, f, pts):
        n = s.new('ShaderNodeValToRGB'); s.lier(f, n.inputs[0]); e = n.color_ramp.elements
        while len(e) < len(pts): e.new(.5)
        for q, (p, c) in zip(e, pts): q.position = p; q.color = tuple(c)[:3] + (1,)
        return So(s, n.outputs[0])

    def bosse(s, h, force=.5, dist=.01, normal=None):
        n = s.new('ShaderNodeBump'); n.inputs['Strength'].default_value = force
        n.inputs['Distance'].default_value = dist; s.lier(h, n.inputs['Height'])
        if normal: s.lier(normal, n.inputs['Normal'])
        return So(s, n.outputs[0])

    def shader(s, k, **kw):
        n = s.new("ShaderNode" + k)
        for a, v in kw.items(): s.lier(v, n.inputs[a.replace('_', ' ')])
        return So(s, n.outputs[0])

    def principled(s, **kw):
        kw.setdefault('Roughness', .7)
        if 'Specular' in kw: kw['Specular_IOR_Level'] = kw.pop('Specular')
        if 'SSS' in kw:
            kw['Subsurface_Weight'] = kw.pop('SSS')
        return s.shader('BsdfPrincipled', **kw)

    def melange(s, f, a, b):
        n = s.new('ShaderNodeMixShader'); s.lier(f, n.inputs[0]); s.lier(a, n.inputs[1]); s.lier(b, n.inputs[2])
        return So(s, n.outputs[0])

    def ajoute(s, a, b):
        n = s.new('ShaderNodeAddShader'); s.lier(a, n.inputs[0]); s.lier(b, n.inputs[1]); return So(s, n.outputs[0])


# ───────── Brume : intégrale de densité en altitude + bancs de brume échantillonnés le long du rayon ─────────
BRUME = dict(dens=.012, z0=0., H=8., soleil=(0, 1, .15), froid=(.50, .55, .66), chaud=(1.35, .78, .36),
             bancs=.8, ech=.035, maxi=.97, loin=90., etal=7.5)


def couleur_brume(N, versRayon):
    """versRayon : direction du regard (vers l'horizon)."""
    b = BRUME
    d = N.vmath('DOT_PRODUCT', versRayon, tuple(b['soleil'])).max(0.)
    c = N.mix(d ** b['etal'], b['froid'], b['chaud'])
    return N.mix((d ** 40.) * .75, c, tuple(min(3., x * 1.9) for x in b['chaud']))


def groupe_brume():
    g = bpy.data.node_groups.get('Brume')
    if g: return g
    b = BRUME
    g = bpy.data.node_groups.new('Brume', 'ShaderNodeTree')
    g.interface.new_socket('Shader', in_out='INPUT', socket_type='NodeSocketShader')
    g.interface.new_socket('Shader', in_out='OUTPUT', socket_type='NodeSocketShader')
    N = Noeuds(g)
    E = g.nodes.new('NodeGroupInput'); O = g.nodes.new('NodeGroupOutput')
    P, I, L = N.geo('Position'), N.geo('Incoming'), N.rayon('Ray Length')
    z1 = N.xyz(P)[2]; Iz = N.xyz(I)[2]
    dz = Iz * L + .0007
    a = ((z1 - b['z0']) / -b['H']).min(4.).exp()
    c = ((z1 + dz - b['z0']) / -b['H']).min(4.).exp()
    moy = ((a - c) / dz * b['H']).max(0.)
    prof = moy * L * b['dens']
    if b['bancs'] > 0:
        Lc = L.min(b['loin'])
        som = None
        for f in (.12, .32, .55, .8):
            q = N.vmath('ADD', P, N.ech(I, L - Lc * f))
            v = N.bruit(N.ech(q, (1., 1., 2.6)), b['ech'], 2.5, .55).lisse(.36, .68)
            som = v if som is None else som + v
        prof = prof * (som * (.25 * 2. * b['bancs']) + (1. - b['bancs']))
    fac = (1. - (-prof).exp()).min(b['maxi'])
    fac = fac * (1. - N.rayon('Is Shadow Ray'))
    em = N.shader('Emission', Color=couleur_brume(N, N.ech(I, -1.)), Strength=1.)
    out = N.melange(fac, So(N, E.outputs[0]), em)
    g.links.new(out.k, O.inputs[0])
    return g


def materiau(nom, f, brume=True, deplacement=None):
    """f(N) -> shader. Ajoute la brume à la sortie."""
    m = bpy.data.materials.get(nom)
    if m: return m
    m = bpy.data.materials.new(nom)
    m.use_nodes = True
    t = m.node_tree; t.nodes.clear()
    N = Noeuds(t); s = f(N)
    o = t.nodes.new('ShaderNodeOutputMaterial')
    if brume:
        gn = t.nodes.new('ShaderNodeGroup'); gn.node_tree = groupe_brume()
        t.links.new(s.k, gn.inputs[0]); s = So(N, gn.outputs[0])
        m.cycles.emission_sampling = 'NONE'
    t.links.new(s.k, o.inputs['Surface'])
    return m
