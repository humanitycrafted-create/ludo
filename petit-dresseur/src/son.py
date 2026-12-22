"""Bande-son 100 % synthétisée : petit orchestre, vent, battements d'ailes, flamme. Aucun fichier extérieur."""
import os, sys, numpy as np
from scipy.signal import butter, sosfilt, fftconvolve, sosfiltfilt
from scipy.io import wavfile
import tomllib
RAC = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CFG = tomllib.load(open(RAC + '/config.toml', 'rb'))
SR = 48000; DUR = float(CFG['duree_secondes']); K = DUR / 30.; N = int(DUR * SR); rng = np.random.default_rng(12); t_ = np.arange(N) / SR
LAT = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
def hz(n):
    m = LAT[n[0]] + (1 if '#' in n else -1 if 'b' in n else 0) + 12 * (int(n[-1]) + 1); return 440 * 2 ** ((m - 69) / 12)
def filtre(x, f, typ='low', o=2): return sosfilt(butter(o, f, typ, fs=SR, output='sos'), x)
def bus(): return np.zeros((2, N + SR * 4))
def pose(b, x, t, g=1., pan=0.):
    i = int(t * K * SR); n = min(len(x), b.shape[1] - i); a = (pan + 1) * np.pi / 4
    if n > 0 and i >= 0: b[0, i:i + n] += x[:n] * g * np.cos(a); b[1, i:i + n] += x[:n] * g * np.sin(a)
def env(n, a, r, courbe=1.):
    e = np.ones(n); A = min(int(a * SR), n // 2); R = min(int(r * SR), n - A); e[:A] = (.5 - .5 * np.cos(np.pi * np.arange(A) / A)) ** courbe; e[n - R:] *= .5 + .5 * np.cos(np.pi * np.arange(R) / R); return e

def cordes(f, d, voix=5, coupe=2200, a=.55, r=1.0):
    n = int((d * K + r) * SR); t = np.arange(n) / SR; s = np.zeros(n)
    for v in range(voix):
        fv = f * (1 + rng.normal(0, .0022)); vib = 1 + .0035 * np.sin(2 * np.pi * rng.uniform(4.8, 5.8) * t + rng.uniform(0, 6)) * np.clip(t / .7, 0, 1); ph = 2 * np.pi * np.cumsum(fv * vib) / SR + rng.uniform(0, 6)
        for h in range(1, 13):
            if f * h < 9000: s += np.sin(h * ph + rng.uniform(0, 6)) / h ** 1.25 * np.exp(-f * h / 8000)
    return filtre(s / voix, coupe) * env(n, a, r)
def flute(f, d, a=.07, r=.22):
    n = int((d * K + r) * SR); t = np.arange(n) / SR; vib = 1 + .006 * np.sin(2 * np.pi * 5.1 * t) * np.clip((t - .18) / .4, 0, 1); ph = 2 * np.pi * np.cumsum(f * vib) / SR
    s = np.sin(ph) + .28 * np.sin(2 * ph) + .10 * np.sin(3 * ph) + .03 * np.sin(4 * ph); so = filtre(rng.normal(0, 1, n), [f * .9, min(f * 2.6, 20000)], 'band') * .10; return (s + so) * env(n, a, r) * (1 + .10 * np.sin(2 * np.pi * 5.1 * t))
def cor(f, d, a=.22, r=.55):
    n = int((d * K + r) * SR); t = np.arange(n) / SR; ph = 2 * np.pi * f * t + .03 * np.sin(2 * np.pi * 4.6 * t); br = np.clip(t / .5, 0, 1); s = sum(np.sin(h * ph) * w * (br ** (h * .22)) for h, w in enumerate((1, .62, .42, .24, .13, .07), 1)); return filtre(s, 1500) * env(n, a, r)
def harpe(f, d=2.2):
    n = int(d * SR); t = np.arange(n) / SR; return sum(np.sin(2 * np.pi * f * h * (1 + .0004 * h * h) * t) * np.exp(-t * (1.7 + 1.1 * h) * (f / 440) ** .35) / h ** 1.35 for h in range(1, 9)) * np.minimum(1, t / .003)
def glock(f, d=2.6):
    n = int(d * SR); t = np.arange(n) / SR; return (np.sin(2 * np.pi * f * t) * np.exp(-t * 2.4) + .35 * np.sin(2 * np.pi * f * 2.756 * t) * np.exp(-t * 6) + .14 * np.sin(2 * np.pi * f * 5.404 * t) * np.exp(-t * 13)) * np.minimum(1, t / .002)
def timbale(f, d=1.8):
    n = int(d * SR); t = np.arange(n) / SR; return (np.sin(2 * np.pi * f * (1 + .06 * np.exp(-t * 22)) * t) * np.exp(-t * 3.0) + .4 * np.sin(2 * np.pi * f * 1.5 * t) * np.exp(-t * 5)) * np.minimum(1, t / .008)

ACC = [(0, 2.5, 'D2 A2 D3 F#3 A3 E4', .55), (2.5, 5, 'G2 D3 B3 D4 A4', .62), (5, 6.6, 'B2 F#3 B3 D4', .42), (6.6, 8.1, 'E2 B2 G3 B3 E4', .42), (8.1, 9.6, 'G2 D3 B3 D4 F#4', .52), (9.6, 11.0, 'A2 E3 A3 D4 E4', .60),
       (11, 11.75, 'A2 E3 A3 C#4 G4', .62), (11.75, 13.55, 'E2 B2 G3 D4 F#4', .40), (13.55, 16, 'D2 A2 D3 A3 D4 F#4 A4', 1.0), (16, 17.7, 'D2 A2 D3 F#3 A3 D4 F#4', .95), (17.7, 19.4, 'B1 F#2 B2 D4 F#4 A4', .92),
       (19.4, 20.8, 'G2 D3 B3 D4 G4', .86), (20.8, 22.2, 'A2 E3 A3 C#4 E4 A4', .92), (22.2, 23.6, 'G2 D3 A3 B3 F#4 B4', .98), (23.6, 25, 'A2 E3 A3 D4 E4 A4', .95), (25, 26.9, 'D2 A2 D3 F#3 A3', .66), (26.9, 27.72, 'E2 B2 G3 B3 D4', .42), (27.72, 30, 'D2 A2 D3 A3 D4 F#4', .80)]
FLU = [(.6, .7, 'A4'), (1.3, .35, 'B4'), (1.65, .85, 'D5'), (2.6, .6, 'E5'), (3.2, .5, 'D5'), (3.7, 1.2, 'B4'), (5.4, .5, 'D5'), (5.9, .5, 'C#5'), (6.4, .9, 'B4'), (8.3, .35, 'B4'), (8.65, .35, 'D5'), (9., .6, 'F#5'), (9.7, .4, 'E5'), (10.1, .8, 'A5'),
       (26.2, .35, 'F#5'), (26.55, .35, 'E5'), (27.95, .35, 'A5'), (28.3, .35, 'F#5'), (28.65, 1.1, 'D6')]
VIO = [(13.6, .75, 'A4'), (14.35, .35, 'D5'), (14.7, 1.2, 'F#5'), (16., .7, 'E5'), (16.7, .35, 'F#5'), (17.05, .7, 'A5'), (17.75, .9, 'F#5'), (18.65, .7, 'D5'), (19.4, .7, 'B4'), (20.1, .35, 'D5'), (20.45, .35, 'G5'), (20.8, .7, 'E5'), (21.5, .7, 'C#5'), (22.2, .7, 'D5'), (22.9, .7, 'F#5'), (23.6, .7, 'A5'), (24.3, .75, 'B5'), (25.05, 1.2, 'A5')]
COR = [(13.55, 1.2, 'D3'), (14.75, 1.1, 'A3'), (16., 1.7, 'F#3'), (17.7, 1.7, 'D3'), (19.4, 1.4, 'G3'), (20.8, 1.4, 'E3'), (22.2, 1.4, 'B3'), (23.6, 1.4, 'A3')]

def musique():
    b, r = bus(), bus()
    for a, z, ns, g in ACC:
        L = ns.split()
        for i, n in enumerate(L): pose(b, cordes(hz(n), z - a, 5, 900 if i < 2 else 2000 + 700 * g, .45 if a not in (13.55,) else .12), a - .06 if a > .1 else a, g * (.075 if i < 2 else .050), -.6 + 1.2 * i / len(L))
    for a, d, n in FLU: pose(b, flute(hz(n), d), a, .072, .15)
    for a, d, n in VIO:
        pose(b, cordes(hz(n), d, 7, 4800, .10, .35), a, .135, -.25); pose(b, flute(hz(n), d), a, .038, .2)
        pose(b, cordes(hz(n) / 2, d, 5, 3000, .12, .35), a, .07, .3)
    for a, d, n in COR: pose(b, cor(hz(n), d), a, .085, .35)
    # harpe : arpèges, glissando au saut
    for a, z, ns, g in ACC:
        L = [n for n in ns.split() if int(n[-1]) >= 2]; p = .25 if 13.5 < a < 25 else .5; L = (L + L[-2:0:-1])
        for k, t in enumerate(np.arange(a, z - .05, p)): pose(b, harpe(hz(L[k % len(L)]) * (2 if 13.5 < a < 25 else 1)), t, .050 * (.7 + .5 * g), .5 * np.sin(k))
    for k, n in enumerate('D4 E4 F#4 A4 B4 D5 E5 F#5 A5 B5 D6 F#6'.split()): pose(b, harpe(hz(n)), 12.98 + k * .05, .035 + .003 * k, -.5 + k * .09)
    for t, n in ((1.65, 'F#6'), (3.3, 'D6'), (13.6, 'D6'), (13.75, 'F#6'), (13.9, 'A6'), (22.2, 'B6'), (22.9, 'F#6'), (23.6, 'A6'), (27.8, 'D6'), (27.95, 'F#6'), (28.1, 'A6'), (28.25, 'D7'), (28.9, 'A6'), (29.2, 'D7')): pose(b, glock(hz(n)), t, .030, .4)
    for t, g in ((11.7, .10), (13.55, .26), (16, .17), (17.7, .12), (19.4, .10), (22.2, .16), (25, .10), (26.05, .12), (27.72, .12)): pose(b, timbale(hz('D2') if t not in (17.7, 19.4) else hz('B1')), t, g)
    n = int(1.7 * SR); cy = filtre(rng.normal(0, 1, n), 5200, 'high') * (np.linspace(0, 1, n) ** 3.2); pose(b, cy, 11.88, .030); n = int(3 * SR); pose(b, filtre(rng.normal(0, 1, n), 5200, 'high') * np.exp(-np.arange(n) / SR * 1.8), 13.56, .034)
    # salle de concert
    m = int(2.6 * SR); tt = np.arange(m) / SR; ir = [filtre(rng.normal(0, 1, m) * np.exp(-tt * 2.5) * np.minimum(1, tt / .02), 5200) for _ in range(2)]
    w = np.stack([fftconvolve(b[c], ir[c] / np.sqrt((ir[c] ** 2).sum()))[:b.shape[1]] for c in (0, 1)]); return b * .80 + w * .42

def battements():
    """Instants où l'aile appuie sur l'air, avec les mêmes formules que l'animation (plans.py)."""
    P = [(14.5, 16, 14.45, .92, 0.), (16, 19.4, 0, .95, 0.), (19.4, 22.2, 0, .98, 1.2), (22.2, 23.2, 0, .92, 2.2), (25, 26.0, 25, 1.35, .4)]; out = []
    for a, z, o, f, d in P:
        for k in range(-2, 60):
            t = o + (np.pi - d + 2 * np.pi * k) / (2 * np.pi * f)
            if a <= t < z: out.append(t)
    return out

def bruitages():
    b = bus(); n = b.shape[1]; tt = np.arange(n) / SR / K
    pts = lambda *p: np.interp(tt, [q[0] for q in p], [q[1] for q in p])
    for c in (0, 1):
        w = rng.normal(0, 1, n); gr = sosfiltfilt(butter(1, .35, 'low', fs=SR, output='sos'), rng.normal(0, 1, n)); gr = 1 + .45 * gr / gr.std()
        g = pts((0, .10), (4, .06), (5, .10), (10, .09), (11.7, .10), (12.3, .30), (13.4, .46), (13.7, .22), (16, .26), (19.4, .20), (22.2, .24), (24.8, .20), (26.2, .05), (30, .03))
        b[c] += filtre(w, [170, 900], 'band', 1) * g * np.clip(gr, .2, 2) * .30; h = pts((0, 0), (11.8, 0), (13.3, .5), (13.7, .1), (16, .2), (25, .12), (26, 0), (30, 0)); b[c] += filtre(w, [900, 3600], 'band', 1) * h * np.clip(gr, .2, 2) * .20
        e = filtre(rng.normal(0, 1, n), [1200, 5200], 'band', 1); b[c] += e * pts((19.3, 0), (19.9, 1), (21.7, 1), (22.3, 0)) * .020 * (1 + .5 * np.sin(2 * np.pi * 1.7 * tt))
    def souffle(d, f0, f1, a):
        m = int(d * SR); x = rng.normal(0, 1, m); u = np.linspace(0, 1, m); y = filtre(x, f0, 'low') * (1 - u) + filtre(x, f1, 'low') * u; return filtre(y, 45, 'high') * np.interp(u, [0, a, 1], [0, 1, 0]) ** 1.5
    for t in battements(): pose(b, souffle(.52, 420, 150, .42), t - .20, .85 if t < 25 else .75, 0); pose(b, souffle(.40, 1500, 500, .40), t - .16, .24, .2)
    pose(b, souffle(.9, 700, 140, .22), 13.42, 1.7); pose(b, timbale(58, .8), 13.6, .16)                     # l'aile claque comme une voile
    for d in (0, .07): pose(b, timbale(62, .35), 26.05 + d, .15)
    # flamme : souffle grave + crépitements
    m = int(1.6 * SR); u = np.arange(m) / SR; e = np.interp(u, [0, .05, .45, .9, 1.6], [0, 1, .8, .25, 0]); fl = (filtre(rng.normal(0, 1, m), 520) * 1.0 + filtre(rng.normal(0, 1, m), [600, 2400], 'band', 1) * .40) * e * (1 + .30 * np.sin(2 * np.pi * 17 * u + 2 * np.sin(2 * np.pi * 5 * u))); pose(b, fl, 27.68, .60)
    for k in range(34): q = int(.012 * SR); pose(b, rng.normal(0, 1, q) * np.exp(-np.arange(q) / SR * 420), 27.8 + rng.gamma(1.6, .45), .035 * rng.random(), rng.uniform(-.5, .5))
    # oiseaux lointains
    for t, f in ((.9, 3300), (1.25, 3700), (2.7, 2900), (4.1, 3500), (6.0, 3200), (25.7, 3400), (26.5, 3000), (29.0, 3600)):
        for k in range(rng.integers(2, 5)): q = int(.085 * SR); v = np.arange(q) / SR; pose(b, np.sin(2 * np.pi * (f * v + 5200 * rng.uniform(.4, 1.2) * v ** 2 * (-1) ** k)) * np.hanning(q), t + k * .13, .018, rng.uniform(-.8, .8))
    # petits roucoulements du dragon
    for t, f0, f1, d in ((6.05, 330, 260, .38), (8.75, 280, 390, .34), (10.35, 320, 470, .30), (14.35, 340, 560, .42), (28.95, 300, 430, .36)):
        q = int(d * SR); u = np.arange(q) / SR; f = f0 + (f1 - f0) * (u / d) ** 1.4; ph = 2 * np.pi * np.cumsum(f * (1 + .02 * np.sin(2 * np.pi * 26 * u))) / SR; x = sum(np.sin(h * ph) * a for h, a in ((1, 1), (2, .45), (3, .16))) * np.hanning(q) ** .7; pose(b, filtre(x, 1800), t, .055)
    return b

if __name__ == '__main__':
    m, s = musique(), bruitages(); m = m + 1.9 * filtre(m, 1500, 'high', 1) - .30 * filtre(m, 150, 'low', 1)      # clarté : doit rester lisible sur un téléphone
    m /= np.abs(m).max(); x = (m * .80 + s * .55)[:, :N]; f = np.ones(N); q = int(.9 * SR); f[-q:] = np.cos(np.linspace(0, np.pi / 2, q)) ** 1.2; q = int(.25 * SR); f[:q] = np.linspace(0, 1, q); x *= f; x = np.tanh(x * 1.05); x = x / np.abs(x).max() * .89
    os.makedirs(RAC + '/sortie', exist_ok=True); wavfile.write(RAC + '/sortie/bande_son.wav', SR, (x.T * 32767).astype(np.int16)); print('son :', x.shape[1] / SR, 's')
