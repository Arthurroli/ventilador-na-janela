"""Le resultados/*.npz e resume: python analise.py  -> tabela + resultados/resumo.json"""
import numpy as np, glob, os, json
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resultados'); V = 4*3*2.6; out = {}
def cross(t, y, lim):
    i = np.argmax(y < lim); return float(t[i]) if (y < lim).any() else None
print('%-15s %5s %6s %6s %5s %5s %6s %6s %6s %6s %6s' % ('caso', 'C60', 'Qef', 'troc/h', 't50', 't63', 't90', 'T60', 'T300', 'Tcama', 'vcama'))
for f in sorted(glob.glob(R+'/*.npz')):
    n = os.path.basename(f)[:-4]; z = np.load(f); r = z['rows']; t = r[:, 0]; C = r[:, 3]
    t2 = min(180, t[-1]); a, b = np.interp([10, t2], t, C); Q = V*np.log(a/b)/(t2-10)
    late = t > .6*t[-1]; at = lambda T, k: float(np.interp(T, t, r[:, k])) if t[-1] >= T-3 else None
    o = dict(C60=at(60, 3), Q=float(Q), ach=float(Q/V*3600), t50=cross(t, C, .5), t63=cross(t, C, .37), t90=cross(t, C, .1), T60=at(60, 1), T300=at(300, 1),
             Tcama=float(r[late, 9].mean()), vcama=float(r[late, 8].mean()), vocc=float(r[late, 11].mean()), desbal=float(abs((r[:, 5]+r[:, 6])[late]).max()), args=json.loads(str(z['args'])))
    out[n] = o; g = lambda k, d=2: '-' if o[k] is None else '%.*f' % (d, o[k])
    print('%-15s %5s %6s %6s %5s %5s %6s %6s %6s %6s %6s' % (n, g('C60'), g('Q', 3), g('ach', 1), g('t50', 0), g('t63', 0), g('t90', 0), g('T60', 1), g('T300', 1), g('Tcama', 1), g('vcama')))
json.dump(out, open(R+'/resumo.json', 'w'), indent=1)
