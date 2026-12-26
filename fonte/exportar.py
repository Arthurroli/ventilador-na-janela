"""Converte resultados em pagina/dados.js (T e velocidade no corte central da janela, series e resumo)."""
import numpy as np, base64, json, os
B = os.path.dirname(os.path.abspath(__file__))+'/../'; b64 = lambda a: base64.b64encode(a.tobytes()).decode()
S = json.load(open(B+'resultados/resumo.json')); D = {}
for o in S.values(): o.pop('args', None)      # nao levar caminhos do PC para a pagina
for n in ['in', 'out', 'out_back50', 'off', 'up30', 'up45', 'up60', 'in_back50', 'out_top']:
    z = np.load(B+f'resultados/{n}.npz'); X, Z, F = z['X'], z['Z'], z['frames'].astype(np.float32)[::2]
    ix = np.where((X > -1.35) & (X < 4.06))[0]; ix = ix[:len(ix)//2*2]; iz = np.where((Z > 0) & (Z < 2.7))[0]; iz = iz[:len(iz)//2*2]
    G = F[:, :, ix][:, :, :, iz]; nt, _, nx, nz = G.shape; r = z['rows']
    T = np.clip((G[:, 0]-24)/8*254, 0, 254).astype(np.uint8); so = z['sol'][np.ix_(ix, iz)]; T[:, so == 1] = 255
    m = G[:, 1:3].reshape(nt, 2, nx//2, 2, nz//2, 2).mean((3, 5)); m = np.clip(np.sign(m)*np.sqrt(abs(m)/6)*127, -127, 127).astype(np.int8)
    k = np.searchsorted(r[:, 0], np.arange(0, 300, 5)); k = k.clip(0, len(r)-1)
    D[n] = dict(nx=nx, nz=nz, nt=nt, x0=float(X[ix[0]]-.025), dt=float(300/nt), T=b64(T), V=b64(m),
                C=[round(float(v), 3) for v in r[k, 3]], Tm=[round(float(v), 2) for v in r[k, 1]], back='back' in n)
open(B+'pagina/dados.js', 'w').write('const D='+json.dumps(D)+';const S='+json.dumps(S)+';')
print(os.path.getsize(B+'pagina/dados.js')/1e6, 'MB')
