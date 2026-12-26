"""CFD 3D (LES simplificada, ar incompressivel + empuxo de Boussinesq) de um quarto com porta
fechada, uma janela e um ventilador. Malha MAC, volumes finitos TVD, projecao com gradiente conjugado.
Roda na GPU com NVIDIA Warp.  Uso: python sim.py CASO [--dx 0.05] [--Q 0.5] [--T 600]
x<0 = rua, x>0 = quarto, z = altura. u,v,w ficam nas faces de menor indice de cada celula."""
import argparse, json, time, os
import numpy as np, warp as wp
P = argparse.ArgumentParser()
P.add_argument('caso', choices=['off', 'in', 'out', 'out_back', 'in_back', 'out_top', 'in_top', 'in_up'])
P.add_argument('--dx', type=float, default=.05); P.add_argument('--Q', type=float, default=.5)
P.add_argument('--T', type=float, default=600.); P.add_argument('--vao', type=float, default=.6)
P.add_argument('--back', type=float, default=.5); P.add_argument('--iters', type=int, default=5)
P.add_argument('--Tout', type=float, default=24.); P.add_argument('--iso', action='store_true', help='sem empuxo')
P.add_argument('--ang', type=float, default=45., help='graus para cima (caso in_up)'); P.add_argument('--cfl', type=float, default=.6); P.add_argument('--nome', default=''); P.add_argument('--every', type=float, default=1.)
P.add_argument('--out', default=os.path.join(os.path.dirname(__file__), '..', 'resultados'))
A = P.parse_args(); wp.config.quiet = True; wp.init(); dev = 'cuda:0'
h = A.dx; Lx, Ly, Lz = 4., 3., 2.6; TIN, TOUT, TW = 32., A.Tout, 32.
r = lambda v: int(round(v/h))
xo, wt, yo, zo = r(2.), max(r(.15), 2), r(.5), r(.6)            # rua, parede, folga lateral, folga acima
nx, ny, nz = xo+wt+r(Lx)+1, r(Ly)+2*yo+1, r(Lz)+zo+2             # +1: parede do fundo / piso
X = (np.arange(nx)+.5-xo-wt)*h; Y = (np.arange(ny)+.5-yo)*h; Z = (np.arange(nz)-.5)*h
sol = np.zeros((nx, ny, nz), np.int32); sol[:, :, 0] = 1       # piso
xx, yy, zz = np.meshgrid(X, Y, Z, indexing='ij')
room = (xx > 0) & (xx < Lx) & (yy > 0) & (yy < Ly) & (zz > 0) & (zz < Lz)
sol[(xx > -wt*h) & ~room] = 1
gh = np.zeros_like(sol, bool); gh[:, -1] = gh[:, :, -1] = True; sol[gh] = 0
sill, H, W = 1.1, 1., A.vao
win = (xx <= 0) & (xx > -wt*h) & (abs(yy-Ly/2) < W/2) & (zz > sill) & (zz < sill+H)
sol[win] = 0
# ventilador: disco de 40 cm, espessura de 2 celulas
D = .40; zc = sill+.05+D/2
if A.caso.endswith('top'): zc = sill+H-.05-D/2
xf = -wt*h/2 if not A.caso.endswith('back') else A.back
disc = ((yy-Ly/2)**2+(zz-zc)**2 < (D/2)**2)
i0 = int(np.argmin(abs((np.arange(nx)-xo-wt)*h-xf)))
fan = np.zeros((nx, ny, nz), np.int32)
if A.caso != 'off': fan[i0] = disc[i0]
cth, sth = 1., 0.; lado_f = np.indices(sol.shape)[0] >= i0
if A.caso == 'in_up':      # disco inclinado em escada: bit 1 = face x (u imposto), bit 2 = face z (w imposto)
    cth, sth = np.cos(np.radians(A.ang)), np.sin(np.radians(A.ang)); fan[:] = 0
    xc = (i0-xo-wt)*h; phi = lambda x, z: (x-xc)*cth+(z-zc)*sth; lado_f = phi(xx, zz) > 1e-6
    den = lambda x, z: (x-xc)**2+(yy-Ly/2)**2+(z-zc)**2 < (D/2)**2
    fan[1:] |= np.where((lado_f[1:] & ~lado_f[:-1]) & den(xx-h/2, zz)[1:], 1, 0)
    fan[:, :, 1:] |= np.where((lado_f[:, :, 1:] & ~lado_f[:, :, :-1]) & den(xx, zz-h/2)[:, :, 1:], 2, 0)
    fan[sol == 1] = 0
area = float(((fan & 1).sum()*cth+(fan & 2).sum()/2*sth)*h*h)
sgn = 1. if A.caso.startswith('in') else -1.
Ut = 0. if A.caso == 'off' else sgn*A.Q/area
solw = wp.array(sol, dtype=wp.int32, device=dev); fanw = wp.array(fan, dtype=wp.int32, device=dev)
rw = wp.array(room.astype(np.int32), dtype=wp.int32, device=dev)
F = lambda a=None: wp.zeros((nx, ny, nz), dtype=float, device=dev) if a is None else wp.array(a.astype(np.float32), dtype=float, device=dev)
rng = np.random.default_rng(1)
u, v, w, un, vn, wn = [F() for _ in range(6)]
T = F(np.where(xx > -wt*h/2, TIN, TOUT)+0.02*rng.standard_normal(xx.shape)); Tn = F()
kz = [int(np.argmin(abs(Z-a))) for a in (.3, 1.3, 2.3)]
c = F(np.where(xx > -wt*h/2, 1., 0.)); cn = F()                 # c = fracao de ar original do quarto
p, nut, rr, d, q = [F() for _ in range(5)]
N = wp.vec3i(nx, ny, nz)
I3 = wp.array3d(dtype=wp.int32); F3 = wp.array3d(dtype=float)

@wp.func
def g(a: F3, i: int, j: int, k: int, N: wp.vec3i):
    return a[wp.clamp(i, 0, N[0]-1), wp.clamp(j, 0, N[1]-1), wp.clamp(k, 0, N[2]-1)]
@wp.func
def s(a: I3, i: int, j: int, k: int, N: wp.vec3i):
    # fora do dominio = aberto (rua)
    if i < 0 or j < 0 or k >= N[2] or j >= N[1]: return 0
    if i >= N[0] or k < 0: return 1
    return a[i, j, k]
@wp.func
def ghost(j: int, k: int, N: wp.vec3i):
    return j >= N[1]-1 or k >= N[2]-1
@wp.func
def flux(vel: float, a: float, b: float, cc: float, dd: float, cr: float):
    # a,b | cc,dd : valores em torno da face entre b e cc. Lax-Wendroff TVD (van Leer)
    up = b; de = cc-b; du = b-a
    if vel < 0.0:
        up = cc; du = dd-cc
    phi = 0.0
    if de*du > 0.0: phi = 2.0*du/(de+du)
    return vel*(up+wp.sign(vel)*0.5*phi*(1.0-wp.abs(vel)*cr)*de)
@wp.func
def off(ax: int, n: int):
    return wp.vec3i(wp.where(ax == 0, n, 0), wp.where(ax == 1, n, 0), wp.where(ax == 2, n, 0))
@wp.func
def ga(a: F3, i: int, j: int, k: int, o: wp.vec3i, N: wp.vec3i):
    return g(a, i+o[0], j+o[1], k+o[2], N)

@wp.kernel
def visc(u: F3, v: F3, w: F3, sol: I3, nut: F3, N: wp.vec3i, h: float):
    i, j, k = wp.tid()
    if sol[i, j, k] == 1:
        nut[i, j, k] = 0.0; return
    ux = (g(u,i+1,j,k,N)-u[i,j,k])/h; vy = (g(v,i,j+1,k,N)-v[i,j,k])/h; wz = (g(w,i,j,k+1,N)-w[i,j,k])/h
    uy = (g(u,i,j+1,k,N)+g(u,i+1,j+1,k,N)-g(u,i,j-1,k,N)-g(u,i+1,j-1,k,N))/(4.0*h)
    uz = (g(u,i,j,k+1,N)+g(u,i+1,j,k+1,N)-g(u,i,j,k-1,N)-g(u,i+1,j,k-1,N))/(4.0*h)
    vx = (g(v,i+1,j,k,N)+g(v,i+1,j+1,k,N)-g(v,i-1,j,k,N)-g(v,i-1,j+1,k,N))/(4.0*h)
    vz = (g(v,i,j,k+1,N)+g(v,i,j+1,k+1,N)-g(v,i,j,k-1,N)-g(v,i,j+1,k-1,N))/(4.0*h)
    wx = (g(w,i+1,j,k,N)+g(w,i+1,j,k+1,N)-g(w,i-1,j,k,N)-g(w,i-1,j,k+1,N))/(4.0*h)
    wy = (g(w,i,j+1,k,N)+g(w,i,j+1,k+1,N)-g(w,i,j-1,k,N)-g(w,i,j-1,k+1,N))/(4.0*h)
    S2 = 2.0*(ux*ux+vy*vy+wz*wz)+(uy+vx)*(uy+vx)+(uz+wx)*(uz+wx)+(vz+wy)*(vz+wy)
    nut[i, j, k] = 1.6e-5+(0.14*h)*(0.14*h)*wp.sqrt(S2)

@wp.kernel
def momentum(ax: int, a: F3, u: F3, v: F3, w: F3, T: F3, nut: F3, sol: I3, fan: I3, an: F3,
             N: wp.vec3i, h: float, dt: float, Ut: float, buoy: float, Tref: float, iext: int, Wt: float):
    i, j, k = wp.tid(); e = off(ax, 1)
    if ghost(j, k, N) and not (ax == 1 and j == N[1]-1 and k < N[2]-1) and not (ax == 2 and k == N[2]-1 and j < N[1]-1):
        an[i, j, k] = a[i, wp.min(j, N[1]-2), wp.min(k, N[2]-2)]; return      # gradiente zero na rua
    if sol[i, j, k] == 1 or s(sol, i-e[0], j-e[1], k-e[2], N) == 1:
        an[i, j, k] = 0.0; return
    cr = dt/h; r = 0.0; a0 = a[i, j, k]
    for m in range(3):
        o = off(m, 1)
        for sd in range(2):
            # face entre l=(sd-1) e l+1 ao longo do eixo m
            l = sd-1
            if m == 0: vel = 0.5*(g(u,i+l+1,j,k,N)+g(u,i+l+1-e[0],j-e[1],k-e[2],N))
            elif m == 1: vel = 0.5*(g(v,i,j+l+1,k,N)+g(v,i-e[0],j+l+1-e[1],k-e[2],N))
            else: vel = 0.5*(g(w,i,j,k+l+1,N)+g(w,i-e[0],j-e[1],k+l+1-e[2],N))
            if m == ax: vel = 0.5*(ga(a,i,j,k,off(m,l),N)+ga(a,i,j,k,off(m,l+1),N))
            b = ga(a,i,j,k,off(m,l),N); cc = ga(a,i,j,k,off(m,l+1),N)
            aa = ga(a,i,j,k,off(m,l-1),N); dd = ga(a,i,j,k,off(m,l+2),N)
            nn = 2*sd-1; q0 = i+nn*o[0]; q1 = j+nn*o[1]; q2 = k+nn*o[2]
            if q0 < 0 or q1 < 0 or ghost(q1, q2, N):       # borda da rua: ar que entra vem parado
                if sd == 0:
                    aa = b
                    if vel > 0.0:
                        aa = 0.0; b = 0.0
                else:
                    dd = cc
                    if vel < 0.0:
                        cc = 0.0; dd = 0.0
            f = flux(vel, aa, b, cc, dd, cr)
            nt = 2*sd-1   # vizinho deste lado
            wall = m != ax and (s(sol,i+nt*o[0],j+nt*o[1],k+nt*o[2],N) == 1 or s(sol,i-e[0]+nt*o[0],j-e[1]+nt*o[1],k-e[2]+nt*o[2],N) == 1)
            nu = 0.5*(g(nut,i,j,k,N)+g(nut,i-e[0],j-e[1],k-e[2],N))
            if wall: f = f + float(nt)*(0.006*wp.abs(a0)*a0+1.6e-5*2.0*a0/h)   # atrito de parede
            else: f = f - nu*(cc-b)/h
            r = r - float(nt)*f
            r = r + float(nt)*vel*a0        # forma advectiva (remove residuo de divergencia)
    a1 = a0+cr*r
    if ax == 2: a1 = a1+dt*buoy*(0.5*(T[i,j,k]+g(T,i,j,k-1,N))-Tref)
    # camada amortecedora de 0,4 m junto as bordas abertas (so na rua)
    m4 = wp.min(wp.min(float(i), float(j)), wp.min(float(N[1]-2-j), float(N[2]-2-k)))*h/0.4
    if m4 < 1.0 and i < iext: a1 = a1/(1.0+dt*4.0*(1.0-wp.max(m4, 0.0)))
    if ax == 0 and (fan[i, j, k] & 1) == 1: a1 = Ut
    if ax == 2 and (fan[i, j, k] & 2) == 2: a1 = Wt
    an[i, j, k] = a1

@wp.kernel
def scalar(a: F3, u: F3, v: F3, w: F3, nut: F3, sol: I3, room: I3, an: F3, N: wp.vec3i, h: float, dt: float,
           amb: float, Tw: float, hw: float):
    i, j, k = wp.tid()
    if sol[i, j, k] == 1:
        an[i, j, k] = a[i, j, k]; return
    if ghost(j, k, N):
        an[i, j, k] = amb; return
    cr = dt/h; r = 0.0; a0 = a[i, j, k]
    uc = 0.5*(u[i,j,k]+g(u,i+1,j,k,N)); vc = 0.5*(v[i,j,k]+g(v,i,j+1,k,N)); wc = 0.5*(w[i,j,k]+g(w,i,j,k+1,N))
    sp = wp.sqrt(uc*uc+vc*vc+wc*wc)
    for m in range(3):
        for sd in range(2):
            l = sd-1; nt = 2*sd-1; o = off(m, nt); f1 = off(m, sd)
            if m == 0: vel = g(u,i+f1[0],j,k,N)
            elif m == 1: vel = g(v,i,j+f1[1],k,N)
            else: vel = g(w,i,j,k+f1[2],N)
            if s(sol, i+o[0], j+o[1], k+o[2], N) == 1:
                if hw > 0.0 and room[i, j, k] == 1: r = r+(hw+4.0*sp)/1190.0*(Tw-a0)   # h = hw+4|u| W/m2K
                continue
            b = ga(a,i,j,k,off(m,l),N); cc = ga(a,i,j,k,off(m,l+1),N)
            aa = ga(a,i,j,k,off(m,l-1),N); dd = ga(a,i,j,k,off(m,l+2),N)
            q0 = off(m,l-1); q1 = off(m,l+2)
            if s(sol,i+q0[0],j+q0[1],k+q0[2],N) == 1: aa = b
            if s(sol,i+q1[0],j+q1[1],k+q1[2],N) == 1: dd = cc
            io = i+o[0]; jo = j+o[1]; ko = k+o[2]
            if io < 0 or jo < 0 or jo >= N[1] or ko >= N[2]:   # borda aberta: ar da rua
                if sd == 0: b = amb; aa = amb
                else: cc = amb; dd = amb
            f = flux(vel, aa, b, cc, dd, cr)-0.5*(nut[i,j,k]+g(nut,io,jo,ko,N))/0.85*(cc-b)/h
            r = r-float(nt)*f+float(nt)*vel*a0
    an[i, j, k] = a0+cr*r

# A p = b ; vizinho solido: Neumann ; fora do dominio (rua): p=0
@wp.func
def lap(p: F3, sol: I3, fan: I3, i: int, j: int, k: int, N: wp.vec3i):
    r = 0.0; p0 = p[i, j, k]
    for m in range(3):
        for sd in range(2):
            o = off(m, 2*sd-1); a = i+o[0]; b = j+o[1]; cc = k+o[2]
            if s(sol, a, b, cc, N) == 1: continue
            if m == 0 and ((sd == 0 and (fan[i,j,k] & 1) == 1) or (sd == 1 and i+1 < N[0] and (fan[wp.min(i+1,N[0]-1),j,k] & 1) == 1)): continue
            if m == 2 and ((sd == 0 and (fan[i,j,k] & 2) == 2) or (sd == 1 and (fan[i,j,wp.min(k+1,N[2]-1)] & 2) == 2)): continue
            if a < 0 or b < 0 or ghost(b, cc, N): r += 2.0*p0
            else: r += p0-p[a, b, cc]
    return r
@wp.kernel
def resid(p: F3, u: F3, v: F3, w: F3, sol: I3, fan: I3, rr: F3, d: F3, N: wp.vec3i, hdt: float):
    i, j, k = wp.tid(); x = 0.0
    if sol[i, j, k] == 0 and not ghost(j, k, N):
        ur = g(u,i+1,j,k,N); vr = g(v,i,j+1,k,N); wr = g(w,i,j,k+1,N)
        if i == N[0]-1: ur = 0.0
        x = -(ur-u[i,j,k]+vr-v[i,j,k]+wr-w[i,j,k])*hdt-lap(p, sol, fan, i, j, k, N)
    rr[i, j, k] = x; d[i, j, k] = x
@wp.kernel
def Ap(d: F3, sol: I3, fan: I3, q: F3, N: wp.vec3i):
    i, j, k = wp.tid()
    q[i, j, k] = wp.where(sol[i,j,k] == 1 or ghost(j, k, N), 0.0, lap(d, sol, fan, i, j, k, N))
@wp.kernel
def upd(p: F3, rr: F3, d: F3, q: F3, a: wp.array(dtype=float), b: wp.array(dtype=float)):
    i, j, k = wp.tid(); al = a[0]/wp.max(b[0], 1.0e-30)
    p[i,j,k] += al*d[i,j,k]; rr[i,j,k] -= al*q[i,j,k]
@wp.kernel
def dirn(rr: F3, d: F3, a: wp.array(dtype=float), b: wp.array(dtype=float)):
    i, j, k = wp.tid(); d[i,j,k] = rr[i,j,k]+b[0]/wp.max(a[0], 1.0e-30)*d[i,j,k]
@wp.kernel
def proj(u: F3, v: F3, w: F3, p: F3, sol: I3, fan: I3, N: wp.vec3i, dth: float):
    i, j, k = wp.tid()
    if sol[i, j, k] == 1: return
    if ghost(j, k, N):
        if j == N[1]-1 and k < N[2]-1 and sol[i,j-1,k] == 0: v[i,j,k] += dth*2.0*p[i,j-1,k]
        if k == N[2]-1 and j < N[1]-1 and sol[i,j,k-1] == 0: w[i,j,k] += dth*2.0*p[i,j,k-1]
        return
    p0 = p[i, j, k]
    if i == 0: u[i,j,k] -= dth*2.0*p0
    elif sol[i-1,j,k] == 0 and (fan[i,j,k] & 1) == 0: u[i,j,k] -= dth*(p0-p[i-1,j,k])
    if j == 0: v[i,j,k] -= dth*2.0*p0
    elif sol[i,j-1,k] == 0: v[i,j,k] -= dth*(p0-p[i,j-1,k])
    if sol[i,j,k-1] == 0 and (fan[i,j,k] & 2) == 0: w[i,j,k] -= dth*(p0-p[i,j,k-1])

# ---------- laco principal ----------
g1, g2, bb = [wp.zeros(1, dtype=float, device=dev) for _ in range(3)]
def L(k, inp): wp.launch(k, dim=(nx, ny, nz), inputs=inp, device=dev)
# precondicionador de dois niveis: Jacobi + correcao grossa (agregados que respeitam paredes e ventilador)
def grosso():
    import scipy.sparse as sp
    fl = (sol == 0) & ~gh; B = max(4, r(.4)); I, J, K = np.indices(sol.shape)
    lado = np.where(xx > 0, 2, np.where(xx > -wt*h, 1, 0)); lado = lado*2+lado_f*(A.caso != 'off')
    key = ((I//B)*1000003+(J//B)*1009+(K//B))*8+lado; ag = np.full(sol.shape, -1, np.int32)
    ag[fl] = np.unique(key[fl], return_inverse=True)[1]; n = int(ag.max())+1; Ac = np.zeros((n, n))
    for m in range(3):
        sl = [slice(None)]*3; sr = [slice(None)]*3; sl[m] = slice(0, -1); sr[m] = slice(1, None); sl, sr = tuple(sl), tuple(sr)
        ok = fl[sl] & fl[sr]
        if m == 0: ok &= (fan[sr] & 1) == 0
        if m == 2: ok &= (fan[sr] & 2) == 0
        a, b = ag[sl][ok], ag[sr][ok]; d = a != b; a, b = a[d], b[d]
        np.add.at(Ac, (a, b), -1.); np.add.at(Ac, (b, a), -1.); np.add.at(Ac, (a, a), 1.); np.add.at(Ac, (b, b), 1.)
    for face in ((0, slice(None), slice(None)), (slice(None), 0, slice(None)), (slice(None), ny-2, slice(None)), (slice(None), slice(None), nz-2)):
        g0 = ag[face]; g0 = g0[g0 >= 0]; np.add.at(Ac, (g0, g0), 2.)
    return ag, np.linalg.inv(Ac), n
ag, Ai, nc = grosso(); agw = wp.array(ag, dtype=wp.int32, device=dev); Aiw = wp.array(Ai.astype(np.float32), dtype=float, device=dev)
rc = wp.zeros(nc, dtype=float, device=dev); ec = wp.zeros(nc, dtype=float, device=dev); z = F()
@wp.kernel
def restr(rr: F3, ag: I3, rc: wp.array(dtype=float)):
    i, j, k = wp.tid()
    if ag[i,j,k] >= 0: wp.atomic_add(rc, ag[i,j,k], rr[i,j,k])
@wp.kernel
def dense(M: wp.array2d(dtype=float), x: wp.array(dtype=float), y: wp.array(dtype=float), n: int):
    i = wp.tid(); a = float(0.0)
    for j in range(n): a += M[i,j]*x[j]
    y[i] = a
@wp.kernel
def prolo(rr: F3, ag: I3, ec: wp.array(dtype=float), z: F3):
    i, j, k = wp.tid()
    if ag[i,j,k] >= 0: z[i,j,k] = rr[i,j,k]/6.0+ec[ag[i,j,k]]
def precond():
    rc.zero_(); L(restr, [rr, agw, rc]); wp.launch(dense, dim=nc, inputs=[Aiw, rc, ec, nc], device=dev); L(prolo, [rr, agw, ec, z])
def pressure(dt, n):
    L(resid, [p, u, v, w, solw, fanw, rr, d, N, h/dt]); precond(); wp.copy(d, z)
    wp.utils.array_inner(rr.flatten(), z.flatten(), out=g1)
    for m in range(n):
        L(Ap, [d, solw, fanw, q, N]); wp.utils.array_inner(d.flatten(), q.flatten(), out=bb)
        L(upd, [p, rr, d, q, g1, bb])
        if m == n-1: break
        precond(); wp.utils.array_inner(rr.flatten(), z.flatten(), out=g2)
        L(dirn, [z, d, g1, g2]); wp.copy(g1, g2)
    L(proj, [u, v, w, p, solw, fanw, N, dt/h])
buoy = 0. if A.iso else 9.81/301.
def step(dt):
    global u, v, w, un, vn, wn, T, Tn, c, cn
    L(visc, [u, v, w, solw, nut, N, h])
    for ax, (a, b) in enumerate(((u, un), (v, vn), (w, wn))):
        L(momentum, [ax, a, u, v, w, T, nut, solw, fanw, b, N, h, dt, Ut*cth, buoy, TOUT, int(xo), Ut*sth])
    u, un, v, vn, w, wn = un, u, vn, v, wn, w
    pressure(dt, A.iters)
    L(scalar, [T, u, v, w, nut, solw, rw, Tn, N, h, dt, TOUT, TW, 3.])
    L(scalar, [c, u, v, w, nut, solw, rw, cn, N, h, dt, 0., 0., 0.])
    T, Tn, c, cn = Tn, T, cn, c
umax0 = max(abs(Ut), 1.)
dt = min(A.cfl*h/(1.5*umax0), .2*h)
for _ in range(3): pressure(dt, 200)
# dt fixo, passos gravados em grafo na GPU (2 passos por grafo: volta aos mesmos vetores)
with wp.ScopedCapture(device=dev) as cap: step(dt); step(dt)
nper = max(1, int(round(A.every/(2*dt)))); nfr = int(A.T/(nper*2*dt))
jm = int(np.argmin(abs(Y-Ly/2))); iw = xo+wt-max(1, wt//2)       # plano central da janela
wj = np.where(win[iw+0].any(axis=1))[0]; wk = np.where(win[iw].any(axis=0))[0]
occ = room & (zz > .4) & (zz < 1.8)
bed = room & (xx > 1.8) & (xx < 3.8) & (yy > .8) & (yy < 2.2) & (zz > .4) & (zz < .9)
nm = A.nome or A.caso; os.makedirs(A.out, exist_ok=True); rows = []; fr = []; um = np.zeros((nx, ny, nz), np.float32); nav = 0; cflm = cmm = 0.
t0 = time.time()
for f in range(nfr):
    for _ in range(nper): wp.capture_launch(cap.graph)
    t = (f+1)*nper*2*dt
    U, V, WW, TT, C = [a.numpy() for a in (u, v, w, T, c)]
    if not np.isfinite(U).all(): raise SystemExit('DIVERGIU em t=%.1f' % t)
    ii = xo+wt                                                       # face interna do vao (x=0)
    uf = U[ii][np.ix_(wj, wk)]
    cin = np.where(uf > 0, C[ii-1][np.ix_(wj, wk)], C[ii][np.ix_(wj, wk)])
    sp = np.sqrt((.5*(U+np.roll(U, -1, 0)))**2+(.5*(V+np.roll(V, -1, 1)))**2+(.5*(WW+np.roll(WW, -1, 2)))**2)
    rows.append([t, TT[room].mean(), TT[occ].mean(), C[room].mean(), C[occ].mean(), uf.clip(0).sum()*h*h, uf.clip(None, 0).sum()*h*h,
                 (uf*cin).sum()*h*h, sp[bed].mean(), TT[bed].mean(), sp.max(), sp[occ].mean(), np.percentile(TT[occ], 90)])
    cflm = max(cflm, float((abs(U)+abs(V)+abs(WW)).max())*dt/h); cmm = max(cmm, float(C.max()))
    if t > A.T*.5: um += sp; nav += 1
    if f % 2 == 0: fr.append(np.stack([TT[:, jm], .5*(U+np.roll(U, -1, 0))[:, jm], .5*(WW+np.roll(WW, -1, 2))[:, jm], C[:, jm]]).astype(np.float16))
    if f % 60 == 0 or f == nfr-1: print(nm, ' '.join('%.3f' % x for x in rows[-1]), '| %.0fs' % (time.time()-t0), flush=True)
p.zero_(); L(resid, [p, u, v, w, solw, fanw, rr, d, N, h/dt]); div = np.abs(rr.numpy()*dt/h/h)   # 1/s
np.savez_compressed(os.path.join(A.out, nm+'.npz'), rows=np.array(rows), frames=np.stack(fr), sol=sol[:, jm], fan=fan[:, jm], X=X, Y=Y, Z=Z,
    dt=dt, Ut=Ut, area=area, umean=um/max(nav, 1), Tfim=TT.astype(np.float16), args=json.dumps(vars(A)), divmax=div.max())
print('FIM', nm, 'malha', nx, ny, nz, 'dt %.4f' % dt, 'area disco %.4f' % area, 'CFL soma max %.2f c max %.3f' % (cflm, cmm), 'desbal %.4f' % abs(rows[-1][5]+rows[-1][6]), 'div max %.2e 1/s media quarto %.2e' % (div.max(), div[room].mean()))
