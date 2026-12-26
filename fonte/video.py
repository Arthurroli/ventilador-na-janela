"""Video 1080x1920 para WhatsApp a partir de resultados/*.npz.  python video.py saida.mp4 [segundos_de_amostra]"""
import numpy as np, subprocess, sys, os
from PIL import Image, ImageDraw, ImageFont
B = os.path.dirname(os.path.abspath(__file__))+'/../'; W, H, FPS = 1080, 1920, 30
def ft(s, w=700):
    f = ImageFont.truetype('C:/Windows/Fonts/bahnschrift.ttf', s); f.set_variation_by_axes([w, 100]); return f
BG, CL, AC = (58, 15, 26), (255, 241, 234), (255, 207, 184); br = lambda v: ('%.1f' % v).replace('.', ',')
st = np.array([[0, 20, 60, 140], [.25, 60, 140, 205], [.5, 240, 225, 190], [.75, 240, 130, 60], [1, 190, 25, 25]]); q = np.linspace(0, 1, 256)
PAL = np.stack([np.interp(q, st[:, 0], st[:, i]) for i in (1, 2, 3)], 1).astype(np.uint8)
rng = np.random.default_rng(0)
class Painel:
    def __init__(s, n, nome, x, z, dx, dz):
        d = np.load(B+f'resultados/{n}.npz'); s.nome, s.fan = nome, (x, z, dx, dz)
        X, Z = d['X'], d['Z']; ix = np.where((X > -1.3) & (X < 4.05))[0]; iz = np.where((Z > 0) & (Z < 2.7))[0]
        s.F = d['frames'][:, :3][:, :, ix][:, :, :, iz].astype(np.float32); s.sol = d['sol'][np.ix_(ix, iz)] == 1; s.x0 = X[ix[0]]-.025
        s.nx, s.nz = len(ix), len(iz); r = d['rows']; s.t, s.T, s.C = r[:, 0], r[:, 1], r[:, 3]; s.p = [[0, 0, 0, []] for _ in range(190)]
    def desenha(s, im, y, w, t):
        k = w/s.nx; h = int(s.nz*k); i = min(t/2.0, len(s.F)-1.001); a = int(i); f = i-a; G = s.F[a]*(1-f)+s.F[min(a+1, len(s.F)-1)]*f
        T = np.clip((G[0]-24)/8, 0, 1); T[s.sol] = .5; img = Image.fromarray(PAL[(T*255).astype(int)].transpose(1, 0, 2)[::-1]).resize((w, h), Image.BICUBIC)
        m = Image.fromarray((s.sol.T[::-1]*255).astype(np.uint8)).resize((w, h), Image.NEAREST); img.paste((30, 8, 14), mask=m); D = ImageDraw.Draw(img, 'RGBA')
        for p in s.p:
            if p[2] <= 0: p[0], p[1], p[2], p[3] = rng.random()*s.nx, rng.random()*s.nz, rng.integers(20, 60), []
            c, e = int(p[0]), int(p[1])
            if not (0 <= p[0] < s.nx and 0 <= p[1] < s.nz) or s.sol[c, e]: p[2] = 0; p[3] = []; continue
            p[3].append((p[0]*k, h-p[1]*k)); p[3] = p[3][-9:]; p[0] += G[1][c, e]*.55; p[1] += G[2][c, e]*.55; p[2] -= 1
            if len(p[3]) > 1: D.line(p[3], fill=(255, 255, 255, 190), width=3)
        x, z, dx, dz = s.fan; cx, cy = (x-s.x0)/.05*k, h-z/.05*k; n = np.array([dx, -dz]); o = np.array([-n[1], n[0]]); c = np.array([cx, cy]); R = .2/.05*k
        D.line([tuple(c-o*R), tuple(c+o*R)], fill='white', width=11); D.polygon([tuple(c+n*52), tuple(c+n*18+o*20), tuple(c+n*18-o*20)], fill='white')
        if x > 0: D.line([(cx, cy+R), (cx, h)], fill='white', width=4)
        for a_, b_ in (('rua', 16), ('quarto', w-130)): D.text((b_, 12), a_, font=ft(32), fill='white', stroke_width=2, stroke_fill=(0, 0, 0, 120))
        im.paste(img, ((W-w)//2, y+58)); D = ImageDraw.Draw(im); x0 = (W-w)//2
        D.text((x0, y+4), s.nome, font=ft(40), fill=CL); tx = f'{br(np.interp(t, s.t, s.T))} °C'; D.text((x0+w, y), tx, font=ft(46), fill=AC, anchor='ra'); return h
def centro(D, y, linhas, s, cor=CL, w=700):
    for l in linhas: D.text((W/2, y), l, font=ft(s, w), fill=cor, anchor='ma'); y += int(s*1.18)
    return y
C45 = np.cos(np.pi/4)
CENA = [(['Porta fechada, uma janela:', 'para que lado vai o ventilador?'], 17, [Painel('in', 'Na janela, para dentro', -.075, 1.35, 1, 0), Painel('out', 'Na janela, para fora', -.075, 1.35, -1, 0), Painel('out_back50', 'A 50 cm da janela, para fora', .5, 1.35, -1, 0)]),
        (['E virado para o teto?'], 11, [Painel('in', 'Para dentro, reto', -.075, 1.35, 1, 0), Painel('up30', 'Inclinado 30°', -.075, 1.35, np.cos(np.pi/6), .5), Painel('up45', 'Inclinado 45°', -.075, 1.35, C45, C45)])]
def quadros():
    for tit, dur, ps in CENA:
        for f in range(dur*FPS):
            t = min(298, 298*f/((dur-1.5)*FPS)); im = Image.new('RGB', (W, H), BG); D = ImageDraw.Draw(im); y = centro(D, 56 if len(tit) > 1 else 84, tit, 58)
            y = 222
            for p in ps: y += p.desenha(im, y, 880, t)+84
            D = ImageDraw.Draw(im); m, s_ = int(t//60), int(t % 60); D.text((100, 1846), f'{m} min {s_:02d} s', font=ft(38), fill=CL)
            for i in range(300): D.line([(560+i, 1852), (560+i, 1878)], fill=tuple(int(v) for v in PAL[int(i/300*255)]))
            D.text((548, 1846), '24 °C', font=ft(32), fill=CL, anchor='ra'); D.text((872, 1846), '32 °C', font=ft(32), fill=CL); yield im
    B5 = [('A 50 cm da janela, para fora', 27.1), ('Na janela, para fora', 27.6), ('Na janela, para dentro', 28.1), ('Para dentro, 30° para o teto', 28.2), ('Para dentro, 45° para o teto', 29.0), ('Desligado', 30.1)]
    im = Image.new('RGB', (W, H), BG); D = ImageDraw.Draw(im); y = centro(D, 150, ['O que mais esfriou:', 'para fora, a 50 cm', 'da janela'], 82); y = centro(D, y+24, ['Temperatura após 5 minutos (barra = acima da rua)'], 38, AC, 400)+44
    for i, (n, v) in enumerate(B5):
        D.text((70, y), n, font=ft(42), fill=CL); D.rectangle((70, y+56, 70+int((v-24)/8*900), y+104), fill=(75, 170, 225) if i == 0 else (217, 90, 60)); D.text((90+int((v-24)/8*900), y+56), f'{br(v)} °C', font=ft(44), fill=AC); y += 146
    y = centro(D, y+30, ['Quer vento na cama? Na janela,', 'para dentro, inclinado 30° para cima.'], 46); centro(D, 1770, ['Simulação de fluidos: quarto de 4 × 3 m a 32 °C,', 'rua a 24 °C sem vento, porta fechada.'], 32, AC, 400)
    for _ in range(7*FPS): yield im
out = sys.argv[1]; am = [float(a) for a in sys.argv[2:]]
if am:
    for i, im in enumerate(quadros()):
        if i in [int(a*FPS) for a in am]: im.save(f'{out}_{i}.png')
else:
    p = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '27', '-preset', 'medium', '-threads', '4', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
    for im in quadros(): p.stdin.write(im.tobytes())
    p.stdin.close(); print('ffmpeg', p.wait())
