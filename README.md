# Ventilador na janela: para dentro ou para fora?

Simulação de fluidos (CFD 3D) de um quarto quente, com a porta fechada e uma só janela.

**[Abrir o estudo animado](https://arthurroli.github.io/ventilador-na-janela/)**

![Quartos animados com a temperatura do ar](animacao.gif)

## Resultado

Quarto a 32 °C, rua a 24 °C, sem vento. Temperatura média do quarto após 5 minutos:

| Posição do ventilador | Temperatura | Ar novo | Vento na cama |
|---|---|---|---|
| **A 50 cm da janela, para fora** | **27,1 °C** | 1.065 m³/h | 0,50 m/s |
| Na janela, para fora | 27,6 °C | 862 m³/h | 0,34 m/s |
| Na janela, para dentro | 28,1 °C | 998 m³/h | 0,51 m/s |
| Para dentro, inclinado 30° para o teto | 28,2 °C | 1.096 m³/h | 0,60 m/s |
| Para dentro, inclinado 45° | 29,0 °C | 901 m³/h | 0,66 m/s |
| Para dentro, inclinado 60° | 29,5 °C | 686 m³/h | 0,51 m/s |
| Desligado | 30,1 °C | 297 m³/h | 0,08 m/s |

- `pagina/index.html`: estudo completo, com um player para cada teste.
- `ventilador na janela - whatsapp.mp4`: resumo em vídeo de 35 s.
- `resultados/tabela.txt`: números de todas as rodadas.

## O quanto confiar

- São suposições: quarto de 4 × 3 × 2,6 m, vão de 60 cm × 1 m, ventilador de 40 cm passando 0,5 m³/s, paredes fixas em 32 °C e rua sem vento.
- Numa malha mais fina (3,3 cm, só o primeiro minuto), o ventilador a 50 cm continuou na frente, com 16% a 18% mais ar novo. Entre "para dentro" e "para fora" na janela, deu empate em ar novo.
- Com o vão de 1 m de largura (malha de 10 cm), "para dentro" trocou mais ar.
- Não foi validado com medições neste quarto. Um [experimento da Universidade de Ciências de Tóquio](https://www.jstage.jst.go.jp/article/shasetaikai/2021.4/0/2021.4_33/_pdf), numa sala com um só lado aberto, também encontrou a melhor ventilação com o ventilador para fora, a 40 cm da abertura.

## Como funciona

`fonte/sim.py` resolve o ar incompressível com empuxo térmico (Boussinesq) numa malha MAC: volumes finitos TVD, turbulência de Smagorinsky e projeção por gradiente conjugado com correção grossa. Roda na GPU com [NVIDIA Warp](https://github.com/NVIDIA/warp). Um traçador marca o ar original do quarto e mede quanto foi trocado.

## Rodar de novo

Precisa de placa NVIDIA e de `pip install warp-lang numpy scipy pillow`. O `rodar_lote.sh` espera o Python em `~/.venvs/cfd`; ajuste a variável `PY` se for outro. O vídeo usa `ffmpeg` e a fonte Bahnschrift do Windows.

```bash
bash fonte/rodar_lote.sh fonte/lote.txt
bash fonte/rodar_lote.sh fonte/lote_teto.txt
python fonte/analise.py > resultados/tabela.txt
python fonte/exportar.py
python fonte/video.py video.mp4
```

Feito com Claude; revisão independente do código e das conclusões pelo Codex.
