#!/bin/bash
# roda fonte/lote.txt, 3 por vez (Git Bash, a partir da pasta do projeto)
PY=~/.venvs/cfd/Scripts/python.exe; export PY; mkdir -p resultados/log
xargs -P 3 -L 1 sh -c 'n=$0; "$PY" fonte/sim.py "$@" --nome $n > resultados/log/$n.log 2>&1; tail -1 resultados/log/$n.log' < ${1:-fonte/lote.txt}
