"""Gera a versao em arquivo unico (abre com dois cliques, sem internet)."""
import os
B = os.path.dirname(os.path.abspath(__file__))+'/../'; s = open(B+'pagina/index.html', encoding='utf8').read()
s = s.replace('<script src="dados.js"></script>', '<script>'+open(B+'pagina/dados.js', encoding='utf8').read()+'</script>')
open(B+'ABRIR - ventilador na janela.html', 'w', encoding='utf8').write(s)
