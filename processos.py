"""Processos externos dos detectores (Py-Feat, OpenFace, emocoes na voz)."""
import os
import subprocess
import sys
from collections import deque

# Sem janela de console piscando no Windows
OPCOES_POPEN = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}


def encerrar(proc):
    """Encerra o processo e os filhos dele (precaucao: no Windows o python.exe de um venv e um
    lancador que abre o Python real como filho; o lancador ja o encerra junto, via job object,
    mas nao dependemos disso)."""
    if proc.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, **OPCOES_POPEN)
    else:
        proc.kill()
    proc.wait()


def rodar_worker(cmd, saida, nome, ao_progresso=None, continuar=None, ao_etapa=None, interrompida=RuntimeError):
    """Roda um worker Python ate ele gravar `saida`.

    Protocolo no stdout do worker: "PROGRESSO feitos total", "ETAPA texto", "PRONTO" ou
    "ERRO mensagem". continuar() falso encerra o processo e levanta `interrompida`.
    """
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace",
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"), **OPCOES_POPEN)
    ultimas, erro = deque(maxlen=15), None
    try:
        for linha in proc.stdout:
            if continuar is not None and not continuar():
                raise interrompida(f"analise interrompida durante a extracao do {nome}")
            linha = linha.strip()
            if linha.startswith("PROGRESSO "):
                feitos, total = map(int, linha.split()[1:3])
                if ao_progresso:
                    ao_progresso(feitos, total)
            elif linha.startswith("ETAPA "):
                if ao_etapa:
                    ao_etapa(linha[6:])
            elif linha.startswith("ERRO "):
                erro = linha[5:]
            elif linha:
                ultimas.append(linha)
        proc.wait()
    finally:
        encerrar(proc)
        proc.stdout.close()
    if proc.returncode != 0 or erro or not os.path.exists(saida):
        detalhe = "\n".join(ultimas)
        raise RuntimeError(f"{nome} falhou: {erro or f'codigo {proc.returncode}'}" + (f"\n{detalhe}" if detalhe else ""))
