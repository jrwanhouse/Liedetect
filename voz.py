"""Emocoes na voz: classifica cada frase falada do video (voz_worker.py, no ambiente do Py-Feat).

O worker roda em paralelo com a analise do rosto (ExtracaoVoz) e grava um CSV em cache na
pasta de saida; reanalisar o mesmo video reaproveita. As frases viram episodios de voz, a
emocao da voz no frame (Resultado.voz) e pontos de atencao de incongruencia rosto/voz.

LIMITACAO: o modelo (emotion2vec+ large, 9 classes, treinado com dados pseudo-rotulados em
varias linguas) foi bem mais coerente que o anterior (IEMOCAP) em fala real em portugues,
mas ainda erra e as vezes e superconfiante; "nojo" na voz e particularmente pouco confiavel.
Os resultados sao pistas para revisao humana, nunca conclusao.
"""
import csv
import os
import shutil
import subprocess
import threading

import pyfeat_backend
from processos import OPCOES_POPEN, rodar_worker

PASTA = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(PASTA, "voz_worker.py")
PASTA_MODELOS = os.path.join(PASTA, "modelos", "emotion2vec_plus_large")
NOTA_VOZ = ("Emoções na voz: modelo emotion2vec+ (9 classes); ainda erra em português e às vezes é "
            "superconfiante, sobretudo em \"nojo\". Use só como pista para revisão humana.")

# rotulos do modelo -> nomes das emocoes do sistema (as mesmas cores e faixas do rosto);
# "other" e "unk" (nenhuma emocao reconhecida) contam como neutro
EMOCOES_VOZ = {"angry": "Raiva", "disgusted": "Nojo", "fearful": "Medo", "happy": "Felicidade",
               "neutral": "Neutro", "other": "Neutro", "sad": "Tristeza", "surprised": "Surpresa",
               "unk": "Neutro"}
LIMIAR = 0.6  # abaixo disto a frase conta como neutra


class AnaliseInterrompida(RuntimeError):
    pass


def tem_audio(video):
    """False se o ffprobe disser que o video nao tem audio; True se tiver ou se nao der para saber."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return True
    try:
        r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index",
                            "-of", "csv=p=0", video], capture_output=True, text=True, timeout=30, **OPCOES_POPEN)
    except (OSError, subprocess.SubprocessError):
        return True
    return r.returncode != 0 or bool(r.stdout.strip())


def caminho_cache(video, pasta):
    info = os.stat(video)
    return os.path.join(pasta, f"voz_e2v_{info.st_size}_{int(info.st_mtime)}.csv")


def extrair(video, saida, python, ao_progresso=None, continuar=None, ao_etapa=None):
    cmd = [python, "-u", WORKER, video, saida, "--modelos", PASTA_MODELOS]
    rodar_worker(cmd, saida, "Emoções na voz", ao_progresso, continuar, ao_etapa, AnaliseInterrompida)


def carregar(caminho):
    """Frases do CSV: [{inicio, fim, emocao, confianca}] (emocao em nomes do sistema ou "Neutro")."""
    frases = []
    with open(caminho, encoding="utf-8", newline="") as f:
        for linha in csv.DictReader(f, delimiter=";"):
            rotulo_modelo = max(EMOCOES_VOZ, key=lambda r: float(linha[r]))
            emocao, p = EMOCOES_VOZ[rotulo_modelo], float(linha[rotulo_modelo])
            if p < LIMIAR:
                emocao = "Neutro"
            frases.append({"inicio": float(linha["inicio"]), "fim": float(linha["fim"]),
                           "emocao": emocao, "confianca": round(p, 3)})
    return frases


def rotulo(frase):
    return f"{frase['emocao']} {frase['confianca']:.0%}"


class ExtracaoVoz(threading.Thread):
    """Roda o worker em paralelo com a analise do rosto; resultado() espera e devolve (frases, erro)."""

    def __init__(self, video, cfg, pasta, ao_etapa=None, continuar=None):
        super().__init__(daemon=True)
        self.video, self.pasta = video, pasta
        self.python = pyfeat_backend.localizar_python(cfg.get("pyfeat_python", ""))
        self.ao_etapa = ao_etapa or (lambda texto: None)
        self.continuar = continuar
        self.frases, self.erro = [], None

    def run(self):
        try:
            if not tem_audio(self.video):
                return
            if not self.python:
                raise RuntimeError("ambiente do Py-Feat não encontrado (.venv-pyfeat), necessário para a voz")
            saida = caminho_cache(self.video, self.pasta)
            if not os.path.exists(saida):
                os.makedirs(self.pasta, exist_ok=True)
                extrair(self.video, saida, self.python, self._progresso, self.continuar, self.ao_etapa)
            self.frases = carregar(saida)
        except AnaliseInterrompida:
            self.erro = None
        except (OSError, RuntimeError, ValueError, KeyError) as e:
            self.erro = str(e).splitlines()[0].removeprefix("Emoções na voz falhou: ")

    def _progresso(self, feitos, total):
        if total:
            self.ao_etapa(f"Voz: {feitos}/{total} frases")

    def resultado(self):
        self.join()
        return self.frases, self.erro
