"""Processo auxiliar de emocoes na voz; roda no ambiente Python do Py-Feat (tem PyTorch).

Uso: python voz_worker.py VIDEO SAIDA.csv --modelos PASTA [--ffmpeg CAMINHO]

1. Extrai o audio com o ffmpeg (mono, 16 kHz).
2. Divide a fala em frases pelas pausas: trechos 25 dB abaixo do pico sao silencio (como o
   librosa.effects.split); pausas menores que PAUSA_MAX_S nao separam frases; frases com menos
   de FRASE_MIN_S ficam de fora (curtas demais para a entonacao); as longas sao divididas em
   partes de ate FRASE_MAX_S.
3. Classifica cada frase com o emotion2vec+ large (voz_modelo.py; pesos do Hugging Face,
   FunASR Model License) em 9 classes: raiva, nojo, medo, alegria, neutro, outro, tristeza,
   surpresa e desconhecido.

Grava um CSV (;): inicio;fim;angry;disgusted;...;unk (segundos e probabilidades). Escreve em
SAIDA.csv.parcial e renomeia so ao terminar.

Protocolo no stdout: "PROGRESSO feitos total", "ETAPA texto", "PRONTO" ou "ERRO mensagem".
Este arquivo so importa o voz_modelo.py do programa principal (outro Python, outras dependencias).
"""
import argparse
import csv
import math
import os
import shutil
import subprocess
import sys
import warnings

import numpy as np

TAXA = 16000
TOP_DB = 25.0
JANELA, PASSO = 2048, 512
PAUSA_MAX_S = 0.4
FRASE_MIN_S = 1.0
FRASE_MAX_S = 8.0
REPOSITORIO = "emotion2vec/emotion2vec_plus_large"
ARQUIVOS = ("model.pt", "tokens.txt")
# ordem do tokens.txt do modelo ("生气/angry", ..., "<unk>")
ROTULOS = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unk"]


def avisar(texto):
    print(texto, flush=True)


def ler_audio(video, ffmpeg):
    """Audio mono 16 kHz em float32; vazio se o video nao tiver audio."""
    proc = subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-i", video, "-vn", "-ac", "1", "-ar", str(TAXA),
                           "-f", "f32le", "-"], capture_output=True)
    if proc.returncode != 0 and not proc.stdout:
        erro = proc.stderr.decode("utf-8", "replace").strip()
        if "does not contain any stream" in erro or "Output file #0 does not contain" in erro or "matches no streams" in erro:
            return np.zeros(0, np.float32)
        raise RuntimeError(f"ffmpeg falhou: {erro[-300:]}")
    return np.frombuffer(proc.stdout, np.float32).copy()


def segmentar(audio, taxa=TAXA):
    """[(inicio, fim)] em amostras das frases de fala (ver docstring do modulo)."""
    if len(audio) < JANELA:
        return []
    n = 1 + (len(audio) - JANELA) // PASSO
    quadros = np.lib.stride_tricks.sliding_window_view(audio, JANELA)[::PASSO][:n]
    rms = np.sqrt(np.mean(quadros.astype(np.float64) ** 2, axis=1))
    pico = rms.max()
    if pico <= 0:
        return []
    voz = 20 * np.log10(np.maximum(rms, 1e-10) / pico) > -TOP_DB
    trechos, i = [], 0
    while i < n:
        if voz[i]:
            j = i
            while j < n and voz[j]:
                j += 1
            trechos.append([i * PASSO, min(len(audio), (j - 1) * PASSO + JANELA)])
            i = j
        else:
            i += 1
    unidos = []
    for ini, fim in trechos:
        if unidos and ini - unidos[-1][1] < PAUSA_MAX_S * taxa:
            unidos[-1][1] = fim
        else:
            unidos.append([ini, fim])
    frases = []
    for ini, fim in unidos:
        if fim - ini < FRASE_MIN_S * taxa:
            continue
        partes = max(1, math.ceil((fim - ini) / (FRASE_MAX_S * taxa)))
        passo = (fim - ini) / partes
        frases += [(int(ini + k * passo), int(ini + (k + 1) * passo)) for k in range(partes)]
    return frases


def carregar_modelo(pasta):
    """(classificar(audio) -> probabilidades, rotulos); baixa os pesos na primeira vez."""
    import torch
    from huggingface_hub import hf_hub_download

    import voz_modelo

    os.makedirs(pasta, exist_ok=True)
    if not all(os.path.exists(os.path.join(pasta, a)) for a in ARQUIVOS):
        avisar("ETAPA Voz: baixando o modelo de emoções (~1,9 GB, só na primeira vez)...")
    caminhos = {a: hf_hub_download(REPOSITORIO, a, local_dir=pasta) for a in ARQUIVOS}
    with open(caminhos["tokens.txt"], encoding="utf-8") as f:
        rotulos = [l.strip().split("/")[-1].strip("<>") for l in f if l.strip()]
    modelo = voz_modelo.carregar(caminhos["model.pt"], len(rotulos))

    def classificar(audio):
        with torch.inference_mode():
            return modelo(torch.from_numpy(audio)[None]).numpy()
    return classificar, rotulos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("saida")
    ap.add_argument("--modelos", required=True, help="pasta onde ficam os pesos do modelo")
    ap.add_argument("--ffmpeg", default="", help="caminho do ffmpeg (padrao: o do PATH)")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

    ffmpeg = args.ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg:
        avisar("ERRO ffmpeg nao encontrado (instale o ffmpeg e coloque-o no PATH)")
        return 2
    avisar("ETAPA Voz: extraindo o áudio...")
    audio = ler_audio(args.video, ffmpeg)
    frases = segmentar(audio)
    avisar(f"PROGRESSO 0 {len(frases)}")

    parcial = args.saida + ".parcial"
    with open(parcial, "w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f, delimiter=";")
        escritor.writerow(["inicio", "fim"] + ROTULOS)
        if frases:
            try:
                classificar, rotulos = carregar_modelo(args.modelos)
            except ImportError as e:
                avisar(f"ERRO dependencia ausente no ambiente do Py-Feat: {e}")
                return 2
            if sorted(rotulos) != sorted(ROTULOS):
                avisar(f"ERRO rotulos inesperados no modelo: {rotulos}")
                return 1
            for n, (ini, fim) in enumerate(frases, 1):
                p = dict(zip(rotulos, classificar(audio[ini:fim])))
                escritor.writerow([f"{ini / TAXA:.3f}", f"{fim / TAXA:.3f}"] + [f"{p[r]:.4f}" for r in ROTULOS])
                f.flush()
                avisar(f"PROGRESSO {n} {len(frases)}")
    os.replace(parcial, args.saida)
    avisar("PRONTO")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # noqa: BLE001  (o programa principal so le o stdout)
        avisar(f"ERRO {type(e).__name__}: {e}")
        sys.exit(1)
