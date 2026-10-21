"""Imita o voz_worker.py (mesmo protocolo) sem PyTorch: grava frases fixas.

FALSO_MODO=erro faz o processo falhar. FALSO_CONTADOR=arquivo acrescenta uma linha a cada execucao.
"""
import csv
import os
import sys

saida = sys.argv[2]
if os.environ.get("FALSO_CONTADOR"):
    with open(os.environ["FALSO_CONTADOR"], "a", encoding="utf-8") as f:
        f.write("x\n")
if os.environ.get("FALSO_MODO") == "erro":
    print("ERRO ffmpeg nao encontrado", flush=True)
    sys.exit(2)

ROTULOS = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unk"]
FRASES = [  # inicio, fim, probabilidades na ordem de ROTULOS
    (1.2, 1.9, 0.97, 0.0, 0.0, 0.01, 0.01, 0.0, 0.01, 0.0, 0.0),  # raiva com rosto neutro -> incongruencia
    (2.1, 2.9, 0.05, 0.0, 0.0, 0.0, 0.05, 0.0, 0.90, 0.0, 0.0),   # tristeza durante o medo do rosto -> congruente
    (3.5, 4.5, 0.0, 0.0, 0.0, 0.99, 0.0, 0.0, 0.01, 0.0, 0.0),    # felicidade
    (4.6, 4.9, 0.50, 0.0, 0.0, 0.10, 0.30, 0.0, 0.10, 0.0, 0.0),  # pouca confianca -> neutro
]
print("ETAPA Voz: extraindo o áudio...", flush=True)
print(f"PROGRESSO 0 {len(FRASES)}", flush=True)
with open(saida + ".parcial", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["inicio", "fim"] + ROTULOS)
    for n, frase in enumerate(FRASES, 1):
        w.writerow(frase)
        print(f"PROGRESSO {n} {len(FRASES)}", flush=True)
os.replace(saida + ".parcial", saida)
print("PRONTO", flush=True)
