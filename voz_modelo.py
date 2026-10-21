"""Modelo emotion2vec+ large (so inferencia), usado pelo voz_worker.py no ambiente do Py-Feat.

emotion2vec+ (Ma et al., https://arxiv.org/abs/2312.15185; pesos em
emotion2vec/emotion2vec_plus_large, FunASR Model License: uso livre com atribuicao aos
autores) e um codificador data2vec 2.0 de audio com uma camada linear para 9 emocoes.

Derivado de funasr/models/emotion2vec (Copyright (c) 2025 FunASR e Copyright (c) Facebook, Inc.
and its affiliates; licenca MIT: https://github.com/modelscope/FunASR/blob/main/LICENSE).
Esta e uma reimplementacao enxuta do caminho de inferencia do FunASR, sem as
partes de treino nem as dependencias do pacote (omegaconf, distutils etc.):
  onda normalizada -> 7 convolucoes (com LayerNorm) -> projecao 512->1024
  -> + codificacao posicional convolucional -> 10 tokens extras na frente
  -> 4 blocos do pre-codificador + 8 blocos principais (atencao com vies ALiBi, pos-norma)
  -> sem os tokens extras -> media no tempo -> linear 1024->9 -> softmax.
Os nomes dos submodulos seguem os do checkpoint, que carrega com strict=True. Conferido contra
o codigo original do FunASR 1.4.16 em audios de exemplo e frases reais: mesmas probabilidades.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DIM = 1024
CABECAS = 16
EXTRAS = 10  # tokens extras do data2vec 2.0
CONVS = [(10, 5)] + [(3, 2)] * 4 + [(2, 2)] * 2  # (kernel, passo), 512 canais
POS_CAMADAS, POS_KERNEL, POS_GRUPOS = 5, 95 // 5, 16
PRE_BLOCOS, BLOCOS = 4, 8


class _Vazio(nn.Module):
    """Contem submodulos com os mesmos nomes do checkpoint (attn, mlp)."""


class Bloco(nn.Module):
    """AltBlock do data2vec 2.0 com layer_norm_first=False (pos-norma)."""

    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.attn = _Vazio()
        self.attn.qkv, self.attn.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.mlp = _Vazio()
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)

    def forward(self, x, alibi):
        b, n, c = x.shape
        q, k, v = self.attn.qkv(x).reshape(b, n, 3, CABECAS, c // CABECAS).permute(2, 0, 3, 1, 4)
        pesos = ((q * (c // CABECAS) ** -0.5) @ k.transpose(-2, -1) + alibi).softmax(-1)
        x = self.norm1(x + self.attn.proj((pesos @ v).transpose(1, 2).reshape(b, n, c)))
        return self.norm2(x + self.mlp.fc2(F.gelu(self.mlp.fc1(x))))


class CodificadorAudio(nn.Module):
    def __init__(self):
        super().__init__()
        self.extra_tokens = nn.Parameter(torch.zeros(1, EXTRAS, DIM))
        self.alibi_scale = nn.Parameter(torch.ones(1, 1, CABECAS, 1, 1))
        # conv_layers.i = (Conv1d, Dropout, (Transpose, LayerNorm, Transpose), GELU)
        canais = [1] + [512] * len(CONVS)
        self.local_encoder = _Vazio()
        self.local_encoder.conv_layers = nn.ModuleList(
            nn.Sequential(nn.Conv1d(canais[i], 512, k, stride=s, bias=False), nn.Identity(),
                          nn.Sequential(nn.Identity(), nn.LayerNorm(512)))
            for i, (k, s) in enumerate(CONVS))
        self.project_features = nn.Sequential(nn.Identity(), nn.LayerNorm(512), nn.Linear(512, DIM))
        self.relative_positional_encoder = nn.Sequential(nn.Identity(), *(
            nn.Sequential(nn.Conv1d(DIM, DIM, POS_KERNEL, padding=POS_KERNEL // 2, groups=POS_GRUPOS))
            for _ in range(POS_CAMADAS)))
        self.context_encoder = _Vazio()
        self.context_encoder.blocks = nn.ModuleList(Bloco() for _ in range(PRE_BLOCOS))
        self.context_encoder.norm = nn.LayerNorm(DIM)

    def forward(self, onda):
        x = onda[:, None]
        for camada in self.local_encoder.conv_layers:
            x = F.gelu(camada[2][1](camada[0](x).transpose(1, 2)).transpose(1, 2))
        x = self.project_features[2](self.project_features[1](x.transpose(1, 2)))
        pos = x.transpose(1, 2)
        for camada in self.relative_positional_encoder[1:]:
            pos = camada[0](pos)
            pos = F.gelu(F.layer_norm(pos.transpose(1, 2), (DIM,)).transpose(1, 2))
        x = x + pos.transpose(1, 2)
        alibi = vies_alibi(x.shape[1], x.device) * self.alibi_scale.clamp_min(0).squeeze(0)
        alibi = F.pad(alibi, (EXTRAS, 0, EXTRAS, 0))
        x = torch.cat([self.extra_tokens.expand(x.shape[0], -1, -1), x], dim=1)
        x = self.context_encoder.norm(x)
        for bloco in self.context_encoder.blocks:
            x = bloco(x, alibi)
        return x, alibi


def vies_alibi(t, device):
    """Vies ALiBi simetrico (1, cabecas, t, t): -inclinacao * |i - j|."""
    inicio = 2 ** (-(2 ** -(math.log2(CABECAS) - 3)))
    inclinacoes = torch.tensor([inicio ** (i + 1) for i in range(CABECAS)], device=device)
    pos = torch.arange(t, device=device)
    return -(inclinacoes[:, None, None] * (pos[None] - pos[:, None]).abs()).unsqueeze(0)


class Emotion2vec(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.modality_encoders = nn.ModuleDict({"AUDIO": CodificadorAudio()})
        self.blocks = nn.ModuleList(Bloco() for _ in range(BLOCOS))
        self.proj = nn.Linear(DIM, classes)

    def forward(self, onda):
        """onda: (1, amostras) a 16 kHz -> probabilidades (classes,)."""
        x = F.layer_norm(onda, onda.shape)
        x, alibi = self.modality_encoders["AUDIO"](x)
        for bloco in self.blocks:
            x = bloco(x, alibi)
        return torch.softmax(self.proj(x[:, EXTRAS:].mean(1)), -1)[0]


def carregar(caminho_pesos, classes):
    """Modelo em modo de avaliacao a partir do model.pt do emotion2vec+ (so os tensores)."""
    ckpt = torch.load(caminho_pesos, map_location="cpu", weights_only=True)
    estado = {k.removeprefix("d2v_model."): v for k, v in ckpt["model"].items()
              if ".decoder." not in k}  # o decodificador so serve para o pre-treino
    modelo = Emotion2vec(classes)
    modelo.load_state_dict(estado, strict=True)
    return modelo.eval()
