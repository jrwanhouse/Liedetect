"""Deteccao de Action Units (FACS) e de emocoes (EMFACS) com o MediaPipe FaceLandmarker.

As AUs faciais vem dos 52 blendshapes do modelo, suavizados no tempo (filtro One-Euro); as AUs
de cabeca (51-58) da rotacao 3D da matriz de transformacao facial. Os primeiros
CALIBRACAO_SEGUNDOS de rosto em repouso definem a linha de base neutra do sujeito, que e
descontada de todos os valores.
"""
import csv
import json
import math
import os
import urllib.request
from collections import namedtuple
from dataclasses import dataclass, field, replace

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from atencao import AVISO, DetectorAtencao

MODELO_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODELO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")

CALIBRACAO_SEGUNDOS = 1.0
# Frames com algum destes blendshapes (brutos) acima do valor nao entram na calibracao:
# fala, sorriso, piscada ou sobrancelha erguida nao sao o rosto neutro
CALIBRACAO_REJEITA = {"jawOpen": 0.3, "mouthSmileLeft": 0.4, "mouthSmileRight": 0.4,
                      "eyeBlinkLeft": 0.5, "eyeBlinkRight": 0.5, "browInnerUp": 0.5}
# Espera por frames em repouso ate este multiplo da calibracao; depois usa o que tiver
CALIBRACAO_ESPERA_MAX = 5
# Filtro One-Euro nos blendshapes (ajustado em video real: ~35% menos oscilacao no limiar,
# e um degrau chega a 75% do valor no primeiro frame, preservando microexpressoes)
SUAVIZACAO_CORTE_HZ = 1.5
SUAVIZACAO_BETA = 3.0
# Histerese: AU ativa so desliga quando o score cai abaixo desta fracao do limiar
HISTERESE_MEDIAPIPE = 0.7
# Rosto alem disto (graus, absolutos) degrada os blendshapes: as AUs faciais sao suspensas
ROSTO_VIRADO_YAW, ROSTO_VIRADO_PITCH = 30.0, 25.0

# AU -> (nome, blendshape base, tem lado esquerdo/direito)
AUS_BLENDSHAPE = {
    1:  ("Elevador interno da sobrancelha", "browInnerUp", False),
    2:  ("Elevador externo da sobrancelha", "browOuterUp", True),
    4:  ("Abaixador da sobrancelha", "browDown", True),
    5:  ("Elevador da palpebra superior", "eyeWide", True),
    6:  ("Elevador da bochecha", "cheekSquint", True),
    7:  ("Tensor da palpebra", "eyeSquint", True),
    9:  ("Franzidor do nariz", "noseSneer", True),
    10: ("Elevador do labio superior", "mouthUpperUp", True),
    12: ("Puxador do canto do labio", "mouthSmile", True),
    14: ("Covinha", "mouthDimple", True),
    15: ("Depressor do canto do labio", "mouthFrown", True),
    16: ("Depressor do labio inferior", "mouthLowerDown", True),
    17: ("Elevador do queixo", "mouthShrugLower", False),
    18: ("Franzidor dos labios (bico)", "mouthPucker", False),
    20: ("Estirador dos labios", "mouthStretch", True),
    22: ("Afunilador dos labios", "mouthFunnel", False),
    23: ("Tensor/pressor dos labios", "mouthPress", True),
    29: ("Projecao da mandibula", "jawForward", False),
    30: ("Mandibula lateral", "jaw", True),
    34: ("Inflar bochechas", "cheekPuff", False),
}
AUS_DERIVADAS = {
    25: "Labios separados",
    26: "Queda da mandibula",
    27: "Estiramento da boca",
    28: "Sugar os labios",
    43: "Olhos fechados",
    45: "Piscada",
    46: "Piscadela",
    51: "Cabeca vira a esquerda",
    52: "Cabeca vira a direita",
    53: "Cabeca para cima",
    54: "Cabeca para baixo",
    55: "Cabeca inclina a esquerda",
    56: "Cabeca inclina a direita",
    57: "Cabeca para frente",
    58: "Cabeca para tras",
    61: "Olhos a esquerda",
    62: "Olhos a direita",
    63: "Olhos para cima",
    64: "Olhos para baixo",
}
# So o Py-Feat mede estas; no MediaPipe a AU24 vem junto com a AU23 (rotulo AU23/24)
AUS_SO_PYFEAT = {11: "Aprofundador nasolabial", 24: "Pressor dos labios"}
NOMES_AU = {au: spec[0] for au, spec in AUS_BLENDSHAPE.items()} | AUS_DERIVADAS | AUS_SO_PYFEAT

# Detectores de AUs e as malhas de pontos que cada um devolve
MEDIAPIPE, PYFEAT, OPENFACE = "mediapipe", "pyfeat", "openface"
# AUs do classificador do Py-Feat; olhos (43/45/46) e cabeca (51-58) vem da malha de 68 pontos
AUS_PYFEAT = [1, 2, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 17, 20, 23, 24, 25, 26, 28, 43]
AUS_MEDIDAS = {MEDIAPIPE: set(NOMES_AU) - set(AUS_SO_PYFEAT),
               PYFEAT: set(AUS_PYFEAT) | {45, 46} | set(range(51, 59))}
# OpenFace 2.2: intensidade 0-5 dessas AUs (AU28 so presenca); olhos e cabeca pela malha de 68 pontos
AUS_OPENFACE = [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26]
AUS_MEDIDAS[OPENFACE] = set(AUS_OPENFACE) | {28, 43, 45, 46} | set(range(51, 59))
MALHA_MEDIAPIPE, MALHA_68 = "mp478", "ibug68"

# AUs do FACS sem sinal correspondente no modelo
NAO_DETECTAVEIS = {
    8: "Labios um em direcao ao outro", 13: "Puxador agudo do labio",
    19: "Mostrar a lingua (o modelo nao emite tongueOut)", 21: "Tensor do pescoco",
    31: "Apertar a mandibula", 32: "Morder o labio", 33: "Soprar", 35: "Sugar as bochechas",
    36: "Protuberancia da lingua", 37: "Limpar os labios", 38: "Dilatar narinas", 39: "Comprimir narinas",
    41: "Palpebra caida", 42: "Fenda palpebral", 44: "Estreitar os olhos",
}

LIMIAR_PADRAO = 0.3
LIMIARES = {25: 0.15, 26: 0.25, 27: 0.65, 43: 0.5, 45: 0.5, 46: 0.5}
LIMIARES |= {au: 0.4 for au in (51, 52, 53, 54, 55, 56, 57, 58, 61, 62, 63, 64)}
# Py-Feat devolve probabilidades: 0.5 e o corte natural; cabeca e olhos seguem a escala do MediaPipe
LIMIAR_PYFEAT = 0.5
LIMIARES_PYFEAT = {au: 0.4 for au in (51, 52, 53, 54, 55, 56, 57, 58)} | {43: 0.5, 45: 0.5}
# OpenFace: score = intensidade/5; ativa a partir de 1 (letra A); AU28 e presenca (0 ou 1)
LIMIAR_OPENFACE = 0.2
LIMIARES_OPENFACE = {au: 0.4 for au in (51, 52, 53, 54, 55, 56, 57, 58)} | {28: 0.5, 43: 0.5, 45: 0.5}
# Score da intensidade E: no OpenFace cada ponto da escala 1-5 vira uma letra (1 = A ... 5 = E)
_TETO_INTENSIDADE = {OPENFACE: 1.2}

# Limiares ajustados pela validacao com codificadores FACS (validacao.py) substituem os padroes
_PASTA = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_LIMIARES = os.path.join(_PASTA, "limiares_aus.json")
ARQUIVOS_LIMIARES = {MEDIAPIPE: ARQUIVO_LIMIARES, PYFEAT: os.path.join(_PASTA, "limiares_aus_pyfeat.json"),
                     OPENFACE: os.path.join(_PASTA, "limiares_aus_openface.json")}
_LIMIARES_ATIVOS = {MEDIAPIPE: LIMIARES, PYFEAT: LIMIARES_PYFEAT, OPENFACE: LIMIARES_OPENFACE}
_LIMIAR_BASE = {MEDIAPIPE: LIMIAR_PADRAO, PYFEAT: LIMIAR_PYFEAT, OPENFACE: LIMIAR_OPENFACE}
_PADROES = {d: {**{au: _LIMIAR_BASE[d] for au in NOMES_AU}, **lim} for d, lim in _LIMIARES_ATIVOS.items()}
LIMIARES_PADRAO = _PADROES[MEDIAPIPE]


def carregar_limiares(caminho=None, detector=MEDIAPIPE):
    """Aplica o arquivo de limiares ({"AU": limiar}) do detector sobre os padroes; retorna os ajustes."""
    caminho = caminho or ARQUIVOS_LIMIARES[detector]
    ativos, base = _LIMIARES_ATIVOS[detector], _LIMIAR_BASE[detector]
    ativos.clear()
    ativos.update({au: v for au, v in _PADROES[detector].items() if v != base})
    ajustes = {}
    if os.path.exists(caminho):
        with open(caminho, encoding="utf-8") as f:
            ajustes = {int(au): float(v) for au, v in json.load(f).items()
                       if int(au) in NOMES_AU and 0 < float(v) < 1}
    ativos.update(ajustes)
    LIMIARES_AJUSTADOS_POR_DETECTOR[detector] = ajustes
    if detector == MEDIAPIPE:
        LIMIARES_AJUSTADOS.clear()
        LIMIARES_AJUSTADOS.update(ajustes)
    return ajustes


def limiar_de(au, detector=MEDIAPIPE):
    return _LIMIARES_ATIVOS[detector].get(au, _LIMIAR_BASE[detector])


def limiar_padrao_de(au, detector=MEDIAPIPE):
    return _PADROES[detector][au]


# Com as palpebras descendo o modelo sobe eyeLookDown e eyeSquint: acima disto o olhar nao e medido
PALPEBRA_MAX_OLHAR = 0.35
LIMIARES_AJUSTADOS = {}  # AUs com limiar vindo de limiares_aus.json (MediaPipe)
LIMIARES_AJUSTADOS_POR_DETECTOR = {}
carregar_limiares(detector=MEDIAPIPE)
carregar_limiares(detector=PYFEAT)
carregar_limiares(detector=OPENFACE)

# Landmarks onde cada AU aparece; AUs bilaterais listam [lado direito do sujeito, lado esquerdo]
PONTOS_AU = {
    1: [107, 336], 2: [70, 300], 4: [9], 5: [159, 386], 6: [205, 425], 7: [145, 374],
    9: [198, 420], 10: [37, 267], 12: [61, 291], 14: [61, 291], 15: [61, 291], 16: [84, 314],
    17: [152], 18: [13], 20: [61, 291], 22: [13], 23: [13], 25: [14], 26: [152],
    27: [152], 28: [14], 29: [152], 30: [172, 397], 34: [205, 425], 43: [159, 386],
    45: [159, 386], 46: [159, 386], 51: [1], 52: [1], 53: [1], 54: [1], 55: [1], 56: [1],
    57: [1], 58: [1], 61: [468, 473], 62: [468, 473], 63: [468, 473], 64: [468, 473],
}

# Mesmo papel na malha de 68 pontos (iBUG) usada pelo Py-Feat; [lado direito, lado esquerdo]
PONTOS_AU_68 = {
    1: [21, 22], 2: [17, 26], 4: [27], 5: [37, 44], 6: [2, 14], 7: [41, 46], 9: [31, 35],
    10: [50, 52], 11: [49, 53], 12: [48, 54], 14: [48, 54], 15: [48, 54], 16: [58, 56], 17: [8],
    18: [62], 20: [48, 54], 22: [62], 23: [62], 24: [62], 25: [66], 26: [8], 27: [8], 28: [62],
    29: [8], 30: [5, 11], 34: [2, 14], 43: [37, 44], 45: [37, 44], 46: [37, 44],
    51: [30], 52: [30], 53: [30], 54: [30], 55: [30], 56: [30], 57: [30], 58: [30],
    61: [37, 44], 62: [37, 44], 63: [37, 44], 64: [37, 44],
}
PONTOS_AU[11] = [206, 426]
PONTOS_AU[24] = [13]
PONTOS_POR_MALHA = {MALHA_MEDIAPIPE: PONTOS_AU, MALHA_68: PONTOS_AU_68}

# Combinacoes EMFACS (prototipos e variantes principais de Ekman & Friesen).
# "U12"/"U14" = AU12/AU14 unilateral.
EMOCOES = {
    "Felicidade": [{6, 12}],
    "Tristeza":   [{1, 4, 15}, {1, 4, 15, 17}, {1, 4, 11, 15}, {6, 15}],
    "Surpresa":   [{1, 2, 5, 26}, {1, 2, 5, 27}, {1, 2, 26}, {1, 2, 5}],
    "Medo":       [{1, 2, 4, 5, 7, 20, 26}, {1, 2, 4, 5, 20, 26}, {1, 2, 4, 5, 20},
                   {1, 2, 4, 5, 25}, {1, 2, 4, 5, 26}, {1, 2, 4, 5, 27}, {1, 2, 4, 5},
                   {1, 2, 4, 20}, {5, 20}],
    "Raiva":      [{4, 5, 7, 23}, {4, 5, 23}, {4, 7, 23}, {4, 5, 7, 24}, {4, 5, 24}, {4, 7, 24},
                   {4, 5, 7}],
    "Nojo":       [{9}, {9, 15, 16}, {9, 17}, {10, 17}, {10, 16, 25}, {10, 15}],
    "Desprezo":   [{"U12"}, {"U14"}],
}
# AU2 (ponta externa da sobrancelha erguida) contradiz a sobrancelha abaixada da raiva
EXCLUSOES = {"Nojo": {12}, "Desprezo": {6}, "Raiva": {2}}

COR_EMOCAO = {  # BGR
    "Felicidade": (0, 215, 255),
    "Tristeza":   (220, 120, 40),
    "Surpresa":   (230, 220, 0),
    "Medo":       (200, 60, 170),
    "Raiva":      (40, 40, 230),
    "Nojo":       (60, 180, 60),
    "Desprezo":   (0, 140, 255),
}
COR_AU_NEUTRA = (200, 200, 200)
COR_ATENCAO = (80, 160, 255)
# emocao vinda do classificador do Py-Feat sem AU que a explique
ROTULO_SEM_AUS = "modelo Py-Feat"


@dataclass
class AU:
    score: float
    intensidade: str  # A (traco) .. E (maxima)
    lado: str = ""    # "L"/"R" quando unilateral


@dataclass
class Resultado:
    tempo: float
    calibrando: bool
    espelhado: bool = False
    malha: str = MALHA_MEDIAPIPE
    landmarks: list | None = None
    aus: dict = field(default_factory=dict)       # num -> AU
    scores: dict = field(default_factory=dict)    # num -> score de toda AU medida, mesmo abaixo do limiar
    emocoes: dict = field(default_factory=dict)   # emocao -> combinacao (set)
    novos_episodios: list = field(default_factory=list)
    alertas: list = field(default_factory=list)
    novos_pontos: list = field(default_factory=list)   # pontos de atencao
    pontos_ativos: list = field(default_factory=list)  # descricoes dos pontos em curso
    rosto_virado: bool = False  # pose extrema: so as AUs de cabeca foram medidas
    voz: str = ""               # emocao da frase falada neste instante (ex.: "Raiva 92%")


def criar_detector():
    """Cria o FaceLandmarker com blendshapes, baixando o modelo na primeira execucao."""
    if not os.path.exists(MODELO_PATH):
        print("Baixando modelo face_landmarker.task...")
        urllib.request.urlretrieve(MODELO_URL, MODELO_PATH)
    opcoes = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODELO_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.7,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    return vision.FaceLandmarker.create_from_options(opcoes)


def intensidade(score, limiar, teto=1.0):
    """Letra A..E; abaixo do limiar (AU mantida pela histerese) vale A."""
    passo = (teto - limiar) / 5
    return "ABCDE"[max(0, min(4, int((score - limiar) / passo + 1e-9)))]  # 1e-9: 0.6-0.2 nao da 0.4 exato


def num_au(token):
    return int(str(token).lstrip("U"))


def rotulo_au(num, au, malha=MALHA_MEDIAPIPE):
    # o MediaPipe nao separa a AU24 da AU23
    nome = "AU23/24" if num == 23 and malha == MALHA_MEDIAPIPE else f"AU{num}"
    return f"{nome}{au.intensidade}" + (f"({au.lado})" if au.lado else "")


def rotulo_combinacao(combo, aus, malha=MALHA_MEDIAPIPE):
    nums = sorted({num_au(t) for t in combo if num_au(t) in aus})
    return "+".join(rotulo_au(n, aus[n], malha) for n in nums)


def classificar_emocoes(aus):
    """Retorna {emocao: combinacao} para cada emocao cuja combinacao de AUs esta ativa."""
    tokens = set(aus) | {f"U{n}" for n in (12, 14) if n in aus and aus[n].lado}
    achadas = {}
    for emocao, combos in EMOCOES.items():
        if EXCLUSOES.get(emocao, set()) & tokens:
            continue
        melhor = max((c for c in combos if c <= tokens), key=len, default=None)
        if melhor:
            achadas[emocao] = melhor
    # Descarta emocao cuja combinacao esta contida na de outra (ex.: 1+2+5 surpresa dentro de 1+2+4+5 medo)
    return {e: c for e, c in achadas.items()
            if not any(c < o for k, o in achadas.items() if k != e)}


# (canto externo do olho direito, do esquerdo, bochecha direita, esquerda, ponta do nariz)
POSE_MEDIAPIPE = (33, 263, 234, 454, 1)
POSE_68 = (36, 45, 0, 16, 30)


def _pose(lm, w, h, indices=POSE_MEDIAPIPE):
    """(yaw, pitch, roll, largura) a partir de pontos que nao se movem com a expressao.

    Os eixos seguem a linha dos olhos (corrige a inclinacao lateral). O pitch usa a distancia
    entre os olhos como escala: o queixo desce quando a boca abre e nao pode servir de referencia.
    """
    p = lambda i: np.array([lm[i].x * w, lm[i].y * h])
    olho_d, olho_e, bochecha_d, bochecha_e, nariz = map(p, indices)
    eixo = olho_e - olho_d
    interocular = np.linalg.norm(eixo)
    horizontal = eixo / interocular
    vertical = np.array([-horizontal[1], horizontal[0]])  # aponta para baixo na imagem
    largura = np.linalg.norm(bochecha_e - bochecha_d)
    yaw = np.dot(nariz - (bochecha_d + bochecha_e) / 2, horizontal) / largura
    pitch = np.dot(nariz - (olho_d + olho_e) / 2, vertical) / interocular
    roll = math.degrees(math.atan2(eixo[1], eixo[0]))
    return np.array([yaw, pitch, roll, largura])


def _pose_matriz(matriz):
    """(yaw, pitch, roll em graus, 1/distancia) da matriz de transformacao facial do MediaPipe.

    Mesmos sinais de _pose (conferido em video real): yaw > 0 e a cabeca virada para a esquerda
    do sujeito, pitch > 0 para baixo, e o ultimo termo cresce quando o rosto se aproxima, como a
    largura do rosto em _pose. Nao depende da expressao nem da perspectiva da imagem.
    """
    m = np.asarray(matriz, dtype=float)
    r = m[:3, :3]
    yaw = math.degrees(math.asin(float(np.clip(-r[2, 0], -1.0, 1.0))))
    pitch = math.degrees(math.atan2(r[2, 1], r[2, 2]))
    roll = -math.degrees(math.atan2(r[1, 0], r[0, 0]))
    return np.array([yaw, pitch, roll, 1.0 / max(abs(m[2, 3]), 1e-6)])


# Desvio (yaw, pitch, roll) que vale o limiar 0.4 em cada medida de pose
LIMITES_POSE_2D = (0.08, 0.08, 8.0)  # razoes da geometria 2D e graus de roll
LIMITES_POSE_3D = (6.0, 8.0, 8.0)    # graus; equivalentes aos 2D nos videos de ajuste


class FiltroOneEuro:
    """Filtro One-Euro (Casiez et al., 2012) sobre um vetor: suaviza muito com o sinal parado
    e pouco em movimento rapido, entao tira o tremor sem atrasar o inicio das expressoes."""

    def __init__(self, fps, corte_hz=SUAVIZACAO_CORTE_HZ, beta=SUAVIZACAO_BETA, corte_derivada_hz=1.0):
        self.te = 1.0 / fps
        self.corte_hz, self.beta, self.corte_derivada_hz = corte_hz, beta, corte_derivada_hz
        self.x = self.dx = None

    def _alfa(self, corte):
        return 1.0 / (1.0 + 1.0 / (2 * math.pi * corte * self.te))

    def reiniciar(self):
        self.x = self.dx = None

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        if self.x is None:
            self.x, self.dx = x, np.zeros_like(x)
            return x
        self.dx = self.dx + self._alfa(self.corte_derivada_hz) * ((x - self.x) / self.te - self.dx)
        self.x = self.x + self._alfa(self.corte_hz + self.beta * np.abs(self.dx)) * (x - self.x)
        return self.x


def _escala(delta, limite):
    """Converte um desvio de pose em score 0..1; vale 0.4 (limiar) quando delta == limite."""
    return min(1.0, abs(delta) / (limite * 2.5))


class AnalisadorBase:
    """Parte comum a todos os detectores: calibracao, cabeca, piscadas, limiares, episodios e atencao.

    Cada detector implementa _medir(frame_bgr, frame_idx, res), preenchendo landmarks, aus,
    scores e emocoes do Resultado.
    """
    detector = MEDIAPIPE
    malha = MALHA_MEDIAPIPE
    limites_pose = LIMITES_POSE_2D
    histerese = 1.0  # 1 = sem histerese

    def __init__(self, fps, espelhado=False, calibracao_segundos=CALIBRACAO_SEGUNDOS):
        """espelhado=True para video de webcam em modo selfie (imagem invertida horizontalmente)."""
        self.fps = fps
        self.espelhado = espelhado
        self.frames_calibracao = max(1, int(fps * calibracao_segundos))
        self._amostras_pose = []
        self.base_pose = None
        self.min_frames_emocao = max(2, round(fps * 0.07))
        self.folga_frames = round(fps * 0.5)
        self.janela_piscadas = int(fps * 5)
        self._frames_fechado = 0
        self.piscadas = 0
        self._rastreio = {e: {"seq": 0, "ausente": 0, "ep": None} for e in EMOCOES}
        self.episodios = []
        self.atencao = DetectorAtencao(fps)
        self._piscou = False
        self._ativas = set()  # AUs ativas no frame anterior (histerese)

    def finalizar(self):
        """Fecha os episodios em aberto no fim do video; retorna os ultimos pontos de atencao."""
        abertos = [r["ep"] for r in self._rastreio.values() if r["ep"] is not None]
        for r in self._rastreio.values():
            r["ep"] = None
        return self.atencao.finalizar(abertos)

    def close(self):
        pass

    def calibrado(self):
        return self.base_pose is not None

    def processar(self, frame_bgr, frame_idx):
        """Analisa um frame (frame_idx comeca em 0).

        Em video espelhado o frame e desespelhado no proprio array antes da analise, para que
        lados (L/R), olhar e movimentos de cabeca fiquem no referencial real do sujeito.
        """
        if self.espelhado:
            frame_bgr[:] = cv2.flip(frame_bgr, 1)
        tempo = frame_idx / self.fps
        res = Resultado(tempo=tempo, calibrando=not self.calibrado(), espelhado=self.espelhado,
                        malha=self.malha)
        self._piscou = False
        self._medir(frame_bgr, frame_idx, res)
        if res.landmarks is None:
            self._ativas = set()

        res.novos_episodios, fechados = self._atualizar_episodios(res, tempo)
        res.novos_pontos, res.pontos_ativos = self.atencao.atualizar(res, self._piscou, fechados)
        if frame_idx > 0 and frame_idx % self.janela_piscadas == 0:
            if self.piscadas > 6:
                res.alertas.append("Frequencia Critica de Piscadas (Estresse)")
            self.piscadas = 0
        return res

    def _medir(self, frame_bgr, frame_idx, res):
        raise NotImplementedError

    def _calibrar_pose(self, pose):
        """Acumula a pose neutra; True quando a calibracao termina neste frame."""
        self._amostras_pose.append(pose)
        if len(self._amostras_pose) >= self.frames_calibracao:
            self.base_pose = np.median(self._amostras_pose, axis=0)
            return True
        return False

    def _olhos(self, s, lados, fechado_e, fechado_d, pisca_e, pisca_d):
        """AU43 (fechados > 0.5 s), AU45 (piscada) e AU46 (piscadela); conta as piscadas."""
        if fechado_e and fechado_d:
            if self._frames_fechado == 0:
                self.piscadas += 1
                self._piscou = True
            self._frames_fechado += 1
            s[43 if self._frames_fechado > self.fps * 0.5 else 45] = min(pisca_e, pisca_d)
        else:
            self._frames_fechado = 0
            lados[46] = (pisca_e, pisca_d)
            s[46] = max(pisca_e, pisca_d)

    def _cabeca(self, pose, s):
        """AU51-58 pelo desvio em relacao a pose neutra da calibracao."""
        d_yaw, d_pitch, d_roll = pose[:3] - self.base_pose[:3]
        razao_largura = pose[3] / self.base_pose[3]
        lim_yaw, lim_pitch, lim_roll = self.limites_pose
        s[51 if d_yaw > 0 else 52] = _escala(d_yaw, lim_yaw)
        s[53 if d_pitch < 0 else 54] = _escala(d_pitch, lim_pitch)
        s[55 if d_roll > 0 else 56] = _escala(d_roll, lim_roll)
        if abs(d_yaw) < lim_yaw:
            if razao_largura > 1:
                s[57] = _escala(razao_largura - 1, 0.15)
            else:
                s[58] = _escala(1 - razao_largura, 0.13)

    def _limiarizar(self, s, lados):
        """Scores -> AUs ativas, com intensidade e lado quando unilateral.

        Com histerese, uma AU ja ativa so desliga abaixo de histerese * limiar.
        """
        limiares, base = _LIMIARES_ATIVOS[self.detector], _LIMIAR_BASE[self.detector]
        aus = {}
        for num, score in s.items():
            limiar = limiares.get(num, base)
            corte = limiar * self.histerese if num in self._ativas else limiar
            if score < corte:
                continue
            lado = ""
            if num in lados:
                e, d = lados[num]
                if e >= corte and d < limiar * 0.5:
                    lado = "L"
                elif d >= corte and e < limiar * 0.5:
                    lado = "R"
            if num == 46 and not lado:
                continue  # os dois olhos meio fechados nao e piscadela
            teto = _TETO_INTENSIDADE.get(self.detector, 1.0)
            if num == 26 and 27 in limiares:  # a AU26 vai ate onde comeca a AU27
                teto = limiares[27]
            aus[num] = AU(score, intensidade(score, limiar, teto), lado)
        self._ativas = set(aus)
        return aus


    def _atualizar_episodios(self, res, tempo):
        novos, fechados = [], []
        for emocao, r in self._rastreio.items():
            if emocao in res.emocoes:
                r["ausente"] = 0
                r["seq"] += 1
                if r["seq"] == 1:
                    r["inicio"] = tempo
                    r["aus"] = rotulo_combinacao(res.emocoes[emocao], res.aus, res.malha) or ROTULO_SEM_AUS
                if r["ep"] is not None:
                    r["ep"]["fim"] = tempo
                elif r["seq"] >= self.min_frames_emocao:
                    r["ep"] = {"emocao": emocao, "inicio": r["inicio"], "fim": tempo, "aus": r["aus"]}
                    self.episodios.append(r["ep"])
                    novos.append(r["ep"])
            else:
                r["seq"] = 0
                if r["ep"] is not None:
                    r["ausente"] += 1
                    if r["ausente"] > self.folga_frames:
                        fechados.append(r["ep"])
                        r["ep"] = None
        return novos, fechados


class AnalisadorFACS(AnalisadorBase):
    """AUs pelos blendshapes do MediaPipe FaceLandmarker.

    Os blendshapes passam pelo filtro One-Euro antes da linha de base; a calibracao so usa
    frames em repouso (CALIBRACAO_REJEITA); a pose vem da matriz 3D do modelo (ou da geometria
    2D, se o modelo nao a devolver).

    Uma linha de base movel (percentil baixo da janela) foi testada e descartada: durante a fala
    ela fica abaixo do neutro e infla AU23/AU28/AU7 (ex.: AU23 de 4% para 44% dos frames).
    """
    histerese = HISTERESE_MEDIAPIPE

    def __init__(self, fps, espelhado=False, calibracao_segundos=CALIBRACAO_SEGUNDOS):
        super().__init__(fps, espelhado, calibracao_segundos)
        self.detector_mp = criar_detector()
        self.filtro = FiltroOneEuro(fps)
        self._chaves = None           # ordem dos blendshapes nos vetores
        self._amostras_cal = []       # (blendshapes, pose) de todo frame da calibracao
        self._amostras_quietas = []   # so os frames em repouso
        self.base_bs = None           # linha de base {blendshape: valor}
        self._pose_3d = None          # decidido no primeiro rosto: a matriz 3D veio?

    def close(self):
        self.detector_mp.close()

    def calibrado(self):
        return self.base_bs is not None

    def _medir_pose(self, r, lm, w, h):
        """Pose do frame; None se o modo 3D esta ativo e a matriz faltou."""
        matrizes = getattr(r, "facial_transformation_matrixes", None)
        if self._pose_3d is None:
            self._pose_3d = bool(matrizes)
            if self._pose_3d:
                self.limites_pose = LIMITES_POSE_3D
        if self._pose_3d:
            return _pose_matriz(matrizes[0]) if matrizes else None
        return _pose(lm, w, h)

    def _rosto_virado(self, pose):
        """Pose absoluta extrema (so no modo 3D, que mede angulos reais)."""
        return bool(self._pose_3d and pose is not None
                    and (abs(pose[0]) > ROSTO_VIRADO_YAW or abs(pose[1]) > ROSTO_VIRADO_PITCH))

    def _medir(self, frame_bgr, frame_idx, res):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        r = self.detector_mp.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                              int(res.tempo * 1000))
        if not r.face_landmarks:
            self.filtro.reiniciar()  # sem rosto: nao mistura com o proximo que aparecer
            return
        lm = r.face_landmarks[0]
        bruto = {c.category_name: c.score for c in r.face_blendshapes[0]}
        if self._chaves is None:
            self._chaves = list(bruto)
        vetor = self.filtro([bruto.get(k, 0.0) for k in self._chaves])
        bs = dict(zip(self._chaves, vetor.tolist()))
        pose = self._medir_pose(r, lm, w, h)
        virado = self._rosto_virado(pose)
        res.landmarks = lm
        res.rosto_virado = virado
        if self.base_bs is None:
            if pose is not None:
                self._calibrar(bs, pose, virado)
            return
        res.aus, res.scores = self._calcular_aus(bs, pose, virado)
        res.emocoes = classificar_emocoes(res.aus)

    def _calibrar(self, bs, pose, virado):
        """Acumula o neutro; termina com frames_calibracao frames em repouso ou, no limite de
        espera, com os em repouso que houver (ou todos, se forem poucos)."""
        self._amostras_cal.append((bs, pose))
        if not virado and all(bs.get(k, 0.0) <= v for k, v in CALIBRACAO_REJEITA.items()):
            self._amostras_quietas.append((bs, pose))
        n = self.frames_calibracao
        if len(self._amostras_quietas) >= n:
            amostras = self._amostras_quietas
        elif len(self._amostras_cal) >= n * CALIBRACAO_ESPERA_MAX:
            poucas = len(self._amostras_quietas) < max(1, n // 3)
            amostras = self._amostras_cal if poucas else self._amostras_quietas
        else:
            return
        base = np.median([[a[k] for k in self._chaves] for a, _ in amostras], axis=0)
        self.base_bs = dict(zip(self._chaves, base.tolist()))
        self.base_pose = np.median([p for _, p in amostras], axis=0)
        self._amostras_cal, self._amostras_quietas = [], []

    def _calcular_aus(self, bs_bruto, pose, virado=False):
        bs = {k: max(0.0, (v - self.base_bs[k]) / (1 - self.base_bs[k])) if self.base_bs[k] < 1 else 0.0
              for k, v in bs_bruto.items()}
        s, lados = {}, {}
        for au, (_, base, bilateral) in AUS_BLENDSHAPE.items():
            if bilateral:
                lados[au] = (bs[base + "Left"], bs[base + "Right"])
                s[au] = max(lados[au])
            else:
                s[au] = bs[base]

        pisca_e, pisca_d = bs["eyeBlinkLeft"], bs["eyeBlinkRight"]
        fechado = (pisca_e >= LIMIARES[45], pisca_d >= LIMIARES[45])
        # O FACS nao codifica AU5/AU7 com a palpebra fechada, e o modelo sobe eyeSquint ao fechar o olho
        for au in (5, 7):
            lados[au] = tuple(0.0 if f else v for v, f in zip(lados[au], fechado))
            s[au] = max(lados[au])

        # O MediaPipe quase nao ativa cheekSquint: o estreitamento do olho (eyeSquint) conta
        # como AU6 durante o sorriso (Duchenne) e como AU7 fora dele.
        if s[12] >= LIMIAR_PADRAO:
            lados[6] = tuple(max(a, b) for a, b in zip(lados[6], lados[7]))
            s[6], s[7], lados[7] = max(lados[6]), 0.0, (0.0, 0.0)

        jaw = bs["jawOpen"]
        s[25] = max(jaw, s[16])
        s[26] = jaw if jaw < LIMIARES[27] else 0.0
        s[27] = jaw if jaw >= LIMIARES[27] else 0.0
        s[28] = max(bs["mouthRollUpper"], bs["mouthRollLower"])

        self._olhos(s, lados, *fechado, pisca_e, pisca_d)
        if max(pisca_e, pisca_d) < PALPEBRA_MAX_OLHAR:  # olhar so e confiavel com olhos abertos
            s[61] = (bs["eyeLookOutLeft"] + bs["eyeLookInRight"]) / 2
            s[62] = (bs["eyeLookInLeft"] + bs["eyeLookOutRight"]) / 2
            s[63] = (bs["eyeLookUpLeft"] + bs["eyeLookUpRight"]) / 2
            s[64] = (bs["eyeLookDownLeft"] + bs["eyeLookDownRight"]) / 2

        if virado:  # blendshapes nao confiaveis: so a cabeca e medida
            s = {au: v for au, v in s.items() if 51 <= au <= 58}
            lados = {}
        if pose is not None:
            self._cabeca(pose, s)
        return self._limiarizar(s, lados), s


Ponto = namedtuple("Ponto", "x y")


def compactar(res):
    """Copia do Resultado so com o necessario para redesenhar o frame depois (player de revisao)."""
    landmarks = None
    if res.landmarks is not None:
        indices = {i for num in res.aus for i in PONTOS_POR_MALHA[res.malha].get(num, [])}
        landmarks = {i: Ponto(res.landmarks[i].x, res.landmarks[i].y) for i in indices}
    return replace(res, landmarks=landmarks, novos_episodios=[], alertas=[], novos_pontos=[])


def formatar_tempo(segundos):
    return f"{int(segundos) // 60:02d}:{int(segundos) % 60:02d}"


def desenhar(frame, res):
    """Marca no frame as AUs ativas (na cor da emocao que integram) e lista as emocoes."""
    h, w = frame.shape[:2]
    escala = max(0.45, w / 1600)
    fonte = cv2.FONT_HERSHEY_SIMPLEX
    linhas = [(f"Tempo: {formatar_tempo(res.tempo)}", (255, 255, 255))]
    if res.espelhado:
        linhas.append(("Webcam: espelhamento corrigido", (255, 255, 255)))
    if res.calibrando:
        linhas.append(("Calibrando - mantenha o rosto neutro", (0, 200, 255)))
    if res.rosto_virado:
        linhas.append(("Rosto muito virado - AUs faciais suspensas", (0, 200, 255)))

    if res.landmarks is not None:
        cor_au = {}
        for emocao, combo in res.emocoes.items():
            for t in combo:
                cor_au[num_au(t)] = COR_EMOCAO[emocao]
        for num, au in sorted(res.aus.items()):
            pontos = PONTOS_POR_MALHA[res.malha].get(num, [])
            if au.lado and len(pontos) == 2:
                pontos = [pontos[0] if au.lado == "R" else pontos[1]]
            cor = cor_au.get(num, COR_AU_NEUTRA)
            for i, idx in enumerate(pontos):
                x, y = int(res.landmarks[idx].x * w), int(res.landmarks[idx].y * h)
                cv2.circle(frame, (x, y), max(3, int(4 * escala)), cor, -1)
                if i == 0:
                    cv2.putText(frame, f"{num}{au.intensidade}", (x + 6, y - 6), fonte,
                                escala * 0.7, cor, 1, cv2.LINE_AA)
        for emocao, combo in res.emocoes.items():
            linhas.append((f"{emocao}: {rotulo_combinacao(combo, res.aus, res.malha) or ROTULO_SEM_AUS}",
                           COR_EMOCAO[emocao]))
        for descricao in res.pontos_ativos:
            linhas.append((f"Atencao: {descricao}", COR_ATENCAO))
    if res.voz:
        linhas.append((f"Voz: {res.voz}", COR_EMOCAO.get(res.voz.rsplit(" ", 1)[0], (255, 255, 255))))
    if res.landmarks is not None:
        if res.aus:
            linhas.append(("AUs: " + " ".join(rotulo_au(n, a, res.malha) for n, a in sorted(res.aus.items())),
                           COR_AU_NEUTRA))

    altura_linha = int(30 * escala * 1.4)
    for i, (texto, cor) in enumerate(linhas):
        pos = (15, 15 + altura_linha * (i + 1))
        cv2.putText(frame, texto, pos, fonte, escala, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, texto, pos, fonte, escala, cor, 1, cv2.LINE_AA)


def salvar_relatorio(caminho, episodios, alertas, pontos=(), frases_voz=()):
    """Grava CSV (separador ;) com episodios de emocao, frases com emocao na voz, pontos de
    atencao e alertas (tempo, texto)."""
    with open(caminho, "w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f, delimiter=";")
        wr.writerow([f"# {AVISO}"])
        wr.writerow(["tipo", "inicio", "fim", "duracao_s", "descricao", "aus"])
        for ep in sorted(episodios, key=lambda e: e["inicio"]):
            wr.writerow(["emocao", formatar_tempo(ep["inicio"]), formatar_tempo(ep["fim"]),
                         f"{ep['fim'] - ep['inicio']:.2f}", ep["emocao"], ep["aus"]])
        for f in frases_voz:
            if f["emocao"] != "Neutro":
                wr.writerow(["voz", formatar_tempo(f["inicio"]), formatar_tempo(f["fim"]),
                             f"{f['fim'] - f['inicio']:.2f}", f"{f['emocao']} ({f['confianca']:.0%})", ""])
        for p in sorted(pontos, key=lambda p: p["inicio"]):
            wr.writerow(["atencao", formatar_tempo(p["inicio"]), formatar_tempo(p["fim"]),
                         f"{p['fim'] - p['inicio']:.2f}", f"{p['tipo']}: {p['descricao']}", ""])
        for tempo, texto in alertas:
            wr.writerow(["alerta", formatar_tempo(tempo), "", "", texto, ""])
