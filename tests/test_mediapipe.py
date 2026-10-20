"""Robustez do detector MediaPipe: suavizacao, histerese, calibracao em repouso e pose 3D.

Rodar: python -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from auxiliares import NEUTRO, analisar_sequencia, landmarks, matriz
from facs import CALIBRACAO_ESPERA_MAX, FiltroOneEuro

CABECA = {51, 52, 53, 54, 55, 56, 57, 58}
SORRISO = NEUTRO | {"mouthSmileLeft": 0.8, "mouthSmileRight": 0.8}


def sobrancelha(valor):
    return NEUTRO | {"browInnerUp": valor}


class Suavizacao(unittest.TestCase):
    def test_sinal_constante_nao_muda(self):
        f = FiltroOneEuro(30)
        saidas = [f([0.4, 0.1])[0] for _ in range(10)]
        self.assertTrue(np.allclose(saidas, 0.4))

    def test_tremor_e_atenuado(self):
        f = FiltroOneEuro(30)
        saidas = [f([0.3 + (0.03 if i % 2 else -0.03)])[0] for i in range(60)]
        self.assertLess(np.ptp(saidas[30:]), 0.03)  # entrada oscila 0.06

    def test_degrau_aparece_ja_no_primeiro_frame(self):
        f = FiltroOneEuro(30)
        for _ in range(10):
            f([0.02])
        self.assertGreater(f([0.8])[0], 0.02 + 0.7 * 0.78)

    def test_rosto_perdido_reinicia_o_filtro(self):
        f = FiltroOneEuro(30)
        f([0.9])
        f.reiniciar()
        self.assertEqual(f([0.1])[0], 0.1)


class Histerese(unittest.TestCase):
    """browInnerUp: base 0.02; 0.45 -> 0.44 (liga), 0.29 -> 0.28 (entre 0.7*0.3 e 0.3), 0.2 -> 0.18."""

    def au1(self, sequencia):
        _, resultados = analisar_sequencia([NEUTRO] * 30 + sequencia)
        return 1 in resultados[-1].aus

    def test_au_ativa_se_mantem_logo_abaixo_do_limiar(self):
        self.assertTrue(self.au1([sobrancelha(0.45)] * 10 + [sobrancelha(0.29)] * 10))

    def test_mesmo_valor_nao_liga_a_au(self):
        self.assertFalse(self.au1([sobrancelha(0.29)] * 20))

    def test_au_desliga_bem_abaixo_do_limiar(self):
        self.assertFalse(self.au1([sobrancelha(0.45)] * 10 + [sobrancelha(0.2)] * 10))

    def test_intensidade_abaixo_do_limiar_e_a(self):
        _, resultados = analisar_sequencia([NEUTRO] * 30 + [sobrancelha(0.45)] * 10 + [sobrancelha(0.29)] * 10)
        self.assertEqual(resultados[-1].aus[1].intensidade, "A")


class Calibracao(unittest.TestCase):
    def test_sorriso_no_inicio_nao_entra_no_neutro(self):
        # antes o neutro virava o sorriso e a AU12 sumia do video inteiro
        _, resultados = analisar_sequencia([SORRISO] * 30 + [NEUTRO] * 30 + [SORRISO] * 5)
        self.assertTrue(resultados[59].calibrando)
        self.assertFalse(resultados[60].calibrando)
        self.assertIn(12, resultados[-1].aus)

    def test_sem_repouso_calibra_no_limite_de_espera(self):
        limite = 30 * CALIBRACAO_ESPERA_MAX
        analisador, resultados = analisar_sequencia([SORRISO] * (limite + 1))
        self.assertTrue(resultados[limite - 1].calibrando)
        self.assertFalse(resultados[limite].calibrando)
        self.assertGreater(analisador.base_bs["mouthSmileLeft"], 0.5)  # usou o que tinha


class Pose3D(unittest.TestCase):
    """AU51-58 pela matriz de transformacao facial; o rosto muito virado suspende as AUs faciais."""

    def cabeca(self, m, bs=NEUTRO):
        _, resultados = analisar_sequencia([NEUTRO] * 30 + [(bs, landmarks(), m)] * 5, matriz_padrao=matriz())
        return resultados[-1]

    def test_direcoes(self):
        casos = {51: matriz(yaw=10), 52: matriz(yaw=-10), 53: matriz(pitch=-12), 54: matriz(pitch=12),
                 55: matriz(roll=12), 56: matriz(roll=-12), 57: matriz(distancia=40), 58: matriz(distancia=62)}
        for au, m in casos.items():
            with self.subTest(au=au):
                self.assertEqual(set(self.cabeca(m).aus) & CABECA, {au})

    def test_pose_3d_ignora_os_landmarks(self):
        # a geometria 2D apontaria giro; com a matriz frontal nao ha AU de cabeca
        lm = landmarks({1: (0.56, 0.52)})
        _, resultados = analisar_sequencia([NEUTRO] * 30 + [(NEUTRO, lm)] * 5, matriz_padrao=matriz())
        self.assertEqual(set(resultados[-1].aus) & CABECA, set())

    def test_rosto_muito_virado_suspende_aus_faciais(self):
        r = self.cabeca(matriz(yaw=40), SORRISO)
        self.assertTrue(r.rosto_virado)
        self.assertEqual(set(r.aus), {51})
        self.assertEqual(r.emocoes, {})

    def test_rosto_pouco_virado_mede_tudo(self):
        r = self.cabeca(matriz(yaw=20), SORRISO)
        self.assertFalse(r.rosto_virado)
        self.assertIn(12, r.aus)


if __name__ == "__main__":
    unittest.main()
