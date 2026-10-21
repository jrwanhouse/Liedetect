"""Testes das emocoes na voz (voz.py, voz_worker.py) sem PyTorch: worker falso com o mesmo protocolo.

O teste com o modelo de verdade so roda com LIEDETECT_TESTE_VOZ=<video ou audio com fala>
(baixa ~1,9 GB na primeira vez e leva ~0,5 s por segundo de fala em CPU).

Rodar: python -m unittest discover -s tests -v
"""
import csv
import os
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import auxiliares
import facs
import preferencias
import projeto
import pyfeat_backend
import voz
import voz_worker
from analise import descrever_evento, executar_analise, resumir_perguntas, separar_resultados
from atencao import incongruencias_voz, linhas_resumo
from test_medo import MEDO

FPS = 30
FALSO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "falso_voz_worker.py")


class Segmentacao(unittest.TestCase):
    """Frases pelas pausas, como o librosa.effects.split(top_db=25) do exemplo."""

    @staticmethod
    def audio(*partes):
        taxa = voz_worker.TAXA
        t = np.arange(int(taxa * 20)) / taxa
        tom = (0.5 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        return np.concatenate([tom[:int(taxa * s)] if fala else np.zeros(int(taxa * s), np.float32)
                               for fala, s in partes])

    def frases_s(self, audio):
        return [(round(i / voz_worker.TAXA, 1), round(f / voz_worker.TAXA, 1)) for i, f in voz_worker.segmentar(audio)]

    def test_pausa_curta_nao_separa_e_longa_separa(self):
        frases = self.frases_s(self.audio((0, 1), (1, 1.5), (0, 0.2), (1, 1), (0, 1.0), (1, 1.5), (0, 1)))
        self.assertEqual(len(frases), 2)
        self.assertAlmostEqual(frases[0][0], 1.0, delta=0.1)
        self.assertAlmostEqual(frases[0][1], 3.7, delta=0.15)  # 1.5 + 0.2 + 1 juntos

    def test_frase_curta_fica_de_fora(self):
        self.assertEqual(self.frases_s(self.audio((0, 1), (1, 0.6), (0, 1))), [])

    def test_frase_longa_e_dividida(self):
        frases = self.frases_s(self.audio((0, 0.5), (1, 17), (0, 0.5)))
        self.assertEqual(len(frases), 3)
        self.assertTrue(all(f - i <= voz_worker.FRASE_MAX_S for i, f in frases))

    def test_silencio_e_audio_vazio(self):
        self.assertEqual(voz_worker.segmentar(np.zeros(16000 * 3, np.float32)), [])
        self.assertEqual(voz_worker.segmentar(np.zeros(0, np.float32)), [])


class Leitura(unittest.TestCase):
    def test_rotulos_e_limiar(self):
        with tempfile.TemporaryDirectory() as tmp:
            caminho = os.path.join(tmp, "voz.csv")
            with open(caminho, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f, delimiter=";")
                w.writerow(["inicio", "fim"] + voz_worker.ROTULOS)
                # angry disgusted fearful happy neutral other sad surprised unk
                w.writerow([0, 1.5, 0.95, 0, 0, 0.02, 0.02, 0, 0.01, 0, 0])
                w.writerow([2, 3.5, 0.5, 0, 0, 0.1, 0.3, 0, 0.1, 0, 0])
                w.writerow([4, 6, 0, 0, 0, 0.99, 0, 0, 0.01, 0, 0])
                w.writerow([7, 8, 0, 0.8, 0.1, 0, 0.1, 0, 0, 0, 0])
                w.writerow([9, 10, 0, 0, 0.05, 0, 0.05, 0.9, 0, 0, 0])
            frases = voz.carregar(caminho)
        self.assertEqual([f["emocao"] for f in frases], ["Raiva", "Neutro", "Felicidade", "Nojo", "Neutro"])
        self.assertEqual(voz.rotulo(frases[0]), "Raiva 95%")
        self.assertEqual(set(voz.EMOCOES_VOZ), set(voz_worker.ROTULOS))
        self.assertTrue(set(voz.EMOCOES_VOZ.values()) - {"Neutro"} <= set(facs.EMOCOES))


class Incongruencia(unittest.TestCase):
    FRASE = {"inicio": 1.0, "fim": 2.0, "emocao": "Raiva", "confianca": 0.9}

    def pontos(self, episodios, presenca=1.0, frase=None):
        return incongruencias_voz([frase or self.FRASE], episodios, lambda i, f: presenca)

    def test_voz_com_raiva_e_rosto_neutro(self):
        p = self.pontos([])
        self.assertEqual(len(p), 1)
        self.assertIn("rosto neutro", p[0]["descricao"])

    def test_sorriso_com_voz_de_raiva_tambem_e_incongruente(self):
        p = self.pontos([{"emocao": "Felicidade", "inicio": 1.5, "fim": 1.8}])
        self.assertIn("com Felicidade", p[0]["descricao"])

    def test_rosto_com_emocao_negativa_e_congruente(self):
        self.assertEqual(self.pontos([{"emocao": "Medo", "inicio": 0.5, "fim": 1.2}]), [])

    def test_sem_rosto_visivel_nao_compara(self):
        self.assertEqual(self.pontos([], presenca=0.2), [])

    def test_voz_com_medo_ou_nojo_tambem_conta(self):
        for emocao in ("Medo", "Nojo"):
            self.assertEqual(len(self.pontos([], frase=dict(self.FRASE, emocao=emocao))), 1)

    def test_voz_feliz_surpresa_ou_neutra_nao_gera_ponto(self):
        for emocao in ("Felicidade", "Surpresa", "Neutro"):
            self.assertEqual(self.pontos([], frase=dict(self.FRASE, emocao=emocao)), [])


class AnaliseComVoz(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = os.path.join(cls.tmp.name, "entrevista.mp4")
        # 1 s de calibracao, 1 s neutro, 1 s de medo, 2 s neutro
        cls.sequencia = [auxiliares.NEUTRO] * 60 + [MEDO] * 30 + [auxiliares.NEUTRO] * 60
        out = cv2.VideoWriter(cls.video, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
        for i in range(len(cls.sequencia)):
            out.write(np.full((48, 64, 3), i % 255, np.uint8))
        out.release()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        self.pasta = tempfile.mkdtemp(dir=self.tmp.name)
        for p in (mock.patch.object(facs, "criar_detector", lambda: auxiliares.DetectorFalso(self.sequencia)),
                  mock.patch.object(voz, "WORKER", FALSO),
                  mock.patch.object(voz, "tem_audio", lambda video: True),
                  mock.patch.object(pyfeat_backend, "localizar_python", lambda configurado="": sys.executable)):
            p.start()
            self.addCleanup(p.stop)

    def analisar(self, **cfg):
        eventos = []
        cfg = {"webcam_espelhada": False, "calibracao_segundos": 1.0, "salvar_recortes": False,
               "emocoes_voz": True} | cfg
        dados = executar_analise(self.video, cfg, self.pasta, ao_evento=lambda t, d: eventos.append((t, d)))
        return dados, eventos

    def test_frases_eventos_incongruencia_e_quadros(self):
        dados, eventos = self.analisar()
        frases = dados["frases_voz"]
        self.assertTrue(dados["completa"])
        self.assertEqual([f["emocao"] for f in frases], ["Raiva", "Tristeza", "Felicidade", "Neutro"])
        voz_eventos = [d for t, d in eventos if t == "voz"]
        self.assertEqual([f["emocao"] for f in voz_eventos], ["Raiva", "Tristeza", "Felicidade"])
        texto, categoria, tempo = descrever_evento("voz", voz_eventos[0])
        self.assertIn("Voz: Raiva 97%", texto)
        self.assertEqual((categoria, tempo), ("Raiva", 1.2))

        # so a raiva com o rosto neutro e incongruente; a tristeza coincide com o medo do rosto
        inc = [p for p in dados["pontos"] if p["tipo"] == "Incongruencia rosto/voz"]
        self.assertEqual([p["inicio"] for p in inc], [1.2])
        self.assertIn(("atencao", inc[0]), eventos)

        # a voz da frase aparece nos frames dela (player de revisao)
        self.assertEqual(dados["resultados"][int(1.5 * FPS)].voz, "Raiva 97%")
        self.assertEqual(dados["resultados"][int(3.2 * FPS)].voz, "")
        with open(os.path.join(self.pasta, "relatorio_emocoes.csv"), encoding="utf-8-sig") as f:
            self.assertIn("Raiva (97%)", f.read())

    def test_resumo_por_pergunta_e_projeto(self):
        dados, _ = self.analisar()
        perguntas = [(1.0, "Onde estava?"), (3.0, "Conhecia a vitima?")]
        linhas = [t for t, _ in linhas_resumo(resumir_perguntas(perguntas, dados, self.pasta))]
        self.assertIn("Voz: Raiva, Tristeza", linhas[0])
        self.assertIn("Voz: Felicidade", linhas[1])

        proj = projeto.novo(self.video, preferencias.PADRAO, os.path.join(self.pasta, "caso.liedetect"))
        proj.analise, proj.resultados = separar_resultados(dados)
        projeto.salvar(proj)
        reaberto = projeto.abrir(proj.caminho)
        self.assertTrue(reaberto.emocoes_voz)
        self.assertEqual(reaberto.analise["frases_voz"], dados["frases_voz"])
        self.assertEqual(reaberto.resultados[int(1.5 * FPS)].voz, "Raiva 97%")

    def test_cache_reaproveita_a_extracao(self):
        contador = os.path.join(self.pasta, "execucoes.txt")
        with mock.patch.dict(os.environ, {"FALSO_CONTADOR": contador}):
            self.analisar()
            dados, _ = self.analisar()
        with open(contador, encoding="utf-8") as f:
            self.assertEqual(len(f.readlines()), 1)
        self.assertEqual(len(dados["frases_voz"]), 4)

    def test_erro_vira_alerta_e_a_analise_continua(self):
        with mock.patch.dict(os.environ, {"FALSO_MODO": "erro"}):
            dados, eventos = self.analisar()
        self.assertEqual(dados["frases_voz"], [])
        self.assertTrue(any("Emoções na voz indisponíveis: ffmpeg nao encontrado" in a[1] for a in dados["alertas"]))
        self.assertEqual([e["emocao"] for e in dados["episodios"]], ["Medo"])

    def test_desligado_ou_sem_audio(self):
        dados, eventos = self.analisar(emocoes_voz=False)
        self.assertEqual(dados["frases_voz"], [])
        with mock.patch.object(voz, "tem_audio", lambda video: False):
            dados, _ = self.analisar()
        self.assertEqual((dados["frases_voz"], dados["alertas"]), ([], []))


@unittest.skipUnless(os.environ.get("LIEDETECT_TESTE_VOZ"), "defina LIEDETECT_TESTE_VOZ=<video com fala>")
class ModeloReal(unittest.TestCase):
    def test_worker_real(self):
        python = pyfeat_backend.localizar_python()
        self.assertIsNotNone(python, "ambiente do Py-Feat nao encontrado")
        with tempfile.TemporaryDirectory() as tmp:
            saida = os.path.join(tmp, "voz.csv")
            voz.extrair(os.environ["LIEDETECT_TESTE_VOZ"], saida, python)
            frases = voz.carregar(saida)
        self.assertTrue(frases, "nenhuma frase de fala encontrada")
        self.assertTrue(all(0 <= f["confianca"] <= 1 and f["fim"] > f["inicio"] for f in frases))


if __name__ == "__main__":
    unittest.main()
