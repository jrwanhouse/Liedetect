"""Testes da interface web (web.py): API, eventos ao vivo, video com Range e fluxo de projeto.

Rodar: python -m unittest discover -s tests -v
"""
import gzip
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

import auxiliares  # noqa: F401  (aplica compat antes do resto)
import cv2
import numpy as np

import facs
import preferencias
import web
from test_medo import MEDO

FPS = 30


def criar_video(caminho, frames):
    out = cv2.VideoWriter(caminho, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (64, 48))
    for i in range(frames):
        out.write(np.full((48, 64, 3), i % 255, np.uint8))
    out.release()


class ServidorWeb(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = os.path.join(cls.tmp.name, "entrevista.mp4")
        # 1 s de calibracao, 1 s neutro, 1 s de medo, 1 s neutro
        cls.sequencia = [auxiliares.NEUTRO] * 60 + [MEDO] * 30 + [auxiliares.NEUTRO] * 30
        criar_video(cls.video, len(cls.sequencia))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        detector = mock.patch.object(facs, "criar_detector", lambda: auxiliares.DetectorFalso(self.sequencia))
        detector.start()
        self.addCleanup(detector.stop)
        self.pasta = tempfile.mkdtemp(dir=self.tmp.name)
        prefs = dict(preferencias.PADRAO, modo_player="revisao", salvar_recortes=False)
        self.servidor = web.criar_servidor(prefs, os.path.join(self.pasta, "prefs.json"),
                                           os.path.join(self.pasta, "projetos"), porta=0)
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()
        self.addCleanup(self._parar)
        self.base = f"http://127.0.0.1:{self.servidor.server_port}"

    def _parar(self):
        self.servidor.app.encerrar()
        self.servidor.shutdown()
        self.servidor.server_close()

    # --- auxiliares ---
    def pedir(self, rota, json_=None, corpo=None, cabecalhos=None, metodo=None):
        dados = json.dumps(json_).encode() if json_ is not None else corpo
        req = urllib.request.Request(self.base + rota, data=dados, method=metodo or ("POST" if dados is not None else "GET"),
                                     headers={"Content-Type": "application/json", **(cabecalhos or {})})
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, dict(resp.headers), resp.read()

    def api(self, rota, json_=None, corpo=None):
        return json.loads(self.pedir(rota, json_, corpo)[2])

    def erro(self, rota, json_=None):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.pedir(rota, json_)
        self.assertEqual(ctx.exception.code, 400)
        with ctx.exception:
            return json.loads(ctx.exception.read())["erro"]

    def novo_projeto(self, nome="caso"):
        return self.api("/api/projeto/novo", {"video": self.video, "nome": nome})

    def analisar(self):
        self.api("/api/analisar", {})
        fim = time.monotonic() + 60
        while self.api("/api/estado")["analisando"]:
            if time.monotonic() > fim:
                raise TimeoutError("analise nao terminou")
            time.sleep(0.05)
        return self.api("/api/estado")

    # --- testes ---
    def test_pagina_e_constantes(self):
        status, cabecalhos, corpo = self.pedir("/")
        self.assertEqual(status, 200)
        self.assertIn(b"SISTEMA FACS", corpo)
        for arquivo in ("app.js", "estilo.css"):
            self.assertEqual(self.pedir(f"/static/{arquivo}")[0], 200)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.pedir("/static/../web.py")
        ctx.exception.close()
        c = self.api("/api/constantes")
        self.assertEqual(c["emocoes"], list(facs.EMOCOES))
        self.assertEqual(c["pontos"]["mp478"]["12"], facs.PONTOS_AU[12])

    def test_criar_analisar_perguntas_e_reabrir(self):
        estado = self.novo_projeto()
        proj = estado["projeto"]
        self.assertTrue(proj["caminho"].endswith("caso.liedetect"))
        self.assertIsNone(proj["analise"])
        self.assertIn("já existe", self.erro("/api/projeto/novo", {"video": self.video, "nome": "caso"}).lower())

        estado = self.analisar()
        a = estado["projeto"]["analise"]
        self.assertEqual([e["emocao"] for e in a["episodios"]], ["Medo"])
        self.assertAlmostEqual(a["episodios"][0]["inicio"], 2.0, delta=1 / FPS)
        self.assertFalse(estado["projeto"]["modificado"], "analise deveria ser salva automaticamente")
        self.assertTrue(any("Medo" in e["texto"] for e in estado["projeto"]["eventos"]))

        # resultados por frame do player de revisao, comprimidos
        _, cabecalhos, corpo = self.pedir("/api/quadros", cabecalhos={"Accept-Encoding": "gzip"})
        self.assertEqual(cabecalhos["Content-Encoding"], "gzip")
        quadros = json.loads(gzip.decompress(corpo))
        self.assertEqual(len(quadros), len(self.sequencia))
        self.assertTrue(quadros[0]["c"])                      # calibrando
        self.assertIn("1", quadros[70]["aus"])                 # AU1 no medo
        self.assertIn("Medo", quadros[70]["emo"])

        # perguntas: marcar, remover e importar recalculam eventos e resumo
        for t, texto in [(0.5, "Nome?"), (1.8, "Onde estava?"), (3.2, "")]:
            estado = self.api("/api/perguntas/marcar", {"tempo": t, "texto": texto})
        self.assertTrue(estado["projeto"]["modificado"])
        self.assertEqual(len(estado["projeto"]["resumo"]), 3)
        estado = self.api("/api/perguntas/remover", {"tempo": 1.8, "texto": "Onde estava?"})
        self.assertEqual([q[1] for q in estado["projeto"]["perguntas"]], ["Nome?", ""])
        self.assertIn("não encontrada", self.erro("/api/perguntas/remover", {"tempo": 9, "texto": "x"}))
        estado = self.api("/api/perguntas/importar?nome=p.txt", corpo="00:02;Importada\n".encode())
        self.assertIn("Importada", [q[1] for q in estado["projeto"]["perguntas"]])
        self.api("/api/projeto/salvar", {})

        # outro servidor abre o mesmo projeto com tudo restaurado
        self.api("/api/projeto/abrir", {"caminho": "caso"})
        estado = self.api("/api/estado")
        self.assertEqual(len(estado["projeto"]["perguntas"]), 3)
        self.assertEqual([p["nome"] for p in self.api("/api/projetos")["projetos"]], ["caso"])

    def test_eventos_ao_vivo(self):
        self.novo_projeto()
        recebidos = []
        resposta = urllib.request.urlopen(self.base + "/api/eventos", timeout=30)

        def ler():
            tipo = None
            for linha in resposta:
                linha = linha.decode().strip()
                if linha.startswith("event:"):
                    tipo = linha[6:].strip()
                elif linha.startswith("data:"):
                    recebidos.append((tipo, json.loads(linha[5:])))
                    if tipo == "concluido":
                        return
        leitor = threading.Thread(target=ler, daemon=True)
        leitor.start()
        time.sleep(0.2)
        self.analisar()
        leitor.join(timeout=30)
        resposta.close()
        tipos = {t for t, _ in recebidos}
        self.assertTrue({"status", "quadro", "linha_tempo", "evento", "concluido"} <= tipos, tipos)
        evento = next(d for t, d in recebidos if t == "evento")
        self.assertIn("Medo", evento["texto"])
        self.assertEqual(evento["cor"], web.hex_bgr(facs.COR_EMOCAO["Medo"]))

    def test_video_com_range(self):
        self.novo_projeto()
        tamanho = os.path.getsize(self.video)
        status, cabecalhos, corpo = self.pedir("/api/video", cabecalhos={"Range": "bytes=10-19"})
        self.assertEqual(status, 206)
        self.assertEqual(cabecalhos["Content-Range"], f"bytes 10-19/{tamanho}")
        with open(self.video, "rb") as f:
            f.seek(10)
            self.assertEqual(corpo, f.read(10))
        status, _, corpo = self.pedir("/api/video")
        self.assertEqual((status, len(corpo)), (200, tamanho))

    def test_enviar_video_pelo_navegador(self):
        with open(self.video, "rb") as f:
            conteudo = f.read()
        caminho = self.api("/api/upload?nome=../../gravacao.mp4", corpo=conteudo)["caminho"]
        self.assertEqual(os.path.dirname(caminho), os.path.join(self.servidor.app.pasta_projetos, "videos"))
        self.assertTrue(caminho.endswith("gravacao.mp4"))
        estado = self.api("/api/projeto/novo", {"video": caminho, "nome": ""})
        self.assertEqual(estado["projeto"]["nome"], "gravacao")

    def test_configuracoes_e_preferencias(self):
        self.novo_projeto()
        estado = self.api("/api/projeto/configurar", {"webcam_espelhada": True, "calibracao_segundos": 2})
        self.assertTrue(estado["projeto"]["configuracoes"]["webcam_espelhada"])
        self.assertTrue(estado["projeto"]["modificado"])
        self.assertIn("inválido", self.erro("/api/projeto/configurar", {"detector": "outro"}))
        estado = self.api("/api/preferencias", {"modo_player": "analise", "volume": 30})
        self.assertEqual((estado["prefs"]["modo_player"], estado["prefs"]["volume"]), ("analise", 30))
        self.assertEqual(preferencias.carregar(self.servidor.app.caminho_prefs)["volume"], 30)

    def test_parar_analise_salva_resultado_parcial(self):
        lento = lambda: auxiliares.DetectorFalso(self.sequencia * 20)
        with mock.patch.object(facs, "criar_detector", lento):
            criar_video(os.path.join(self.pasta, "longo.mp4"), len(self.sequencia) * 20)
            self.api("/api/projeto/novo", {"video": os.path.join(self.pasta, "longo.mp4"), "nome": "longo"})
            self.api("/api/analisar", {})
            time.sleep(0.3)
            self.api("/api/parar", {})
            fim = time.monotonic() + 60
            while self.api("/api/estado")["analisando"] and time.monotonic() < fim:
                time.sleep(0.05)
        estado = self.api("/api/estado")
        self.assertIsNotNone(estado["projeto"]["analise"], f"analise nao terminou: {estado['status']}")
        self.assertFalse(estado["projeto"]["analise"]["completa"])
        self.assertIn("interrompida", estado["status"])

    def test_sem_projeto_avisa(self):
        self.assertIn("Nenhum projeto", self.erro("/api/analisar", {}))
        self.assertIn("Não foi possível abrir", self.erro("/api/projeto/abrir", {"caminho": "inexistente"}))


if __name__ == "__main__":
    unittest.main()
