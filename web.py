"""Interface web (navegador) do Liedetect, servida localmente com a biblioteca padrao do Python.

Mesma interface e mesmos projetos (.liedetect) da interface grafica: o servidor reaproveita a
analise, os projetos, as perguntas e a validacao; o navegador exibe o video com as AUs
desenhadas por cima, a linha do tempo, os eventos, o resumo por pergunta e o medidor de AUs.

Rodar: python web.py [--porta 8765] [--host 127.0.0.1] [--pasta projetos_web]

Por padrao so este computador acessa (127.0.0.1). --host 0.0.0.0 abre para a rede local:
nao ha login, entao qualquer pessoa na rede veria e alteraria os projetos.
"""
import compat  # noqa: F401  (antes de qualquer outro import)
import argparse
import gzip
import json
import mimetypes
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2

import facs
import openface_backend
import preferencias
import projeto as proj_mod
import pyfeat_backend
import validacao
import voz as voz_mod
from analise import descrever_evento, executar_analise, resumir_perguntas, separar_resultados
from atencao import AVISO, carregar_perguntas, linhas_resumo

PASTA_PROGRAMA = os.path.dirname(os.path.abspath(__file__))
PASTA_ESTATICOS = os.path.join(PASTA_PROGRAMA, "web")
PASTA_PROJETOS_PADRAO = os.path.join(PASTA_PROGRAMA, "projetos_web")
PORTA_PADRAO = 8765
TAMANHO_BLOCO = 1 << 20  # envio do video em blocos de 1 MB

CORES_EVENTO = {"alerta": "#FF8A80", "pergunta": "#80D8FF", "resumo": "#E0E0E0", "destaque": "#FFD180"}


class ErroUsuario(Exception):
    """Erro a mostrar ao usuario (HTTP 400)."""


def hex_bgr(bgr):
    b, g, r = bgr
    return f"#{r:02X}{g:02X}{b:02X}"


def cor_evento(categoria):
    if categoria in facs.COR_EMOCAO:
        return hex_bgr(facs.COR_EMOCAO[categoria])
    if categoria == "atencao":
        return hex_bgr(facs.COR_ATENCAO)
    return CORES_EVENTO.get(categoria, "#FFFFFF")


def item_evento(tipo, dado):
    texto, categoria, tempo = descrever_evento(tipo, dado)
    return {"texto": texto, "cor": cor_evento(categoria), "tempo": tempo,
            "pergunta": list(dado) if tipo == "pergunta" else None}


def constantes():
    """Tabelas que o navegador usa para desenhar as AUs, o medidor e a linha do tempo."""
    return {
        "emocoes": list(facs.EMOCOES),
        "cores_emocao": {e: hex_bgr(c) for e, c in facs.COR_EMOCAO.items()},
        "cor_atencao": hex_bgr(facs.COR_ATENCAO),
        "cor_au_neutra": hex_bgr(facs.COR_AU_NEUTRA),
        "cor_pergunta": CORES_EVENTO["pergunta"],
        "nomes_au": {str(n): nome for n, nome in facs.NOMES_AU.items()},
        "pontos": {malha: {str(n): p for n, p in pontos.items()} for malha, pontos in facs.PONTOS_POR_MALHA.items()},
        "malha_mediapipe": facs.MALHA_MEDIAPIPE,
        "rotulo_sem_aus": facs.ROTULO_SEM_AUS,
        "aviso": AVISO,
        "detectores": preferencias.DETECTORES,
        "modos_player": preferencias.MODOS_PLAYER,
        "modos_emocao": pyfeat_backend.MODOS_EMOCAO,
        "modelos_pyfeat": pyfeat_backend.MODELOS,
        "notas_detector": {"pyfeat": pyfeat_backend.NOTA_PYFEAT, "openface": openface_backend.NOTA_OPENFACE},
        "nota_voz": voz_mod.NOTA_VOZ,
        "extensao": proj_mod.EXTENSAO,
    }


def limiares():
    """Limiar em uso de cada AU por detector (mudam ao aplicar limiares da validacao)."""
    return {d: {str(au): facs.limiar_de(au, d) for au in facs.NOMES_AU}
            for d in (facs.MEDIAPIPE, facs.PYFEAT, facs.OPENFACE)}


def _nome_seguro(nome):
    nome = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", os.path.basename(nome or "")).strip(" .")
    return nome or "video"


class AnaliseWeb(threading.Thread):
    """Roda executar_analise e publica o andamento para os navegadores conectados."""

    def __init__(self, app, proj, cfg, tempo_real):
        super().__init__(daemon=True)
        self.app, self.proj, self.cfg, self.tempo_real = app, proj, cfg, tempo_real
        self.continuar = True
        self.eventos = []  # eventos recebidos ate agora (para quem recarregar a pagina)
        self.posicao = 0.0

    def run(self):
        publicar = self.app.publicar
        publicar("status", "Analisando... (F2 marca uma pergunta)" if self.tempo_real else "Analisando...")
        try:
            dados = executar_analise(self.proj.video, self.cfg, self.proj.pasta_saida(),
                                     ao_evento=self._ao_evento, ao_frame=self._ao_frame,
                                     continuar=lambda: self.continuar, tempo_real=self.tempo_real,
                                     ao_etapa=lambda texto: publicar("status", texto))
        except (pyfeat_backend.AnaliseInterrompida, openface_backend.AnaliseInterrompida):
            dados, erro = None, "Análise interrompida durante a extração do detector."
        except (OSError, RuntimeError) as e:
            dados, erro = None, f"Erro: {e}"
        else:
            erro = None
        self.app.analise_concluida(self, dados, erro)

    def _ao_evento(self, tipo, dado):
        item = item_evento(tipo, dado)
        self.eventos.append(item)
        self.app.publicar("evento", item)

    def _ao_frame(self, frame_idx, total, frame, res, analisador):
        # sem tempo real so uma previa a cada 10 frames; enviar todos atrasaria a analise
        if not (self.tempo_real or frame_idx % 10 == 1):
            return
        self.posicao = res.tempo
        self.app.publicar("quadro", proj_mod._resultado_para_dict(facs.compactar(res)))
        if self.tempo_real and frame_idx % 5 != 1:
            return
        self.app.publicar("linha_tempo", {"episodios": [dict(e) for e in analisador.episodios],
                                          "pontos": [dict(p) for p in analisador.atencao.pontos],
                                          "posicao": res.tempo})
        if not self.tempo_real and total:
            self.app.publicar("status", f"Analisando... {100 * frame_idx / total:.0f}%")


class AppWeb:
    """Estado do servidor: um projeto aberto por vez, como na interface grafica."""

    def __init__(self, prefs, caminho_prefs, pasta_projetos):
        self.prefs, self.caminho_prefs = prefs, caminho_prefs
        self.pasta_projetos = os.path.abspath(pasta_projetos)
        os.makedirs(self.pasta_projetos, exist_ok=True)
        self.lock = threading.RLock()
        self.projeto = None
        self.analise = None       # AnaliseWeb em andamento
        self.assinantes = []      # filas dos navegadores conectados (eventos do servidor)
        self.status = "Crie um projeto ou abra um existente."
        self._quadros = None      # (id dos resultados, json gzip) do player de revisao

    # --- eventos para o navegador ---
    def publicar(self, tipo, dado):
        if tipo == "status":
            self.status = dado
        with self.lock:
            assinantes = list(self.assinantes)
        for fila in assinantes:
            fila.put((tipo, dado))

    def assinar(self):
        fila = queue.Queue()
        with self.lock:
            self.assinantes.append(fila)
        return fila

    def cancelar(self, fila):
        with self.lock:
            if fila in self.assinantes:
                self.assinantes.remove(fila)

    # --- estado ---
    def analisando(self):
        return self.analise is not None and self.analise.is_alive()

    def _exigir_projeto(self):
        if not self.projeto:
            raise ErroUsuario("Nenhum projeto aberto.")
        return self.projeto

    def estado(self):
        proj = self.projeto
        dados = {"status": self.status, "analisando": self.analisando(), "prefs": self.prefs,
                 "pasta_projetos": self.pasta_projetos, "limiares": limiares(), "projeto": None}
        if not proj:
            return dados
        a = proj.analise
        dados["projeto"] = {
            "nome": proj.nome, "caminho": proj.caminho, "video": proj.video,
            "video_existe": os.path.exists(proj.video), "pasta_saida": proj.pasta_saida(),
            "modificado": proj.modificado, "configuracoes": proj.configuracoes(),
            "perguntas": sorted([t, texto] for t, texto in proj.perguntas),
            "duracao": a["duracao"] if a else self._duracao_video(proj.video),
            "analise": None if not a else {
                "fps": a["fps"], "duracao": a["duracao"], "completa": a["completa"], "data": a.get("data"),
                "detector": a.get("detector", facs.MEDIAPIPE), "episodios": a["episodios"],
                "pontos": a["pontos"], "frases_voz": a.get("frases_voz", []),
                "tem_quadros": bool(proj.resultados)},
            "eventos": self._eventos(),
            "resumo": self._resumo(),
        }
        if self.analisando():
            dados["projeto"]["posicao_analise"] = self.analise.posicao
        return dados

    @staticmethod
    def _duracao_video(video):
        cap = cv2.VideoCapture(video)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        duracao = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        cap.release()
        return max(duracao, 0.0)

    def _eventos(self):
        """Lista de eventos como na interface grafica: da analise salva e das perguntas."""
        proj = self.projeto
        perguntas = [("pergunta", q) for q in proj.perguntas]
        if self.analisando():
            return sorted([item_evento(*ev) for ev in perguntas] + self.analise.eventos, key=lambda i: i["tempo"])
        a = proj.analise
        eventos = perguntas
        if a:
            eventos += ([("emocao", e) for e in a["episodios"]] + [("atencao", p) for p in a["pontos"]]
                        + [("alerta", tuple(al)) for al in a["alertas"]]
                        + [("voz", f) for f in a.get("frases_voz", []) if f["emocao"] != "Neutro"])
        return sorted((item_evento(*ev) for ev in eventos), key=lambda i: i["tempo"])

    def _resumo(self):
        proj = self.projeto
        if not (proj.analise and proj.perguntas) or self.analisando():
            return []
        try:
            resumo = resumir_perguntas(proj.perguntas, proj.analise, proj.pasta_saida())
        except OSError as e:
            self.status = f"Erro ao salvar resumo: {e}"
            return []
        return [{"texto": texto, "cor": cor_evento("destaque" if destaque else "resumo"), "tempo": r["inicio"]}
                for (texto, destaque), r in zip(linhas_resumo(resumo), resumo)]

    # --- projetos ---
    def listar_projetos(self):
        projetos = []
        for raiz, pastas, arquivos in os.walk(self.pasta_projetos):
            pastas[:] = [p for p in pastas if not p.endswith("_saida")]
            for nome in arquivos:
                if nome.lower().endswith(proj_mod.EXTENSAO):
                    caminho = os.path.join(raiz, nome)
                    projetos.append({"nome": os.path.splitext(nome)[0], "caminho": caminho,
                                     "alterado": os.path.getmtime(caminho)})
        return sorted(projetos, key=lambda p: -p["alterado"])

    def _caminho_projeto(self, nome_ou_caminho):
        texto = (nome_ou_caminho or "").strip()
        if not texto:
            raise ErroUsuario("Informe o nome do projeto.")
        if os.path.isabs(texto):
            caminho = texto
        else:
            caminho = os.path.join(self.pasta_projetos, _nome_seguro(texto))
        if not caminho.lower().endswith(proj_mod.EXTENSAO):
            caminho += proj_mod.EXTENSAO
        return os.path.abspath(caminho)

    def receber_video(self, nome, leitor, tamanho):
        """Grava um video enviado pelo navegador em <pasta de projetos>/videos; retorna o caminho."""
        pasta = os.path.join(self.pasta_projetos, "videos")
        os.makedirs(pasta, exist_ok=True)
        base, ext = os.path.splitext(_nome_seguro(nome))
        caminho, n = os.path.join(pasta, base + ext), 1
        while os.path.exists(caminho):
            n += 1
            caminho = os.path.join(pasta, f"{base}_{n}{ext}")
        restante = tamanho
        with open(caminho, "wb") as f:
            while restante > 0:
                bloco = leitor.read(min(TAMANHO_BLOCO, restante))
                if not bloco:
                    break
                f.write(bloco)
                restante -= len(bloco)
        if restante:
            os.remove(caminho)
            raise ErroUsuario("Envio do vídeo incompleto.")
        return caminho

    def novo_projeto(self, video, nome):
        video = os.path.abspath((video or "").strip())
        if not os.path.isfile(video):
            raise ErroUsuario(f"Vídeo não encontrado: {video}")
        caminho = self._caminho_projeto(nome or os.path.splitext(os.path.basename(video))[0])
        if os.path.exists(caminho):
            raise ErroUsuario(f"Já existe um projeto com esse nome: {caminho}")
        proj = proj_mod.novo(video, self.prefs, caminho)
        try:
            os.makedirs(os.path.dirname(caminho), exist_ok=True)
            proj_mod.salvar(proj)
        except OSError as e:
            raise ErroUsuario(f"Não foi possível criar o projeto: {e}") from e
        self._carregar(proj)
        self.status = "Projeto criado. Importe ou marque perguntas se quiser e clique em Analisar."

    def abrir_projeto(self, caminho):
        try:
            proj = proj_mod.abrir(self._caminho_projeto(caminho))
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise ErroUsuario(f"Não foi possível abrir '{caminho}': {e}") from e
        self._carregar(proj)
        self.status = f"Projeto aberto: {proj.caminho}"

    def _carregar(self, proj):
        self.encerrar()
        self.projeto = proj
        self._quadros = None

    def localizar_video(self, video):
        proj = self._exigir_projeto()
        video = os.path.abspath((video or "").strip())
        if not os.path.isfile(video):
            raise ErroUsuario(f"Vídeo não encontrado: {video}")
        proj.video = video
        proj.modificado = True

    def salvar(self):
        proj = self._exigir_projeto()
        try:
            proj_mod.salvar(proj)
        except OSError as e:
            raise ErroUsuario(f"Não foi possível salvar: {e}") from e
        self.status = f"Projeto salvo: {proj.caminho}"

    def salvar_como(self, destino):
        proj = self._exigir_projeto()
        caminho = self._caminho_projeto(destino)
        saida_anterior = proj.pasta_saida()
        proj.caminho = caminho
        os.makedirs(os.path.dirname(caminho), exist_ok=True)
        aviso = ""
        if os.path.isdir(saida_anterior) and saida_anterior != proj.pasta_saida():
            try:  # relatorios e recortes acompanham o projeto
                shutil.copytree(saida_anterior, proj.pasta_saida(), dirs_exist_ok=True)
            except OSError as e:
                aviso = f" Relatórios e recortes não foram copiados: {e}"
        self.salvar()
        self.status += aviso

    def configurar(self, valores):
        proj = self._exigir_projeto()
        atuais = proj.configuracoes()
        novos = {}
        for chave, atual in atuais.items():
            if chave not in valores:
                continue
            valor = valores[chave]
            if isinstance(atual, bool):
                valor = bool(valor)
            elif isinstance(atual, int):
                valor = max(1, int(valor))
            elif isinstance(atual, float):
                valor = max(0.0, float(valor))
            elif chave in preferencias.OPCOES and valor not in preferencias.OPCOES[chave]:
                raise ErroUsuario(f"Valor inválido para {chave}: {valor}")
            novos[chave] = valor
        if any(atuais[k] != v for k, v in novos.items()):
            for chave, valor in novos.items():
                setattr(proj, chave, valor)
            proj.modificado = True
            if proj.analise:
                self.status = "Configuração alterada: vale para a próxima análise (Analisar novamente)."

    def salvar_preferencias(self, valores):
        for chave, padrao in preferencias.PADRAO.items():
            if chave not in valores:
                continue
            valor = valores[chave]
            if isinstance(padrao, bool):
                valor = bool(valor)
            elif isinstance(padrao, int):
                valor = int(valor)
            elif isinstance(padrao, float):
                valor = float(valor)
            else:
                valor = str(valor).strip()
            if chave in preferencias.OPCOES and valor not in preferencias.OPCOES[chave]:
                raise ErroUsuario(f"Valor inválido para {chave}: {valor}")
            if chave == "modo_player" and valor not in preferencias.MODOS_PLAYER:
                raise ErroUsuario(f"Modo do player inválido: {valor}")
            self.prefs[chave] = valor
        self.prefs["pasta_saida"] = self.prefs["pasta_saida"] or preferencias.PADRAO["pasta_saida"]
        self.prefs["pyfeat_pular"] = max(1, self.prefs["pyfeat_pular"])
        try:
            preferencias.salvar(self.prefs, self.caminho_prefs)
        except OSError as e:
            raise ErroUsuario(f"Não foi possível salvar: {e}") from e
        self.status = f"Preferências salvas em {self.caminho_prefs}."

    def verificar_ferramentas(self, pyfeat_python="", openface_exe=""):
        return {"pyfeat": pyfeat_backend.localizar_python(pyfeat_python) or "",
                "openface": openface_backend.localizar_executavel(openface_exe) or "",
                "pyfeat_padrao": pyfeat_backend.python_padrao(),
                "openface_padrao": openface_backend.executavel_padrao()}

    # --- analise ---
    def analisar(self):
        proj = self._exigir_projeto()
        if self.analisando():
            raise ErroUsuario("Já há uma análise em andamento.")
        if not os.path.exists(proj.video):
            raise ErroUsuario(f"Vídeo não encontrado: {proj.video}")
        cfg = proj.configuracoes() | {k: self.prefs[k] for k in ("pyfeat_python", "openface_exe")}
        self._quadros = None
        self.analise = AnaliseWeb(self, proj, cfg, self.prefs["modo_player"] == "analise")
        self.analise.start()

    def parar(self):
        if self.analisando():
            self.analise.continuar = False  # o resultado parcial chega por analise_concluida

    def analise_concluida(self, analise, dados, erro):
        with self.lock:
            if analise is not self.analise or self.projeto is not analise.proj:
                return  # o projeto foi trocado durante a analise
            if dados is None:
                self.analise = None
                self.publicar("status", erro)
                self.publicar("concluido", None)
                return
            proj = self.projeto
            proj.analise, proj.resultados = separar_resultados(dados)
            proj.modificado = True
            self._quadros = None
            status = "Análise concluída" if proj.analise["completa"] else "Análise interrompida (resultado parcial)"
            try:  # analise e cara: salva automaticamente
                proj_mod.salvar(proj)
                status += " e salva no projeto"
            except OSError as e:
                status += f" (não foi salva: {e})"
            self.analise = None
        self.publicar("status", f"{status}. Espaço = play/pausa; clique na linha do tempo para navegar.")
        self.publicar("concluido", True)

    def encerrar(self):
        """Interrompe a analise em andamento sem aproveitar o resultado (troca de projeto).

        Nao espera a thread: ela termina sozinha e analise_concluida descarta o resultado.
        """
        analise, self.analise = self.analise, None
        if analise and analise.is_alive():
            analise.continuar = False

    def quadros_gzip(self):
        """Resultados por frame (formato do quadros.json.gz) para o player de revisao."""
        proj = self._exigir_projeto()
        if not proj.resultados:
            raise ErroUsuario("Projeto sem resultados por frame.")
        chave = id(proj.resultados)
        if not self._quadros or self._quadros[0] != chave:
            texto = json.dumps([proj_mod._resultado_para_dict(r) for r in proj.resultados], separators=(",", ":"))
            self._quadros = (chave, gzip.compress(texto.encode("utf-8"), compresslevel=5))
        return self._quadros[1]

    # --- perguntas ---
    def marcar_pergunta(self, tempo, texto):
        proj = self._exigir_projeto()
        proj.perguntas.append((float(tempo), (texto or "").strip()))
        proj.modificado = True

    def remover_pergunta(self, tempo, texto):
        proj = self._exigir_projeto()
        alvo = next((q for q in proj.perguntas if abs(q[0] - float(tempo)) < 1e-6 and q[1] == texto), None)
        if alvo is None:
            raise ErroUsuario("Pergunta não encontrada.")
        proj.perguntas.remove(alvo)
        proj.modificado = True

    def importar_perguntas(self, nome, conteudo):
        proj = self._exigir_projeto()
        with tempfile.TemporaryDirectory() as tmp:
            caminho = os.path.join(tmp, _nome_seguro(nome))
            with open(caminho, "wb") as f:
                f.write(conteudo)
            try:
                novas = carregar_perguntas(caminho)
            except (OSError, UnicodeDecodeError) as e:
                raise ErroUsuario(f"Erro ao ler perguntas: {e}") from e
        proj.perguntas.extend(novas)
        proj.modificado = True
        self.status = f"{len(novas)} pergunta(s) importada(s) de {nome}."

    # --- validacao FACS ---
    def exportar_validacao(self, n, pasta):
        proj = self._exigir_projeto()
        if not (proj.analise and proj.resultados):
            raise ErroUsuario("Abra um projeto já analisado para exportar a amostra.")
        pasta = os.path.abspath(pasta or os.path.join(proj.pasta_saida(), "validacao"))
        try:
            exportadas = validacao.exportar_amostra(proj, pasta, int(n))
        except (OSError, ValueError) as e:
            raise ErroUsuario(f"Não foi possível exportar: {e}") from e
        return (f"{exportadas} amostra(s) exportada(s) em:\n{pasta}\n\n"
                f"Entregue a cada codificador a pasta '{validacao.PASTA_AMOSTRAS}', o LEIA-ME.txt e uma cópia de "
                f"{validacao.ARQUIVO_MODELO}.\nNÃO entregue {validacao.ARQUIVO_PREDICOES} (codificação cega).")

    def avaliar_validacao(self, pasta, planilhas):
        """planilhas: [(nome, bytes)] enviadas pelo navegador ou caminhos ja existentes na pasta."""
        pasta = os.path.abspath(pasta or "")
        if not os.path.exists(os.path.join(pasta, validacao.ARQUIVO_META)):
            raise ErroUsuario(f"'{pasta}' não tem uma amostra exportada ({validacao.ARQUIVO_META}).")
        destino = os.path.join(pasta, "codificacoes")
        os.makedirs(destino, exist_ok=True)
        caminhos = []
        for nome, conteudo in planilhas:
            caminho = os.path.join(destino, _nome_seguro(nome))
            with open(caminho, "wb") as f:
                f.write(conteudo)
            caminhos.append(caminho)
        if not caminhos:
            raise ErroUsuario("Envie as planilhas preenchidas (uma por codificador).")
        try:
            resultado = validacao.avaliar(pasta, caminhos)
        except (OSError, ValueError, KeyError) as e:
            raise ErroUsuario(f"Não foi possível avaliar: {e}") from e
        return {"texto": validacao.texto_resumo(resultado), "codificadores": len(caminhos), "pasta": pasta,
                "relatorio": os.path.join(pasta, validacao.ARQUIVO_RELATORIO),
                "sugeridos": {str(r["au"]): r["limiar_sugerido"] for r in resultado if r["sugerir"]}}

    def aplicar_limiares(self, pasta):
        try:
            ajustes = validacao.aplicar_limiares_sugeridos(os.path.abspath(pasta))
        except (OSError, ValueError) as e:
            raise ErroUsuario(f"Não foi possível aplicar: {e}") from e
        return (f"{len(ajustes)} limiar(es) ajustado(s) ativo(s). Projetos já analisados precisam "
                "ser analisados novamente para usar os novos limiares.")


class Manipulador(BaseHTTPRequestHandler):
    """Rotas: / e /static/* (pagina), /api/* (JSON), /api/eventos (SSE), /api/video (com Range)."""
    app: AppWeb = None
    protocol_version = "HTTP/1.1"

    def log_message(self, formato, *args):
        pass  # sem log por requisicao no terminal

    # --- respostas ---
    def _enviar(self, status, corpo=b"", tipo="application/json; charset=utf-8", cabecalhos=None):
        self.send_response(status)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(corpo)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (cabecalhos or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(corpo)

    def _json(self, dado, status=HTTPStatus.OK):
        self._enviar(status, json.dumps(dado, ensure_ascii=False).encode("utf-8"))

    def _corpo(self):
        """Corpo da requisicao, lido uma vez so (ver _rotear)."""
        if self._lido is None:
            tamanho = int(self.headers.get("Content-Length") or 0)
            self._lido = self.rfile.read(tamanho) if tamanho else b""
        return self._lido

    def _corpo_json(self):
        corpo = self._corpo()
        return json.loads(corpo) if corpo else {}

    def _parametros(self):
        return {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}

    # --- metodos HTTP ---
    def do_GET(self):
        self._rotear("GET")

    def do_HEAD(self):
        self._rotear("GET")

    def do_POST(self):
        self._rotear("POST")

    def _rotear(self, metodo):
        rota = urlparse(self.path).path
        self._lido = None
        try:
            if metodo == "GET" and rota in ("/", "/index.html"):
                return self._estatico("index.html")
            if metodo == "GET" and rota.startswith("/static/"):
                return self._estatico(rota[len("/static/"):])
            if metodo == "GET" and rota == "/api/eventos":
                return self._eventos()
            if metodo == "GET" and rota == "/api/video":
                return self._video()
            funcao = ROTAS.get((metodo, rota))
            if funcao is not Manipulador.r_upload:
                # le o corpo mesmo quando a rota nao usa: fechar a conexao com bytes nao lidos
                # faz o Windows mandar RST, e o navegador perde a resposta
                self._corpo()
            if not funcao:
                return self._json({"erro": "rota inexistente"}, HTTPStatus.NOT_FOUND)
            if funcao in SEM_LOCK:  # envio longo: nao trava o resto do servidor
                resposta = funcao(self)
            else:
                with self.app.lock:
                    resposta = funcao(self)
            if isinstance(resposta, tuple):  # (bytes, tipo, cabecalhos)
                return self._enviar(HTTPStatus.OK, *resposta)
            self._json(resposta if resposta is not None else self.app.estado())
        except ErroUsuario as e:
            self._json({"erro": str(e)}, HTTPStatus.BAD_REQUEST)
        except (json.JSONDecodeError, ValueError, TypeError, KeyError) as e:
            self._json({"erro": f"requisição inválida: {e}"}, HTTPStatus.BAD_REQUEST)
        except (ConnectionError, TimeoutError):
            pass  # o navegador fechou a conexao

    def _estatico(self, nome):
        caminho = os.path.realpath(os.path.join(PASTA_ESTATICOS, nome))
        if not caminho.startswith(os.path.realpath(PASTA_ESTATICOS) + os.sep) or not os.path.isfile(caminho):
            return self._json({"erro": "arquivo inexistente"}, HTTPStatus.NOT_FOUND)
        tipo = mimetypes.guess_type(caminho)[0] or "application/octet-stream"
        if tipo.startswith("text/") or tipo.endswith("javascript"):
            tipo += "; charset=utf-8"
        with open(caminho, "rb") as f:
            self._enviar(HTTPStatus.OK, f.read(), tipo)

    def _eventos(self):
        """Eventos do servidor (SSE): status, evento, quadro, linha_tempo, concluido."""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        fila = self.app.assinar()
        try:
            self.wfile.write(b"retry: 2000\n\n")
            self.wfile.flush()
            while True:
                try:
                    tipo, dado = fila.get(timeout=15)
                    mensagem = f"event: {tipo}\ndata: {json.dumps(dado, ensure_ascii=False)}\n\n"
                except queue.Empty:
                    mensagem = ": ativo\n\n"  # mantem a conexao aberta
                self.wfile.write(mensagem.encode("utf-8"))
                self.wfile.flush()
        except (ConnectionError, OSError):
            pass
        finally:
            self.app.cancelar(fila)

    def _video(self):
        """Video do projeto aberto, com suporte a Range (o navegador busca trechos ao navegar)."""
        proj = self.app.projeto
        if not proj or not os.path.isfile(proj.video):
            return self._json({"erro": "vídeo não encontrado"}, HTTPStatus.NOT_FOUND)
        tamanho = os.path.getsize(proj.video)
        inicio, fim = 0, tamanho - 1
        faixa = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        if faixa and (faixa.group(1) or faixa.group(2)):
            if faixa.group(1):
                inicio = int(faixa.group(1))
                fim = min(int(faixa.group(2)), tamanho - 1) if faixa.group(2) else tamanho - 1
            else:  # ultimos N bytes
                inicio = max(0, tamanho - int(faixa.group(2)))
            if inicio > fim:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{tamanho}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(HTTPStatus.PARTIAL_CONTENT)
            self.send_header("Content-Range", f"bytes {inicio}-{fim}/{tamanho}")
        else:
            self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", mimetypes.guess_type(proj.video)[0] or "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(fim - inicio + 1))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command == "HEAD":
            return
        with open(proj.video, "rb") as f:
            f.seek(inicio)
            restante = fim - inicio + 1
            while restante > 0:
                bloco = f.read(min(TAMANHO_BLOCO, restante))
                if not bloco:
                    break
                self.wfile.write(bloco)
                restante -= len(bloco)

    # --- rotas da API (rodam com app.lock; None = responde o estado) ---
    def r_estado(self):
        return None

    def r_constantes(self):
        return constantes()

    def r_projetos(self):
        return {"pasta": self.app.pasta_projetos, "projetos": self.app.listar_projetos()}

    def r_upload(self):
        tamanho = int(self.headers.get("Content-Length") or 0)
        if tamanho <= 0:
            raise ErroUsuario("Arquivo vazio.")
        caminho = self.app.receber_video(self._parametros().get("nome", "video.mp4"), self.rfile, tamanho)
        return {"caminho": caminho}

    def r_novo(self):
        d = self._corpo_json()
        self.app.novo_projeto(d.get("video"), d.get("nome"))

    def r_abrir(self):
        self.app.abrir_projeto(self._corpo_json().get("caminho"))

    def r_localizar_video(self):
        self.app.localizar_video(self._corpo_json().get("video"))

    def r_salvar(self):
        self.app.salvar()

    def r_salvar_como(self):
        self.app.salvar_como(self._corpo_json().get("destino"))

    def r_configurar(self):
        self.app.configurar(self._corpo_json())

    def r_preferencias(self):
        self.app.salvar_preferencias(self._corpo_json())

    def r_ferramentas(self):
        p = self._parametros()
        return self.app.verificar_ferramentas(p.get("pyfeat_python", ""), p.get("openface_exe", ""))

    def r_analisar(self):
        self.app.analisar()

    def r_parar(self):
        self.app.parar()

    def r_quadros(self):
        corpo = self.app.quadros_gzip()
        if "gzip" in self.headers.get("Accept-Encoding", ""):
            return corpo, "application/json; charset=utf-8", {"Content-Encoding": "gzip"}
        return gzip.decompress(corpo), "application/json; charset=utf-8", {}

    def r_marcar(self):
        d = self._corpo_json()
        self.app.marcar_pergunta(d["tempo"], d.get("texto", ""))

    def r_remover(self):
        d = self._corpo_json()
        self.app.remover_pergunta(d["tempo"], d.get("texto", ""))

    def r_importar(self):
        self.app.importar_perguntas(self._parametros().get("nome", "perguntas.txt"), self._corpo())

    def r_exportar_validacao(self):
        d = self._corpo_json()
        return {"mensagem": self.app.exportar_validacao(d.get("n", 100), d.get("pasta"))}

    def r_avaliar_validacao(self):
        d = self._corpo_json()
        planilhas = [(p["nome"], p["conteudo"].encode("utf-8")) for p in d.get("planilhas", [])]
        return self.app.avaliar_validacao(d.get("pasta"), planilhas)

    def r_aplicar_limiares(self):
        return {"mensagem": self.app.aplicar_limiares(self._corpo_json().get("pasta", ""))}


ROTAS = {
    ("GET", "/api/estado"): Manipulador.r_estado,
    ("GET", "/api/constantes"): Manipulador.r_constantes,
    ("GET", "/api/projetos"): Manipulador.r_projetos,
    ("GET", "/api/ferramentas"): Manipulador.r_ferramentas,
    ("GET", "/api/quadros"): Manipulador.r_quadros,
    ("POST", "/api/upload"): Manipulador.r_upload,
    ("POST", "/api/projeto/novo"): Manipulador.r_novo,
    ("POST", "/api/projeto/abrir"): Manipulador.r_abrir,
    ("POST", "/api/projeto/localizar_video"): Manipulador.r_localizar_video,
    ("POST", "/api/projeto/salvar"): Manipulador.r_salvar,
    ("POST", "/api/projeto/salvar_como"): Manipulador.r_salvar_como,
    ("POST", "/api/projeto/configurar"): Manipulador.r_configurar,
    ("POST", "/api/preferencias"): Manipulador.r_preferencias,
    ("POST", "/api/analisar"): Manipulador.r_analisar,
    ("POST", "/api/parar"): Manipulador.r_parar,
    ("POST", "/api/perguntas/marcar"): Manipulador.r_marcar,
    ("POST", "/api/perguntas/remover"): Manipulador.r_remover,
    ("POST", "/api/perguntas/importar"): Manipulador.r_importar,
    ("POST", "/api/validacao/exportar"): Manipulador.r_exportar_validacao,
    ("POST", "/api/validacao/avaliar"): Manipulador.r_avaliar_validacao,
    ("POST", "/api/validacao/aplicar"): Manipulador.r_aplicar_limiares,
}

SEM_LOCK = {Manipulador.r_upload, Manipulador.r_constantes}


class ServidorWeb(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            return  # navegador fechou a aba ou cancelou um trecho do video
        super().handle_error(request, client_address)


def criar_servidor(prefs, caminho_prefs, pasta_projetos=PASTA_PROJETOS_PADRAO, host="127.0.0.1", porta=PORTA_PADRAO):
    """Servidor pronto para serve_forever(); porta 0 escolhe uma livre (servidor.server_port)."""
    app = AppWeb(prefs, caminho_prefs, pasta_projetos)
    manipulador = type("ManipuladorApp", (Manipulador,), {"app": app})
    servidor = ServidorWeb((host, porta), manipulador)
    servidor.app = app
    return servidor


def rodar_modo_web(prefs, caminho_prefs, pasta_projetos=PASTA_PROJETOS_PADRAO, host="127.0.0.1",
                   porta=PORTA_PADRAO, projeto=None, abrir_navegador=True):
    servidor = criar_servidor(prefs, caminho_prefs, pasta_projetos, host, porta)
    if projeto:
        servidor.app.abrir_projeto(projeto)
    endereco = f"http://{'127.0.0.1' if host in ('0.0.0.0', '') else host}:{servidor.server_port}/"
    print(f"Liedetect web em {endereco}  (projetos em {servidor.app.pasta_projetos})")
    if host not in ("127.0.0.1", "localhost"):
        print("Atenção: acessível pela rede e sem login; qualquer pessoa na rede pode ver e alterar os projetos.")
    print("Ctrl+C encerra.")
    if abrir_navegador:
        threading.Timer(0.5, webbrowser.open, (endereco,)).start()
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        servidor.app.encerrar()
        servidor.server_close()


def main():
    parser = argparse.ArgumentParser(description="Interface web do Liedetect (servidor local).")
    parser.add_argument("--config", default=preferencias.ARQUIVO_PADRAO, help="arquivo de preferencias")
    parser.add_argument("--pasta", default=PASTA_PROJETOS_PADRAO, help="pasta dos projetos da interface web")
    parser.add_argument("--host", default="127.0.0.1", help="127.0.0.1 (so este computador) ou 0.0.0.0 (rede)")
    parser.add_argument("--porta", type=int, default=PORTA_PADRAO)
    parser.add_argument("--projeto", help=f"projeto ({proj_mod.EXTENSAO}) a abrir")
    parser.add_argument("--sem-navegador", action="store_true", help="nao abrir o navegador")
    args = parser.parse_args()
    rodar_modo_web(preferencias.carregar(args.config), args.config, args.pasta, args.host, args.porta,
                   args.projeto, not args.sem_navegador)


if __name__ == "__main__":
    main()
