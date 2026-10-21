// Interface web do Liedetect: mesma organizacao da interface grafica (gui.py).
// O servidor (web.py) analisa e guarda os projetos; aqui o video toca no navegador e as AUs
// sao desenhadas por cima (porta de facs.desenhar), com medidor, linha do tempo e eventos.
"use strict";

const $ = (id) => document.getElementById(id);

const S = {
  C: null,              // constantes do servidor (/api/constantes)
  estado: null,         // /api/estado
  chaveVideo: null,     // projeto + video carregados no <video>
  chaveQuadros: null,   // analise cujos quadros estao carregados
  quadros: null,        // resultados por frame (player de revisao)
  ultimoIdx: -1,
  aoVivo: null,         // ultimo quadro recebido durante a analise
  linha: { episodios: [], pontos: [], voz: [], posicao: 0, duracao: 0, perguntas: [] },
  eventos: [],          // itens da lista de eventos
  selecionado: -1,
  sync: null,           // estado da sincronizacao do audio com a analise
  audioIniciado: false,
  ultimaBusca: 0,
};

// ---------------------------------------------------------------- utilidades
function formatarTempo(s) {
  s = Math.max(0, Math.floor(s));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

function el(tag, attrs = {}, ...filhos) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v === true) e.setAttribute(k, "");
    else if (v !== false && v != null) e.setAttribute(k, v);
  }
  for (const f of filhos) if (f != null) e.append(f);
  return e;
}

async function api(rota, { metodo = "GET", json, corpo } = {}) {
  const opcoes = { method: metodo };
  if (json !== undefined) {
    opcoes.body = JSON.stringify(json);
    opcoes.headers = { "Content-Type": "application/json" };
  } else if (corpo !== undefined) {
    opcoes.body = corpo;
  }
  const resp = await fetch(rota, opcoes);
  const dados = await resp.json().catch(() => ({}));
  if (!resp.ok) throw new Error(dados.erro || `HTTP ${resp.status}`);
  return dados;
}

function mostrarStatus(texto) { $("status").textContent = texto || ""; }

function projeto() { return S.estado && S.estado.projeto; }

function analisando() { return !!(S.estado && S.estado.analisando); }

function revisaoAtiva() { return !!(S.quadros && projeto() && !analisando()); }

// ---------------------------------------------------------------- dialogos
let resolverDialogo = null;

function dialogo(titulo, corpo, botoes) {
  const d = $("dialogo");
  $("dialogo-titulo").textContent = titulo;
  const c = $("dialogo-corpo");
  c.replaceChildren(...(typeof corpo === "string" ? [el("p", { text: corpo, style: "white-space: pre-wrap" })] : [corpo]));
  const b = $("dialogo-botoes");
  b.replaceChildren(...botoes.map((bt) => el("button", {
    type: bt.submit ? "submit" : "button", class: bt.principal ? "principal-btn" : "",
    value: bt.valor, text: bt.rotulo,
    onclick: (ev) => { if (!bt.submit) { ev.preventDefault(); fecharDialogo(bt.valor); } },
  })));
  return new Promise((resolve) => {
    resolverDialogo = resolve;
    d.showModal();
    const foco = c.querySelector("input:not([type=checkbox]), select, li") || b.querySelector(".principal-btn");
    if (foco) foco.focus();
  });
}

function fecharDialogo(valor) {
  const d = $("dialogo");
  if (d.open) d.close();
  if (resolverDialogo) { const r = resolverDialogo; resolverDialogo = null; r(valor); }
}

$("dialogo-form").addEventListener("submit", (ev) => {
  ev.preventDefault();
  const principal = $("dialogo-botoes").querySelector(".principal-btn");
  fecharDialogo(principal ? principal.value : "ok");
});
$("dialogo").addEventListener("cancel", (ev) => { ev.preventDefault(); fecharDialogo(null); });

const OK_CANCELAR = [{ rotulo: "Cancelar", valor: null }, { rotulo: "OK", valor: "ok", principal: true, submit: true }];

function mensagem(titulo, texto) {
  return dialogo(titulo, texto, [{ rotulo: "OK", valor: "ok", principal: true }]);
}

async function erro(titulo, e) {
  mostrarStatus(e.message);
  await mensagem(titulo, e.message);
}

function campo(form, rotulo, entrada) {
  form.append(el("label", { text: rotulo }), entrada);
  return entrada;
}

// ---------------------------------------------------------------- estado
async function atualizarEstado(estado) {
  S.estado = estado || await api("/api/estado");
  renderizar();
}

function renderizar() {
  const e = S.estado;
  const p = e.projeto;
  document.title = "Detector Forense" + (p ? ` — ${p.nome}${p.modificado ? " *" : ""}` : "");
  const nomeDetector = (d) => ({ pyfeat: "Py-Feat", openface: "OpenFace" })[d] || "MediaPipe";
  $("lbl-projeto").textContent = p
    ? `Projeto: ${p.caminho}   |   Vídeo: ${p.video}   |   Detector: ${nomeDetector(p.configuracoes.detector)}`
    : "Nenhum projeto aberto";
  $("lbl-modo").textContent = `Player: ${S.C.modos_player[e.prefs.modo_player]}`;
  mostrarStatus(e.status);

  const tem = !!p;
  const an = e.analisando;
  $("btn-analisar").disabled = !tem;
  $("btn-analisar").textContent = an ? "■ Parar análise" : (tem && p.analise ? "Analisar novamente" : "Analisar");
  for (const id of ["btn-marcar", "btn-importar", "txt-pergunta"]) $(id).disabled = !tem;
  $("chk-webcam").disabled = !tem || an;
  $("chk-webcam").checked = tem && p.configuracoes.webcam_espelhada;

  carregarVideo();
  renderizarEventos(p ? p.eventos : []);
  renderizarResumo(p ? p.resumo : []);
  S.linha.perguntas = p ? p.perguntas : [];
  if (!an) {
    S.linha.episodios = p && p.analise ? p.analise.episodios : [];
    S.linha.pontos = p && p.analise ? p.analise.pontos : [];
    S.linha.voz = p && p.analise ? p.analise.frases_voz.filter((f) => f.emocao !== "Neutro") : [];
    S.linha.duracao = p ? p.duracao : 0;
  }
  carregarQuadros();
  atualizarBotaoPlay();
  desenharLinhaTempo();
}

function atualizarBotaoPlay() {
  const v = $("video");
  $("btn-play").disabled = !revisaoAtiva();
  $("btn-play").textContent = revisaoAtiva() && !v.paused ? "⏸ Pausa" : "▶ Play";
}

function aplicarAudio() {
  const v = $("video");
  v.muted = !S.estado.prefs.audio;
  v.volume = Math.min(1, Math.max(0, S.estado.prefs.volume / 100));
}

function carregarVideo() {
  const p = projeto();
  const v = $("video");
  const chave = p ? `${p.caminho}|${p.video}` : null;
  if (chave === S.chaveVideo) {
    if (p) v.classList.toggle("espelhado", espelhadoAtual());
    return;
  }
  S.chaveVideo = chave;
  S.quadros = null;
  S.chaveQuadros = null;
  S.ultimoIdx = -1;
  S.aoVivo = null;
  limparSobreposicao();
  limparMedidor("Sem análise");
  if (!p) {
    v.removeAttribute("src");
    v.load();
    $("palco").hidden = true;
    $("placa-video").hidden = false;
    $("placa-video").textContent = "Crie um projeto (Ctrl+Alt+N) ou abra um existente (Ctrl+O).";
    return;
  }
  if (!p.video_existe) {
    v.removeAttribute("src");
    v.load();
    $("palco").hidden = true;
    $("placa-video").hidden = false;
    $("placa-video").textContent = "Vídeo não encontrado.";
    return;
  }
  $("placa-video").hidden = true;
  $("palco").hidden = false;
  v.src = `/api/video?p=${encodeURIComponent(chave)}&t=${Date.now()}`;
  v.classList.toggle("espelhado", espelhadoAtual());
  aplicarAudio();
}

function espelhadoAtual() {
  const r = S.quadros && S.quadros[0];
  if (r) return !!r.e;
  return !!(projeto() && projeto().configuracoes.webcam_espelhada);
}

async function carregarQuadros() {
  const p = projeto();
  if (!p || !p.analise || !p.analise.tem_quadros || analisando()) {
    if (!p || !p.analise) { S.quadros = null; S.chaveQuadros = null; }
    return;
  }
  const chave = `${p.caminho}|${p.analise.data}|${p.analise.duracao}`;
  if (chave === S.chaveQuadros) return;
  S.chaveQuadros = chave;
  mostrarStatus("Carregando resultados por frame...");
  try {
    const resp = await fetch("/api/quadros");
    if (!resp.ok) throw new Error((await resp.json()).erro);
    const quadros = await resp.json();
    if (S.chaveQuadros !== chave) return;
    S.quadros = quadros;
    S.ultimoIdx = -1;
    const inicio = /^#t=([\d.]+)$/.exec(location.hash);  // link direto para um instante: #t=12.5
    if (inicio) irPara(Number(inicio[1]));
    $("video").classList.toggle("espelhado", espelhadoAtual());
    mostrarStatus(S.estado.status);
    atualizarBotaoPlay();
    mostrarQuadroAtual(true);
  } catch (e) {
    S.chaveQuadros = null;
    mostrarStatus(`Erro ao carregar resultados: ${e.message}`);
  }
}

// ---------------------------------------------------------------- listas
function renderizarEventos(itens) {
  S.eventos = itens.slice();
  S.selecionado = -1;
  const ul = $("lista-eventos");
  ul.replaceChildren(...S.eventos.map((it, i) => itemLista(it, i, ul)));
}

function adicionarEvento(item) {
  S.eventos.push(item);
  const ul = $("lista-eventos");
  const fim = ul.scrollTop + ul.clientHeight >= ul.scrollHeight - 4;
  ul.append(itemLista(item, S.eventos.length - 1, ul));
  if (fim) ul.scrollTop = ul.scrollHeight;
}

function itemLista(it, i, ul) {
  const li = el("li", { text: it.texto });
  li.style.color = it.cor;
  li.addEventListener("click", () => selecionar(ul, li, i));
  li.addEventListener("dblclick", () => { if (it.tempo != null) irPara(it.tempo); });
  return li;
}

function selecionar(ul, li, i) {
  for (const x of ul.querySelectorAll(".selecionado")) x.classList.remove("selecionado");
  li.classList.add("selecionado");
  if (ul.id === "lista-eventos") S.selecionado = i;
  ul.focus();
}

function renderizarResumo(itens) {
  const ul = $("lista-resumo");
  ul.replaceChildren(...itens.map((it, i) => itemLista(it, i, ul)));
}

// ---------------------------------------------------------------- medidor de AUs
const LINHAS_MEDIDOR = 12;
const SCORE_MINIMO = 0.02;

function rotuloAu(num, au, malha) {
  const nome = num === 23 && malha === S.C.malha_mediapipe ? "AU23/24" : `AU${num}`;
  return `${nome}${au[1]}` + (au[2] ? `(${au[2]})` : "");
}

function detectorAtual() {
  const p = projeto();
  if (!p) return "mediapipe";
  return p.analise && !analisando() ? p.analise.detector : p.configuracoes.detector;
}

function limparMedidor(texto) {
  $("medidor-linhas").replaceChildren();
  $("medidor-mensagem").textContent = texto;
}

function atualizarMedidor(r) {
  if (!r) return limparMedidor("Sem análise");
  if (r.lm == null) return limparMedidor(r.c ? "Calibrando..." : "Rosto não detectado");
  if (r.c) return limparMedidor("Calibrando — rosto neutro");
  let scores = r.sc && Object.keys(r.sc).length ? r.sc : Object.fromEntries(Object.entries(r.aus).map(([n, a]) => [n, a[0]]));
  const fortes = Object.entries(scores).map(([n, v]) => [Number(n), v]).filter(([, v]) => v >= SCORE_MINIMO)
    .sort((a, b) => b[1] - a[1] || b[0] - a[0]).slice(0, LINHAS_MEDIDOR);
  const limiares = S.estado.limiares[detectorAtual()] || {};
  const linhas = fortes.map(([num, score]) => {
    const au = r.aus[num];
    let codigo = au ? rotuloAu(num, au, r.m) : (num === 23 && r.m === S.C.malha_mediapipe ? "AU23/24" : `AU${num}`);
    const nome = S.C.nomes_au[num] || "";
    const limiar = limiares[num] ?? 0.3;
    const rotulo = el("span", { class: "rotulo", text: `${codigo}${nome ? ` (${nome})` : ""}: ${score.toFixed(2)}`,
                               title: `${codigo} ${nome} — limiar ${limiar.toFixed(2)}` });
    const barra = el("span", { class: "barra" });
    barra.style.width = `${Math.max(0.5, Math.min(score, 1) * 100)}%`;
    const marca = el("span", { class: "limiar" });
    marca.style.left = `${Math.min(limiar, 1) * 100}%`;
    return el("div", { class: `medidor-linha${au ? "" : " inativa"}` }, rotulo, el("span", { class: "trilha" }, barra, marca));
  });
  $("medidor-linhas").replaceChildren(...linhas);
  $("medidor-mensagem").textContent = r.rv ? "Rosto muito virado: só cabeça" : (linhas.length ? "" : "Nenhuma AU acima do neutro");
}

// ---------------------------------------------------------------- sobreposicao (facs.desenhar)
function limparSobreposicao() {
  const c = $("sobreposicao");
  c.getContext("2d").clearRect(0, 0, c.width, c.height);
}

function numAu(token) { return Number(String(token).replace(/^U/, "")); }

function rotuloCombinacao(combo, aus, malha) {
  const nums = [...new Set(combo.map(numAu))].filter((n) => aus[n]).sort((a, b) => a - b);
  return nums.map((n) => rotuloAu(n, aus[n], malha)).join("+");
}

function desenharSobreposicao(r) {
  const v = $("video");
  const c = $("sobreposicao");
  const w = v.videoWidth, h = v.videoHeight;
  if (!w || !h) return;
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  const g = c.getContext("2d");
  g.clearRect(0, 0, w, h);
  if (!r) return;
  // como no facs.desenhar, mas com letra de pelo menos ~13 px na tela quando o video aparece reduzido
  const exibido = Math.min(c.clientWidth / w, c.clientHeight / h) || 1;
  const escala = Math.max(0.45, w / 1600, 13 / 24 / exibido);
  const fonte = (k) => `${Math.round(24 * escala * k)}px "Segoe UI", Arial, sans-serif`;
  const linhas = [[`Tempo: ${formatarTempo(r.t)}`, "#FFFFFF"]];
  if (r.e) linhas.push(["Webcam: espelhamento corrigido", "#FFFFFF"]);
  if (r.c) linhas.push(["Calibrando - mantenha o rosto neutro", "#FFC800"]);
  if (r.rv) linhas.push(["Rosto muito virado - AUs faciais suspensas", "#FFC800"]);

  if (r.lm != null) {
    const corAu = {};
    for (const [emocao, combo] of Object.entries(r.emo)) for (const t of combo) corAu[numAu(t)] = S.C.cores_emocao[emocao];
    const pontosMalha = S.C.pontos[r.m] || {};
    const nums = Object.keys(r.aus).map(Number).sort((a, b) => a - b);
    g.font = fonte(0.7);
    for (const num of nums) {
      const au = r.aus[num];
      let pontos = pontosMalha[num] || [];
      if (au[2] && pontos.length === 2) pontos = [au[2] === "R" ? pontos[0] : pontos[1]];
      const cor = corAu[num] || S.C.cor_au_neutra;
      pontos.forEach((idx, i) => {
        const p = r.lm[idx];
        if (!p) return;
        const x = p[0] * w, y = p[1] * h;
        g.fillStyle = cor;
        g.beginPath();
        g.arc(x, y, Math.max(3, 4 * escala), 0, 2 * Math.PI);
        g.fill();
        if (i === 0) g.fillText(`${num}${au[1]}`, x + 6, y - 6);
      });
    }
    for (const [emocao, combo] of Object.entries(r.emo)) {
      linhas.push([`${emocao}: ${rotuloCombinacao(combo, r.aus, r.m) || S.C.rotulo_sem_aus}`, S.C.cores_emocao[emocao]]);
    }
    for (const d of r.pa || []) linhas.push([`Atencao: ${d}`, S.C.cor_atencao]);
  }
  if (r.vz) linhas.push([`Voz: ${r.vz}`, S.C.cores_emocao[r.vz.replace(/ \S+$/, "")] || "#FFFFFF"]);
  if (r.lm != null) {
    const nums = Object.keys(r.aus).map(Number).sort((a, b) => a - b);
    if (nums.length) linhas.push(["AUs: " + nums.map((n) => rotuloAu(n, r.aus[n], r.m)).join(" "), S.C.cor_au_neutra]);
  }

  const alturaLinha = Math.round(30 * escala * 1.4);
  g.font = fonte(1);
  g.lineJoin = "round";
  g.lineWidth = Math.max(3, 4 * escala);
  linhas.forEach(([texto, cor], i) => {
    const y = 15 + alturaLinha * (i + 1);
    g.strokeStyle = "#000000";
    g.strokeText(texto, 15, y);
    g.fillStyle = cor;
    g.fillText(texto, 15, y);
  });
}

// ---------------------------------------------------------------- player de revisao
function mostrarQuadroAtual(forcar = false) {
  if (!revisaoAtiva()) return;
  const v = $("video");
  const fps = projeto().analise.fps;
  const idx = Math.min(Math.floor(v.currentTime * fps + 1e-6), S.quadros.length - 1);
  if (idx < 0 || (idx === S.ultimoIdx && !forcar)) return;
  S.ultimoIdx = idx;
  const r = S.quadros[idx];
  desenharSobreposicao(r);
  atualizarMedidor(r);
  S.linha.posicao = idx / fps;
  atualizarTempo(S.linha.posicao);
  desenharLinhaTempo();
}

function atualizarTempo(t) {
  $("lbl-tempo").textContent = `${formatarTempo(t)} / ${formatarTempo(S.linha.duracao)}`;
}

function laco() {
  if (revisaoAtiva()) mostrarQuadroAtual();
  requestAnimationFrame(laco);
}

function alternarPlay() {
  if (!revisaoAtiva()) return;
  const v = $("video");
  if (v.paused) {
    if (v.currentTime >= S.linha.duracao - 1 / projeto().analise.fps) v.currentTime = 0;
    v.playbackRate = 1;
    aplicarAudio();
    v.play().catch((e) => mostrarStatus(`Não foi possível tocar: ${e.message}`));
  } else {
    v.pause();
  }
}

function irPara(segundos) {
  if (!revisaoAtiva()) return;
  const v = $("video");
  v.currentTime = Math.min(Math.max(0, segundos), S.linha.duracao);
  S.ultimoIdx = -1;
}

function posicaoAtual() {
  if (revisaoAtiva()) return $("video").currentTime;
  if (analisando()) return S.linha.posicao;
  return null;
}

// ---------------------------------------------------------------- linha do tempo (LinhaDoTempo)
const ALTURA_FAIXA = 18, LARGURA_ROTULO = 90, TOPO = 14;

function desenharLinhaTempo() {
  if (!S.C) return;
  const c = $("linha-tempo");
  const dpr = window.devicePixelRatio || 1;
  const largTotal = c.clientWidth, altTotal = c.clientHeight;
  if (c.width !== Math.round(largTotal * dpr) || c.height !== Math.round(altTotal * dpr)) {
    c.width = Math.round(largTotal * dpr);
    c.height = Math.round(altTotal * dpr);
  }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, largTotal, altTotal);
  const largura = largTotal - LARGURA_ROTULO - 5;
  const duracao = Math.max(S.linha.duracao, S.linha.posicao, 0.001);
  const xDe = (t) => LARGURA_ROTULO + Math.round(t / duracao * largura);
  const faixas = S.C.emocoes.map((e) => [e, S.C.cores_emocao[e], S.linha.episodios.filter((ep) => ep.emocao === e)]);
  faixas.push(["Atenção", S.C.cor_atencao, S.linha.pontos]);
  faixas.push(["Voz", null, S.linha.voz]);
  g.font = '12px "Segoe UI", system-ui, sans-serif';
  g.textBaseline = "middle";
  faixas.forEach(([nome, cor, trechos], i) => {
    const y = TOPO + i * ALTURA_FAIXA;
    g.fillStyle = "#CCCCCC";
    g.textAlign = "right";
    g.fillText(nome, LARGURA_ROTULO - 5, y + (ALTURA_FAIXA - 2) / 2);
    g.fillStyle = "#2A2A2A";
    g.fillRect(LARGURA_ROTULO, y + 2, largura, ALTURA_FAIXA - 6);
    for (const t of trechos) {
      g.fillStyle = cor || S.C.cores_emocao[t.emocao] || "#FFFFFF";
      const x0 = xDe(t.inicio);
      g.fillRect(x0, y + 2, Math.max(2, xDe(t.fim) - x0), ALTURA_FAIXA - 6);
    }
  });
  g.textAlign = "left";
  g.textBaseline = "alphabetic";
  g.strokeStyle = S.C.cor_pergunta;
  g.fillStyle = S.C.cor_pergunta;
  g.setLineDash([4, 3]);
  g.lineWidth = 1;
  S.linha.perguntas.forEach(([t], n) => {
    const x = xDe(t) + 0.5;
    g.beginPath(); g.moveTo(x, TOPO); g.lineTo(x, altTotal); g.stroke();
    g.fillText(`P${n + 1}`, x + 2, TOPO - 3);
  });
  g.setLineDash([]);
  g.strokeStyle = "#FFFFFF";
  const xp = xDe(S.linha.posicao) + 0.5;
  g.beginPath(); g.moveTo(xp, 0); g.lineTo(xp, altTotal); g.stroke();
}

$("linha-tempo").addEventListener("mousedown", (ev) => {
  const largura = $("linha-tempo").clientWidth - LARGURA_ROTULO - 5;
  const x = ev.offsetX - LARGURA_ROTULO;
  if (x >= 0 && x <= largura) irPara(x / largura * Math.max(S.linha.duracao, S.linha.posicao, 0.001));
});
new ResizeObserver(desenharLinhaTempo).observe($("linha-tempo"));
new ResizeObserver(() => {  // a letra minima depende do tamanho exibido do video
  if (revisaoAtiva()) mostrarQuadroAtual(true);
  else if (S.aoVivo) desenharSobreposicao(S.aoVivo);
}).observe($("palco"));

// ---------------------------------------------------------------- analise
async function analisar() {
  const p = projeto();
  if (!p) return;
  if (analisando()) {
    try { await api("/api/parar", { metodo: "POST" }); } catch (e) { await erro("Analisar", e); }
    return;
  }
  if (p.analise) {
    const r = await dialogo("Analisar novamente", "Substituir a análise atual do projeto? As perguntas são mantidas.",
      [{ rotulo: "Não", valor: null }, { rotulo: "Sim", valor: "sim", principal: true }]);
    if (r !== "sim") return;
  }
  const v = $("video");
  v.pause();
  S.quadros = null;
  S.chaveQuadros = null;
  S.aoVivo = null;
  S.audioIniciado = false;
  S.sync = null;
  S.linha.episodios = [];
  S.linha.pontos = [];
  S.linha.voz = [];
  S.linha.posicao = 0;
  limparMedidor("Calibrando...");
  try {
    await atualizarEstado(await api("/api/analisar", { metodo: "POST" }));
  } catch (e) {
    await erro("Analisar", e);
  }
}

function tempoReal() { return S.estado.prefs.modo_player === "analise"; }

function aoQuadroAoVivo(r) {
  S.aoVivo = r;
  desenharSobreposicao(r);
  atualizarMedidor(r);
  const v = $("video");
  if (!tempoReal() && v.readyState >= 1 && !v.seeking) {
    const agora = performance.now();
    if (agora - S.ultimaBusca > 250 && Math.abs(v.currentTime - r.t) > 0.2) {
      S.ultimaBusca = agora;
      v.currentTime = r.t;  // previa: mostra o trecho que esta sendo analisado
    }
  }
}

function aoLinhaTempo(d) {
  S.linha.episodios = d.episodios;
  S.linha.pontos = d.pontos;
  S.linha.posicao = d.posicao;
  if (S.linha.duracao < d.posicao) S.linha.duracao = d.posicao;
  desenharLinhaTempo();
  atualizarTempo(d.posicao);
  if (tempoReal() && analisando() && !S.audioIniciado) {
    S.audioIniciado = true;
    const v = $("video");
    aplicarAudio();
    v.currentTime = d.posicao;
    v.play().catch(() => mostrarStatus("Clique em qualquer lugar da página para liberar o áudio do vídeo."));
  }
}

// Modo analise: a velocidade do video (com audio) segue o ritmo em que os frames sao analisados
function sincronizarAudio() {
  const v = $("video");
  if (!(analisando() && tempoReal() && S.audioIniciado)) return;
  const pos = S.linha.posicao, agora = performance.now() / 1000;
  let diferenca = pos - v.currentTime;  // > 0: video atrasado
  if (Math.abs(diferenca) > 0.6) {
    v.currentTime = pos;
    diferenca = 0;
  }
  let ritmo = 1;
  if (S.sync) {
    const [posAnt, tAnt, ritmoAnt] = S.sync;
    const medida = (pos - posAnt) / Math.max(agora - tAnt, 1e-3);
    ritmo = 0.5 * ritmoAnt + 0.5 * Math.min(1, Math.max(0.25, medida));
    const taxa = Math.min(1.15, Math.max(0.25, ritmo + diferenca / 2));
    if (Math.abs(taxa - v.playbackRate) > 0.03) v.playbackRate = Math.round(taxa * 100) / 100;
  }
  S.sync = [pos, agora, ritmo];
  if (v.paused && v.readyState >= 2) v.play().catch(() => {});
}
setInterval(sincronizarAudio, 250);

async function analiseConcluida() {
  const v = $("video");
  v.pause();
  v.playbackRate = 1;
  S.sync = null;
  S.aoVivo = null;
  await atualizarEstado();
  if (projeto() && projeto().analise) irPara(0);
}

// ---------------------------------------------------------------- eventos do servidor (SSE)
function conectar() {
  const fonte = new EventSource("/api/eventos");
  fonte.addEventListener("status", (ev) => mostrarStatus(JSON.parse(ev.data)));
  fonte.addEventListener("evento", (ev) => { if (analisando()) adicionarEvento(JSON.parse(ev.data)); });
  fonte.addEventListener("quadro", (ev) => { if (analisando()) aoQuadroAoVivo(JSON.parse(ev.data)); });
  fonte.addEventListener("linha_tempo", (ev) => { if (analisando()) aoLinhaTempo(JSON.parse(ev.data)); });
  fonte.addEventListener("concluido", () => analiseConcluida());
  let primeira = true;
  fonte.addEventListener("open", () => {
    if (!primeira) atualizarEstado().catch(() => {});  // reconectou: o servidor pode ter mudado
    primeira = false;
  });
}

// ---------------------------------------------------------------- perguntas
async function marcarPergunta() {
  if (!projeto()) return;
  const tempo = posicaoAtual();
  if (tempo == null) {
    mostrarStatus("Marque perguntas durante a análise ou no player de revisão; antes da análise, importe um arquivo de perguntas.");
    return;
  }
  try {
    const estado = await api("/api/perguntas/marcar", { metodo: "POST", json: { tempo, texto: $("txt-pergunta").value.trim() } });
    $("txt-pergunta").value = "";
    await manterPosicao(estado);
  } catch (e) { await erro("Marcar pergunta", e); }
}

async function removerPergunta() {
  const it = S.eventos[S.selecionado];
  if (!projeto() || !it || !it.pergunta) return;
  try {
    const [tempo, texto] = it.pergunta;
    await manterPosicao(await api("/api/perguntas/remover", { metodo: "POST", json: { tempo, texto } }));
  } catch (e) { await erro("Remover pergunta", e); }
}

// durante a analise a lista tem eventos ao vivo; o estado traz os recebidos ate agora
async function manterPosicao(estado) {
  const pos = S.linha.posicao;
  await atualizarEstado(estado);
  if (analisando()) { S.linha.posicao = pos; desenharLinhaTempo(); }
}

$("arq-perguntas").addEventListener("change", async () => {
  const arq = $("arq-perguntas").files[0];
  $("arq-perguntas").value = "";
  if (!arq) return;
  try {
    await manterPosicao(await api(`/api/perguntas/importar?nome=${encodeURIComponent(arq.name)}`,
      { metodo: "POST", corpo: await arq.arrayBuffer() }));
  } catch (e) { await erro("Importar perguntas", e); }
});

// ---------------------------------------------------------------- projetos
async function confirmarDescarte() {
  const p = projeto();
  if (!(p && p.modificado)) return true;
  const r = await dialogo("Projeto alterado", `Salvar as alterações do projeto '${p.nome}'?`, [
    { rotulo: "Cancelar", valor: null }, { rotulo: "Descartar", valor: "descartar" },
    { rotulo: "Salvar", valor: "salvar", principal: true }]);
  if (r === "salvar") return salvarProjeto();
  return r === "descartar";
}

function enviarArquivo(arquivo, aoProgresso) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `/api/upload?nome=${encodeURIComponent(arquivo.name)}`);
    xhr.upload.onprogress = (ev) => { if (ev.lengthComputable) aoProgresso(ev.loaded / ev.total); };
    xhr.onload = () => {
      const dados = JSON.parse(xhr.responseText || "{}");
      if (xhr.status === 200) resolve(dados.caminho);
      else reject(new Error(dados.erro || `HTTP ${xhr.status}`));
    };
    xhr.onerror = () => reject(new Error("falha no envio do vídeo"));
    xhr.send(arquivo);
  });
}

// Campos para escolher um video: enviar do navegador ou caminho ja existente no servidor
function camposVideo(form) {
  const arquivo = el("input", { type: "file", accept: "video/*,.mp4,.avi,.mov,.mkv,.webm" });
  const caminho = el("input", { type: "text", placeholder: "ou caminho do vídeo neste computador (C:\\...\\video.mp4)" });
  campo(form, "Vídeo:", arquivo);
  campo(form, "", caminho);
  const progresso = el("div", { class: "progresso linha-inteira" });
  form.append(progresso);
  return {
    arquivo, caminho, progresso,
    async obter() {
      if (arquivo.files[0]) {
        const f = arquivo.files[0];
        return enviarArquivo(f, (x) => { progresso.textContent = `Enviando ${f.name}... ${Math.round(x * 100)}%`; });
      }
      const texto = caminho.value.trim();
      if (!texto) throw new Error("Escolha um vídeo.");
      return texto;
    },
  };
}

async function novoProjeto() {
  if (!await confirmarDescarte()) return;
  const form = el("div", { class: "form" });
  const video = camposVideo(form);
  const nome = campo(form, "Nome do projeto:", el("input", { type: "text", placeholder: "nome (ou caminho completo do .liedetect)" }));
  form.append(el("div", { class: "nota", text: `Projetos ficam em ${S.estado.pasta_projetos}, salvo se você indicar um caminho completo.` }));
  const sugerir = (n) => { if (!nome.value) nome.value = n.replace(/^.*[\\/]/, "").replace(/\.[^.]+$/, ""); };
  video.arquivo.addEventListener("change", () => video.arquivo.files[0] && sugerir(video.arquivo.files[0].name));
  video.caminho.addEventListener("change", () => sugerir(video.caminho.value));
  while (true) {
    if (await dialogo("Novo projeto", form, OK_CANCELAR) !== "ok") return;
    try {
      const caminho = await video.obter();
      video.arquivo.value = "";
      video.caminho.value = caminho;
      video.progresso.textContent = "";
      await atualizarEstado(await api("/api/projeto/novo", { metodo: "POST", json: { video: caminho, nome: nome.value } }));
      return;
    } catch (e) {
      video.progresso.textContent = "";
      await erro("Novo projeto", e);
    }
  }
}

async function abrirProjeto() {
  if (!await confirmarDescarte()) return;
  let lista;
  try { lista = await api("/api/projetos"); } catch (e) { return erro("Abrir projeto", e); }
  const form = el("div", { class: "form" });
  const caminho = el("input", { type: "text", placeholder: `caminho de um projeto (*${S.C.extensao})` });
  const ul = el("ul", { class: "lista-projetos linha-inteira", tabindex: "0" });
  for (const p of lista.projetos) {
    const li = el("li", {}, p.nome, el("small", { text: p.caminho }));
    li.addEventListener("click", () => {
      for (const x of ul.querySelectorAll(".selecionado")) x.classList.remove("selecionado");
      li.classList.add("selecionado");
      caminho.value = p.caminho;
    });
    li.addEventListener("dblclick", () => { caminho.value = p.caminho; fecharDialogo("ok"); });
    ul.append(li);
  }
  if (!lista.projetos.length) ul.append(el("li", { text: `Nenhum projeto em ${lista.pasta}` }));
  form.append(el("div", { class: "linha-inteira", text: `Projetos em ${lista.pasta}:` }), ul);
  campo(form, "Projeto:", caminho);
  if (await dialogo("Abrir projeto", form, OK_CANCELAR) !== "ok" || !caminho.value.trim()) return;
  try {
    await atualizarEstado(await api("/api/projeto/abrir", { metodo: "POST", json: { caminho: caminho.value.trim() } }));
  } catch (e) { return erro("Abrir projeto", e); }
  const p = projeto();
  if (p && !p.video_existe) await localizarVideo(p);
}

async function localizarVideo(p) {
  const form = el("div", { class: "form" });
  form.append(el("div", { class: "nota linha-inteira", text: `O vídeo do projeto não foi encontrado:\n${p.video}\n\nIndique onde ele está.` }));
  const video = camposVideo(form);
  while (await dialogo("Vídeo não encontrado", form, OK_CANCELAR) === "ok") {
    try {
      const caminho = await video.obter();
      await atualizarEstado(await api("/api/projeto/localizar_video", { metodo: "POST", json: { video: caminho } }));
      return;
    } catch (e) {
      video.progresso.textContent = "";
      await erro("Localizar vídeo", e);
    }
  }
}

async function salvarProjeto() {
  if (!projeto()) return false;
  try {
    await atualizarEstado(await api("/api/projeto/salvar", { metodo: "POST" }));
    return true;
  } catch (e) {
    await erro("Salvar projeto", e);
    return false;
  }
}

async function salvarProjetoComo() {
  const p = projeto();
  if (!p) return;
  const form = el("div", { class: "form" });
  const destino = campo(form, "Salvar como:", el("input", { type: "text", value: p.caminho }));
  form.append(el("div", { class: "nota", text: "Nome (na pasta de projetos) ou caminho completo. Relatórios e recortes acompanham o projeto." }));
  if (await dialogo("Salvar projeto como", form, OK_CANCELAR) !== "ok") return;
  try {
    await atualizarEstado(await api("/api/projeto/salvar_como", { metodo: "POST", json: { destino: destino.value } }));
  } catch (e) { await erro("Salvar projeto como", e); }
}

// Campos de analise e detector, comuns as preferencias e ao projeto (_campos_analise/CamposDetector)
function camposAnalise(form, valores, rotuloWebcam) {
  const webcam = el("input", { type: "checkbox", checked: !!valores.webcam_espelhada });
  form.append(el("span"), el("label", { class: "checkbox" }, webcam, rotuloWebcam));
  const calibracao = campo(form, "Calibração neutra (s):",
    el("input", { type: "number", min: "0", max: "10", step: "0.5", value: valores.calibracao_segundos }));
  const recortes = el("input", { type: "checkbox", checked: !!valores.salvar_recortes });
  form.append(el("span"), el("label", { class: "checkbox" }, recortes, "Salvar recorte de 5 s de cada evento"));
  const voz = el("input", { type: "checkbox", checked: !!valores.emocoes_voz });
  form.append(el("span"), el("label", { class: "checkbox", title: S.C.nota_voz }, voz, "Detectar emoções na voz (áudio)"));

  const opcoes = (mapa, atual) => Object.entries(mapa).map(([k, nome]) => el("option", { value: k, text: nome, selected: k === atual }));
  const detector = campo(form, "Detector de AUs:", el("select", {}, ...opcoes(S.C.detectores, valores.detector)));
  const emocoes = campo(form, "Emoções (Py-Feat):", el("select", {}, ...opcoes(S.C.modos_emocao, valores.emocoes_pyfeat)));
  const modelo = campo(form, "Modelo (Py-Feat):", el("select", {}, ...opcoes(S.C.modelos_pyfeat, valores.pyfeat_modelo)));
  const pular = campo(form, "Analisar 1 a cada N frames:", el("input", { type: "number", min: "1", max: "30", step: "1", value: valores.pyfeat_pular,
    title: "1 = todos os frames. Valores maiores aceleram, mas podem perder microexpressões." }));
  const nota = el("div", { class: "nota" });
  form.append(nota);
  const atualizar = () => {
    for (const x of [emocoes, modelo, pular]) x.disabled = detector.value !== "pyfeat";
    const texto = S.C.notas_detector[detector.value];
    nota.textContent = texto ? `ℹ ${texto}` : "";
    nota.hidden = !texto;
  };
  detector.addEventListener("change", atualizar);
  atualizar();
  return () => ({
    webcam_espelhada: webcam.checked, calibracao_segundos: Math.min(10, Math.max(0, Number(calibracao.value) || 0)),
    salvar_recortes: recortes.checked, emocoes_voz: voz.checked, detector: detector.value, emocoes_pyfeat: emocoes.value,
    pyfeat_modelo: modelo.value, pyfeat_pular: Math.min(30, Math.max(1, Math.round(Number(pular.value) || 1))),
  });
}

async function configurarProjeto() {
  const p = projeto();
  if (!p) { mostrarStatus("Nenhum projeto aberto."); return; }
  const form = el("div", { class: "form" });
  form.append(el("label", { text: "Vídeo:" }), el("span", { class: "caminho", text: p.video }));
  form.append(el("label", { text: "Saída:" }), el("span", { class: "caminho", text: p.pasta_saida }));
  const valores = camposAnalise(form, p.configuracoes, "Vídeo de webcam (imagem espelhada) — corrigir lados das AUs");
  if (p.analise) form.append(el("div", { class: "nota aviso-cor", text: "Mudanças valem para a próxima análise (Analisar novamente)." }));
  if (await dialogo(`Configurações do projeto — ${p.nome}`, form, OK_CANCELAR) !== "ok") return;
  try {
    await atualizarEstado(await api("/api/projeto/configurar", { metodo: "POST", json: valores() }));
  } catch (e) { await erro("Configurações do projeto", e); }
}

async function abrirPreferencias() {
  const prefs = S.estado.prefs;
  const form = el("div", { class: "form" });
  const modo = campo(form, "Modo do player:", el("select", {},
    ...Object.entries(S.C.modos_player).map(([k, n]) => el("option", { value: k, text: n, selected: k === prefs.modo_player }))));
  const audio = el("input", { type: "checkbox", checked: !!prefs.audio });
  form.append(el("span"), el("label", { class: "checkbox" }, audio, "Reproduzir áudio"));
  const volume = campo(form, "Volume:", el("input", { type: "range", min: "0", max: "100", value: prefs.volume }));
  form.append(el("div", { class: "secao", text: "Padrões para novos projetos" }));
  const valores = camposAnalise(form, prefs, "Vídeo de webcam (espelhado)");

  const ferramenta = (rotulo, valor) => {
    const entrada = campo(form, rotulo, el("input", { type: "text", value: valor }));
    const situacao = el("span", { class: "ok" });
    form.append(el("span"), situacao);
    return [entrada, situacao];
  };
  const [python, sitPython] = ferramenta("Python do Py-Feat:", prefs.pyfeat_python);
  const [openface, sitOpenface] = ferramenta("FeatureExtraction do OpenFace:", prefs.openface_exe);
  let espera = null;
  const verificar = () => {
    clearTimeout(espera);
    espera = setTimeout(async () => {
      try {
        const r = await api(`/api/ferramentas?pyfeat_python=${encodeURIComponent(python.value.trim())}&openface_exe=${encodeURIComponent(openface.value.trim())}`);
        python.placeholder = r.pyfeat_padrao;
        openface.placeholder = r.openface_padrao;
        sitPython.className = r.pyfeat ? "ok" : "falta";
        sitPython.textContent = r.pyfeat ? `✔ ${r.pyfeat}` : "✖ ambiente do Py-Feat não encontrado (veja o README)";
        sitOpenface.className = r.openface ? "ok" : "falta";
        sitOpenface.textContent = r.openface ? `✔ ${r.openface}` : "✖ OpenFace não encontrado (veja o README)";
      } catch (e) { sitPython.textContent = e.message; }
    }, 250);
  };
  python.addEventListener("input", verificar);
  openface.addEventListener("input", verificar);
  verificar();

  form.append(el("div", { class: "secao", text: "Modo terminal sem projeto" }));
  const pasta = campo(form, "Pasta de saída:", el("input", { type: "text", value: prefs.pasta_saida }));
  if (await dialogo("Preferências", form, OK_CANCELAR) !== "ok") return;
  try {
    await atualizarEstado(await api("/api/preferencias", { metodo: "POST", json: {
      modo_player: modo.value, audio: audio.checked, volume: Number(volume.value), ...valores(),
      pyfeat_python: python.value.trim(), openface_exe: openface.value.trim(), pasta_saida: pasta.value.trim(),
    } }));
    aplicarAudio();
  } catch (e) { await erro("Preferências", e); }
}

async function alterarWebcam() {
  if (!projeto()) return;
  try {
    await atualizarEstado(await api("/api/projeto/configurar", { metodo: "POST", json: { webcam_espelhada: $("chk-webcam").checked } }));
  } catch (e) { await erro("Webcam", e); }
}

// ---------------------------------------------------------------- validacao FACS
async function exportarValidacao() {
  const p = projeto();
  if (!(p && p.analise && p.analise.tem_quadros)) {
    return mensagem("Validação FACS", "Abra um projeto já analisado para exportar a amostra.");
  }
  const form = el("div", { class: "form" });
  const n = campo(form, "Quantidade de frames a codificar:", el("input", { type: "number", min: "10", max: "2000", value: "100" }));
  const pasta = campo(form, "Pasta para a amostra:", el("input", { type: "text", value: `${p.pasta_saida}\\validacao` }));
  form.append(el("div", { class: "nota", text: "De preferência uma pasta vazia, neste computador." }));
  if (await dialogo("Validação FACS", form, OK_CANCELAR) !== "ok") return;
  mostrarStatus("Exportando amostra...");
  try {
    const r = await api("/api/validacao/exportar", { metodo: "POST", json: { n: Number(n.value), pasta: pasta.value.trim() } });
    mostrarStatus("Amostra exportada.");
    await mensagem("Validação FACS", r.mensagem);
  } catch (e) { await erro("Validação FACS", e); }
}

async function avaliarValidacao() {
  const p = projeto();
  const form = el("div", { class: "form" });
  const pasta = campo(form, "Pasta da amostra exportada:", el("input", { type: "text", value: p ? `${p.pasta_saida}\\validacao` : "" }));
  const planilhas = campo(form, "Planilhas preenchidas:", el("input", { type: "file", accept: ".csv", multiple: true }));
  form.append(el("div", { class: "nota", text: "Uma planilha (.csv) por codificador." }));
  if (await dialogo("Validação FACS", form, OK_CANCELAR) !== "ok") return;
  let r;
  try {
    const arquivos = await Promise.all([...planilhas.files].map(async (f) => ({ nome: f.name, conteudo: await f.text() })));
    r = await api("/api/validacao/avaliar", { metodo: "POST", json: { pasta: pasta.value.trim(), planilhas: arquivos } });
  } catch (e) { return erro("Validação FACS", e); }
  const corpo = el("div", {},
    el("div", { class: "texto-mono", text: r.texto }),
    el("p", { class: "dica", text: `pos = positivos no consenso · F1/kappa = sistema × consenso · k.cod = kappa entre codificadores · lim/sug = limiar atual/sugerido. Relatório completo: ${r.relatorio}` }));
  const sugeridos = Object.entries(r.sugeridos);
  const botoes = [{ rotulo: "Fechar", valor: null, principal: !sugeridos.length }];
  if (sugeridos.length) botoes.unshift({ rotulo: `Aplicar limiares sugeridos (${sugeridos.length} AU)`, valor: "aplicar", principal: true });
  if (await dialogo(`Validação FACS — ${r.codificadores} codificador(es)`, corpo, botoes) !== "aplicar") return;
  const lista = sugeridos.map(([au, v]) => `AU${au}=${v.toFixed(2)}`).join(", ");
  const confirma = await dialogo("Aplicar limiares", `Gravar os limiares sugeridos e usar nas próximas análises?\n${lista}`,
    [{ rotulo: "Não", valor: null }, { rotulo: "Sim", valor: "sim", principal: true }]);
  if (confirma !== "sim") return;
  try {
    const res = await api("/api/validacao/aplicar", { metodo: "POST", json: { pasta: r.pasta } });
    await atualizarEstado();
    await mensagem("Aplicar limiares", res.mensagem);
  } catch (e) { await erro("Aplicar limiares", e); }
}

// ---------------------------------------------------------------- menus e atalhos
const ACOES = {
  novo: novoProjeto, abrir: abrirProjeto, salvar: salvarProjeto, salvar_como: salvarProjetoComo,
  configurar: configurarProjeto, preferencias: abrirPreferencias,
  exportar_validacao: exportarValidacao, avaliar_validacao: avaliarValidacao,
};

function fecharMenus() { for (const m of document.querySelectorAll(".menu.aberto")) m.classList.remove("aberto"); }

for (const menu of document.querySelectorAll(".menu")) {
  menu.querySelector(".menu-titulo").addEventListener("click", (ev) => {
    ev.stopPropagation();
    const aberto = menu.classList.contains("aberto");
    fecharMenus();
    if (!aberto) menu.classList.add("aberto");
  });
  menu.addEventListener("mouseenter", () => {
    if (document.querySelector(".menu.aberto") && !menu.classList.contains("aberto")) { fecharMenus(); menu.classList.add("aberto"); }
  });
}
for (const b of document.querySelectorAll(".menu-itens button")) {
  b.addEventListener("click", () => { fecharMenus(); ACOES[b.dataset.acao](); });
}
document.addEventListener("click", fecharMenus);

document.addEventListener("keydown", (ev) => {
  if ($("dialogo").open) return;
  const tecla = ev.key.toLowerCase();
  const ctrl = ev.ctrlKey || ev.metaKey;
  const atalhos = {
    "ctrl+alt+n": novoProjeto, "ctrl+o": abrirProjeto, "ctrl+s": salvarProjeto,
    "ctrl+shift+s": salvarProjetoComo, "ctrl+,": abrirPreferencias,
  };
  const combo = (ctrl ? "ctrl+" : "") + (ev.altKey ? "alt+" : "") + (ev.shiftKey ? "shift+" : "") + tecla;
  if (atalhos[combo]) { ev.preventDefault(); atalhos[combo](); return; }
  if (ev.key === "F2") { ev.preventDefault(); marcarPergunta(); return; }
  const digitando = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName);
  if (ev.key === " " && !digitando) { ev.preventDefault(); alternarPlay(); return; }
  if ((ev.key === "Delete" || ev.key === "Backspace") && document.activeElement === $("lista-eventos")) {
    ev.preventDefault();
    removerPergunta();
  }
});

window.addEventListener("beforeunload", (ev) => {
  const p = projeto();
  if (p && p.modificado) ev.preventDefault();
});

// ---------------------------------------------------------------- inicio
$("btn-play").addEventListener("click", alternarPlay);
$("btn-analisar").addEventListener("click", analisar);
$("btn-marcar").addEventListener("click", marcarPergunta);
$("btn-importar").addEventListener("click", () => $("arq-perguntas").click());
$("txt-pergunta").addEventListener("keydown", (ev) => { if (ev.key === "Enter") marcarPergunta(); });
$("chk-webcam").addEventListener("change", alterarWebcam);
const video = $("video");
for (const tipo of ["play", "pause", "ended"]) video.addEventListener(tipo, atualizarBotaoPlay);
video.addEventListener("loadeddata", () => {
  S.ultimoIdx = -1;
  if (revisaoAtiva()) mostrarQuadroAtual(true);
  else if (S.aoVivo) desenharSobreposicao(S.aoVivo);
});
video.addEventListener("seeked", () => { if (!revisaoAtiva() && S.aoVivo) desenharSobreposicao(S.aoVivo); });
video.addEventListener("error", () => {
  if (!projeto() || !video.getAttribute("src")) return;
  $("placa-video").hidden = false;
  $("placa-video").textContent = "O navegador não reproduz este formato de vídeo. A análise funciona, mas o player "
    + "precisa de MP4 (H.264) ou WebM; converta o vídeo para revisar no navegador ou use a interface gráfica.";
});

(async function iniciar() {
  try {
    S.C = await api("/api/constantes");
    $("aviso").textContent = `⚠ ${S.C.aviso}`;
    await atualizarEstado();
  } catch (e) {
    mostrarStatus(`Não foi possível falar com o servidor: ${e.message}`);
    return;
  }
  conectar();
  requestAnimationFrame(laco);
})();
