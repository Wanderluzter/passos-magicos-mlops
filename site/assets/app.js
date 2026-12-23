// Interface da página: simulador, tabela de resultados e diagrama do pipeline.
(function () {
  const R = window.Regra;
  const $ = (id) => document.getElementById(id);
  const fmtPct = (x) => (x * 100).toLocaleString('pt-BR', { maximumFractionDigits: 1 }) + '%';
  const fmtNum = (x, d = 2) => x.toLocaleString('pt-BR', { minimumFractionDigits: d, maximumFractionDigits: d });

  // ---------- Simulador ----------
  const inde = $('inde');
  const indeNum = $('inde-num');
  const fase = $('fase');
  for (let f = 0; f <= 10; f++) {
    const o = document.createElement('option');
    o.value = String(f);
    o.textContent = f === 0 ? 'Fase 0 (alfabetização)' : 'Fase ' + f;
    fase.appendChild(o);
  }
  fase.value = '2';

  const exemplos = [
    { nome: 'Ágata, logo acima do corte', inde: 6.15, fase: 2 },
    { nome: 'Ágata, no meio da faixa', inde: 6.6, fase: 3 },
    { nome: 'Ametista, colado no corte', inde: 7.05, fase: 4 },
    { nome: 'Topázio, folgado', inde: 8.9, fase: 7 },
    { nome: 'Quartzo (fora do escopo)', inde: 5.4, fase: 1 },
  ];
  const chips = $('exemplos');
  exemplos.forEach((ex) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip';
    b.textContent = ex.nome;
    b.addEventListener('click', () => {
      setInde(ex.inde);
      fase.value = String(ex.fase);
      render();
    });
    chips.appendChild(b);
  });

  function setInde(v) {
    inde.value = String(v);
    indeNum.value = String(v);
  }
  inde.addEventListener('input', () => { indeNum.value = inde.value; render(); });
  indeNum.addEventListener('input', () => {
    const v = parseFloat(indeNum.value);
    if (Number.isFinite(v)) inde.value = String(Math.min(10, Math.max(0, v)));
    render();
  });
  fase.addEventListener('change', render);

  function render() {
    const v = parseFloat(indeNum.value);
    $('inde-out').textContent = Number.isFinite(v) ? v.toFixed(2) : '–';
    const rec = { inde: Number.isFinite(v) ? v : null, fase: parseInt(fase.value, 10) };
    const out = R.pontuar(rec);
    const erro = $('erro');
    if (out.erros) {
      erro.hidden = false;
      erro.innerHTML = '<b>O endpoint recusaria com HTTP 400:</b><br>' + out.erros.map(escapeHtml).join('<br>');
      $('o-pedra').textContent = v >= 0 && v < R.PARAMS.cuts[0] ? 'Quartzo' : '–';
      $('o-dist').textContent = 'não existe Pedra inferior';
      $('o-prob').textContent = '–';
      $('o-thr').textContent = '';
      const s = $('o-sinal');
      s.className = 'badge';
      s.textContent = 'Fora do escopo';
      $('o-leitura').textContent = '';
      $('o-json').textContent = JSON.stringify({ error_code: 'BAD_REQUEST', erros: out.erros }, null, 2);
      drawCurve(null);
      return;
    }
    erro.hidden = true;
    const r = out.resultado;
    $('o-pedra').textContent = r.pedra_atual;
    $('o-dist').textContent = fmtNum(r.dist_corte_inferior) + ' acima do corte de baixo';
    $('o-prob').textContent = fmtPct(r.probabilidade_queda);
    $('o-thr').textContent = 'limite de atenção: ' + fmtPct(r.threshold);
    const s = $('o-sinal');
    s.className = 'badge ' + (r.sinal_de_atencao ? 'warn' : 'ok');
    s.textContent = r.sinal_de_atencao ? 'Sinal de atenção aceso' : 'Sem sinal de atenção';
    $('o-leitura').textContent = r.leitura + ' ' + r.aviso;
    $('o-json').textContent = JSON.stringify({ predictions: [r] }, null, 2);
    drawCurve(v);
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  }

  // Curva da chance de queda conforme o INDE (6 a 10), com o limite de atenção.
  function drawCurve(current) {
    const svg = $('curva');
    const W = 520, H = 220, L = 40, Rm = 12, T = 14, B = 34;
    const x = (v) => L + ((v - 6) / 4) * (W - L - Rm);
    const y = (p) => T + (1 - p / 0.6) * (H - T - B);
    const cuts = R.PARAMS.cuts;
    let path = '';
    let prevIdx = -1;
    for (let k = 0; k <= 400; k++) {
      const vv = 6 + k / 100;
      const idx = R.pedraIndex(vv, cuts);
      const p = R.probabilidade(R.distancia(vv, cuts), R.PARAMS);
      path += (idx === prevIdx ? 'L' : 'M') + x(vv).toFixed(1) + ' ' + y(p).toFixed(1);
      prevIdx = idx;
    }
    const thr = R.PARAMS.threshold;
    let g = '';
    // grade
    [0, 0.2, 0.4, 0.6].forEach((p) => {
      g += `<line x1="${L}" x2="${W - Rm}" y1="${y(p)}" y2="${y(p)}" stroke="rgba(255,255,255,.07)"/>`;
      g += `<text x="${L - 6}" y="${y(p) + 4}" fill="#6b7280" font-size="10" text-anchor="end">${Math.round(p * 100)}%</text>`;
    });
    const nomes = ['Ágata', 'Ametista', 'Topázio'];
    [6, 7, 8, 9, 10].forEach((c) => {
      g += `<line x1="${x(c)}" x2="${x(c)}" y1="${T}" y2="${H - B}" stroke="rgba(255,255,255,${cuts.includes(c) ? '.18' : '.06'})" ${cuts.includes(c) ? 'stroke-dasharray="3 3"' : ''}/>`;
      g += `<text x="${x(c)}" y="${H - B + 14}" fill="#6b7280" font-size="10" text-anchor="middle">${c}</text>`;
    });
    nomes.forEach((n, i) => {
      const a = cuts[i], b = cuts[i + 1] || 10;
      g += `<text x="${(x(a) + x(b)) / 2}" y="${H - 6}" fill="#9aa0ab" font-size="11" text-anchor="middle">${n}</text>`;
    });
    g += `<line x1="${L}" x2="${W - Rm}" y1="${y(thr)}" y2="${y(thr)}" stroke="#fbbf24" stroke-dasharray="5 4"/>`;
    g += `<text x="${W - Rm}" y="${y(thr) - 5}" fill="#fbbf24" font-size="10" text-anchor="end">limite de atenção ${fmtPct(thr)}</text>`;
    g += `<path d="${path}" fill="none" stroke="#3b82f6" stroke-width="2.5"/>`;
    if (current !== null && current >= 6 && current <= 10) {
      const p = R.probabilidade(R.distancia(current, cuts), R.PARAMS);
      g += `<circle cx="${x(current)}" cy="${y(p)}" r="6" fill="#fff" stroke="#3b82f6" stroke-width="3"/>`;
    }
    svg.innerHTML = g;
  }

  setInde(6.15);
  render();

  // ---------- Tabela de modelos (docs/model_card.md) ----------
  const linhas = [
    ['Validação 2023→24', 'Baseline INDE', 0.51, 0.279, 0.7, 0.28, 0.69],
    ['Validação 2023→24', 'Baseline distância ao corte', 0.661, 0.405, 0.7, 0.36, 0.54, true],
    ['Validação 2023→24', 'Regressão logística', 0.628, 0.334, 0.7, 0.36, 0.54],
    ['Validação 2023→24', 'Gradient boosting', 0.604, 0.366, 0.7, 0.33, 0.6],
    ['Validação 2023→24', 'Regressão logística + derivadas', 0.647, 0.349, 0.7, 0.38, 0.51],
    ['Validação 2023→24', 'Gradient boosting + derivadas (campeão)', 0.64, 0.386, 0.7, 0.34, 0.58],
    ['Validação 2023→24', 'Gradient boosting monotônico', 0.645, 0.376, 0.7, 0.34, 0.56],
    ['Teste 2024→25', 'Baseline INDE', 0.418, 0.285, 0.81, 0.34, 0.82],
    ['Teste 2024→25', 'Baseline distância ao corte', 0.652, 0.485, 0.64, 0.44, 0.5, true],
    ['Teste 2024→25', 'Gradient boosting + derivadas (campeão)', 0.676, 0.52, 0.75, 0.45, 0.58],
  ];
  $('tabela-modelos').innerHTML = linhas
    .map((l) => `<tr${l[7] ? ' class="hl"' : ''}><td>${l[0]}</td><td>${l[1]}</td>` +
      [[l[2], 3], [l[3], 3], [l[4], 2], [l[5], 2]].map(([n, d]) => `<td class="num">${fmtNum(n, d)}</td>`).join('') +
      `<td class="num">${Math.round(l[6] * 100)}%</td></tr>`)
    .join('');

  // ---------- Diagrama do pipeline ----------
  const etapas = [
    {
      t: 'Bronze', s: 'notebook 01',
      d: '<p>A planilha do PEDE (abas 2022 a 2025) sobe para um Volume do Unity Catalog e vira a tabela Delta <code>pede_bronze</code>, como veio, com nomes de coluna saneados e a coluna <code>ano</code>. A correspondência entre nome original e nome na bronze fica em <code>pede_bronze_colunas</code>.</p>',
    },
    {
      t: 'Silver', s: 'src/data.py',
      d: '<p>Formato aluno-ano com nomes iguais entre anos, tipos numéricos e sem nome, avaliadores, escola e turma. Os RA renumerados em 2025 são ligados aos de 2024 em <code>pede_ligacao_ra</code>. As verificações de qualidade vão para <code>pede_qualidade</code>.</p>',
    },
    {
      t: 'Features', s: 'src/features.py',
      d: '<p>Pares t → t+1 em <code>pede_features</code>, com o split temporal e só dados do ano t ou anteriores (sem vazamento). Alvo: <code>queda_pedra = 1</code> se a Pedra em t+1 for inferior à de t, recalculada pelo INDE nos cortes 6, 7 e 8.</p>',
    },
    {
      t: 'Treino', s: 'notebook 02 · MLflow',
      d: '<p>Dois baselines obrigatórios (INDE e distância ao corte) e candidatos em duas rodadas: regressão logística e gradient boosting, depois com features derivadas dentro do Pipeline e uma versão monotônica. Parâmetros, métricas, artefatos e commit vão para o experimento MLflow.</p>',
    },
    {
      t: 'Quality gate', s: 'critérios no config',
      d: '<p>Critérios fixados no <code>configs/config.yaml</code> antes do treino. Os candidatos perderam da distância ao corte na validação nas duas rodadas: <b>reprovados</b>. O resultado fica no artefato <code>quality_gate_resultado.json</code> e na tag do run.</p>',
    },
    {
      t: 'Registro', s: 'Unity Catalog',
      d: '<p><code>workspace.default.modelo_passos_magicos</code>: a regra entra como <code>mlflow.pyfunc</code> com alias <code>champion</code> e assinatura inde/fase. O gradient boosting reprovado fica sem alias, só para rastreabilidade.</p>',
    },
    {
      t: 'Model Serving', s: 'notebook 03',
      d: '<p>Endpoint REST <code>passos_magicos_endpoint</code> (Small, scale to zero). O modelo valida a entrada de novo e devolve HTTP 400 com a lista de erros. O cliente em <code>src/client.py</code> lê o token de variáveis de ambiente, então esta página não chama o endpoint: ela roda a mesma regra no navegador.</p>',
    },
    {
      t: 'Monitoramento', s: 'src/monitoring.py',
      d: '<p>Log de previsões em <code>pede_predictions</code>, PSI das entradas, taxa de recusa e de alerta, e a qualidade real quando o PEDE do ano seguinte fecha. O plano está em <code>docs/monitoring_plan.md</code>.</p>',
    },
  ];
  const flow = $('flow');
  const detail = $('flow-detail');
  etapas.forEach((e, i) => {
    if (i > 0) {
      const a = document.createElement('span');
      a.className = 'arrow';
      a.textContent = '→';
      a.setAttribute('aria-hidden', 'true');
      flow.appendChild(a);
    }
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'node';
    b.innerHTML = `<div class="t">${e.t}</div><div class="s">${e.s}</div>`;
    b.addEventListener('click', () => select(i));
    flow.appendChild(b);
  });
  function select(i) {
    flow.querySelectorAll('.node').forEach((n, j) => n.setAttribute('aria-pressed', j === i ? 'true' : 'false'));
    detail.innerHTML = `<h3>${etapas[i].t}</h3>${etapas[i].d}`;
  }
  select(0);
})();
