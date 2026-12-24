// Port em JavaScript de src/serving.py (score_records + scope_errors) e da validação de
// src/predict.py, para a página rodar a regra no navegador sem chamar a Databricks.
// Parâmetros: os do docs/model_card.md (intercepto e coeficiente arredondados no model card;
// threshold 0,2451 como no exemplo de resposta do README). A versão no endpoint usa os
// valores exatos do run do notebook 03, então a probabilidade pode diferir na 3ª casa.
(function (root) {
  const PARAMS = { intercept: -0.077, coef: -1.877, threshold: 0.2451, cuts: [6, 7, 8] };
  const PEDRAS = ['Quartzo', 'Ágata', 'Ametista', 'Topázio'];
  const SCHEMA = { inde: { type: 'float', min: 0, max: 10 }, fase: { type: 'int', min: 0, max: 10 } };
  const MODELO = 'regra_distancia_corte';
  const AVISO =
    'Sinal de apoio à investigação pedagógica. Não é um rótulo definitivo sobre o ' +
    'estudante e não substitui a avaliação da equipe.';

  function pedraIndex(inde, cuts) {
    // np.searchsorted(cuts, inde, side="right")
    let i = 0;
    while (i < cuts.length && inde >= cuts[i]) i++;
    return i;
  }

  function distancia(inde, cuts) {
    const idx = pedraIndex(inde, cuts) - 1;
    return idx >= 0 ? inde - cuts[idx] : NaN;
  }

  function probabilidade(dist, p) {
    return 1 / (1 + Math.exp(-(p.intercept + p.coef * dist)));
  }

  function validar(rec) {
    const erros = [];
    for (const [campo, regra] of Object.entries(SCHEMA)) {
      const v = rec[campo];
      if (v === undefined || v === null || (typeof v === 'number' && Number.isNaN(v))) {
        erros.push(`${campo} é obrigatório`);
        continue;
      }
      if (typeof v !== 'number' || !Number.isFinite(v)) {
        erros.push(`${campo} precisa ser um número`);
        continue;
      }
      if (regra.type === 'int' && !Number.isInteger(v)) erros.push(`${campo} precisa ser inteiro`);
      if (v < regra.min || v > regra.max) erros.push(`${campo}=${v} fora da faixa [${regra.min}, ${regra.max}]`);
    }
    for (const campo of Object.keys(rec)) {
      if (!(campo in SCHEMA)) erros.push(`campo não esperado: ${campo}`);
    }
    const low = PARAMS.cuts[0];
    if (typeof rec.inde === 'number' && rec.inde >= 0 && rec.inde < low) {
      erros.push(`inde=${rec.inde} é Quartzo (abaixo de ${low}); não existe Pedra inferior, então o aluno fica fora do escopo do modelo`);
    }
    return erros;
  }

  function leitura(prob, sinal, pedra, dist) {
    const base = `${pedra}, ${dist.toFixed(2)} ponto(s) acima do corte de baixo da faixa`;
    const pct = Math.round(prob * 100) + '%';
    return sinal
      ? `${base}. Risco de queda acima do limite de atenção (${pct}).`
      : `${base}. Risco de queda abaixo do limite de atenção (${pct}).`;
  }

  function round(x, n) {
    const f = Math.pow(10, n);
    return Math.round(x * f) / f;
  }

  /** Devolve {erros: [...]} ou {resultado: {...}} no formato de uma previsão do endpoint. */
  function pontuar(rec, params) {
    const p = params || PARAMS;
    const erros = validar(rec);
    if (erros.length) return { erros };
    const idx = pedraIndex(rec.inde, p.cuts);
    const dist = distancia(rec.inde, p.cuts);
    const prob = probabilidade(dist, p);
    const sinal = prob >= p.threshold;
    const pedra = PEDRAS[idx];
    return {
      resultado: {
        pedra_atual: pedra,
        dist_corte_inferior: round(dist, 4),
        probabilidade_queda: round(prob, 4),
        sinal_de_atencao: sinal,
        threshold: round(p.threshold, 4),
        leitura: leitura(prob, sinal, pedra, dist),
        modelo: MODELO,
        aviso: AVISO,
      },
    };
  }

  /** Distância ao corte em que a probabilidade cruza o threshold. */
  function distanciaDoLimite(p) {
    const q = p || PARAMS;
    return (Math.log(q.threshold / (1 - q.threshold)) - q.intercept) / q.coef;
  }

  const api = { PARAMS, PEDRAS, pontuar, probabilidade, distancia, pedraIndex, distanciaDoLimite };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.Regra = api;
})(typeof window !== 'undefined' ? window : globalThis);
