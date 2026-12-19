/* Interactive part of the lead scoring case. Plain JavaScript + Chart.js, from data.json
   (python -m scripts.export_app). The live calculations are in core.js. */
(function () {
  'use strict';
  var root = document.getElementById('lsm-app');
  if (!root || !window.LSM) return;
  var L = window.LSM;
  var SRC = root.getAttribute('data-src') || 'data.json';
  var PT = (document.documentElement.lang || '').toLowerCase().indexOf('pt') === 0 || /[?&]lang=pt/.test(location.search);
  var NA = PT ? 'n/d' : 'n/a';
  var LOC = PT ? 'pt-BR' : 'en-US';
  var COL = { a: '#1d5fb0', b: '#c2410c', c: '#00785a', truth: '#6d28d9', grey: '#6b7280', ink: '#111827' };
  var POL = { points: '#6b7280', propensity: '#1d5fb0', uplift: '#00785a' };

  var T = PT ? {
    loading: 'Carregando...', failed: 'Não foi possível carregar os dados. Recarregue a página para tentar de novo.',
    tabs: ['Funil', 'Fila de vendas', 'Roteamento', 'Monitoramento', 'Holdout', 'Arquitetura'],
    notIn: 'Este estudo ainda não está nos resultados.',
    show: 'Mostrar gabarito', hide: 'Esconder gabarito', yes: 'sim', no: 'não',
    f: { cards: ['Leads ligados a uma conta', 'Leads sem conta encontrada', 'Tempo mediano até uma oportunidade (Kaplan-Meier)', 'Corte dos dados'],
      days: 'dias', bySource: 'Por origem do lead', cohort: 'Por mês de entrada do lead', km: 'Parcela de leads com oportunidade até o dia',
      h: ['Origem', 'Leads', 'Ligados em 90 dias', 'Oportunidade em 90 dias', 'Oportunidade em 180 dias', 'Ganho em 180 dias'],
      opp90: 'Oportunidade em 90 dias', won180: 'Ganho em 180 dias', called90: 'Ligados em 90 dias', day: 'Dias desde a entrada', share: 'Parcela',
      camp: 'Campanhas com mais pipeline atribuído pelo primeiro toque',
      hc: ['Campanha', 'Tipo', 'Pipeline (primeiro toque)', 'Pipeline (último toque)', 'Ganho (primeiro toque)'],
      say: 'O funil inteiro é sintético. Taxas usam só leads com idade suficiente no corte para os 90 ou 180 dias completos. Atribuição por primeiro e último toque é contabilidade, não efeito: o número incremental vem do holdout, nas abas seguintes.' },
    q: { say: 'Semana de {w} no mundo {world}: {n} contas elegíveis, capacidade de {k} ligações. A ordem é pela nota da conta (o melhor lead dela, chance de oportunidade em 90 dias); a estimativa de uplift é a da regra de uplift naquela semana. As razões são as que o CRM recebe, em inglês.',
      cards: ['Contas elegíveis', 'Capacidade semanal (K)', 'Das K de maior nota, parcela que também está entre as K de maior uplift estimado', 'Das K de maior nota, parcela que está entre as K de maior uplift verdadeiro'],
      filter: 'Mostrar', filters: ['As 200 primeiras', 'Só as K de maior nota', 'Onde nota e uplift discordam'],
      h: ['Posição', 'Conta', 'Nota', 'Uplift estimado (ARR)', 'Entre as K de maior uplift estimado', 'Razão principal'],
      ht: ['Uplift verdadeiro (ARR)', 'Uplift verdadeiro (chance de oportunidade, p.p.)', 'Entre as K de maior uplift verdadeiro'] },
    r: { k: 'Capacidade semanal (K)', ex: 'Parcela da capacidade para exploração', est: 'Estimado pelo holdout', tru: 'Verdadeiro',
      pol: { points: 'Pontos (regra antiga)', propensity: 'Propensão', uplift: 'Uplift' },
      say: 'Cada regra roda 2024 e 2025 no mesmo mundo simulado, para cada K e parcela de exploração, com 10% da lista em holdout. Estimado: o ARR incremental das contas ligadas a partir da lista, medido contra as contas em holdout. Verdadeiro: o uplift real dessas mesmas contas, que só o simulador conhece. Entre os pontos da grade, os valores são interpolados em linha reta.',
      axK: 'Capacidade semanal (K)', axV: 'ARR incremental em 2024 e 2025',
      h: ['Regra', 'Estimado no K escolhido', 'Verdadeiro no K escolhido', 'Erro de MC do verdadeiro (ponto da grade mais próximo)', 'Verdadeiro com as exploradas'],
      meta: 'Escala {s} ({b} ligações por semana na escala), {n} réplicas.' },
    m: { say: 'Um mundo com todas as mudanças ligadas. O modelo é treinado no início de 2024 e não é retreinado; os seis monitores olham para ele toda segunda-feira. O AUC verdadeiro e a chance verdadeira de oportunidade entre as contas de maior nota vêm do simulador; o M4 estima essa chance sem esperar os rótulos.',
      axW: 'Semana', auc: 'AUC verdadeiro', ptrue: 'Chance verdadeira no topo', pest: 'Chance estimada no topo (M4)', axAuc: 'AUC', axP: 'Chance de oportunidade em 90 dias',
      strip: 'Estado de cada monitor por semana', drift: 'início de mudança', ok: 'ok', alarm: 'alarme', insuf: 'dados insuficientes', ev: 'retreino ou promoção',
      mon: { m1: 'M1 entrada', m2: 'M2 nota', m3: 'M3 qualidade', m4: 'M4 desempenho estimado', m5: 'M5 risco sequencial', m6: 'M6 taxa de oportunidade' },
      dh: ['Mudança', 'Início', 'Tipo', 'Primeiro monitor a alarmar', 'Quando', 'Dias depois do início'], kinds: { harmful: 'prejudicial', benign: 'inofensiva' },
      ph: ['Política', 'Quando retreina', 'Retreinos neste mundo', 'ARR incremental verdadeiro neste mundo', 'Média no estudo (erro de MC)', 'Retreinos no estudo'],
      pol: { R0: 'nunca', R1: 'todo trimestre', R2: 'alarme de entrada ou qualidade (M1, M3)', R3: 'alarme de desempenho (M4, M5)', R4: 'desafiante em sombra, promovido se vencer' },
      det: 'Detecção no estudo: parcela dos mundos em que o monitor alarmou até 91 dias depois do início (erro de MC)', none: 'nenhum', best: 'Melhor política no estudo pela média do ARR incremental: {p}.',
      study: 'Estudo de monitoramento: escala {s}, {n} réplicas.' },
    h: { effect: 'Efeito a detectar (p.p. na taxa)', hold: 'Parcela da lista em holdout', base: 'Taxa sem ligação', k: 'Contas na lista por semana', cycle: 'Resultado',
      cycles: { opp90: 'oportunidade em 90 dias', arr180: 'ganho em 180 dias' },
      cards: ['Semanas inscrevendo', 'Semanas até a resposta (com maturação)', 'Contas em holdout no total', 'Contas ligadas no total'],
      axH: 'Parcela em holdout', axW: 'Semanas até a resposta',
      say: 'Quantas semanas um holdout precisa para enxergar o efeito com 80% de poder e alfa de 5% bilateral, mais o tempo para o resultado amadurecer. Holdout maior responde mais cedo, mas cada conta em holdout é uma ligação a menos naquela semana.' },
    a: { legend: ['rodou na integração contínua', 'roda localmente', 'compilado, não executado'],
      cards: ['Versão do modelo no deploy', 'Imagem (ID)', 'Latência p50 / p95', 'Requisições / erros na carga', 'Teste de fumaça'],
      h: ['Parte', 'Onde rodou', 'Evidência'], ci: 'integração contínua', local: 'localmente', compiled: 'compilado, não executado', pending: 'ainda não',
      rows: ['Testes unitários e dbt', 'DAGs do Airflow (dags test)', 'Pipeline do Kubeflow', 'Imagem Docker, kind, fumaça e carga', 'Portão de promoção num pull request', 'Estudos de simulação'],
      runlink: 'execução', say: 'A latência foi medida com hey por port-forward, num runner compartilhado do GitHub, por 30 segundos com 8 conexões: serve para comparar versões, não como latência de produção.',
      src: 'Origem do modelo: {s}.', smoke: '{n} notas, {w} com aviso' }
  } : {
    loading: 'Loading...', failed: 'Could not load the data. Reload the page to try again.',
    tabs: ['Funnel', 'Sales queue', 'Routing', 'Monitoring', 'Holdout planner', 'Architecture'],
    notIn: 'This study is not in the results yet.',
    show: 'Show the truth', hide: 'Hide the truth', yes: 'yes', no: 'no',
    f: { cards: ['Leads matched to an account', 'Leads with no account found', 'Median time to an opportunity (Kaplan-Meier)', 'Data cut'],
      days: 'days', bySource: 'By lead source', cohort: 'By month the lead came in', km: 'Share of leads with an opportunity by day',
      h: ['Source', 'Leads', 'Called within 90 days', 'Opportunity within 90 days', 'Opportunity within 180 days', 'Won within 180 days'],
      opp90: 'Opportunity within 90 days', won180: 'Won within 180 days', called90: 'Called within 90 days', day: 'Days since the lead came in', share: 'Share',
      camp: 'Campaigns with the most first-touch pipeline',
      hc: ['Campaign', 'Type', 'Pipeline (first touch)', 'Pipeline (last touch)', 'Won (first touch)'],
      say: 'The whole funnel is synthetic. Rates use only leads old enough at the cut to have the full 90 or 180 days. First and last touch credit is bookkeeping, not an effect: the incremental number comes from the holdout, in the next tabs.' },
    q: { say: 'Week of {w} in world {world}: {n} eligible accounts, capacity for {k} calls. The order is by account score (its best lead, chance of an opportunity within 90 days); the uplift estimate is the uplift rule\'s that week. Reasons are the ones the CRM receives.',
      cards: ['Eligible accounts', 'Weekly capacity (K)', 'Of the top K by score, share also in the top K by estimated uplift', 'Of the top K by score, share in the top K by true uplift'],
      filter: 'Show', filters: ['The first 200', 'Only the top K by score', 'Where score and uplift disagree'],
      h: ['Rank', 'Account', 'Score', 'Estimated uplift (ARR)', 'In the top K by estimated uplift', 'Main reason'],
      ht: ['True uplift (ARR)', 'True uplift (chance of an opportunity, pp)', 'In the top K by true uplift'] },
    r: { k: 'Weekly capacity (K)', ex: 'Share of capacity for exploration', est: 'Holdout estimate', tru: 'Truth',
      pol: { points: 'Points (legacy rule)', propensity: 'Propensity', uplift: 'Uplift' },
      say: 'Each rule runs 2024 and 2025 in the same simulated world, at each K and exploration share, with 10% of the list held out. Estimated: the incremental ARR of the accounts called from the list, measured against the held-out accounts. Truth: the real uplift of those same accounts, which only the simulator knows. Between grid points, values are interpolated on a straight line.',
      axK: 'Weekly capacity (K)', axV: 'Incremental ARR, 2024 and 2025',
      h: ['Rule', 'Estimated at the chosen K', 'Truth at the chosen K', 'MC error of the truth (nearest grid point)', 'Truth with explored accounts'],
      meta: 'Scale {s} ({b} calls a week at that scale), {n} replicates.' },
    m: { say: 'One world with every drift on. The model is trained at the start of 2024 and never retrained; the six monitors look at it every Monday. The true AUC and the true chance of an opportunity among the top-scored accounts come from the simulator; M4 estimates that chance without waiting for labels.',
      axW: 'Week', auc: 'True AUC', ptrue: 'True chance at the top', pest: 'Estimated chance at the top (M4)', axAuc: 'AUC', axP: 'Chance of an opportunity within 90 days',
      strip: 'State of each monitor by week', drift: 'drift start', ok: 'ok', alarm: 'alarm', insuf: 'not enough data', ev: 'retrain or promotion',
      mon: { m1: 'M1 inputs', m2: 'M2 score', m3: 'M3 data quality', m4: 'M4 estimated performance', m5: 'M5 sequential risk', m6: 'M6 opportunity rate' },
      dh: ['Drift', 'Start', 'Kind', 'First monitor to alarm', 'When', 'Days after the start'], kinds: { harmful: 'harmful', benign: 'benign' },
      ph: ['Policy', 'When it retrains', 'Retrains in this world', 'True incremental ARR in this world', 'Study mean (MC error)', 'Retrains in the study'],
      pol: { R0: 'never', R1: 'every quarter', R2: 'input or quality alarm (M1, M3)', R3: 'performance alarm (M4, M5)', R4: 'shadow challenger, promoted if it wins' },
      det: 'Detection in the study: share of worlds where the monitor alarmed within 91 days of the start (MC error)', none: 'none', best: 'Best policy in the study by mean incremental ARR: {p}.',
      study: 'Monitoring study: scale {s}, {n} replicates.' },
    h: { effect: 'Effect to detect (pp on the rate)', hold: 'Share of the list held out', base: 'Rate without a call', k: 'Accounts listed per week', cycle: 'Outcome',
      cycles: { opp90: 'opportunity within 90 days', arr180: 'won within 180 days' },
      cards: ['Weeks enrolling', 'Weeks to the answer (with maturity)', 'Held-out accounts in all', 'Called accounts in all'],
      axH: 'Share held out', axW: 'Weeks to the answer',
      say: 'How many weeks a holdout needs to see the effect with 80% power at a two-sided 5% alpha, plus the time the outcome takes to mature. A larger holdout answers sooner, but each held-out account is one call fewer that week.' },
    a: { legend: ['ran in continuous integration', 'runs locally', 'compiled, not executed'],
      cards: ['Model version in the deploy', 'Image (ID)', 'Latency p50 / p95', 'Requests / errors under load', 'Smoke test'],
      h: ['Part', 'Where it ran', 'Evidence'], ci: 'continuous integration', local: 'locally', compiled: 'compiled, not executed', pending: 'not yet',
      rows: ['Unit tests and dbt', 'Airflow DAGs (dags test)', 'Kubeflow pipeline', 'Docker image, kind, smoke and load', 'Promotion gate on a pull request', 'Simulation studies'],
      runlink: 'run', say: 'Latency was measured with hey through port-forward on a shared GitHub runner, for 30 seconds at 8 connections: it compares versions, it is not a production latency.',
      src: 'Model source: {s}.', smoke: '{n} scored, {w} with warnings' }
  };

  function ok(x) { return x !== null && x !== undefined && isFinite(x); }
  function nf(x, d) { if (!ok(x)) return NA; var r = Number(Number(x).toFixed(d || 0)) || 0; return r.toLocaleString(LOC, { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }); }
  function pct(x, d) { return ok(x) ? nf(100 * x, d) + '%' : NA; }
  function money(x) {
    if (!ok(x)) return NA;
    var a = Math.abs(x), s = x < 0 ? '-' : '';
    if (a >= 1e6) return s + (PT ? 'US$ ' + nf(a / 1e6, 2) + ' mi' : '$' + nf(a / 1e6, 2) + 'M');
    if (a >= 1e3) return s + (PT ? 'US$ ' + nf(a / 1e3, 0) + ' mil' : '$' + nf(a / 1e3, 0) + 'K');
    return s + (PT ? 'US$ ' : '$') + nf(a, 0);
  }
  function fill(s, o) { return s.replace(/\{(\w+)\}/g, function (_, k) { return o[k]; }); }
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined && html !== null) e.innerHTML = html; return e; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function yn(b) { return b ? '<span class="lsm-yes">' + T.yes + '</span>' : '<span class="lsm-no">' + T.no + '</span>'; }
  function cards(list) {
    var box = el('div', 'lsm-cards');
    list.forEach(function (c) {
      var d = el('div', 'lsm-card'); d.appendChild(el('div', 'lsm-card-l', esc(c[0]))); d.appendChild(el('div', 'lsm-card-v' + (c[2] ? ' lsm-truth' : ''), c[1])); box.appendChild(d);
    });
    return box;
  }
  function table(head, rows, truthFrom) {
    var t = el('table', 'lsm-table'), tr = el('tr');
    head.forEach(function (h, i) { tr.appendChild(el('th', truthFrom !== undefined && i >= truthFrom ? 'lsm-truth' : null, esc(h))); }); t.appendChild(tr);
    rows.forEach(function (r) { var x = el('tr'); r.forEach(function (v, i) { x.appendChild(el('td', truthFrom !== undefined && i >= truthFrom ? 'lsm-truth' : null, v)); }); t.appendChild(x); });
    var w = el('div', 'lsm-scroll'); w.appendChild(t); return w;
  }
  function ctl(label, input) { var w = el('label', 'lsm-ctl'); w.appendChild(el('span', null, esc(label))); w.appendChild(input); return w; }
  function select(opts, val) {
    var s = el('select'); opts.forEach(function (o) { var x = el('option', null, esc(o[1])); x.value = o[0]; if (String(o[0]) === String(val)) x.selected = true; s.appendChild(x); });
    return s;
  }
  function range(g, val) { var r = el('input'); r.type = 'range'; r.min = g[0]; r.max = g[1]; r.step = g[2]; r.value = val; return r; }
  var charts = [];
  function chart(box, cfg) {
    if (!window.Chart) return null;
    var c = el('canvas'); box.appendChild(c); cfg.options = cfg.options || {}; cfg.options.locale = LOC;
    cfg.options.maintainAspectRatio = false; cfg.options.responsive = true;
    var ch = new window.Chart(c, cfg); charts.push(ch); return ch;
  }
  function notIn(box) { box.appendChild(el('p', 'lsm-note', esc(T.notIn))); }

  // ------------------------------------------------------------------ funnel
  function funnelTab(box, d) {
    var f = d.funnel, t = T.f;
    if (!f) return notIn(box);
    var s = f.summary;
    box.appendChild(cards([[t.cards[0], nf(s.n_leads_matched)], [t.cards[1], nf(s.n_unmatched)],
      [t.cards[2], nf(s.median_days_to_opp) + ' ' + t.days], [t.cards[3], esc(String(s.data_cut).slice(0, 10))]]));
    box.appendChild(el('p', 'lsm-say', esc(t.say)));
    box.appendChild(el('h4', null, esc(t.bySource)));
    var c1 = el('div', 'lsm-chart'); box.appendChild(c1);
    chart(c1, { type: 'bar', data: { labels: f.by_source.map(function (r) { return r.lead_source; }), datasets: [
      { label: t.opp90, data: f.by_source.map(function (r) { return 100 * r.opp90_rate; }), backgroundColor: COL.a },
      { label: t.won180, data: f.by_source.map(function (r) { return 100 * r.won180_rate; }), backgroundColor: COL.c }] },
      options: { scales: { y: { title: { display: true, text: '%' } } } } });
    box.appendChild(table(t.h, f.by_source.map(function (r) {
      return [esc(r.lead_source), nf(r.n_leads), pct(r.called90_rate, 1), pct(r.opp90_rate, 1), pct(r.opp180_rate, 1), pct(r.won180_rate, 1)];
    })));
    box.appendChild(el('h4', null, esc(t.cohort)));
    var rows = f.by_cohort_month.filter(function (r) { return ok(r.opp90_rate); });
    var c2 = el('div', 'lsm-chart'); box.appendChild(c2);
    chart(c2, { type: 'line', data: { labels: rows.map(function (r) { return r.cohort_month; }), datasets: [
      { label: t.called90, data: rows.map(function (r) { return 100 * r.called90_rate; }), borderColor: COL.grey, pointRadius: 0 },
      { label: t.opp90, data: rows.map(function (r) { return 100 * r.opp90_rate; }), borderColor: COL.a, pointRadius: 0 },
      { label: t.won180, data: rows.map(function (r) { return ok(r.won180_rate) ? 100 * r.won180_rate : null; }), borderColor: COL.c, pointRadius: 0 }] },
      options: { scales: { y: { title: { display: true, text: '%' } } } } });
    box.appendChild(el('h4', null, esc(t.km)));
    var c3 = el('div', 'lsm-chart'); box.appendChild(c3);
    chart(c3, { type: 'line', data: { datasets: [
      { label: t.share, data: f.km.map(function (r) { return { x: r.days, y: 1 - r.survival }; }), borderColor: COL.a, pointRadius: 0, stepped: true }] },
      options: { parsing: true, scales: { x: { type: 'linear', title: { display: true, text: t.day } }, y: { min: 0, title: { display: true, text: t.share } } },
        plugins: { legend: { display: false } } } });
    box.appendChild(el('h4', null, esc(t.camp)));
    box.appendChild(table(t.hc, f.campaigns.map(function (c) {
      return [esc(c.campaign_name), esc(c.campaign_type), money(c.first_touch_pipeline), money(c.last_touch_pipeline), money(c.first_touch_won)];
    })));
  }

  // ------------------------------------------------------------------ queue
  function queueTab(box, d) {
    var q = d.queue, t = T.q;
    if (!q) return notIn(box);
    var truth = false, mode = '0';
    box.appendChild(el('p', 'lsm-say', esc(fill(t.say, { w: String(q.week).slice(0, 10), world: q.world || NA, n: nf(q.n_eligible), k: nf(q.k) }))));
    var top = el('div'); box.appendChild(top);
    var btns = el('div', 'lsm-btns'), tb = el('button', null, esc(T.show)); btns.appendChild(tb);
    var sel = select(t.filters.map(function (x, i) { return [String(i), x]; }), mode);
    var cw = el('div', 'lsm-ctls'); cw.appendChild(ctl(t.filter, sel));
    box.appendChild(cw); box.appendChild(btns);
    var tw = el('div'); box.appendChild(tw);
    function draw() {
      top.innerHTML = '';
      var list = [[t.cards[0], nf(q.n_eligible)], [t.cards[1], nf(q.k)], [t.cards[2], pct(q.overlap_score_top_k_with_uplift_top_k, 0)]];
      if (truth) list.push([t.cards[3], pct(q.truth_overlap_score_top_k_with_best_k, 0), true]);
      top.appendChild(cards(list));
      var rows = q.rows.filter(function (r) {
        if (mode === '1') return r.in_score_top_k;
        if (mode === '2') return r.in_score_top_k !== r.in_uplift_top_k;
        return true;
      });
      var head = t.h.slice(), out = rows.map(function (r) {
        var x = [nf(r.rank), esc(r.account_id), pct(r.score, 1), money(r.uplift_est), yn(r.in_uplift_top_k), esc((r.reasons || [])[0] || '')];
        if (truth) x.push(money(r.truth_uplift_arr), nf(100 * r.truth_uplift_opp, 1), yn(r.truth_in_best_k));
        return x;
      });
      if (truth) head = head.concat(t.ht);
      tw.innerHTML = ''; tw.appendChild(table(head, out, truth ? t.h.length : undefined));
    }
    tb.onclick = function () { truth = !truth; tb.textContent = truth ? T.hide : T.show; draw(); };
    sel.onchange = function () { mode = sel.value; draw(); };
    draw();
  }

  // ------------------------------------------------------------------ routing
  function routingTab(box, d) {
    var g = d.routing, t = T.r;
    if (!g) return notIn(box);
    var ks = g.k, es = g.explore, pols = Object.keys(g.policies);
    var k = ks[Math.floor(ks.length / 2)], ex = es.indexOf(0.1) >= 0 ? 0.1 : es[0];
    box.appendChild(el('p', 'lsm-say', esc(t.say)));
    box.appendChild(el('p', 'lsm-note', esc(fill(t.meta, { s: g.meta.scale, b: g.meta.base_k, n: g.meta.reps }))));
    var cw = el('div', 'lsm-ctls'), kr = range([ks[0], ks[ks.length - 1], 1], k), kl = el('span', 'lsm-val', nf(k));
    var exs = select(es.map(function (e) { return [String(e), pct(e, 0)]; }), ex);
    var kc = ctl(t.k, kr); kc.firstChild.appendChild(document.createTextNode(': ')); kc.firstChild.appendChild(kl);
    cw.appendChild(kc); cw.appendChild(ctl(t.ex, exs)); box.appendChild(cw);
    var top = el('div'); box.appendChild(top);
    var c1 = el('div', 'lsm-chart'); box.appendChild(c1);
    var tw = el('div'); box.appendChild(tw);
    var ch = chart(c1, { type: 'line', data: { datasets: [] }, options: { scales: { x: { type: 'linear', title: { display: true, text: t.axK } },
      y: { title: { display: true, text: t.axV }, ticks: { callback: function (v) { return money(v); } } } } },
      plugins: [{ id: 'lsmK', afterDatasetsDraw: function (c) {
        if (!ok(c.$lsmK)) return;
        var x = c.scales.x, a = c.chartArea, ctx = c.ctx, px = x.getPixelForValue(c.$lsmK);
        ctx.save(); ctx.strokeStyle = COL.ink; ctx.setLineDash([2, 3]);
        ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke(); ctx.restore();
      } }] });
    function near(arr, v) { var j = 0; arr.forEach(function (a, i) { if (Math.abs(a - v) < Math.abs(arr[j] - v)) j = i; }); return j; }
    function draw() {
      var j = near(es, ex), i = near(ks, k), vals = {};
      pols.forEach(function (p) { vals[p] = L.interpPolicy(g, p, k, ex); });
      top.innerHTML = '';
      top.appendChild(cards(pols.map(function (p) { return [t.pol[p] || p, money(vals[p].truth_inc_arr) + ' <span class="lsm-card-s">(' + esc(t.est) + ' ' + money(vals[p].estimated) + ')</span>']; })));
      if (ch) {
        ch.data.datasets = [];
        pols.forEach(function (p) {
          var pp = g.policies[p];
          ch.data.datasets.push({ label: (t.pol[p] || p) + ', ' + t.tru, data: ks.map(function (kk, r) { return { x: kk, y: pp.truth_inc_arr[r][j] }; }), borderColor: POL[p] || COL.ink, backgroundColor: POL[p] || COL.ink });
          ch.data.datasets.push({ label: (t.pol[p] || p) + ', ' + t.est, data: ks.map(function (kk, r) { return { x: kk, y: pp.estimated[r][j] }; }), borderColor: POL[p] || COL.ink, borderDash: [5, 4], pointRadius: 2 });
        });
        ch.data.datasets.push({ label: t.k, data: [], borderColor: COL.ink, borderDash: [2, 3], pointRadius: 0 });
        ch.$lsmK = k; ch.update();
      }
      tw.innerHTML = '';
      tw.appendChild(table(t.h, pols.map(function (p) {
        var pp = g.policies[p];
        return [esc(t.pol[p] || p), money(vals[p].estimated), money(vals[p].truth_inc_arr), money(pp.truth_inc_arr_mcse[i][j]), money(pp.truth_inc_arr_all[i][j])];
      })));
    }
    kr.oninput = function () { k = Number(kr.value); kl.textContent = nf(k); draw(); };
    exs.onchange = function () { ex = Number(exs.value); draw(); };
    draw();
  }

  // ------------------------------------------------------------------ monitoring
  var MONS = ['m1', 'm2', 'm3', 'm4', 'm5', 'm6'];
  function monitoringTab(box, d) {
    var m = d.monitoring, t = T.m;
    if (!m) return notIn(box);
    var tl = m.timeline, weeks = tl.weeks, labels = weeks.map(function (w) { return w.week; });
    box.appendChild(el('p', 'lsm-say', esc(t.say)));
    var driftIdx = tl.drifts.map(function (dr) { var i = labels.findIndex(function (w) { return w >= dr.start; }); return i; }).filter(function (i) { return i >= 0; });
    var c1 = el('div', 'lsm-chart'); box.appendChild(c1);
    chart(c1, { type: 'line', data: { labels: labels, datasets: [
      { label: t.auc, data: weeks.map(function (w) { return ok(w.truth_auc) ? w.truth_auc : null; }), borderColor: COL.truth, pointRadius: 0, yAxisID: 'y' },
      { label: t.ptrue, data: weeks.map(function (w) { return ok(w.truth_precision_top) ? w.truth_precision_top : null; }), borderColor: COL.c, pointRadius: 0, yAxisID: 'y1' },
      { label: t.pest, data: weeks.map(function (w) { return ok(w.est_precision_top) ? w.est_precision_top : null; }), borderColor: COL.a, borderDash: [5, 4], pointRadius: 0, yAxisID: 'y1' }] },
      options: { scales: { x: { ticks: { maxTicksLimit: 8 } }, y: { position: 'left', title: { display: true, text: t.axAuc } },
        y1: { position: 'right', grid: { drawOnChartArea: false }, title: { display: true, text: t.axP } } } },
      plugins: [{ id: 'lsmDrift', afterDatasetsDraw: function (c) {
        var x = c.scales.x, a = c.chartArea, ctx = c.ctx; ctx.save(); ctx.strokeStyle = COL.a; ctx.setLineDash([2, 3]);
        driftIdx.forEach(function (i) { var px = x.getPixelForValue(i); ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke(); });
        ctx.restore();
      } }] });
    box.appendChild(el('h4', null, esc(t.strip)));
    var lg = el('div', 'lsm-legend');
    [['ok', t.ok], ['alarm', t.alarm], ['insufficient_data', t.insuf], ['drift', t.drift], ['ev', t.ev]].forEach(function (x) {
      var s = el('span'); var i = el('i'); i.className = ''; i.style.background = { ok: 'rgba(0,120,90,.35)', alarm: '#c2410c', insufficient_data: 'rgba(127,127,127,.25)', drift: '#1d5fb0', ev: '#111827' }[x[0]];
      s.appendChild(i); s.appendChild(document.createTextNode(x[1])); lg.appendChild(s);
    });
    box.appendChild(lg);
    var strip = el('div', 'lsm-tl'), dset = {};
    driftIdx.forEach(function (i) { dset[i] = true; });
    function row(name, cells) { strip.appendChild(el('span', null, esc(name))); var r = el('div', 'lsm-tl-row'); cells.forEach(function (c) { r.appendChild(c); }); strip.appendChild(r); }
    row(T.m.drift.split(' ')[0], labels.map(function (w, i) { var c = el('i', dset[i] ? 'drift' : ''); c.title = w; return c; }));
    MONS.forEach(function (mm) {
      row(mm.toUpperCase(), weeks.map(function (w) { var s = w[mm] || {}; var c = el('i', s.status || 'insufficient_data'); c.title = w.week + ' ' + (t.mon[mm] || mm) + ': ' + (s.status || NA) + (ok(s.value) ? ' (' + nf(s.value, 3) + ')' : ''); return c; }));
    });
    Object.keys(tl.policies).forEach(function (p) {
      var evs = {}; tl.policies[p].events.forEach(function (e) { evs[e.week] = e; });
      row(p, labels.map(function (w) { var c = el('i', evs[w] ? 'ev' : ''); if (evs[w]) c.title = w + ' ' + evs[w].decision + (evs[w].alarms.length ? ' (' + evs[w].alarms.join(', ') + ')' : ''); return c; }));
    });
    var sw = el('div', 'lsm-scroll'); sw.appendChild(strip); box.appendChild(sw);
    box.appendChild(table(t.dh, tl.drifts.map(function (dr) {
      var first = null;
      weeks.forEach(function (w) {
        if (first || w.week < dr.start) return;
        MONS.forEach(function (mm) { if (!first && w[mm] && w[mm].alarm) first = { m: mm, w: w.week }; });
      });
      var days = first ? Math.round((Date.parse(first.w) - Date.parse(dr.start)) / 864e5) : null;
      return [esc(dr.name), esc(dr.start), esc(t.kinds[dr.kind] || dr.kind), first ? esc(t.mon[first.m]) : esc(t.none), first ? esc(first.w) : NA, ok(days) ? nf(days) : NA];
    })));
    var st = m.study;
    box.appendChild(table(t.ph, Object.keys(tl.policies).map(function (p) {
      var sp = st && st.policies && st.policies[p];
      return [esc(p), esc(t.pol[p] || ''), nf(tl.policies[p].n_retrain), money(tl.policies[p].truth_inc_arr),
        sp ? money(sp.inc_arr.mean) + ' (' + money(sp.inc_arr.mcse) + ')' : NA, sp ? nf(sp.n_retrain.mean, 1) : NA];
    })));
    if (!st) { notIn(box); return; }
    box.appendChild(el('p', 'lsm-note', esc(fill(t.study, { s: m.study_meta.scale, n: m.study_meta.reps }))));
    box.appendChild(el('p', 'lsm-say', esc(fill(t.best, { p: st.best_policy_by_mean_inc_arr + ' (' + (t.pol[st.best_policy_by_mean_inc_arr] || '') + ')' }))));
    box.appendChild(el('h4', null, esc(t.det)));
    box.appendChild(table([T.m.dh[0]].concat(MONS.map(function (mm) { return t.mon[mm]; })), Object.keys(st.detection).map(function (name) {
      var dd = st.detection[name];
      return [esc(name)].concat(MONS.map(function (mm) { var x = dd[mm] && dd[mm].within_91d; return x && ok(x.share) ? pct(x.share, 0) + ' (' + pct(x.mcse, 0) + ')' : NA; }));
    })));
  }

  // ------------------------------------------------------------------ holdout planner
  function holdoutTab(box, d) {
    var h = d.holdout, t = T.h, g = h.grid, v = { effect: h.defaults.effect, holdout: h.defaults.holdout, base_rate: h.defaults.base_rate, k: h.defaults.k }, cyc = h.defaults.cycle;
    box.appendChild(el('p', 'lsm-say', esc(t.say)));
    var cw = el('div', 'lsm-ctls'), inputs = {}, labels = {};
    [['effect', t.effect, function (x) { return nf(100 * x, 1); }], ['holdout', t.hold, function (x) { return pct(x, 0); }],
      ['base_rate', t.base, function (x) { return pct(x, 0); }], ['k', t.k, function (x) { return nf(x); }]].forEach(function (s) {
      var r = range(g[s[0]], L.clampToGrid(g, s[0], v[s[0]])), lab = el('span', 'lsm-val', s[2](v[s[0]]));
      var c = ctl(s[1], r); c.firstChild.appendChild(document.createTextNode(': ')); c.firstChild.appendChild(lab); cw.appendChild(c);
      inputs[s[0]] = r; labels[s[0]] = [lab, s[2]];
    });
    var cs = select(Object.keys(h.cycles).map(function (c) { return [c, t.cycles[c] || c]; }), cyc); cw.appendChild(ctl(t.cycle, cs));
    box.appendChild(cw);
    var top = el('div'); box.appendChild(top);
    var c1 = el('div', 'lsm-chart'); box.appendChild(c1);
    var ch = chart(c1, { type: 'line', data: { datasets: [] }, options: { plugins: { legend: { display: false } },
      scales: { x: { type: 'linear', title: { display: true, text: t.axH }, ticks: { callback: function (x) { return pct(x, 0); } } }, y: { min: 0, title: { display: true, text: t.axW } } } } });
    function draw() {
      var days = h.cycles[cyc], r = L.holdoutWeeks(v.effect, v.holdout, v.base_rate, days, v.k, h.z);
      top.innerHTML = '';
      top.appendChild(cards([[t.cards[0], nf(r.weeks_enrolling)], [t.cards[1], nf(r.weeks_to_80pct)], [t.cards[2], nf(r.n_control)], [t.cards[3], nf(r.n_called)]]));
      if (ch) {
        var pts = [];
        for (var x = g.holdout[0]; x <= g.holdout[1] + 1e-9; x += g.holdout[2]) { var hx = Number(x.toFixed(4)); pts.push({ x: hx, y: L.holdoutWeeks(v.effect, hx, v.base_rate, days, v.k, h.z).weeks_to_80pct }); }
        ch.data.datasets = [{ label: t.axW, data: pts, borderColor: COL.a, pointRadius: 0 },
          { label: t.hold, data: [{ x: v.holdout, y: r.weeks_to_80pct }], borderColor: COL.b, backgroundColor: COL.b, pointRadius: 5, showLine: false }];
        ch.update();
      }
    }
    Object.keys(inputs).forEach(function (key) {
      inputs[key].oninput = function () { v[key] = L.clampToGrid(g, key, Number(inputs[key].value)); labels[key][0].textContent = labels[key][1](v[key]); draw(); };
    });
    cs.onchange = function () { cyc = cs.value; draw(); };
    draw();
  }

  // ------------------------------------------------------------------ architecture
  function svgBox(x, y, w, h, cls, lines) {
    var s = '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="8" class="' + cls + '"/>';
    lines.forEach(function (l, i) { s += '<text x="' + (x + w / 2) + '" y="' + (y + 20 + i * 15) + '" text-anchor="middle"' + (i === 0 ? ' font-weight="600"' : '') + '>' + esc(l) + '</text>'; });
    return s;
  }
  function arrow(x1, y1, x2, y2) { return '<path class="line" d="M' + x1 + ' ' + y1 + ' L' + x2 + ' ' + y2 + '"/>'; }
  function archSvg() {
    var P = PT;
    var s = '<svg class="lsm-arch" viewBox="0 0 900 420" role="img" aria-label="' + esc(P ? 'Arquitetura do sistema' : 'System architecture') + '">' +
      '<defs><marker id="lsm-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#475569"/></marker></defs>';
    s += svgBox(10, 20, 160, 80, 'box', P ? ['Fontes', 'CRM, automação,', 'GA4 (sintéticos)'] : ['Sources', 'CRM, marketing,', 'GA4 (synthetic)']);
    s += svgBox(200, 20, 160, 80, 'ci', P ? ['Armazém', 'dbt-duckdb: staging,', 'atributos na data'] : ['Warehouse', 'dbt-duckdb: staging,', 'features as of a date']);
    s += svgBox(390, 20, 160, 80, 'ci', P ? ['Modelo', 'LightGBM, calibração,', 'razões por lead'] : ['Model', 'LightGBM, calibration,', 'reasons per lead']);
    s += svgBox(580, 20, 150, 80, 'ci', P ? ['Registro', 'MLflow, campeão', 'fixado por release'] : ['Registry', 'MLflow, champion', 'pinned by release']);
    s += svgBox(750, 20, 140, 80, 'ci', P ? ['Serviço', 'FastAPI no Docker,', 'kind, 2 réplicas'] : ['Service', 'FastAPI in Docker,', 'kind, 2 replicas']);
    s += arrow(170, 60, 198, 60) + arrow(360, 60, 388, 60) + arrow(550, 60, 578, 60) + arrow(730, 60, 748, 60);
    s += svgBox(750, 150, 140, 70, 'box', P ? ['Volta ao CRM', 'nota, razões,', 'avisos'] : ['Back to the CRM', 'score, reasons,', 'warnings']);
    s += arrow(820, 100, 820, 148);
    s += svgBox(200, 150, 220, 70, 'ci', P ? ['Airflow', 'diário, semanal, retreino', '(dags test na CI)'] : ['Airflow', 'daily, weekly, retrain', '(dags test in CI)']);
    s += svgBox(440, 150, 220, 70, 'compiled', P ? ['Kubeflow', 'mesmo ciclo semanal', '(compilado, não executado)'] : ['Kubeflow', 'same weekly cycle', '(compiled, not executed)']);
    s += svgBox(300, 260, 260, 60, 'box', P ? ['Funções de tarefa', 'leadflow.cli run_*'] : ['Task functions', 'leadflow.cli run_*']);
    s += arrow(310, 220, 380, 258) + arrow(550, 220, 480, 258);
    s += svgBox(10, 260, 250, 70, 'box', P ? ['Monitores M1 a M6', 'semanais, rótulos atrasados'] : ['Monitors M1 to M6', 'weekly, delayed labels']);
    s += svgBox(10, 345, 250, 60, 'box', P ? ['Política de retreino', 'R0 a R4'] : ['Retraining policy', 'R0 to R4']);
    s += arrow(135, 330, 135, 343) + arrow(262, 290, 298, 290);
    s += svgBox(590, 260, 300, 70, 'ci', P ? ['Portão de promoção', 'comentário no pull request', 'que muda o campeão'] : ['Promotion gate', 'comment on the pull request', 'that changes the champion']);
    s += svgBox(590, 345, 300, 60, 'ci', P ? ['Simulador com gabarito', 'mundos, réplicas, erro de MC'] : ['Simulator with known truth', 'worlds, replicates, MC error']);
    s += arrow(740, 260, 680, 102);
    return s + '</svg>';
  }
  function archTab(box, d) {
    var t = T.a, c = d.ci || {};
    box.appendChild(el('div', null, archSvg()));
    var lg = el('div', 'lsm-legend');
    [['rgba(0,120,90,.25)', t.legend[0]], ['rgba(29,95,176,.2)', t.legend[1]], ['rgba(127,127,127,.25)', t.legend[2]]].forEach(function (x) {
      var s = el('span'), i = el('i'); i.style.background = x[0]; s.appendChild(i); s.appendChild(document.createTextNode(x[1])); lg.appendChild(s);
    });
    box.appendChild(lg);
    var smoke = c.smoke && typeof c.smoke === 'object' ? fill(t.smoke, { n: nf(c.smoke.scored), w: nf(c.smoke.with_warnings) }) : (c.smoke ? String(c.smoke) : NA);
    box.appendChild(cards([[t.cards[0], esc(c.model_version || NA)], [t.cards[1], esc(c.image_id ? String(c.image_id).replace('sha256:', '').slice(0, 12) : NA)],
      [t.cards[2], (ok(c.p50_ms) ? nf(c.p50_ms) + ' / ' + nf(c.p95_ms) + ' ms' : NA)], [t.cards[3], ok(c.requests) ? nf(c.requests) + ' / ' + nf(c.errors) : NA],
      [t.cards[4], esc(smoke)]]));
    if (c.model_source) box.appendChild(el('p', 'lsm-note', esc(fill(t.src, { s: c.model_source }))));
    box.appendChild(el('p', 'lsm-say', esc(t.say)));
    function link(u) { return u ? '<a href="' + esc(u) + '" rel="noopener">' + esc(t.runlink) + '</a>' : NA; }
    box.appendChild(table(t.h, [
      [esc(t.rows[0]), esc(t.ci), link(c.ci_run)],
      [esc(t.rows[1]), esc(t.ci), link(c.ci_run)],
      [esc(t.rows[2]), esc(c.kfp_executed ? t.ci : t.compiled), link(c.ci_run)],
      [esc(t.rows[3]), esc(c.deploy_run ? t.ci : t.pending), link(c.deploy_run)],
      [esc(t.rows[4]), esc(c.promote_pr ? t.ci : t.pending), c.promote_pr ? '<a href="' + esc(c.promote_pr) + '" rel="noopener">PR</a>' : NA],
      [esc(t.rows[5]), esc(t.local), NA]]));
  }

  // ------------------------------------------------------------------ start
  function start(d) {
    root.innerHTML = '';
    var bar = el('div', 'lsm-tabs'), panes = [], drawn = [];
    var fns = [funnelTab, queueTab, routingTab, monitoringTab, holdoutTab, archTab];
    T.tabs.forEach(function (name, i) {
      var b = el('button', i === 0 ? 'on' : null, esc(name)); b.type = 'button'; bar.appendChild(b);
      var p = el('div'); p.style.display = i === 0 ? '' : 'none'; panes.push(p); drawn.push(false);
      b.onclick = function () { show(i); };
    });
    root.appendChild(bar); panes.forEach(function (p) { root.appendChild(p); });
    function show(i) {
      Array.prototype.forEach.call(bar.children, function (b, j) { b.className = j === i ? 'on' : ''; });
      panes.forEach(function (p, j) { p.style.display = j === i ? '' : 'none'; });
      if (!drawn[i]) { drawn[i] = true; fns[i](panes[i], d); }
      charts.forEach(function (c) { c.resize(); });
    }
    show(0);
  }
  root.innerHTML = '<p class="lsm-note">' + esc(T.loading) + '</p>';
  fetch(SRC).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(start).catch(function () { root.innerHTML = '<p class="lsm-note">' + esc(T.failed) + '</p>'; });
})();
