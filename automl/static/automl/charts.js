/* Graphiques SVG faits main : aucune dépendance. Chaque fonction écrit dans un conteneur. */
(function (root) {
  'use strict';
  const NS = 'http://www.w3.org/2000/svg';

  function svg(tag, attrs, parent) {
    const el = document.createElementNS(NS, tag);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(el);
    return el;
  }
  function text(parent, x, y, str, attrs) {
    const t = svg('text', Object.assign({ x, y }, attrs || {}), parent);
    t.textContent = str;
    return t;
  }
  function fmt(v) {
    if (v === null || v === undefined || isNaN(v)) return '–';
    const a = Math.abs(v);
    if (a >= 1e6) return (v / 1e6).toFixed(1) + 'M';
    if (a >= 1e4) return (v / 1e3).toFixed(0) + 'k';
    if (a >= 100) return v.toFixed(0);
    if (a >= 1) return (+v.toFixed(2)).toString();
    return (+v.toFixed(3)).toString();
  }
  function clear(el) { while (el.firstChild) el.removeChild(el.firstChild); }
  function esc(s) { return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c])); }

  /* Histogramme. opts: {color, height, spark} */
  function histogram(el, edges, counts, opts) {
    opts = opts || {};
    clear(el);
    const spark = opts.spark;
    const W = spark ? 84 : 420, H = opts.height || (spark ? 22 : 150);
    const padL = spark ? 0 : 34, padB = spark ? 0 : 20, padT = spark ? 0 : 8, padR = spark ? 0 : 4;
    const s = svg('svg', { viewBox: `0 0 ${W} ${H}`, class: spark ? 'spark' : 'plot', preserveAspectRatio: spark ? 'none' : 'xMidYMid meet', role: 'img', 'aria-label': 'Histogramme' }, el);
    const max = Math.max.apply(null, counts) || 1;
    const bw = (W - padL - padR) / counts.length;
    const ih = H - padT - padB;
    if (!spark) {
      [0, .5, 1].forEach(t => {
        const y = padT + ih - t * ih;
        svg('line', { x1: padL, x2: W - padR, y1: y, y2: y, class: 'grid' }, s);
        text(s, padL - 5, y + 3, fmt(max * t), { 'text-anchor': 'end' });
      });
    }
    counts.forEach((c, i) => {
      const h = Math.max(c ? 1 : 0, (c / max) * ih);
      const r = svg('rect', { x: padL + i * bw + (spark ? .3 : 1), y: padT + ih - h, width: Math.max(.5, bw - (spark ? .6 : 2)), height: h, fill: opts.color || 'currentColor' }, s);
      if (!spark) { const t = svg('title', {}, r); t.textContent = `${fmt(edges[i])} → ${fmt(edges[i + 1])} : ${c}`; }
    });
    if (!spark) {
      svg('line', { x1: padL, x2: W - padR, y1: padT + ih, y2: padT + ih, class: 'axis' }, s);
      [0, Math.floor(counts.length / 2), counts.length].forEach((i, k) => {
        text(s, padL + i * bw, H - 5, fmt(edges[i]), { 'text-anchor': k === 0 ? 'start' : (k === 2 ? 'end' : 'middle') });
      });
    }
  }

  /* Barres horizontales HTML. rows: [[label, value]] */
  function hbars(el, rows, opts) {
    opts = opts || {};
    const max = Math.max.apply(null, rows.map(r => r[1])) || 1;
    const total = rows.reduce((s, r) => s + r[1], 0) || 1;
    el.innerHTML = '<div class="hbars">' + rows.map((r, i) =>
      `<div class="hb${i === 0 ? ' top' : ''}"><span title="${esc(r[0])}">${esc(r[0])}</span><span class="bar-bg"><i style="width:${(r[1] / max * 100).toFixed(1)}%"></i></span><em>${r[1]}${opts.pct ? ' · ' + Math.round(r[1] / total * 100) + '%' : ''}</em></div>`).join('') + '</div>';
  }

  /* Courbes ROC. curves: [{label, auc, fpr[], tpr[]}] */
  function roc(el, curves) {
    clear(el);
    const S = 240, pad = 30;
    const s = svg('svg', { viewBox: `0 0 ${S + pad + 10} ${S + pad + 10}`, class: 'plot', role: 'img', 'aria-label': 'Courbe ROC' }, el);
    const X = v => pad + v * S, Y = v => 10 + (1 - v) * S;
    [0, .25, .5, .75, 1].forEach(t => {
      svg('line', { x1: X(0), x2: X(1), y1: Y(t), y2: Y(t), class: 'grid' }, s);
      svg('line', { x1: X(t), x2: X(t), y1: Y(0), y2: Y(1), class: 'grid' }, s);
      if (t === 0 || t === .5 || t === 1) {
        text(s, pad - 6, Y(t) + 3, t, { 'text-anchor': 'end' });
        text(s, X(t), Y(0) + 14, t, { 'text-anchor': 'middle' });
      }
    });
    svg('line', { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), class: 'diag' }, s);
    svg('rect', { x: X(0), y: Y(1), width: S, height: S, fill: 'none', class: 'axis' }, s);
    const palette = ['#E5481C', '#EDEAE0', '#B8B39F', '#8F8B7D', '#E5A58F', '#6E6A5E', '#F3C9BB', '#CFCBBD'];
    curves.forEach((c, k) => {
      const pts = c.fpr.map((f, i) => `${X(f).toFixed(1)},${Y(c.tpr[i]).toFixed(1)}`).join(' ');
      svg('polyline', { points: pts, fill: 'none', stroke: palette[k % palette.length], 'stroke-width': k === 0 ? 2 : 1.4, 'stroke-linejoin': 'round' }, s);
    });
    text(s, X(.5), Y(0) + 27, 'Taux de faux positifs', { 'text-anchor': 'middle' });
    const lg = document.createElement('div');
    lg.className = 'legend';
    lg.innerHTML = curves.map((c, k) => `<span><i style="background:${palette[k % palette.length]}"></i>${esc(c.label)} · AUC ${c.auc.toFixed(3)}</span>`).join('');
    el.appendChild(lg);
  }

  /* Nuage valeur prédite vs valeur réelle. points: [[reel, predit]] */
  function scatter(el, points) {
    clear(el);
    const S = 260, pad = 36;
    const s = svg('svg', { viewBox: `0 0 ${S + pad + 10} ${S + pad + 10}`, class: 'plot', role: 'img', 'aria-label': 'Valeurs prédites contre valeurs réelles' }, el);
    const vals = points.reduce((a, p) => a.concat(p), []);
    let lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    if (lo === hi) { lo -= 1; hi += 1; }
    const X = v => pad + (v - lo) / (hi - lo) * S, Y = v => 10 + (1 - (v - lo) / (hi - lo)) * S;
    [0, .5, 1].forEach(t => {
      const v = lo + t * (hi - lo);
      svg('line', { x1: X(lo), x2: X(hi), y1: Y(v), y2: Y(v), class: 'grid' }, s);
      text(s, pad - 6, Y(v) + 3, fmt(v), { 'text-anchor': 'end' });
      text(s, X(v), Y(lo) + 14, fmt(v), { 'text-anchor': 'middle' });
    });
    svg('rect', { x: X(lo), y: Y(hi), width: S, height: S, fill: 'none', class: 'axis' }, s);
    svg('line', { x1: X(lo), y1: Y(lo), x2: X(hi), y2: Y(hi), class: 'diag' }, s);
    points.forEach(p => { const c = svg('circle', { cx: X(p[0]), cy: Y(p[1]), r: 2.6, fill: '#E5481C', 'fill-opacity': .7 }, s); const t = svg('title', {}, c); t.textContent = `réel ${fmt(p[0])} · prédit ${fmt(p[1])}`; });
    text(s, X((lo + hi) / 2), Y(lo) + 28, 'Valeur réelle', { 'text-anchor': 'middle' });
    text(s, 8, 8, 'Prédite ↑', {});
  }

  /* Carte de corrélation. matrix: n×n */
  function heatmap(el, labels, matrix) {
    const n = labels.length;
    el.innerHTML = '';
    const g = document.createElement('div');
    g.className = 'heat';
    g.style.gridTemplateColumns = `minmax(70px, 110px) repeat(${n}, minmax(0, 1fr))`;
    let h = '<div class="h"></div>' + labels.map(l => `<div class="h" title="${esc(l)}" style="justify-content:center">${esc(l.slice(0, 6))}</div>`).join('');
    for (let i = 0; i < n; i++) {
      h += `<div class="h" title="${esc(labels[i])}">${esc(labels[i])}</div>`;
      for (let j = 0; j < n; j++) {
        const v = matrix[i][j];
        if (v === null || v === undefined) { h += '<div class="v"></div>'; continue; }
        const a = Math.min(1, Math.abs(v));
        const bg = v >= 0 ? `rgba(229,72,28,${a.toFixed(2)})` : `rgba(22,21,15,${a.toFixed(2)})`;
        const fg = a > .55 ? '#fff' : '#16150F';
        h += `<div class="v" style="background:${bg};color:${fg}" title="${esc(labels[i])} × ${esc(labels[j])} : ${v}">${n <= 8 ? v.toFixed(2) : ''}</div>`;
      }
    }
    g.innerHTML = h;
    el.appendChild(g);
  }

  /* Matrice de confusion (HTML). rows: [{label, cells:[{v,a}]}] */
  function confusion(el, labels, rows) {
    el.innerHTML = '<table class="cm"><thead><tr><th></th>' + labels.map(l => `<th>${esc(l)}</th>`).join('') + '</tr></thead><tbody>' +
      rows.map(r => `<tr><th>${esc(r.label)}</th>` + r.cells.map(c => `<td style="background:rgba(229,72,28,${Math.max(.06, c.a)});color:${c.a > .5 ? '#fff' : '#EDEAE0'}">${c.v}</td>`).join('') + '</tr>').join('') +
      '</tbody></table><div class="lbl" style="margin-top:8px">Lignes : classe réelle · Colonnes : classe prédite</div>';
  }

  root.Charts = { histogram, hbars, roc, scatter, heatmap, confusion, fmt, esc };
})(window);
