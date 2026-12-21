/* ML Studio — comportements de l'interface. Chaque module s'active seulement si ses éléments existent. */
(function () {
  'use strict';
  document.documentElement.classList.add('js');
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.prototype.slice.call((r || document).querySelectorAll(s));
  const C = window.Charts;
  const json = id => { const n = document.getElementById(id); return n ? JSON.parse(n.textContent) : null; };
  const esc = s => C.esc(s);
  const octets = n => n < 1024 ? n + ' o' : n < 1048576 ? (n / 1024).toFixed(1) + ' Ko' : (n / 1048576).toFixed(1) + ' Mo';

  /* ---------------------------------------------------------------- toasts */
  const box = $('#toasts');
  function toast(msg, kind) {
    if (!box) return;
    const t = document.createElement('div');
    t.className = 'toast ' + (kind || 'info');
    t.setAttribute('data-flash', kind || 'info');
    t.innerHTML = '<span>' + esc(msg) + '</span><button class="x" aria-label="Fermer" type="button">×</button>';
    box.appendChild(t);
    setTimeout(() => t.remove(), kind === 'error' ? 9000 : 5000);
  }
  document.addEventListener('click', e => { const x = e.target.closest('.toast .x'); if (x) x.parentNode.remove(); });
  $$('.toast').forEach(t => setTimeout(() => t.remove(), t.classList.contains('error') ? 9000 : 5000));

  /* zone de dépôt générique */
  function bindDrop(zone, input, onFiles) {
    ['dragenter', 'dragover'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.add('over'); }));
    ['dragleave', 'drop'].forEach(ev => zone.addEventListener(ev, e => { e.preventDefault(); zone.classList.remove('over'); }));
    zone.addEventListener('drop', e => {
      if (e.dataTransfer.files.length) { input.files = e.dataTransfer.files; onFiles(e.dataTransfer.files[0]); }
    });
    input.addEventListener('change', () => { if (input.files.length) onFiles(input.files[0]); });
    zone.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
  }

  /* aperçu des premières lignes d'un fichier texte, côté navigateur, avant envoi */
  function peek(file, cb) {
    if (!/\.(csv|tsv|txt)$/i.test(file.name)) return cb(null);
    file.slice(0, 3000).text().then(t => cb(t.split(/\r?\n/).slice(0, 6).join('\n'))).catch(() => cb(null));
  }
  function header(file, cb) {
    if (!/\.(csv|tsv|txt)$/i.test(file.name)) return cb(null);
    file.slice(0, 4000).text().then(t => {
      const first = t.split(/\r?\n/)[0].replace(/^\uFEFF/, '');
      const sep = [';', ',', '\t'].map(s => [s, first.split(s).length]).sort((a, b) => b[1] - a[1])[0][0];
      cb(first.split(sep).map(c => c.trim().replace(/^"|"$/g, '')));
    }).catch(() => cb(null));
  }

  /* ---------------------------------------------------------------- A+B : import */
  const intake = $('#intake');
  if (intake) {
    const form = $('#intake-form'), input = $('#intake-file');
    const idle = $('#intake-idle'), busy = $('#intake-busy');
    intake.addEventListener('click', e => { if (!intake.classList.contains('busy') && !e.target.closest('a,button,input')) input.click(); });

    function start(file) {
      if (!/\.(csv|tsv|txt|xlsx|xls)$/i.test(file.name)) { toast('Format non supporté : utilisez CSV, TSV, TXT, XLSX ou XLS.', 'error'); input.value = ''; return; }
      if (file.size > 50 * 1048576) { toast('Fichier trop volumineux (50 Mo maximum).', 'error'); input.value = ''; return; }
      intake.classList.add('busy');
      idle.classList.add('hidden'); busy.classList.remove('hidden');
      $('#f-name').textContent = file.name;
      $('#f-size').textContent = octets(file.size);
      $('#f-type').textContent = (file.name.split('.').pop() || '').toUpperCase();
      $('#f-stage').textContent = 'Envoi en cours…';
      const bar = $('#f-bar'); bar.style.width = '0%'; $('#f-pct').textContent = '0 %';
      peek(file, t => { const p = $('#f-peek'); if (t) { p.textContent = t; p.classList.remove('hidden'); } else p.classList.add('hidden'); });

      const fd = new FormData(form); fd.set('fichier', file);
      const xhr = new XMLHttpRequest();
      xhr.open('POST', form.action || location.href);
      xhr.upload.onprogress = e => {
        if (!e.lengthComputable) return;
        const p = Math.round(e.loaded / e.total * 100);
        bar.style.width = p + '%'; $('#f-pct').textContent = p + ' %';
      };
      xhr.upload.onload = () => { $('#f-stage').textContent = 'Analyse du fichier par le serveur…'; $('#f-bar').parentNode.classList.add('indet'); $('#f-pct').textContent = ''; };
      xhr.onload = () => {
        let path = null; try { path = new URL(xhr.responseURL).pathname; } catch (e) { /* ignore */ }
        if (path && path !== location.pathname) { location.href = xhr.responseURL; return; }
        const doc = new DOMParser().parseFromString(xhr.responseText, 'text/html');
        const flashes = $$('[data-flash]', doc);
        if (flashes.length) flashes.forEach(n => toast((n.querySelector('span') || n).textContent, n.getAttribute('data-flash')));
        else toast('Le serveur a répondu de façon inattendue.', 'error');
        reset();
      };
      xhr.onerror = () => { toast("Échec de l'envoi : serveur injoignable.", 'error'); reset(); };
      xhr.send(fd);
    }
    function reset() {
      intake.classList.remove('busy'); idle.classList.remove('hidden'); busy.classList.add('hidden');
      $('#f-bar').parentNode.classList.remove('indet'); input.value = '';
    }
    bindDrop(intake, input, start);
  }

  /* ---------------------------------------------------------------- C+D+E : dataset */
  const A = json('analysis');
  if (A && $('#exp')) initDataset(A);

  function initDataset(A) {
    const cols = A.colonnes, by = {}; cols.forEach(c => { by[c.nom] = c; });
    const isNum = c => c.type === 'numérique';
    const detect = c => (isNum(c) && c.uniques > 15) ? 'regression' : 'classification';
    const form = $('#exp');

    /* onglets (état dans l'URL : #analyse / #preparation / #experience) */
    const tabs = $$('[role=tab]'), panes = $$('.pane');
    function show(id, push) {
      if (!panes.some(p => p.id === id)) id = 'analyse';
      tabs.forEach(t => t.setAttribute('aria-selected', t.getAttribute('data-pane') === id));
      panes.forEach(p => { p.hidden = p.id !== id; });
      if (push) history.replaceState(null, '', '#' + id);
      if (id === 'analyse') drawInspector();
    }
    tabs.forEach(t => t.addEventListener('click', () => { show(t.getAttribute('data-pane'), true); window.scrollTo({ top: 0 }); }));
    $$('[data-goto]').forEach(b => b.addEventListener('click', () => { show(b.getAttribute('data-goto'), true); window.scrollTo({ top: 0 }); }));

    /* sparklines + inspecteur */
    function drawDist(el, c, big) {
      if (c.hist) C.histogram(el, c.hist.edges, c.hist.counts, big ? { height: 150 } : { spark: true });
      else if (c.top_valeurs && big) C.hbars(el, c.top_valeurs.slice(0, 10), { pct: true });
      else if (c.top_valeurs) C.histogram(el, [0].concat(c.top_valeurs.map((_, i) => i + 1)), c.top_valeurs.slice(0, 10).map(v => v[1]), { spark: true });
    }
    $$('[data-spark]').forEach(el => { const c = by[el.getAttribute('data-spark')]; if (c) drawDist(el, c, false); });
    let selected = cols[0].nom;
    function drawInspector() {
      const c = by[selected]; if (!c) return;
      $('#insp-name').textContent = c.nom;
      $('#insp-type').textContent = c.type + ' · ' + c.dtype;
      drawDist($('#insp-chart'), c, true);
      const st = [['Valeurs distinctes', c.uniques], ['Manquants', c.manquants + (c.manquants ? ' (' + c.pct_manquants + '%)' : '')]];
      if (isNum(c)) st.push(['Moyenne', C.fmt(c.moyenne)], ['Médiane', C.fmt(c.mediane)], ['Écart-type', C.fmt(c.ecart)], ['Min', C.fmt(c.min)], ['Max', C.fmt(c.max)]);
      else st.push(['Plus fréquente', c.top]);
      $('#insp-stats').innerHTML = st.map(s => '<div><span class="lbl">' + esc(s[0]) + '</span><b>' + esc(s[1]) + '</b></div>').join('');
      $$('.colrow').forEach(r => r.classList.toggle('is-sel', r.getAttribute('data-col') === selected));
    }
    $$('.colrow').forEach(r => { r.addEventListener('click', () => { selected = r.getAttribute('data-col'); drawInspector(); }); });

    /* corrélations */
    if (A.correlation && A.correlation.colonnes.length >= 2) C.heatmap($('#heat'), A.correlation.colonnes, A.correlation.matrice);

    /* expérience : logique du formulaire */
    const sel = n => form.elements[n];
    function algosChecked() { return $$('input[name=algos]:checked', form).map(i => i.value); }
    function taskNow() { const t = sel('tache').value; return t === 'auto' ? detect(by[sel('cible').value]) : t; }

    function syncFeatures() {
      const target = sel('cible').value;
      $$('.feat').forEach(r => {
        const isT = r.getAttribute('data-col') === target;
        const cb = $('input', r); cb.disabled = isT; if (isT) cb.checked = false;
        r.classList.toggle('mute', isT);
        $('.ft', r).textContent = isT ? 'cible' : (A.ignorees.indexOf(r.getAttribute('data-col')) > -1 ? 'ignorée auto.' : '');
      });
    }
    function drawTarget() {
      const c = by[sel('cible').value], task = taskNow();
      $('#t-name').textContent = c.nom;
      $('#t-task').textContent = task === 'classification' ? 'Classification' : 'Régression';
      $('#t-auto').classList.toggle('hidden', sel('tache').value !== 'auto');
      const chart = $('#t-chart'), warn = $('#t-warn');
      warn.classList.add('hidden');
      if (task === 'regression' && c.hist) { chart.className = 'paper'; C.histogram(chart, c.hist.edges, c.hist.counts, { height: 120 }); }
      else if (c.top_valeurs) {
        chart.className = ''; C.hbars(chart, c.top_valeurs.slice(0, 8), { pct: true });
        const cs = c.top_valeurs.map(v => v[1]);
        if (cs.length > 1 && Math.max.apply(null, cs) / Math.max(1, Math.min.apply(null, cs)) > 3) {
          warn.textContent = 'Classes déséquilibrées : la plus fréquente est ' + (Math.max.apply(null, cs) / Math.max(1, Math.min.apply(null, cs))).toFixed(1) + '× la plus rare. Préférez le F1-score à l\'accuracy.';
          warn.classList.remove('hidden');
        }
        if (task === 'classification' && c.uniques > 50) { warn.textContent = 'Plus de 50 valeurs distinctes : choisissez plutôt « Régression ».'; warn.classList.remove('hidden'); }
      } else { chart.innerHTML = '<span class="mute">Pas d\'aperçu disponible pour cette colonne.</span>'; }
      $$('[data-task-only]').forEach(el => el.classList.toggle('hidden', el.getAttribute('data-task-only') !== task));
      $$('.algo .nm').forEach(n => { n.textContent = task === 'classification' ? n.getAttribute('data-c') : n.getAttribute('data-r'); });
      $$('.algo [data-hp-task]').forEach(el => { el.classList.toggle('hidden', el.getAttribute('data-hp-task') && el.getAttribute('data-hp-task') !== task); });
    }

    function plan() {
      const target = sel('cible').value, tmiss = by[target].manquants;
      const dedup = sel('dedup').checked, imp = sel('num_impute').value, sc = sel('scaling').value, enc = sel('encodage').value;
      const test = +sel('test_size').value;
      const chosen = $$('input[name=inclure]:checked', form).map(i => i.value).filter(n => n !== target);
      const ign = A.ignorees, used = chosen.filter(n => ign.indexOf(n) < 0);
      const num = used.filter(n => isNum(by[n])), cat = used.filter(n => !isNum(by[n]));
      const nm = a => a.reduce((s, n) => s + by[n].manquants, 0);
      const rows = A.n_lignes - tmiss - (dedup ? A.n_doublons : 0);
      const impL = { median: 'médiane', mean: 'moyenne', most_frequent: 'valeur la plus fréquente' }[imp];
      const scL = { standard: 'StandardScaler', minmax: 'MinMaxScaler', none: 'aucune' }[sc];
      const excl = cols.length - 1 - chosen.length;
      const steps = [
        ['Chargement', A.n_lignes + ' lignes · ' + A.n_colonnes + ' colonnes', '', true],
        ['Valeur cible', 'Retire les lignes sans « ' + target + ' »', tmiss ? '−' + tmiss + ' lignes' : 'aucune', tmiss > 0],
        ['Doublons', dedup ? 'Lignes identiques retirées' : 'Conservés', dedup ? (A.n_doublons ? '−' + A.n_doublons + ' lignes' : 'aucun') : '—', dedup && A.n_doublons > 0],
        ['Sélection de variables', excl + ' exclue(s) par vous · ' + chosen.filter(n => ign.indexOf(n) > -1).length + ' ignorée(s) auto.', used.length + ' variables', excl > 0 || ign.length > 0],
        ['Valeurs manquantes num.', 'Remplacées par la ' + impL, nm(num) + ' cellules', nm(num) > 0],
        ['Valeurs manquantes cat.', 'Remplacées par la valeur la plus fréquente', nm(cat) + ' cellules', nm(cat) > 0],
        ['Encodage', enc === 'onehot' ? 'One-Hot (colonnes 0/1)' : 'Ordinal (entiers)', cat.length + ' variable(s)', cat.length > 0],
        ['Normalisation', scL, num.length + ' variable(s)', sc !== 'none' && num.length > 0],
        ['Découpage', (100 - test) + ' % entraînement / ' + test + ' % test', '≈ ' + Math.round(rows * (1 - test / 100)) + ' / ' + Math.round(rows * test / 100), true]
      ];
      $('#plan').innerHTML = steps.map(s => '<li class="' + (s[3] ? 'on' : 'off') + '"><b>' + esc(s[0]) + '</b><small>' + esc(s[1]) + '</small><em>' + esc(s[2]) + '</em></li>').join('');
      return { rows: rows, used: used.length };
    }

    function runbar() {
      const n = algosChecked().length, task = taskNow(), test = sel('test_size').value;
      $('#rb-target').textContent = sel('cible').value;
      $('#rb-task').textContent = task === 'classification' ? 'Classification' : 'Régression';
      $('#rb-algos').textContent = n + ' modèle' + (n > 1 ? 's' : '');
      $('#rb-split').textContent = (100 - test) + ' / ' + test;
      $('#tv').textContent = test;
      $('#rb-go').toggleAttribute('disabled', n === 0);
      $$('.algo').forEach(a => a.classList.toggle('sel', $('input[name=algos]', a).checked));
    }
    function refresh() { syncFeatures(); drawTarget(); plan(); runbar(); }
    form.addEventListener('input', refresh); form.addEventListener('change', refresh);
    $('#sel-all').addEventListener('click', () => { $$('input[name=algos]', form).forEach(i => { i.checked = true; }); refresh(); });
    $('#sel-none').addEventListener('click', () => { $$('input[name=algos]', form).forEach(i => { i.checked = false; }); refresh(); });
    $('#feat-all').addEventListener('click', () => { $$('input[name=inclure]:not(:disabled)', form).forEach(i => { i.checked = true; }); refresh(); });
    $('#feat-none').addEventListener('click', () => { $$('input[name=inclure]:not(:disabled)', form).forEach(i => { i.checked = false; }); refresh(); });

    /* surcouche d'entraînement (indicateur honnête : le serveur travaille, durée réelle écoulée) */
    form.addEventListener('submit', () => {
      if (!algosChecked().length) return;
      const ov = $('#overlay'); ov.classList.add('on');
      $('#ov-algos').innerHTML = $$('input[name=algos]:checked', form).map(i => '<li><span class="chip">' + esc($('.nm', i.closest('.algo')).textContent) + '</span></li>').join('');
      const t0 = Date.now(), tm = $('#ov-time');
      setInterval(() => { const s = Math.floor((Date.now() - t0) / 1000); tm.textContent = String(Math.floor(s / 60)).padStart(2, '0') + ':' + String(s % 60).padStart(2, '0'); }, 500);
    });

    refresh();
    show((location.hash || '#analyse').slice(1), false);
    window.addEventListener('hashchange', () => show(location.hash.slice(1), false));
  }

  /* ---------------------------------------------------------------- F : évaluation */
  const D = json('models-data');
  if (D && $('#panel')) initRun(D);

  function initRun(D) {
    const cls = D.task === 'classification';
    const byId = {}; D.modeles.forEach(m => { byId[m.id] = m; });
    const f3 = v => (v === null || v === undefined) ? '–' : (+v).toFixed(3);

    function draw(id) {
      const m = byId[id], x = m.m;
      $$('#board tbody tr').forEach(r => r.classList.toggle('is-sel', +r.getAttribute('data-id') === id));
      const kp = cls ? [['Accuracy', x.accuracy], ['Précision', x.precision], ['Rappel', x.recall], ['F1-score', x.f1], ['ROC-AUC', x.auc]]
        : [['R²', x.r2], ['MAE', x.mae], ['MSE', x.mse], ['RMSE', x.rmse]];
      const gap = (x.train_score || 0) - (cls ? x.f1 : x.r2);
      const hp = x.params && Object.keys(x.params).length ? Object.keys(x.params).map(k => '<span class="chip">' + esc(k) + ' = ' + esc(x.params[k]) + '</span>').join(' ') : '<span class="mute">paramètres par défaut</span>';
      $('#panel').innerHTML =
        '<div class="head" style="padding:0 0 18px"><div><div class="lbl">' + (m.meilleur ? 'Meilleur modèle · ' : 'Modèle sélectionné · ') + 'entraîné en ' + m.temps + ' s</div>' +
        '<h3 class="display" style="font-size:30px;margin-top:4px">' + esc(m.nom) + '</h3></div>' +
        '<div style="display:flex;gap:8px;flex-wrap:wrap"><a class="btn btn-accent" href="' + m.download + '">↓ Exporter .joblib</a><a class="btn" href="' + m.predict + '">Prédire →</a></div></div>' +
        '<div class="kpis">' + kp.map(k => '<div><span class="lbl">' + k[0] + '</span><span class="med">' + (k[1] === undefined || k[1] === null ? '–' : (+k[1]).toFixed(k[0] === 'MAE' || k[0] === 'MSE' || k[0] === 'RMSE' ? 2 : 3)) + '</span></div>').join('') + '</div>' +
        '<div class="cols-2" style="margin-top:26px"><div><div class="lbl" style="margin-bottom:10px">' + (cls ? 'Courbe ROC' + (x.roc && !x.roc.binaire ? ' · une contre toutes' : '') : 'Prédit contre réel') + '</div><div id="p-left"></div></div>' +
        '<div><div class="lbl" style="margin-bottom:10px">' + (cls ? 'Matrice de confusion' : 'Variables les plus influentes') + '</div><div id="p-right" class="scroll"></div></div></div>' +
        '<hr class="sep" style="margin:26px 0 16px"><div class="cols-2"><div><div class="lbl" style="margin-bottom:8px">Généralisation</div><div class="meter ac thin"><b style="width:' + Math.max(0, Math.min(100, (cls ? x.f1 : x.r2) * 100)) + '%"></b></div>' +
        '<p class="mute" style="margin-top:8px;font-size:12.5px">Test ' + f3(cls ? x.f1 : x.r2) + ' · entraînement ' + f3(x.train_score) + (m.surapprentissage ? ' — <span style="color:#E5A58F">écart marqué : risque de surapprentissage</span>' : (gap > 0.03 ? ' — léger écart' : ' — stable')) + '</p></div>' +
        '<div><div class="lbl" style="margin-bottom:8px">Hyperparamètres</div><div class="tag-row">' + hp + '</div></div></div>' +
        '<hr class="sep" style="margin:16px 0"><dl class="kv-list"><dt>Fichier</dt><dd>' + esc(m.fichier) + '</dd><dt>Taille</dt><dd>' + esc(m.taille) + '</dd><dt>Date</dt><dd>' + esc(m.date) + '</dd><dt>Contenu</dt><dd>préparation des données + modèle (format joblib)</dd></dl>';

      const L = $('#p-left'), R = $('#p-right');
      if (cls) {
        if (x.roc) C.roc(L, x.roc.curves); else L.innerHTML = '<p class="mute">Courbe ROC indisponible pour ce modèle (pas de scores de probabilité).</p>';
        if (x.confusion) C.confusion(R, x.confusion_labels, x.confusion); else R.innerHTML = '<p class="mute">Trop de classes pour afficher la matrice.</p>';
      } else {
        if (x.scatter) C.scatter(L, x.scatter);
        if (x.importances && x.importances.length) R.innerHTML = x.importances.map(i => '<div class="imp"><span title="' + esc(i[0]) + '">' + esc(i[0]) + '</span><span class="meter"><b style="width:' + i[2] + '%"></b></span><span class="n mute right">' + i[1] + '</span></div>').join('');
        else R.innerHTML = '<p class="mute">Ce modèle n\'expose pas l\'importance des variables.</p>';
      }
      if (cls && x.importances && x.importances.length) {
        R.insertAdjacentHTML('beforeend', '<div class="lbl" style="margin:22px 0 8px">Variables les plus influentes</div>' + x.importances.slice(0, 6).map(i => '<div class="imp"><span title="' + esc(i[0]) + '">' + esc(i[0]) + '</span><span class="meter"><b style="width:' + i[2] + '%"></b></span><span class="n mute right">' + i[1] + '</span></div>').join(''));
      }
    }
    $$('#board tbody tr').forEach(r => r.addEventListener('click', e => { if (!e.target.closest('a')) draw(+r.getAttribute('data-id')); }));
    draw((D.modeles.filter(m => m.meilleur)[0] || D.modeles[0]).id);
  }

  /* ---------------------------------------------------------------- G : registre */
  const q = $('#reg-q');
  if (q) {
    const rows = $$('#reg tbody tr'), none = $('#reg-none'), tsel = $('#reg-task');
    const f = () => {
      const t = q.value.trim().toLowerCase(), k = tsel.value; let n = 0;
      rows.forEach(r => { const ok = (!t || r.getAttribute('data-q').indexOf(t) > -1) && (!k || r.getAttribute('data-task') === k); r.classList.toggle('hidden', !ok); if (ok) n++; });
      none.classList.toggle('hidden', n > 0);
    };
    q.addEventListener('input', f); tsel.addEventListener('change', f);
  }

  /* ---------------------------------------------------------------- H : prédiction */
  const pz = $('#pdz');
  if (pz) {
    const input = $('#pfile'), exp = json('expected') || [], go = $('#pgo'), form = $('#pform');
    const sw = $('#model-switch');
    if (sw) sw.addEventListener('change', () => { location.href = sw.options[sw.selectedIndex].getAttribute('data-url'); });
    function chosen(file) {
      $('#pinfo').classList.remove('hidden');
      $('#pname').textContent = file.name + ' · ' + octets(file.size);
      go.removeAttribute('disabled');
      header(file, cols => {
        const out = $('#pcheck');
        if (!cols) { out.innerHTML = '<span class="mute">Les colonnes seront vérifiées par le serveur.</span>'; return; }
        const miss = exp.filter(c => cols.indexOf(c) < 0);
        out.innerHTML = exp.map(c => '<span class="chip ' + (cols.indexOf(c) > -1 ? 'ok' : 'ko') + '">' + (cols.indexOf(c) > -1 ? '✓ ' : '✕ ') + esc(c) + '</span>').join(' ') +
          (miss.length ? '<p style="margin-top:10px;color:var(--bad)">' + miss.length + ' colonne(s) manquante(s) : la prédiction sera refusée.</p>' : '<p style="margin-top:10px;color:var(--good)">Toutes les colonnes attendues sont présentes.</p>');
        go.toggleAttribute('disabled', miss.length > 0);
      });
    }
    pz.addEventListener('click', e => { if (!e.target.closest('input,a,button')) input.click(); });
    pz.setAttribute('tabindex', '0');
    bindDrop(pz, input, chosen);
    form.addEventListener('submit', () => { go.setAttribute('disabled', ''); go.innerHTML = '<span class="spin"></span> Prédiction en cours…'; });
  }
})();
