// PolicyLens front-end. Vanilla ES module, no build step.

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const icon = (name, cls = 'icon') => `<svg class="${cls}"><use href="#i-${name}"/></svg>`;
const pct = (v) => Math.round((v ?? 0) * 100);
const fmtMs = (ms) => (ms == null ? '' : ms < 1000 ? `${ms} ms` : `${(ms / 1000).toFixed(1)} s`);
const storage = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* private mode */ } },
};

const STOP = new Set('the and for are was what does how can with that this from about which when who whom where why will would should could into have has had any all our your their there them they you not but its per may must also than then over under onto more most some such only same each other been being were is am an of to in on by or as at it be do if so no my me we i a'.split(' '));
const MODE_LABEL = { vector: 'Vector only', bm25: 'Keyword (BM25)', hybrid: 'Hybrid (RRF)', 'hybrid+rerank': 'Hybrid + rerank', 'hybrid+rerank+understand': '+ Query understanding' };
const STAGES = [['understand', 'Understanding'], ['search', 'Searching'], ['rerank', 'Reranking'], ['write', 'Writing']];

const state = {
  docs: [], scope: new Set(), known: new Set(), outlines: {},
  turns: [], busy: false, health: null,
  activeTurn: null, activeSource: null, pageToken: 0, pageUrl: null,
};

const ta = $('#input');
const thread = $('#thread');
const threadInner = $('#threadInner');
const welcomeHTML = $('#welcome').outerHTML;

/* ------------------------------------------------------------------ utils */

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try { msg = (await r.json()).detail || msg; } catch { /* not json */ }
    throw new Error(msg);
  }
  return r;
}

function toast(msg, kind = 'ok') {
  const el = document.createElement('div');
  el.className = `toast ${kind}`;
  el.innerHTML = icon(kind === 'ok' ? 'check' : 'alert') + `<span>${esc(msg)}</span>`;
  $('#toasts').append(el);
  setTimeout(() => { el.classList.add('out'); setTimeout(() => el.remove(), 260); }, 3400);
}

function prettyName(name) {
  const base = name.replace(/\.(pdf|docx|md|markdown|html?|txt)$/i, '').replace(/[_-]+/g, ' ').trim();
  return base === base.toLowerCase() ? base.replace(/\b\w/g, (c) => c.toUpperCase()) : base;
}

function ago(iso) {
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  const d = Math.floor(s / 86400);
  return d === 1 ? 'yesterday' : `${d}d ago`;
}

function splitSection(name) {
  const m = name.match(/^(?:section\s+)?(\d+(?:\.\d+)*)[.)]?\s+(.*)$/i);
  return m ? { num: m[1], title: m[2] } : { num: '', title: name };
}

// Heading words read mid-sentence: "Remote Work Outside India" -> "remote work outside India".
// Acronyms (HR, MFA) and place names keep their capitals.
const PROPER = new Set(['India', 'Indian', 'Acme']);
const topicCase = (t) => t.split(' ').map((w) => (/[A-Z].*[A-Z]/.test(w) || PROPER.has(w) ? w : w.toLowerCase())).join(' ');
const sentence = (s) => s.charAt(0).toUpperCase() + s.slice(1);
const plural = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`;

function queryTerms(q) {
  return [...new Set((q.toLowerCase().match(/[a-z0-9][a-z0-9,.]*[a-z0-9]|[a-z0-9]/g) || [])
    .filter((t) => t.length > 2 && !STOP.has(t)))];
}

function markTerms(escaped, terms) {
  if (!terms.length) return escaped;
  const re = new RegExp(`(?<![&#\\w])(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('|')})(?!\\w)`, 'gi');
  return escaped.replace(re, '<mark>$1</mark>');
}

function snippetText(text) {
  return text.split('\n')
    .filter((l) => !/^\s*\|[\s|:-]+\|\s*$/.test(l))
    .map((l) => (/^\s*\|.*\|\s*$/.test(l) ? l.trim().slice(1, -1).split('|').map((c) => c.trim()).join('  ·  ') : l))
    .join('\n');
}

function countUp(el, to) {
  const from = +el.textContent || 0;
  if (from === to) return;
  const t0 = performance.now(), dur = 900;
  const step = (t) => {
    const k = Math.min(1, (t - t0) / dur);
    el.textContent = Math.round(from + (to - from) * (1 - (1 - k) ** 3));
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* -------------------------------------------------------------- markdown */

function md(text, turn) {
  // Small models sometimes write "According to SOURCE [1]"; keep just the citation.
  text = text.replace(/\bSOURCES?\s+(?=\[\d+\])/g, '');
  const lines = esc(text).split('\n');
  let html = '', list = null, table = null, quote = false;
  const inline = (s) => s.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/`([^`]+)`/g, '<code>$1</code>');
  const close = () => {
    if (list) { html += `</${list}>`; list = null; }
    if (table) { html += '</table></div>'; table = null; }
    if (quote) { html += '</blockquote>'; quote = false; }
  };
  for (const raw of lines) {
    const line = raw.trimEnd();
    let m;
    if (/^\s*\|.*\|\s*$/.test(line)) {
      if (/^\s*\|[\s|:-]+\|\s*$/.test(line)) continue;
      if (!table) { close(); html += '<div class="table-wrap"><table>'; table = 'head'; }
      const tag = table === 'head' ? 'th' : 'td';
      html += '<tr>' + line.trim().slice(1, -1).split('|').map((c) => `<${tag}>${inline(c.trim())}</${tag}>`).join('') + '</tr>';
      table = 'body';
      continue;
    }
    if ((m = line.match(/^\s*[-*•]\s+(.*)/))) {
      if (list !== 'ul') { close(); html += '<ul>'; list = 'ul'; }
      html += `<li>${inline(m[1])}</li>`;
      continue;
    }
    if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) {
      if (list !== 'ol') { close(); html += '<ol>'; list = 'ol'; }
      html += `<li>${inline(m[1])}</li>`;
      continue;
    }
    if ((m = line.match(/^&gt;\s?(.*)/))) {
      if (!quote) { close(); html += '<blockquote>'; quote = true; }
      html += inline(m[1]) + ' ';
      continue;
    }
    if ((m = line.match(/^#{1,4}\s+(.*)/))) { close(); html += `<p><strong>${inline(m[1])}</strong></p>`; continue; }
    close();
    if (line.trim()) html += `<p>${inline(line)}</p>`;
  }
  close();
  // Bilingual answers: "**Policy:** <English rule>" then "**Jawab:** / **उत्तर:** <answer>".
  html = html.replace(/<p><strong>Policy:<\/strong>/g, '<p class="bi bi-en"><strong>Policy</strong>')
    .replace(/<p><strong>(Jawab|उत्तर):<\/strong>/g, '<p class="bi bi-local"><strong>$1</strong>');
  const n = turn?.meta?.sources?.length || 0;
  return html.replace(/\[(\d+)\]/g, (_, d) => {
    const ok = +d >= 1 && +d <= n;
    return `<span class="cite${ok ? '' : ' invalid'}" data-turn="${turn?.i}" data-n="${d}" role="button" tabindex="0"${ok ? '' : ' title="Unverified citation"'}>${d}</span>`;
  });
}

/* ----------------------------------------------------------------- theme */

const currentTheme = () => document.documentElement.dataset.theme || 'dark';
function syncThemeIcon() {
  $('#themeToggle use').setAttribute('href', currentTheme() === 'dark' ? '#i-sun' : '#i-moon');
  $('meta[name="theme-color"]').setAttribute('content', currentTheme() === 'dark' ? '#18181b' : '#ffffff');
}
function toggleTheme() {
  const next = currentTheme() === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = next;
  storage.set('pl-theme', next);
  syncThemeIcon();
}
$('#themeToggle').addEventListener('click', toggleTheme);

/* ---------------------------------------------------------------- health */

async function checkHealth() {
  try {
    state.health = (await (await api('/api/health')).json()).llm;
  } catch {
    state.health = { ollama: false, model: 'server offline', model_available: false, server: false };
  }
  renderHealth();
  clearTimeout(checkHealth.t);
  if (!(state.health.ollama && state.health.model_available)) checkHealth.t = setTimeout(checkHealth, 15000);
}

function renderHealth() {
  const h = state.health;
  const ready = h.ollama && h.model_available;
  $('#modelEq').className = `eq ${ready ? 'ok' : 'bad'}`;
  $('#modelName').textContent = h.model;
  $('#modelStatus').textContent = ready ? 'Online · running locally' : h.server === false ? 'Cannot reach the server' : h.ollama ? 'Model not downloaded' : 'Ollama is offline';
  $$('.hero-model').forEach((el) => { el.textContent = h.model; });
  const box = $('#offline');
  if (ready) { box.innerHTML = ''; return; }
  const body = h.server === false
    ? '<b>Can’t reach the PolicyLens server.</b> Start it with <code>uvicorn app.main:app</code>.'
    : h.ollama
      ? `<b>${esc(h.model)} isn’t downloaded yet.</b> Run <code>ollama pull ${esc(h.model)}</code>.`
      : '<b>The local model is offline.</b> Open the Ollama app or run <code>ollama serve</code>. Search still works without it.';
  box.innerHTML = `<div class="offline">${icon('cpu')}<div>${body}</div><button type="button" class="btn" id="retryHealth">Retry</button></div>`;
  $('#retryHealth').onclick = () => { $('#retryHealth').textContent = 'Checking…'; checkHealth(); };
}

/* --------------------------------------------------------------- library */

async function loadDocs() {
  let docs;
  try { docs = await (await api('/api/documents')).json(); } catch (e) { toast(`Could not load library: ${e.message}`, 'err'); return; }
  const ids = new Set(docs.map((d) => d.doc_id));
  for (const d of docs) if (!state.known.has(d.doc_id)) { state.known.add(d.doc_id); state.scope.add(d.doc_id); }
  for (const id of [...state.scope]) if (!ids.has(id)) state.scope.delete(id);
  for (const id of [...state.known]) if (!ids.has(id)) state.known.delete(id);
  state.docs = docs;
  await Promise.all(docs.filter((d) => !state.outlines[d.doc_id]).map(async (d) => {
    try { state.outlines[d.doc_id] = await (await api(`/api/documents/${d.doc_id}/outline`)).json(); } catch { state.outlines[d.doc_id] = []; }
  }));
  renderDocs();
  renderScope();
  renderStarter();
}

function renderDocs() {
  $('#docCount').textContent = state.docs.length ? `· ${state.docs.length}` : '';
  $('#scopeAll').hidden = !state.docs.length || state.scope.size === state.docs.length;
  if (!state.docs.length) {
    $('#docList').innerHTML = '<div class="lib-empty">Your library is empty. Add a policy document (PDF, Word, Markdown, HTML or TXT) to begin.</div>';
    return;
  }
  $('#docList').innerHTML = state.docs.map((d) => {
    const on = state.scope.has(d.doc_id);
    const sections = (state.outlines[d.doc_id] || []).length;
    return `<div class="doc-card ${on ? 'in-scope' : ''}" data-id="${d.doc_id}">
      <div class="doc-tile"></div>
      <div class="doc-main" data-act="outline" role="button" tabindex="0" title="View structure">
        <div class="doc-name">${esc(prettyName(d.name))}</div>
        <div class="doc-meta">${esc(d.format || 'PDF')} · ${plural(d.pages, 'page')} · ${plural(sections, 'section')} · ${ago(d.uploaded_at)}</div>
      </div>
      <div class="doc-actions">
        <button class="icon-btn" data-act="outline" type="button" title="Document structure">${icon('tree')}</button>
        <a class="icon-btn" href="/api/documents/${d.doc_id}/file" target="_blank" rel="noopener" title="${d.format && d.format !== 'PDF' ? 'Open (rendered as PDF)' : 'Open original PDF'}">${icon('external')}</a>
        <button class="icon-btn danger" data-act="delete" type="button" title="Remove from library">${icon('trash')}</button>
      </div>
      <button class="switch" data-act="scope" type="button" role="switch" aria-checked="${on}" title="${on ? 'Exclude from' : 'Include in'} search"></button>
    </div>`;
  }).join('');
}

function renderScope() {
  const total = state.docs.length, n = state.scope.size;
  $('#scopeChip span').textContent = !total ? 'No documents' : n === total ? `All ${total} doc${total === 1 ? '' : 's'}` : `${n} of ${total} docs`;
  const secs = state.docs.filter((d) => state.scope.has(d.doc_id)).flatMap((d) => state.outlines[d.doc_id] || []);
  const counts = { docs: n, sections: secs.length, chunks: secs.reduce((a, s) => a + s.chunks, 0) };
  $$('[data-count]').forEach((el) => countUp(el, counts[el.dataset.count]));
}

$('#docList').addEventListener('click', async (e) => {
  const actEl = e.target.closest('[data-act]');
  if (!actEl) return;
  const id = actEl.closest('.doc-card').dataset.id;
  const act = actEl.dataset.act;
  if (act === 'scope') {
    state.scope.has(id) ? state.scope.delete(id) : state.scope.add(id);
    renderDocs(); renderScope(); renderStarter();
  } else if (act === 'outline') {
    openOutline(id);
  } else if (act === 'delete') {
    const d = state.docs.find((x) => x.doc_id === id);
    if (!confirm(`Remove “${prettyName(d.name)}” from the library? Its index entries will be deleted.`)) return;
    try {
      await api(`/api/documents/${id}`, { method: 'DELETE' });
      delete state.outlines[id];
      toast(`Removed ${prettyName(d.name)}`);
      loadDocs();
    } catch (err) { toast(err.message, 'err'); }
  }
});
$('#docList').addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target.matches('.doc-main')) e.target.click(); });
$('#scopeAll').addEventListener('click', () => {
  state.docs.forEach((d) => state.scope.add(d.doc_id));
  renderDocs(); renderScope(); renderStarter();
});

/* ---------------------------------------------------------------- upload */

const SUPPORTED_FILE = /\.(pdf|docx|md|markdown|html?|txt)$/i;
const UPLOAD_STEPS = ['Uploading', 'Reading layout & tables', 'Detecting sections', 'Embedding clauses'];

async function uploadFiles(fileList) {
  const files = [...fileList];
  const ok = files.filter((f) => SUPPORTED_FILE.test(f.name));
  if (ok.length < files.length) toast('Supported: PDF, Word (.docx), Markdown, HTML, TXT', 'err');
  for (const f of ok) await uploadOne(f);
  await loadDocs();
}

async function uploadOne(file) {
  const card = document.createElement('div');
  card.className = 'upload-card';
  card.innerHTML = `<div class="u-name">${esc(prettyName(file.name))}</div><ul class="u-steps">${UPLOAD_STEPS.map((s) => `<li>${s}</li>`).join('')}</ul>`;
  $('#uploads').append(card);
  const lis = $$('li', card);
  let step = 0;
  const setStep = (i) => {
    lis.forEach((li, j) => { li.className = j < i ? 'done' : j === i ? 'active' : ''; });
    card.style.setProperty('--p', `${Math.min(100, ((i + 0.6) / UPLOAD_STEPS.length) * 100)}%`);
  };
  setStep(0);
  // Indexing is one request; advance the visual steps while we wait.
  const timer = setInterval(() => { if (step < UPLOAD_STEPS.length - 1) setStep(++step); }, 1100);
  try {
    const fd = new FormData();
    fd.append('file', file);
    const d = await (await api('/api/documents', { method: 'POST', body: fd })).json();
    clearInterval(timer);
    setStep(UPLOAD_STEPS.length);
    card.insertAdjacentHTML('beforeend', `<div class="u-ok">Indexed · ${plural(d.pages, 'page')} · ${plural(d.chunks, 'clause')}</div>`);
    toast(`${prettyName(d.name)} added to your library`);
    setTimeout(() => card.remove(), 1800);
  } catch (e) {
    clearInterval(timer);
    card.classList.add('error');
    card.insertAdjacentHTML('beforeend', `<div class="u-error">${esc(e.message)}</div>`);
    setTimeout(() => card.remove(), 7000);
  }
}

$('#fileInput').addEventListener('change', (e) => { uploadFiles(e.target.files); e.target.value = ''; });

let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
window.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; dragDepth++; $('#dropOverlay').classList.add('show'); });
window.addEventListener('dragleave', (e) => { if (!hasFiles(e)) return; if (--dragDepth <= 0) { dragDepth = 0; $('#dropOverlay').classList.remove('show'); } });
window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
window.addEventListener('drop', (e) => {
  if (!hasFiles(e)) return;
  e.preventDefault();
  dragDepth = 0;
  $('#dropOverlay').classList.remove('show');
  uploadFiles(e.dataTransfer.files);
});

/* --------------------------------------------------------------- starter */

const TEMPLATES = [
  (t) => `What does the policy say about ${t}?`,
  (t) => `What are the rules on ${t}?`,
  (t) => `Summarise the ${t} section for me.`,
  (t) => `${t} ke baare mein policy kya kehti hai?`,
];

function sectionPool(scopedOnly = true) {
  const pool = [];
  for (const d of state.docs.filter((x) => !scopedOnly || state.scope.has(x.doc_id))) {
    for (const s of state.outlines[d.doc_id] || []) {
      const parts = s.section.split(' > ');
      const { num, title } = splitSection(parts.at(-1));
      if (parts.length < 2 && !num) continue;
      if (title.length < 3 || title.length > 48) continue;
      pool.push({ num, title, doc: prettyName(d.name), docId: d.doc_id, page: s.page_start });
    }
  }
  return pool;
}

function renderStarter() {
  const box = $('#starter');
  if (!box) return;
  if (!state.docs.length) {
    box.innerHTML = `<div class="empty-cta">
      <span class="dz-icon">${icon('books')}</span>
      <div style="flex:1"><b>Start by adding a policy</b><p>HR handbooks, travel rules, IT security policies. Text-based PDF, Word (.docx), Markdown, HTML or TXT.</p></div>
      <button class="btn-grad" type="button" id="ctaUpload">${icon('upload')} Add document</button></div>`;
    $('#ctaUpload').onclick = () => $('#fileInput').click();
    return;
  }
  const pool = sectionPool();
  const picks = [];
  const stride = Math.max(1, Math.floor(pool.length / 4));
  for (let i = 0; i < pool.length && picks.length < 4; i += stride) picks.push(pool[i]);
  box.innerHTML = picks.length ? `<div class="suggest-label">Try asking</div><div class="suggestions">${picks.map((p, i) => {
    const q = sentence(TEMPLATES[i % TEMPLATES.length](topicCase(p.title)));
    return `<button class="suggestion" type="button" data-q="${esc(q)}"><span class="s-text">${esc(q)}<small>${p.num ? `§${esc(p.num)} · ` : ''}${esc(p.doc)}</small></span>${icon('arrow')}</button>`;
  }).join('')}</div>` : '';
}

threadInner.addEventListener('click', (e) => {
  const s = e.target.closest('.suggestion');
  if (s) ask(s.dataset.q);
});

/* ------------------------------------------------------------------ chat */

function autoResize() {
  ta.style.height = 'auto';
  ta.style.height = `${Math.min(ta.scrollHeight, 200)}px`;
  $('#send').disabled = !ta.value.trim() || state.busy;
}
ta.addEventListener('input', autoResize);
ta.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); }
});
$('#composer').addEventListener('submit', (e) => { e.preventDefault(); ask(); });

const nearBottom = () => thread.scrollHeight - thread.scrollTop - thread.clientHeight < 140;
const toBottom = () => { thread.scrollTop = thread.scrollHeight; };

function setBusy(on) {
  state.busy = on;
  $('#composerGlow').classList.toggle('busy', on);
  $('#send').classList.toggle('busy', on);
  autoResize();
  if (on) $('#send').disabled = true;
}

function historyForApi() {
  return state.turns.filter((t) => t.done && !t.error)
    .flatMap((t) => [{ role: 'user', content: t.question }, { role: 'assistant', content: t.answer }]);
}

function setStage(el, stage, detail) {
  const idx = STAGES.findIndex(([k]) => k === stage);
  $$('.step', el).forEach((s, i) => { s.className = `step ${i < idx ? 'done' : i === idx ? 'active' : ''}`; });
  if (detail != null) { const d = $('.live-detail', el); if (d) d.textContent = detail; }
}

async function ask(preset) {
  const question = (preset ?? ta.value).trim();
  if (!question || state.busy) return;
  if (!state.docs.length) { toast('Add a policy PDF first', 'err'); return; }
  if (!state.scope.size) { toast('Select at least one document to search', 'err'); return; }

  const history = historyForApi();
  ta.value = '';
  setBusy(true);
  $('#welcome')?.remove();
  if (!state.turns.length) { $('#chatTitle').textContent = question; $('#chatTitle').classList.add('has'); }

  const turn = { i: state.turns.length, question, answer: '', meta: null, done: null, error: null };
  state.turns.push(turn);
  const scopeN = state.scope.size;

  threadInner.insertAdjacentHTML('beforeend', `<div class="msg msg-user"><div class="bubble">${esc(question)}</div></div>`);
  threadInner.insertAdjacentHTML('beforeend', `<div class="msg msg-bot" data-turn="${turn.i}">
    <div class="orb pulsing"></div>
    <div class="bot-body">
      <div class="rewrite-slot"></div>
      <div class="live">
        <div class="steps">${STAGES.map(([k, label], i) => `${i ? '<span class="step-sep"></span>' : ''}<span class="step" data-s="${k}"><span class="s-ic"></span>${label}</span>`).join('')}</div>
        <div class="live-detail">${history.length ? 'Resolving your follow-up into a standalone question…' : 'Reading your question…'}</div>
        <div class="shims"><div class="shimmer" style="width:94%"></div><div class="shimmer" style="width:81%"></div><div class="shimmer" style="width:58%"></div></div>
      </div>
      <div class="answer"></div>
      <div class="foot-slot"></div>
    </div></div>`);
  const el = threadInner.lastElementChild;
  const answerEl = $('.answer', el);
  setStage(el, 'understand');
  toBottom();

  const allScoped = state.scope.size === state.docs.length;
  let frame = 0;
  const paint = () => {
    frame = 0;
    const stick = nearBottom();
    answerEl.innerHTML = md(turn.answer, turn) + '<span class="caret"></span>';
    if (stick) toBottom();
  };

  try {
    const res = await api('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question, history, doc_ids: allScoped ? null : [...state.scope] }),
    });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    let started = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const ev = JSON.parse(buf.slice(0, nl));
        buf = buf.slice(nl + 1);
        if (ev.type === 'stage') {
          const detail = {
            understand: null,
            search: `Searching ${scopeN} document${scopeN === 1 ? '' : 's'} by meaning and keywords…`,
            rerank: `Re-reading ${ev.candidates ?? ''} candidate clauses for true relevance…`,
            write: 'Drafting a grounded answer from the top clauses…',
          }[ev.stage];
          setStage(el, ev.stage, detail);
        } else if (ev.type === 'meta') {
          turn.meta = ev;
          renderEvidence(turn);
        } else if (ev.type === 'token') {
          turn.answer += ev.text;
          if (!started) { started = true; $('.shims', el)?.remove(); $('.live-detail', el)?.remove(); }
          if (!frame) frame = requestAnimationFrame(paint);
        } else if (ev.type === 'done') {
          cancelAnimationFrame(frame);
          turn.done = ev;
          turn.answer = ev.answer;
          finishTurn(turn, el);
        } else if (ev.type === 'error') {
          throw new Error(ev.message);
        }
      }
    }
    if (!turn.done) throw new Error('The answer stream ended unexpectedly.');
  } catch (err) {
    cancelAnimationFrame(frame);
    turn.error = err.message;
    $('.bot-body > .live', el)?.remove();
    $('.orb', el)?.classList.remove('pulsing');
    const offline = /unavailable|connect|refused|ollama|not found/i.test(err.message);
    answerEl.innerHTML = `<div class="error-card">${icon('alert')}<div><b>${offline ? 'The local model isn’t reachable.' : 'Something went wrong.'}</b>
      <div class="muted">${esc(err.message)}${turn.meta?.sources?.length ? '<br>The retrieved clauses are still shown in the Evidence panel.' : ''}</div>
      <button type="button" class="btn retry">Try again</button></div></div>`;
    $('.retry', answerEl).onclick = () => ask(question);
    if (offline) checkHealth();
  } finally {
    setBusy(false);
  }
}

function gaugeSvg(v) {
  const r = 8, c = 2 * Math.PI * r;
  const color = v >= 0.6 ? 'var(--ok)' : v >= 0.25 ? 'var(--warn)' : 'var(--bad)';
  return `<svg viewBox="0 0 20 20"><circle class="track" cx="10" cy="10" r="${r}" fill="none" stroke-width="3"/>
    <circle cx="10" cy="10" r="${r}" fill="none" stroke="${color}" stroke-width="3" stroke-linecap="round" stroke-dasharray="${c * v} ${c}"/></svg>`;
}

function finishTurn(turn, el) {
  const { meta, done } = turn;
  $('.bot-body > .live', el)?.remove();
  $('.orb', el)?.classList.remove('pulsing');
  const answerEl = $('.answer', el);
  answerEl.innerHTML = md(turn.answer, turn);
  answerEl.classList.toggle('refused', done.refused);

  const tr = meta.trace || {};
  const chips = [];
  if (tr.language && tr.language !== 'english') chips.push(`<span class="rewrite lang">${tr.language === 'hindi' ? 'हिंदी' : 'Hinglish'}</span>`);
  if (meta.standalone_question && meta.standalone_question.trim().toLowerCase() !== turn.question.trim().toLowerCase()) {
    chips.push(`<span class="rewrite">${icon('rewrite')} Understood as “${esc(meta.standalone_question)}”</span>`);
  }
  if (tr.keywords?.length) chips.push(`<span class="rewrite kw">${icon('search')} ${tr.keywords.map(esc).join(' · ')}</span>`);
  $('.rewrite-slot', el).innerHTML = chips.join('');

  const n = meta.sources.length;
  const badges = [];
  if (done.refused) badges.push(`<span class="badge warn">${icon('ban')} Not covered by these policies</span>`);
  else if (done.grounded) badges.push(`<span class="badge ok">${icon('shield')} Grounded in ${done.cited.length} clause${done.cited.length === 1 ? '' : 's'}</span>`);
  else badges.push(`<span class="badge warn">${icon('alert')} No citations · verify manually</span>`);
  if (done.auto_cited) badges.push(`<span class="badge neutral" title="The model forgot to cite; the answer's wording matched this source, so the verifier added the citation.">${icon('check')} Citation added by verifier</span>`);
  if (!done.refused && !meta.confident) badges.push(`<span class="badge neutral" title="The best-matching clause scored low. The answer may rely on a paraphrase; check the highlighted source.">${icon('info')} Low retrieval confidence</span>`);
  const top = meta.top_score ?? 0;
  const gauge = n ? `<span class="gauge" title="Relevance of the best-matching clause (cross-encoder score)">${gaugeSvg(top)}Best match <b>${pct(top)}%</b></span>` : '';

  const t = meta.trace || {};
  const total = (t.rewrite_ms || 0) + (t.search_ms || 0) + (t.rerank_ms || 0) + (done.generate_ms || 0);
  const steps = [
    ['rewrite', 'Understood the question',
      [
        t.language && t.language !== 'english' ? `Detected <b>${t.language === 'hindi' ? 'Hindi' : 'Hinglish'}</b> and translated it for the English policies.` : '',
        t.rewritten ? 'Resolved the follow-up using the conversation.' : '',
        `Searched as <b>“${esc(meta.standalone_question)}”</b>`,
        t.keywords?.length ? `plus policy vocabulary: <b>${t.keywords.map(esc).join(', ')}</b>` : '',
      ].filter(Boolean).join(' '),
      t.rewrite_ms],
    ['search', 'Searched the library',
      `<b>${t.vector_hits ?? 0}</b> semantic + <b>${t.keyword_hits ?? 0}</b> keyword matches (${t.overlap ?? 0} found by both), fused into <b>${t.candidates ?? 0}</b> candidates`,
      t.search_ms],
    ['sort', 'Reranked by true relevance',
      `A cross-encoder re-read every candidate and kept the top <b>${t.kept ?? n}</b>. Best match scored <b>${pct(top)}%</b>${meta.confident ? '' : ' (below the confidence threshold)'}`,
      t.rerank_ms],
    ['shield', 'Wrote a grounded answer',
      done.refused ? `<b>${esc(t.model || '')}</b> found no answer in the clauses and declined rather than guess`
        : `<b>${esc(t.model || '')}</b> answered from the sources only. <b>${done.cited.length}</b> of ${n} clauses cited, all citations verified`,
      done.generate_ms],
  ];

  $('.foot-slot', el).innerHTML = `
    <div class="answer-foot">
      ${badges.join('')}${gauge}
      <span class="foot-spacer"></span>
      <button class="act" data-act="copy" type="button" title="Copy answer">${icon('copy')}</button>
      <button class="act" data-act="up" type="button" title="Helpful">${icon('up')}</button>
      <button class="act" data-act="down" type="button" title="Not helpful">${icon('down')}</button>
    </div>
    <details class="trace">
      <summary>${icon('route')} How I found this <span class="total">${fmtMs(total)}</span>${icon('chev', 'icon chev')}</summary>
      <ol class="trace-steps">${steps.map(([ic, title, desc, ms]) => `
        <li><span class="t-dot">${icon(ic)}</span><div><div class="t-title">${title}</div><div class="t-desc">${desc}</div></div><span class="t-time">${fmtMs(ms)}</span></li>`).join('')}
      </ol>
    </details>`;

  renderEvidence(turn);
  if (done.cited.length) showPage(turn, done.cited[0], null, { reveal: false });
}

threadInner.addEventListener('click', async (e) => {
  const cite = e.target.closest('.cite');
  if (cite && !cite.classList.contains('invalid') && cite.dataset.turn !== 'undefined') {
    const turn = state.turns[+cite.dataset.turn];
    renderEvidence(turn);
    showPage(turn, +cite.dataset.n);
    return;
  }
  const act = e.target.closest('.act');
  if (!act) return;
  const turn = state.turns[+act.closest('.msg-bot').dataset.turn];
  if (act.dataset.act === 'copy') {
    try { await navigator.clipboard.writeText(turn.answer); toast('Answer copied'); } catch { toast('Copy failed', 'err'); }
    return;
  }
  const rating = act.dataset.act === 'up' ? 1 : -1;
  $$('.act[data-act="up"], .act[data-act="down"]', act.parentElement).forEach((b) => b.classList.remove('on', 'down'));
  act.classList.add('on');
  if (rating < 0) act.classList.add('down');
  try {
    await api('/api/feedback', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: turn.question, answer: turn.answer, rating, sources: (turn.meta?.sources || []).map((s) => s.chunk_id) }),
    });
    toast(rating > 0 ? 'Thanks! Marked as helpful' : 'Logged. Failures become new evaluation cases');
  } catch (err) { toast(err.message, 'err'); }
});
threadInner.addEventListener('keydown', (e) => {
  if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('.cite')) { e.preventDefault(); e.target.click(); }
});

function newConversation() {
  if (state.busy) return;
  state.turns = [];
  threadInner.innerHTML = welcomeHTML;
  $('#chatTitle').textContent = 'New conversation';
  $('#chatTitle').classList.remove('has');
  renderHealth();
  renderScope();
  renderStarter();
  resetEvidence();
  ta.focus();
}
$('#newChat').addEventListener('click', newConversation);

/* -------------------------------------------------------------- evidence */

const EMPTY_ART = `<div class="art"><div class="sheet back"><i></i><i></i></div><div class="sheet back2"><i></i><i></i></div>
  <div class="sheet"><i style="width:60%"></i><i></i><i class="hl"></i><i></i><i style="width:70%"></i></div></div>`;

function resetEvidence() {
  state.activeTurn = null;
  state.activeSource = null;
  $('#srcCount').textContent = '0';
  $('#paneSources').innerHTML = `<div class="ev-empty">${EMPTY_ART}<b>Evidence appears here</b>Every answer lists the clauses it drew from.<br>Click a citation to see it highlighted on the page.</div>`;
  $('#panePage').innerHTML = `<div class="ev-empty">${EMPTY_ART}<b>No page open</b>Click a source or a citation like <span class="cite" style="cursor:default">1</span> to open the original page with the clause highlighted.</div>`;
  switchTab('sources');
}

function switchTab(name) {
  $('#segTabs').dataset.active = name;
  $$('.tab').forEach((t) => t.classList.toggle('active', t.dataset.tab === name));
  $('#paneSources').hidden = name !== 'sources';
  $('#panePage').hidden = name !== 'page';
  $('#evBody').scrollTop = 0;
}
$$('.tab').forEach((t) => t.addEventListener('click', () => switchTab(t.dataset.tab)));

function renderEvidence(turn) {
  state.activeTurn = turn.i;
  const sources = turn.meta?.sources || [];
  const cited = turn.done?.cited || [];
  const terms = queryTerms(turn.meta?.standalone_question || turn.question);
  $('#srcCount').textContent = sources.length;
  if (!sources.length) {
    $('#paneSources').innerHTML = `<div class="ev-empty">${EMPTY_ART}<b>No matching clauses</b>Nothing in the selected documents relates to this question.</div>`;
    return;
  }
  $('#paneSources').innerHTML = `<div class="ev-query">${sources.length} clauses retrieved for <q>${esc(turn.meta.standalone_question)}</q></div>` +
    sources.map((s, idx) => {
      const parts = s.section.split(' > ');
      const leaf = parts.at(-1);
      const crumbs = parts.slice(Math.max(0, parts.length - 3), -1).join(' › ');
      const isCited = cited.includes(s.n);
      const dim = turn.done && cited.length && !isCited;
      const pages = s.page_start === s.page_end ? `p.${s.page_start}` : `pp.${s.page_start}–${s.page_end}`;
      return `<article class="src-card ${isCited ? 'cited' : ''} ${dim ? 'dim' : ''} ${state.activeSource === s.n ? 'active' : ''}" data-n="${s.n}" tabindex="0" style="animation-delay:${idx * 50}ms">
        <div class="src-top"><span class="src-n">${s.n}</span><span class="src-doc">${esc(prettyName(s.doc_name))}</span><span class="src-page">${pages}</span></div>
        <div class="src-sec">${esc(leaf)}</div>
        ${crumbs ? `<div class="src-crumbs">${esc(crumbs)}</div>` : ''}
        <p class="src-snip">${markTerms(esc(snippetText(s.text)), terms)}</p>
        <div class="src-foot">
          <div class="rel" title="Reranker relevance"><div class="rel-bar"><i style="width:${pct(s.score)}%"></i></div><span>${pct(s.score)}%</span></div>
          ${isCited ? `<span class="cited-tag">${icon('check')} Cited</span>` : ''}
        </div>
      </article>`;
    }).join('');
}

$('#paneSources').addEventListener('click', (e) => {
  const card = e.target.closest('.src-card');
  if (card) showPage(state.turns[state.activeTurn], +card.dataset.n);
});
$('#paneSources').addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target.matches('.src-card')) e.target.click(); });

async function showPage(turn, n, page = null, { reveal = true } = {}) {
  const s = turn?.meta?.sources?.[n - 1];
  if (!s) return;
  state.activeSource = n;
  $$('.src-card').forEach((c) => c.classList.toggle('active', +c.dataset.n === n));
  const cited = turn.done?.cited?.includes(n);
  const caption = `Highlighted: the exact passage retrieved as source <b>[${n}]</b>${cited ? ' and cited in the answer' : ''}.`;
  return renderPage(s, page, caption, { reveal, again: (p) => showPage(turn, n, p, { reveal }) });
}

/** Render a chunk's page in the Evidence panel with the chunk highlighted. `s` needs doc/chunk/page fields. */
async function renderPage(s, page, caption, { reveal = true, again = null } = {}) {
  const p = page ?? s.page_start;
  const pages = [];
  for (let i = s.page_start; i <= s.page_end; i++) pages.push(i);
  const leaf = s.section.split(' > ').at(-1);
  again = again || ((x) => renderPage(s, x, caption, { reveal }));

  $('#panePage').innerHTML = `
    <div class="page-toolbar">
      <div class="pt-info"><b>${esc(leaf)}</b>${esc(prettyName(s.doc_name))} · page ${p}</div>
      ${pages.length > 1 ? `<div class="mini-seg">${pages.map((x) => `<button type="button" data-p="${x}" class="${x === p ? 'on' : ''}">${x}</button>`).join('')}</div>` : ''}
      <button class="tool" type="button" id="zoomBtn">${icon('zoom')} Zoom</button>
      <a class="tool" href="/api/documents/${s.doc_id}/file#page=${p}" target="_blank" rel="noopener">${icon('external')} PDF</a>
    </div>
    <div class="page-stage" id="stage">
      <div class="page-loader"><div class="shimmer" style="width:60%;height:14px"></div><div class="shimmer" style="width:90%"></div><div class="shimmer" style="width:84%"></div><div class="shimmer" style="width:70%"></div></div>
      <img class="page-img loading" alt="Page ${p} of ${esc(prettyName(s.doc_name))} with the source clause highlighted">
    </div>
    <div class="page-caption"><span class="swatch"></span><span>${caption}</span></div>`;
  $$('#panePage .mini-seg button').forEach((b) => { b.onclick = () => again(+b.dataset.p); });
  switchTab('page');
  if (reveal && matchMedia('(max-width: 1100px)').matches) openDrawer('evidence');

  const token = ++state.pageToken;
  const stage = $('#stage');
  const img = $('.page-img', stage);
  let focus = null;
  const scrollToFocus = () => {
    if (focus == null) return;
    stage.scrollTop = Math.max(0, 14 + focus * img.offsetHeight - stage.clientHeight * 0.3);
  };
  $('#zoomBtn').onclick = () => {
    stage.classList.toggle('zoom');
    $('#zoomBtn').classList.toggle('on');
    stage.scrollLeft = 0;
    requestAnimationFrame(scrollToFocus);
  };
  try {
    const r = await api(`/api/documents/${s.doc_id}/pages/${p}.png?chunk_id=${encodeURIComponent(s.chunk_id)}`);
    const top = parseFloat(r.headers.get('X-Highlight-Top'));
    focus = Number.isFinite(top) ? top : null;
    const blob = await r.blob();
    if (token !== state.pageToken) return;
    if (state.pageUrl) URL.revokeObjectURL(state.pageUrl);
    state.pageUrl = URL.createObjectURL(blob);
    img.onload = () => {
      $('.page-loader', stage)?.remove();
      img.classList.remove('loading');
      scrollToFocus();
    };
    img.src = state.pageUrl;
  } catch (err) {
    if (token === state.pageToken) stage.innerHTML = `<div class="ev-empty">Could not render this page.<br>${esc(err.message)}</div>`;
  }
}

/* ----------------------------------------------------------------- modal */

function openModal(html) {
  closePalette();
  $('#modalBody').innerHTML = html;
  $('#modal').hidden = false;
  $('#modalClose').focus();
}
function closeModal() { $('#modal').hidden = true; hideTip(); }
$('#modalClose').addEventListener('click', closeModal);
$('#modal').addEventListener('click', (e) => { if (e.target.id === 'modal') closeModal(); });

function prefill(q) {
  closeModal();
  closePalette();
  closeDrawers();
  ta.value = q;
  autoResize();
  ta.focus();
}

function openOutline(id) {
  const d = state.docs.find((x) => x.doc_id === id);
  if (!d) return;
  const secs = state.outlines[id] || [];
  const roots = new Set(secs.map((s) => s.section.split(' > ')[0]));
  const dropRoot = roots.size === 1 && secs.some((s) => s.section.includes(' > '));
  const rows = [];
  const seen = new Set();
  for (const s of secs) {
    let parts = s.section.split(' > ');
    if (dropRoot && parts.length > 1) parts = parts.slice(1);
    parts.forEach((name, i) => {
      const key = parts.slice(0, i + 1).join(' > ');
      const isLeaf = i === parts.length - 1;
      if (seen.has(key) && !isLeaf) return;
      seen.add(key);
      // Text before the first heading sits under the document title itself.
      const label = dropRoot && s.section === parts[0] && !s.section.includes(' > ') ? 'Preamble' : name;
      rows.push({ name: label, depth: Math.min(i + 1, 3), leaf: isLeaf ? s : null });
    });
  }
  const totalChunks = secs.reduce((a, s) => a + s.chunks, 0);
  openModal(`
    <div class="m-head">
      <div class="eyebrow">Document structure</div>
      <h2>${esc(prettyName(d.name))}</h2>
      <p>Detected automatically from font sizes, bold text and clause numbering. Each section is indexed as its own retrieval unit, so answers never blend clauses from unrelated sections.</p>
      <div class="o-stats"><div><b>${d.pages}</b>pages</div><div><b>${secs.length}</b>sections</div><div><b>${totalChunks}</b>indexed clauses</div><div><b>${ago(d.uploaded_at)}</b>added</div></div>
    </div>
    <div class="m-body">
      <ul class="outline">${rows.map((r) => {
        const { num, title } = splitSection(r.name);
        const q = `What does the policy say about ${topicCase(title)}?`;
        return `<li class="d${r.depth}" data-q="${esc(q)}">
          <span class="o-name"><span class="o-num">${esc(num)}</span>${esc(title)}</span>
          <span class="o-meta"><span class="o-ask">Ask about this →</span>${r.leaf ? `<span>p.${r.leaf.page_start}${r.leaf.page_end !== r.leaf.page_start ? '–' + r.leaf.page_end : ''}</span><span>${r.leaf.chunks} clause${r.leaf.chunks === 1 ? '' : 's'}</span>` : ''}</span>
        </li>`;
      }).join('')}</ul>
    </div>`);
  $$('#modalBody .outline li').forEach((li) => { li.onclick = () => prefill(li.dataset.q); });
}

async function openInsights() {
  openModal('<div class="m-head"><div class="eyebrow">Insights</div><h2>Evaluation</h2><p>Loading…</p></div>');
  let d;
  try { d = await (await api('/api/eval')).json(); } catch (e) { d = { available: false, error: e.message }; }
  if (!d.available) {
    $('#modalBody').innerHTML = `<div class="m-head"><div class="eyebrow">Insights</div><h2>No evaluation results yet</h2>
      <p>Run the evaluation harness against your gold question set, then reopen this panel.</p></div>
      <div class="m-body"><div class="code-block">python -m eval.run_eval --with-llm</div></div>`;
    return;
  }
  const e2e = d.end_to_end;
  const rows = d.retrieval || [];
  const rr = rows.find((r) => r.mode === 'hybrid+rerank');
  const answerable = (d.questions || 0) - (d.unanswerable || 0);
  const kpis = e2e ? [
    ['Answer accuracy', e2e['answer acc.'], `${answerable} answerable questions`],
    ['Citation rate', e2e['citation rate'], 'answers citing a verified source'],
    ['Refusal accuracy', e2e['refusal acc.'], `${d.unanswerable} out-of-scope questions`],
  ] : [
    ['Hit@1', rr?.['hit@1'], 'right clause ranked first'],
    ['Hit@5', rr?.['hit@5'], 'right clause in top five'],
    ['MRR', rr?.MRR, 'mean reciprocal rank'],
  ];
  const chart = (key, title) => {
    const best = Math.max(...rows.map((r) => r[key] ?? 0));
    return `<div class="mini-chart"><h4>${title}</h4>
      ${rows.map((r) => `<div class="bar-row ${r[key] === best ? 'best' : ''}" data-tt-title="${esc(MODE_LABEL[r.mode] || r.mode)}" data-tt-body="${esc(title)}: ${(r[key] ?? 0).toFixed(2)} · ${Math.round(r['ms/query'])} ms/query">
        <span class="lbl">${esc(MODE_LABEL[r.mode] || r.mode)}</span>
        <span class="track"><span class="bar" style="width:0" data-w="${(r[key] ?? 0) * 100}"></span></span>
        <span class="val">${(r[key] ?? 0).toFixed(2)}</span></div>`).join('')}
      <div class="axis"><span></span><div><span>0</span><span>0.5</span><span>1</span></div><span></span></div></div>`;
  };
  const table = `<table class="data-table"><thead><tr><th>Retriever</th><th>hit@1</th><th>hit@5</th><th>MRR</th><th>ms / query</th></tr></thead><tbody>
    ${rows.map((r) => `<tr><td>${esc(MODE_LABEL[r.mode] || r.mode)}</td><td>${r['hit@1'].toFixed(2)}</td><td>${r['hit@5'].toFixed(2)}</td><td>${r.MRR.toFixed(2)}</td><td>${Math.round(r['ms/query'])}</td></tr>`).join('')}
    </tbody></table>`;

  $('#modalBody').innerHTML = `
    <div class="m-head">
      <div class="eyebrow">Insights</div>
      <h2>Evaluation results</h2>
      <p>${d.questions} gold questions (${d.unanswerable} deliberately unanswerable)${d.model ? ` · generator <b>${esc(d.model)}</b>` : ''} · run ${esc(new Date(d.generated_at).toLocaleString())}</p>
    </div>
    <div class="m-body">
      <div class="m-section">
        <h3>${e2e ? 'End-to-end quality' : 'Retrieval quality (hybrid + rerank)'}</h3>
        <p>${e2e ? 'Full pipeline: retrieval, guardrail and the local language model.' : 'Run with --with-llm to also score full answers.'}</p>
        <div class="kpis">${kpis.map(([label, v, note]) => `<div class="kpi"><div class="kpi-label">${label}</div><div class="kpi-value"><span data-kpi="${pct(v)}">0</span><small>%</small></div><div class="kpi-note">${note}</div></div>`).join('')}</div>
      </div>
      <div class="m-section">
        <h3>Retriever ablation</h3>
        <p>Does each stage earn its place? Same questions, each retrieval stage added in turn. <button class="link-btn" type="button" id="toggleTable">Show as table</button></p>
        <div id="ablation"><div class="multiples">${chart('hit@1', 'Hit@1')}${chart('hit@5', 'Hit@5')}${chart('MRR', 'Mean reciprocal rank')}</div></div>
        <div id="ablationTable" hidden>${table}</div>
      </div>
      ${rr && rr['answerable wrongly flagged'] != null ? `
      <div class="m-section">
        <h3>Why the model, not a score threshold, makes the final call</h3>
        <div class="callout">${icon('info')}<div>A relevance cut-off at ${Math.round((d.threshold ?? 0.25) * 100)}% catches <b>${pct(rr['unanswerable flagged'])}%</b> of out-of-scope questions, but would also wrongly reject <b>${pct(rr['answerable wrongly flagged'])}%</b> of valid ones, mostly paraphrases like “pen drive” vs “USB drive”. So a low score only flags <i>low confidence</i>; the grounded model decides whether the clauses actually answer the question.</div></div>
      </div>` : ''}
      <div class="m-section"><p style="margin:0">Refresh these numbers any time:</p><div class="code-block">python -m eval.run_eval --with-llm</div></div>
    </div>`;
  requestAnimationFrame(() => {
    $$('#modalBody [data-kpi]').forEach((el) => countUp(el, +el.dataset.kpi));
    $$('#modalBody .bar[data-w]').forEach((b) => { b.style.width = `${b.dataset.w}%`; });
  });
  $('#toggleTable').onclick = () => {
    const showTable = $('#ablationTable').hidden;
    $('#ablationTable').hidden = !showTable;
    $('#ablation').hidden = showTable;
    $('#toggleTable').textContent = showTable ? 'Show as chart' : 'Show as table';
  };
}
$('#openInsights').addEventListener('click', openInsights);

/* ------------------------------------------------------------- conflicts */

let cfResults = [];
let cfScanning = false;

function conflictCard(r, idx) {
  const side = (s, says, key) => `
    <div class="cf-side">
      <div class="cf-doc">${esc(prettyName(s.doc_name))} · p.${s.page_start}</div>
      <div class="cf-sec">${esc(s.section.split(' > ').at(-1))}</div>
      ${says ? `<div class="cf-says">${esc(says)}</div>` : ''}
      <p class="cf-quote">${esc(snippetText(s.text))}</p>
      <button class="tool" type="button" data-view="${idx}:${key}">${icon('hl')} View on page</button>
    </div>`;
  const review = r.severity === 'review';
  const SRC = { table: 'table cell', rule: 'approver rule', model: 'extracted' };
  const rows = (r.comparisons || []).map((c) => `<tr class="${c.differ ? 'diff' : ''}">
      <td>${esc(c.aspect)}</td><td>${esc(c.a)}</td><td>${esc(c.b)}</td>
      <td class="cf-src">${c.differ ? icon('alert') : icon('check')} ${SRC[c.source] || ''}</td></tr>`).join('');
  return `<article class="cf-card ${review ? 'review' : ''}" style="animation-delay:${Math.min(idx, 6) * 60}ms">
    <div class="cf-top"><span class="cf-badge">${icon('alert')} ${review ? 'Needs review' : 'Conflict'}</span><h4>${esc(r.topic || 'Contradicting rules')}</h4><span class="cf-sim" title="Embedding similarity of the two clauses">${pct(r.similarity)}% same topic</span></div>
    <div class="cf-sides">${side(r.a, r.a_says, 'a')}<div class="cf-vs">vs</div>${side(r.b, r.b_says, 'b')}</div>
    ${rows ? `<div class="cf-table"><table><thead><tr><th>Rule</th><th>${esc(prettyName(r.a.doc_name))}</th><th>${esc(prettyName(r.b.doc_name))}</th><th></th></tr></thead><tbody>${rows}</tbody></table></div>` : ''}
    ${review ? `<p class="cf-expl">${icon('info')}<span>Only the wording differs, which may just be a difference in scope. A person should confirm whether this is a real contradiction.</span></p>` : ''}
  </article>`;
}

function renderConflictList(results, summary) {
  cfResults = results;
  const found = results.filter((r) => r.conflict || r.severity === 'review')
    .sort((x, y) => (x.severity === 'review') - (y.severity === 'review'));
  const ok = results.filter((r) => !r.conflict && r.severity !== 'review');
  const hard = results.filter((r) => r.conflict).length;
  $('#cfMeta').innerHTML = summary
    ? `Last scan ${ago(summary.scanned_at)} · ${summary.checked} same-topic pairs · ${Math.round(summary.seconds)} s on ${esc(summary.model)}`
    : '';
  $('#cfList').innerHTML = !summary ? '' : `
    <div class="cf-summary">
      <div class="cf-stat ${hard ? 'bad' : 'good'}"><b>${hard}</b>conflict${hard === 1 ? '' : 's'}</div>
      <div class="cf-stat ${found.length - hard ? 'warn' : ''}"><b>${found.length - hard}</b>need review</div>
      <div class="cf-stat good"><b>${ok.length}</b>consistent</div>
      <div class="cf-stat"><b>${summary.checked}</b>pairs checked</div>
    </div>
    ${found.length ? found.map((r) => conflictCard(r, results.indexOf(r))).join('') : `<div class="ev-empty"><b>No contradictions found</b>Same-topic clauses across your documents agree with each other.</div>`}
    ${ok.length ? `<details class="trace cf-ok"><summary>${icon('check')} Consistent pairs <span class="total">${ok.length}</span>${icon('chev', 'icon chev')}</summary>
      <ul class="cf-ok-list">${ok.map((r) => `<li><b>${esc(r.topic || r.a.section.split(' > ').at(-1))}</b><span>${esc(r.a.section.split(' > ').at(-1))} ↔ ${esc(r.b.section.split(' > ').at(-1))}</span><em>${esc(r.explanation)}</em></li>`).join('')}</ul></details>` : ''}`;
}

async function openConflicts() {
  openModal(`
    <div class="m-head">
      <div class="eyebrow">Consistency check</div>
      <h2>Policy conflicts</h2>
      <p>Finds clauses in different documents that give contradictory rules for the same situation: different limits, deadlines, approvers or permissions. Same-topic clauses are paired by meaning; the local model extracts what each one says, and the values are compared rule by rule (tables cell by cell).</p>
      <div class="cf-actions"><button class="btn-grad" type="button" id="cfScan">${icon('search')} Run scan</button><span class="cf-meta" id="cfMeta"></span></div>
    </div>
    <div class="m-body"><div id="cfProgress"></div><div id="cfList"></div></div>`);
  $('#cfScan').onclick = runConflictScan;
  if (cfScanning) { $('#cfScan').disabled = true; $('#cfProgress').innerHTML = '<div class="cf-progress"><div class="live-detail">A scan is already running…</div></div>'; return; }
  if (state.docs.length < 2) $('#cfMeta').textContent = 'Tip: add a second policy document. With one document, its sections are compared with each other.';
  try {
    const d = await (await api('/api/conflicts')).json();
    if (d.available) renderConflictList(d.results, d);
    else $('#cfList').innerHTML = `<div class="ev-empty">${EMPTY_ART}<b>No scan yet</b>Run a scan to check your ${state.docs.length} document${state.docs.length === 1 ? '' : 's'} for contradicting rules.</div>`;
  } catch (e) { toast(e.message, 'err'); }
}

async function runConflictScan() {
  if (cfScanning) return;
  cfScanning = true;
  $('#cfScan').disabled = true;
  const results = [];
  let total = 0;
  const prog = (i, label) => {
    const box = $('#cfProgress');
    if (!box) return;
    box.innerHTML = `<div class="cf-progress"><div class="cf-bar"><i style="width:${total ? (i / total) * 100 : 4}%"></i></div>
      <div class="live-detail">${label}</div></div>`;
  };
  prog(0, 'Pairing same-topic clauses across documents…');
  $('#cfList').innerHTML = '';
  try {
    const res = await api('/api/conflicts/scan', { method: 'POST' });
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf('\n')) >= 0) {
        const ev = JSON.parse(buf.slice(0, nl));
        buf = buf.slice(nl + 1);
        if (ev.type === 'start') { total = ev.pairs; prog(0, total ? `Found ${total} same-topic pairs. Checking each with the model…` : 'No same-topic clauses found across documents.'); }
        else if (ev.type === 'checking') prog(ev.i - 1, `Comparing ${ev.i} of ${total}: <b>${esc(ev.a)}</b> ↔ <b>${esc(ev.b)}</b>`);
        else if (ev.type === 'checked') {
          results.push(ev);
          if ((ev.conflict || ev.severity === 'review') && $('#cfList')) { $('#cfList').insertAdjacentHTML('beforeend', conflictCard(ev, results.length - 1)); cfResults = results; }
        } else if (ev.type === 'done') {
          $('#cfProgress') && ($('#cfProgress').innerHTML = '');
          if ($('#cfList')) renderConflictList(results, ev);
          toast(ev.conflicts ? `${ev.conflicts} policy conflict${ev.conflicts === 1 ? '' : 's'} found` : 'No conflicts found', ev.conflicts ? 'err' : 'ok');
        } else if (ev.type === 'error') throw new Error(ev.message);
      }
    }
  } catch (e) {
    toast(`Scan failed: ${e.message}`, 'err');
    $('#cfProgress') && ($('#cfProgress').innerHTML = '');
  } finally {
    cfScanning = false;
    if ($('#cfScan')) { $('#cfScan').disabled = false; $('#cfScan').innerHTML = `${icon('search')} Re-scan`; }
  }
}

$('#modalBody').addEventListener('click', (e) => {
  const v = e.target.closest('[data-view]');
  if (!v) return;
  const [idx, key] = v.dataset.view.split(':');
  const r = cfResults[+idx];
  if (!r) return;
  const s = r[key];
  closeModal();
  renderPage(s, null, `Highlighted: the clause from <b>${esc(prettyName(s.doc_name))}</b> involved in the “${esc(r.topic)}” conflict.`);
});
$('#openConflicts').addEventListener('click', openConflicts);

/* ------------------------------------------------------- command palette */

let palItems = [];
let palSel = 0;

function paletteEntries(q) {
  const ql = q.trim().toLowerCase();
  const match = (s) => !ql || s.toLowerCase().includes(ql);
  const groups = [];
  if (ql) groups.push(['Ask', [{ icon: 'chat', label: `Ask “${q.trim()}”`, run: () => { closePalette(); ask(q.trim()); } }]]);
  const actions = [
    { icon: 'plus', label: 'New conversation', sub: 'Alt N', run: () => { closePalette(); newConversation(); } },
    { icon: 'upload', label: 'Upload policy document', run: () => { closePalette(); $('#fileInput').click(); } },
    { icon: 'chart', label: 'Open evaluation insights', run: openInsights },
    { icon: 'alert', label: 'Scan policies for conflicts', run: openConflicts },
    { icon: currentTheme() === 'dark' ? 'sun' : 'moon', label: `Switch to ${currentTheme() === 'dark' ? 'light' : 'dark'} mode`, run: () => { toggleTheme(); closePalette(); } },
  ].filter((a) => match(a.label));
  if (actions.length) groups.push(['Actions', actions]);
  const sections = sectionPool(false)
    .filter((s) => match(`${s.num} ${s.title} ${s.doc}`))
    .slice(0, ql ? 8 : 5)
    .map((s) => ({ icon: 'spark', label: `Ask about ${s.title}`, sub: `${s.num ? '§' + s.num + ' · ' : ''}${s.doc}`, run: () => prefill(`What does the policy say about ${topicCase(s.title)}?`) }));
  if (sections.length) groups.push(['Sections', sections]);
  const docs = state.docs.filter((d) => match(prettyName(d.name)))
    .map((d) => ({ icon: 'tree', label: prettyName(d.name), sub: `${plural(d.pages, 'page')} · structure`, run: () => openOutline(d.doc_id) }));
  if (docs.length) groups.push(['Documents', docs]);
  return groups;
}

function renderPalette() {
  const groups = paletteEntries($('#palInput').value);
  palItems = groups.flatMap(([, items]) => items);
  palSel = Math.min(palSel, Math.max(0, palItems.length - 1));
  let i = 0;
  $('#palList').innerHTML = palItems.length ? groups.map(([name, items]) => `<div class="pal-group">${name}</div>` +
    items.map((it) => { const idx = i++; return `<div class="pal-item ${idx === palSel ? 'sel' : ''}" data-i="${idx}" role="option">${icon(it.icon)}<span>${esc(it.label)}</span>${it.sub ? `<span class="p-sub">${esc(it.sub)}</span>` : ''}</div>`; }).join('')).join('')
    : '<div class="pal-empty">No matches. Press Enter to ask anyway.</div>';
  $('.pal-item.sel')?.scrollIntoView({ block: 'nearest' });
}

function openPalette() {
  $('#palette').hidden = false;
  $('#palInput').value = '';
  palSel = 0;
  renderPalette();
  $('#palInput').focus();
}
function closePalette() { $('#palette').hidden = true; }
$('#openPalette').addEventListener('click', openPalette);
$('#palette').addEventListener('click', (e) => { if (e.target.id === 'palette') closePalette(); });
$('#palInput').addEventListener('input', () => { palSel = 0; renderPalette(); });
$('#palInput').addEventListener('keydown', (e) => {
  if (e.key === 'ArrowDown') { e.preventDefault(); palSel = (palSel + 1) % Math.max(1, palItems.length); renderPalette(); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); palSel = (palSel - 1 + palItems.length) % Math.max(1, palItems.length); renderPalette(); }
  else if (e.key === 'Enter') {
    e.preventDefault();
    if (palItems[palSel]) palItems[palSel].run();
    else if ($('#palInput').value.trim()) { const q = $('#palInput').value.trim(); closePalette(); ask(q); }
  }
});
$('#palList').addEventListener('mousemove', (e) => {
  const it = e.target.closest('.pal-item');
  if (it && +it.dataset.i !== palSel) { palSel = +it.dataset.i; $$('.pal-item').forEach((x) => x.classList.toggle('sel', +x.dataset.i === palSel)); }
});
$('#palList').addEventListener('click', (e) => { const it = e.target.closest('.pal-item'); if (it) palItems[+it.dataset.i]?.run(); });

/* --------------------------------------------------------------- tooltip */

const tip = $('#tooltip');
function showTip(target, html) {
  tip.innerHTML = html;
  tip.hidden = false;
  const r = target.getBoundingClientRect();
  const w = tip.offsetWidth, h = tip.offsetHeight;
  const x = Math.max(8, Math.min(r.left + r.width / 2 - w / 2, innerWidth - w - 8));
  let y = r.top - h - 8;
  if (y < 8) y = r.bottom + 8;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
function hideTip() { tip.hidden = true; }

document.addEventListener('mouseover', (e) => {
  const cite = e.target.closest('.cite[data-turn]');
  if (cite && !cite.classList.contains('invalid')) {
    const s = state.turns[+cite.dataset.turn]?.meta?.sources?.[+cite.dataset.n - 1];
    if (s) { showTip(cite, `<div class="tt-head">${esc(s.section.split(' > ').at(-1))}<span>p.${s.page_start}</span></div><div class="tt-body">${esc(snippetText(s.text))}</div>`); return; }
  }
  const bar = e.target.closest('[data-tt-title]');
  if (bar) { showTip(bar, `<div class="tt-head">${esc(bar.dataset.ttTitle)}</div><div class="tt-body">${esc(bar.dataset.ttBody)}</div>`); return; }
  hideTip();
});
document.addEventListener('scroll', hideTip, true);

/* --------------------------------------------------------------- drawers */

function openDrawer(which) {
  $(which === 'sidebar' ? '#sidebar' : '#evidence').classList.add('open');
  $('#scrim').classList.add('show');
}
function closeDrawers() {
  $('#sidebar').classList.remove('open');
  $('#evidence').classList.remove('open');
  $('#scrim').classList.remove('show');
}
$('#menuBtn').addEventListener('click', () => openDrawer('sidebar'));
$('#evidenceBtn').addEventListener('click', () => openDrawer('evidence'));
$('#evidenceClose').addEventListener('click', closeDrawers);
$('#scrim').addEventListener('click', closeDrawers);

/* ------------------------------------------------------------- shortcuts */

document.addEventListener('keydown', (e) => {
  const typing = /^(INPUT|TEXTAREA)$/.test(document.activeElement?.tagName);
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); $('#palette').hidden ? openPalette() : closePalette(); }
  else if (e.key === 'Escape') { if (!$('#palette').hidden) closePalette(); else if (!$('#modal').hidden) closeModal(); else closeDrawers(); hideTip(); }
  else if (e.key === '/' && !typing) { e.preventDefault(); ta.focus(); }
  else if (e.altKey && e.key.toLowerCase() === 'n') { e.preventDefault(); newConversation(); }
});

/* ------------------------------------------------------------------ boot */

syncThemeIcon();
resetEvidence();
autoResize();
checkHealth();
loadDocs();
ta.focus();
