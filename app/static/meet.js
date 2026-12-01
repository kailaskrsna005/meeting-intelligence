const $ = id => document.getElementById(id);
let selected = null, current = null, lastState = null, busy = false, submitting = false;
let refreshError = null;
const make = (tag, text, className) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (className) e.className = className;
  return e;
};
function error(message) { $('error').textContent = message || ''; $('error').hidden = !message; }
async function api(path, data) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 15000);
  try {
    const response = await fetch('/api/bot' + path, {signal: controller.signal, ...(data === undefined ? {} : {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)
    })});
    const result = await response.json();
    if (!response.ok || result.ok === false) throw Error(result.error || 'Request failed');
    return result;
  } catch (e) {
    if (e.name === 'AbortError') throw Error('The app took too long to respond. Check the meeting status before retrying.');
    throw e;
  } finally { clearTimeout(timeout); }
}
function action(fn) { return async event => { event?.preventDefault(); error(''); try { await fn(); } catch (e) { error(e.message); } }; }
const time = seconds => `${Math.floor((seconds || 0) / 60).toString().padStart(2, '0')}:${Math.floor((seconds || 0) % 60).toString().padStart(2, '0')}`;
function checks(target, rows) {
  target.replaceChildren();
  for (const row of rows) {
    const item = make('li', undefined, 'check ' + row.state);
    item.append(make('strong', `${row.state === 'pass' ? '✓' : '•'} ${row.label}`), make('span', row.detail));
    target.append(item);
  }
}
async function history() {
  const rows = await api('/captures');
  $('history').replaceChildren();
  if (!rows.length) $('history').append(make('p', 'No saved meetings yet.', 'hint'));
  for (const row of rows) {
    const b = make('button', new Date(row.started_at_ms || 0).toLocaleString(), 'session' + (selected === row.id ? ' active' : ''));
    b.append(make('small', `${time(row.duration_seconds)} · ${row.usable_audio ? (row.has_report ? 'Report available' : 'Ready to analyze') : 'No usable audio'}`));
    b.append(make('small', row.participants.join(', ') || 'Names unavailable'));
    b.onclick = action(() => select(row.id));
    $('history').append(b);
  }
}
function findings(title, values) {
  $('report-summary').append(make('h2', title));
  if (!values.length) { $('report-summary').append(make('p', 'None extracted.', 'hint')); return; }
  const list = make('ul');
  for (const value of values) list.append(make('li', value));
  $('report-summary').append(list);
}
function taskEditor(task = {}) {
  const row = make('div', undefined, 'task-edit');
  for (const [key, title] of [['task', 'Task'], ['owner', 'Owner'], ['due', 'Deadline']]) {
    const label = make('label', title), input = make('input');
    input.value = task[key] || ''; input.dataset.field = key;
    label.append(input); row.append(label);
  }
  const remove = make('button', 'Remove task', 'secondary');
  remove.onclick = () => row.remove(); row.append(remove); $('edit-tasks').append(row);
}
async function select(id) {
  const detail = await api('/captures/' + id);
  current = detail; selected = id;
  $('empty').hidden = true; $('selected').hidden = false; $('build').hidden = false;
  $('selected-title').textContent = 'Meeting · ' + time((current.manifest.ended_at_ms - current.manifest.started_at_ms) / 1000);
  $('review-note').textContent = current.quality.report_stale ? 'Speaker labels changed. Rebuild the report to apply them.' : 'Listen to the separate recordings. Unresolved speakers remain unknown until verified.';
  $('tracks').replaceChildren();
  const names = current.manifest.participants.filter(p => p.name && !p.is_self && !p.parent_id);
  for (const t of current.manifest.tracks.filter(t => t.health === 'nonzero_audio')) {
    const box = make('div', undefined, 'track'); box.append(make('strong', t.label));
    const audio = make('audio'); audio.controls = true; audio.preload = 'none';
    audio.src = `/api/bot/captures/${id}/audio/${t.label}`; box.append(audio);
    const label = make('label', 'Verified speaker'); label.htmlFor = 'speaker-' + t.label;
    const picker = make('select'); picker.id = label.htmlFor; picker.dataset.track = t.label;
    picker.append(new Option('Unknown / more than one speaker', ''));
    for (const p of names) picker.append(new Option(p.name, p.participant_id));
    const known = current.review?.tracks.find(r => r.track === t.label && r.human_identity_verified);
    if (known) picker.value = known.participant_id || names.find(p => p.name === known.participant_name)?.participant_id || '';
    box.append(label, picker); $('tracks').append(box);
  }
  const r = current.report;
  const review = current.report_review;
  $('findings-editor').hidden = !review;
  $('confirm-findings').checked = false;
  $('edit-tasks').replaceChildren();
  if (review) {
    $('edit-summary').value = review.summary;
    $('edit-decisions').value = review.decisions.join('\n');
    $('edit-pending').value = review.pending_topics.join('\n');
    for (const task of review.action_items) taskEditor(task);
    $('findings-status').textContent = review.approved ? 'Your review is saved.' : 'Generated findings — review before sharing.';
  }
  const missing = r ? current.quality.checks.filter(c => c.state === 'missing').map(c => c.label) : [];
  $('report-alert').hidden = !current.quality.report_stale && !missing.length;
  $('report-alert').textContent = current.quality.report_stale ? 'This report uses the previous speaker names. Click Rebuild report to apply your changes.' : missing.length ? 'Report incomplete: ' + missing.join(', ') + '. Open Recording details, resolve the issue and rebuild.' : '';
  $('build').textContent = r ? 'Rebuild report' : 'Build report';
  const preview = $('report-preview');
  preview.onload = () => {
    // Saved reports predate embedding: dashboard navigation must leave the frame.
    const back = preview.contentDocument?.querySelector('nav[aria-label="Report navigation"] a');
    if (back) back.target = '_top';
  };
  preview.hidden = !r;
  if (r) preview.src = `/api/bot/captures/${id}/download/report.html?v=${Date.now()}`;
  else preview.removeAttribute('src');
  $('quality').hidden = false; checks($('quality-checks'), current.quality.checks);
  $('quality-note').textContent = current.quality.note;
  $('downloads').replaceChildren(); $('report-summary').replaceChildren(); $('warnings').replaceChildren();
  $('transcript').textContent = r?.transcript || 'Build the report to see the transcript.';
  if (r) {
    for (const [filename, title, download] of [['report.html', 'Open full report', false], ['report.html', 'Download report', true], ['transcript.txt', 'Download transcript', true]]) {
      const a = make('a', title); a.href = `/api/bot/captures/${id}/download/${filename}${download ? '?attachment=1' : ''}`;
      if (!download) a.className = 'report-link';
      else a.setAttribute('download', filename);
      $('downloads').append(a);
    }
    $('report-summary').append(make('h2', 'Summary'), make('p', r.summary || 'Summary generation failed. Your transcript and saved names are available. Select Build report to retry.'));
    findings('Decisions', r.decisions || []);
    findings('Assigned tasks', (r.action_items || []).map(t => `${t.task} — ${t.owner || 'Owner not specified'}; due ${t.due || 'not specified'}`));
    findings('Unresolved topics', r.pending_topics || []);
    for (const w of r.analysis_warnings || []) $('warnings').append(make('li', w));
  }
  await history(); controls();
}
function controls() {
  $('start').disabled = busy; $('build').disabled = busy || !current?.manifest.usable_audio;
  $('url').disabled = busy; $('duration').disabled = busy; $('provider').disabled = busy;
  $('save').disabled = busy;
  $('save-findings').disabled = busy || !!current?.quality.report_stale;
  $('add-task').disabled = busy;
  for (const s of $('tracks').querySelectorAll('select')) s.disabled = busy;
}
async function poll() {
  try {
    const state = await api('/status');
    if (refreshError && $('error').textContent === refreshError) error('');
    refreshError = null;
    busy = submitting || ['joining', 'recording', 'stopping', 'analysing'].includes(state.state);
    const stages = {idle: 'Ready', joining: 'Waiting to join', recording: 'Recording — you can speak now', stopping: 'Saving your meeting', analysing: 'Preparing your report', done: 'Your report is ready', failed: 'Meeting needs attention'};
    $('stage').textContent = stages[state.state] || state.stage;
    $('timer').textContent = state.state === 'recording' ? `${time(state.elapsed)} / ${time(state.duration_limit)}` : '';
    $('stop').hidden = !['joining', 'recording', 'stopping'].includes(state.state);
    $('stop').disabled = state.state === 'stopping'; $('health').replaceChildren();
    const notes = [];
    if (state.state === 'recording') {
      if (state.visual_warning) notes.push(state.visual_warning);
      notes.push(`Recording stops automatically after ${time(state.duration_limit)}.`);
      if (state.elapsed >= 15 && !state.audible_tracks) notes.push('No audible signal: check remote microphones.');
      if (state.elapsed >= 15 && state.audio_coverage_pct != null && state.audio_coverage_pct < 95) notes.push(`Audio gaps detected: ${state.audio_coverage_pct}% of samples retained. This recording may be incomplete.`);
      if (state.elapsed >= 20 && !state.named_video_frames && !state.visual_warning) notes.push('No camera evidence yet. Keep participant cameras on.');
    } else {
      const messages = {idle: 'Paste a meeting link to begin.', joining: 'In the bot browser, turn off its microphone and camera, then click Ask to join. Have the host admit it.', stopping: 'Saving the recording and leaving the call.', analysing: 'Your recording is saved. The report will appear below automatically.', done: 'Open your report below. You can review any unresolved speaker names.', failed: 'Any saved recording remains available below.'};
      notes.push(messages[state.state] || '');
    }
    $('status-note').textContent = notes.join(' ');
    if (state.error) error(state.error);
    const stateKey = `${state.state}:${state.capture_id || ''}`;
    if (lastState !== stateKey) {
      await history();
      if (['done', 'failed'].includes(state.state) && state.capture_id) {
        try { await select(state.capture_id); } catch (e) { if (state.state === 'done') throw e; }
      }
      lastState = stateKey;
    }
    controls();
  } catch (e) { refreshError = 'Could not refresh: ' + e.message; error(refreshError); }
  finally { setTimeout(poll, 1200); }
}
$('join').onsubmit = action(async () => {
  if (busy) return;
  submitting = true; busy = true; controls();
  try {
    $('stage').textContent = 'Checking setup';
    const setup = await api('/preflight?provider=' + encodeURIComponent($('provider').value));
    if (!setup.ready) throw Error('Setup needs attention: ' + setup.checks.filter(c => c.state !== 'pass').map(c => c.label).join(', ') + '. Open Settings → Check connection for details.');
    await api('/start', {url: $('url').value.trim(), duration: Number($('duration').value), provider: $('provider').value});
    lastState = null;
    $('stage').textContent = 'Waiting to join';
  } catch (e) { busy = false; controls(); throw e; }
  finally { submitting = false; }
});
$('stop').onclick = action(() => api('/stop', {}));
$('build').onclick = action(async () => {
  await api(`/captures/${selected}/analyse`, {provider: $('provider').value});
  busy = true; lastState = null; controls();
});
$('save').onclick = action(async () => {
  const assignments = {};
  for (const picker of $('tracks').querySelectorAll('select')) assignments[picker.dataset.track] = picker.value;
  await api(`/captures/${selected}/speakers`, {assignments});
  await select(selected);
});
$('add-task').onclick = () => taskEditor();
$('save-findings').onclick = action(async () => {
  if (busy) return;
  if (!$('confirm-findings').checked) throw Error('Confirm your review before saving.');
  const lines = id => $(id).value.split('\n').map(s => s.trim()).filter(Boolean);
  const tasks = [...$('edit-tasks').querySelectorAll('.task-edit')].map(row => {
    const task = {};
    for (const input of row.querySelectorAll('input')) task[input.dataset.field] = input.value.trim() || null;
    return task;
  });
  $('save-findings').disabled = true;
  try {
    await api(`/captures/${selected}/report-review`, {revision: current.report_review.revision, confirmed: true,
      summary: $('edit-summary').value, decisions: lines('edit-decisions'), pending_topics: lines('edit-pending'), action_items: tasks});
    await select(selected);
  } finally { controls(); }
});
$('preflight').onclick = action(async () => {
  $('preflight').disabled = true;
  try {
    const result = await api('/preflight?provider=' + encodeURIComponent($('provider').value));
    checks($('setup-checks'), result.checks); $('setup-note').textContent = result.note;
  } finally { $('preflight').disabled = false; }
});
$('provider').onchange = () => { $('setup-checks').replaceChildren(); $('setup-note').textContent = 'Provider changed. Run Check setup again.'; };
history().catch(e => error(e.message)); poll();
