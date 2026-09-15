function escapeHtml(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

let currentTab = 'assistant';
function selectTab(name) {
  currentTab = name;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.tab === name));
  document.querySelectorAll('.tab-content').forEach(c => c.toggleAttribute('hidden', c.dataset.tab !== name));
}

// «Действия» — субстрат занят одним делом: глаз или радио; панельные поллеры гейтятся видимостью.
let currentAct = (() => { try { return localStorage.getItem('baddleAct') || 'eye'; } catch (e) { return 'eye'; } })();
function selectAct(name) {
  if (name === 'drive' || name === 'vision') name = 'eye';
  currentAct = name;
  try { localStorage.setItem('baddleAct', name); } catch (e) {}
  document.querySelectorAll('#act-bar .act-btn').forEach(b => b.classList.toggle('active', b.dataset.act === name));
  document.querySelectorAll('.act-panel').forEach(p => p.toggleAttribute('hidden', p.dataset.act !== name));
  const eye = document.getElementById('eye-shared');
  if (eye) eye.toggleAttribute('hidden', name === 'radio');
}
document.querySelectorAll('#act-bar .act-btn').forEach(b => b.addEventListener('click', () => selectAct(b.dataset.act)));
selectAct(currentAct);   // старое имя из localStorage (drive/vision) сводится к «eye»; панель красится без клика
