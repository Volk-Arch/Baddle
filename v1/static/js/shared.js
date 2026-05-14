// ── Shared utilities (loaded first для обеих pages: Baddle + Lab) ──
//
// Утилиты которые используются и Baddle UI (cards / activity / modals /
// neurochem-panel / etc.), и Lab UI (graph-render / graph-detail / etc.).
// Грузятся ПЕРВЫМ скриптом на любой page чтобы все остальные модули
// могли reference как global.

function _esc(s) {
  if (s === null || s === undefined) return '';
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}
