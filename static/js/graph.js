// ── Context Menu ──

// ── Keyboard shortcuts ──
document.addEventListener('keydown', function(e) {
  if (mode !== 'graph') return;
  // Don't intercept when typing in inputs
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;

  if ((e.ctrlKey || e.metaKey) && e.key === 'z') {
    e.preventDefault();
    graphUndo();
  } else if (e.key === 'Delete' || e.key === 'Backspace') {
    if (graphSelectedNode >= 0) {
      e.preventDefault();
      graphRemoveThought(graphSelectedNode);
      graphSelectedNode = -1;
      graphShowDetail(-1);
    }
  } else if (e.key === 'Escape') {
    graphDetailClose();
    graphHideContextMenu();
  }
});

