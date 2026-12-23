// Abas acessíveis: botões .tab com aria-controls apontando para .panel.
(function () {
  const tabs = Array.from(document.querySelectorAll('.tab'));
  function show(tab) {
    tabs.forEach((t) => {
      const on = t === tab;
      t.setAttribute('aria-selected', on ? 'true' : 'false');
      t.tabIndex = on ? 0 : -1;
      const panel = document.getElementById(t.getAttribute('aria-controls'));
      if (panel) panel.hidden = !on;
    });
    try { history.replaceState(null, '', '#' + tab.getAttribute('aria-controls')); } catch (e) { /* file:// ou sandbox */ }
  }
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => show(t));
    t.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      const next = tabs[(i + (e.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
      next.focus();
      show(next);
    });
  });
  const fromHash = tabs.find((t) => '#' + t.getAttribute('aria-controls') === location.hash);
  show(fromHash || tabs[0]);
})();
