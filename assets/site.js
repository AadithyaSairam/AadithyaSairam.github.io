// Project filters + gentle reveal-on-scroll (never leaves content hidden).
(() => {
  const grid = document.getElementById('grid');
  if (grid) {
    const btns = document.querySelectorAll('.chip-btn');
    btns.forEach((b) => b.addEventListener('click', () => {
      btns.forEach((x) => x.setAttribute('aria-pressed', x === b));
      const f = b.dataset.f;
      grid.querySelectorAll('.card').forEach((c) => { c.hidden = f !== 'all' && c.dataset.cat !== f; });
    }));
  }
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  let els = [...document.querySelectorAll('.card, .timeline > li, .skills > div')]
    .filter((el) => el.getBoundingClientRect().top > innerHeight); // only things below the fold
  els.forEach((el) => el.classList.add('reveal'));
  const check = () => {
    els = els.filter((el) => {
      if (el.getBoundingClientRect().top < innerHeight - 30) { el.classList.add('in'); return false; }
      return true;
    });
    if (!els.length) removeEventListener('scroll', onScroll);
  };
  let raf = 0;
  const onScroll = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; check(); }); };
  addEventListener('scroll', onScroll, { passive: true });
  addEventListener('resize', onScroll);
  check();
})();
