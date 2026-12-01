// Click any project image to view it full size; click or press Esc to close.
(() => {
  const dlg = document.createElement('dialog');
  dlg.className = 'lb';
  dlg.innerHTML = '<img alt=""><p></p>';
  document.body.appendChild(dlg);
  const big = dlg.querySelector('img'), cap = dlg.querySelector('p');
  document.addEventListener('click', (e) => {
    const img = e.target.closest('.card img, figure img, .featured .media img');
    if (img && !dlg.open) {
      big.src = img.currentSrc || img.src;
      big.alt = img.alt;
      cap.textContent = img.alt;
      dlg.showModal();
    } else if (dlg.open && (e.target === dlg || e.target === big)) {
      dlg.close();
    }
  });
})();
