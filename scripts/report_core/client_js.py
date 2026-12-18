"""Embedded client-side JS controller (filters, lightbox, 3D preview iframe) for the HTML report."""
from __future__ import annotations

JS_SCRIPT = """
(() => {
  const cards = Array.from(document.querySelectorAll('.case-card'));
  const tocPills = Array.from(document.querySelectorAll('.toc-pill'));
  const countEl = document.getElementById('filterCount');
  const emptyEl = document.getElementById('emptyState');
  const searchEl = document.getElementById('caseSearch');
  const resetBtn = document.getElementById('resetFilters');

  const state = { track: 'all', tier: 'all', status: 'all', q: '' };

  function matchStatus(card, st) {
    if (st === 'all') return true;
    const cs = card.dataset.status || '';
    const win = card.dataset.winner || '';
    const gsb = card.dataset.gsb || '';
    if (st === 'pass') return cs === 'pass' || cs === 'mixed';
    if (st === 'fail') return cs === 'fail' || cs === 'mixed';
    if (st === 'arm1win') return win === 'arm1';
    if (st === 'arm0win') return win === 'arm0';
    if (st === 'gsb_g') return gsb === 'g';
    if (st === 'gsb_s') return gsb === 's';
    if (st === 'gsb_b') return gsb === 'b';
    return true;
  }

  function applyFilters() {
    let shown = 0;
    const visibleIds = new Set();
    const q = state.q.trim().toLowerCase();
    cards.forEach((card) => {
      const okTrack = state.track === 'all' || card.dataset.track === state.track;
      const okTier = state.tier === 'all' || card.dataset.tier === state.tier;
      const okStatus = matchStatus(card, state.status);
      const okQuery = !q || (card.dataset.search || '').includes(q);
      const show = okTrack && okTier && okStatus && okQuery;
      card.classList.toggle('hidden', !show);
      if (show) {
        shown += 1;
        visibleIds.add(card.dataset.caseId);
      }
    });
    tocPills.forEach((pill) => {
      pill.classList.toggle('toc-dim', !visibleIds.has(pill.dataset.tocId));
    });
    if (countEl) countEl.textContent = `当前显示 ${shown} / ${cards.length} 题`;
    if (emptyEl) emptyEl.classList.toggle('show', shown === 0);
  }

  function bindFilterGroup(attrName, stateKey) {
    const btns = Array.from(document.querySelectorAll(`[data-filter-${attrName}]`));
    btns.forEach((btn) => {
      btn.addEventListener('click', () => {
        btns.forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        state[stateKey] = btn.getAttribute(`data-filter-${attrName}`) || 'all';
        applyFilters();
      });
    });
  }
  bindFilterGroup('track', 'track');
  bindFilterGroup('tier', 'tier');
  bindFilterGroup('status', 'status');

  if (searchEl) {
    searchEl.addEventListener('input', () => {
      state.q = searchEl.value || '';
      applyFilters();
    });
  }
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      state.track = 'all';
      state.tier = 'all';
      state.status = 'all';
      state.q = '';
      if (searchEl) searchEl.value = '';
      ['track', 'tier', 'status'].forEach((k) => {
        document.querySelectorAll(`[data-filter-${k}]`).forEach((b) => {
          b.classList.toggle('active', b.getAttribute(`data-filter-${k}`) === 'all');
        });
      });
      applyFilters();
    });
  }

  // Lightbox with Prev/Next navigation
  const imgModal = document.getElementById('imgModal');
  const modalImg = document.getElementById('modalImg');
  const modalCap = document.getElementById('modalCap');
  const zoomEls = Array.from(document.querySelectorAll('[data-zoom]'));
  let zoomIndex = -1;

  function visibleZoomEls() {
    return zoomEls.filter((el) => {
      if (el.dataset.zoomAlias === '1') return false;
      const card = el.closest('.case-card');
      return !card || !card.classList.contains('hidden');
    });
  }

  function openLightbox(el) {
    const list = visibleZoomEls();
    const targetSrc = el.dataset.zoom || '';
    zoomIndex = list.indexOf(el);
    if (zoomIndex < 0) {
      zoomIndex = list.findIndex((item) => (item.dataset.zoom || '') === targetSrc);
    }
    modalImg.src = targetSrc;
    modalCap.textContent = el.dataset.caption || '';
    imgModal.classList.add('open');
    imgModal.setAttribute('aria-hidden', 'false');
  }

  function stepLightbox(delta) {
    if (!imgModal.classList.contains('open')) return;
    const list = visibleZoomEls();
    if (!list.length) return;
    zoomIndex = (zoomIndex + delta + list.length) % list.length;
    const el = list[zoomIndex];
    modalImg.src = el.dataset.zoom || '';
    modalCap.textContent = el.dataset.caption || '';
  }

  function closeLightbox() {
    imgModal.classList.remove('open');
    imgModal.setAttribute('aria-hidden', 'true');
    modalImg.src = 'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==';
  }

  zoomEls.forEach((el) => el.addEventListener('click', () => openLightbox(el)));
  const lbClose = document.getElementById('modalClose');
  const lbPrev = document.getElementById('modalPrev');
  const lbNext = document.getElementById('modalNext');
  if (lbClose) lbClose.addEventListener('click', closeLightbox);
  if (lbPrev) lbPrev.addEventListener('click', (e) => { e.stopPropagation(); stepLightbox(-1); });
  if (lbNext) lbNext.addEventListener('click', (e) => { e.stopPropagation(); stepLightbox(1); });
  if (imgModal) {
    imgModal.addEventListener('click', (e) => {
      if (e.target === imgModal) closeLightbox();
    });
  }

  // Interactive Three.js scene modal
  const sceneModal = document.getElementById('sceneModal');
  const sceneFrame = document.getElementById('sceneFrame');
  const sceneTitle = document.getElementById('sceneModalTitle');
  const sceneOpenLink = document.getElementById('sceneOpenTab');
  const sceneReloadBtn = document.getElementById('sceneReload');
  const sceneCloseBtn = document.getElementById('sceneClose');
  let activeSceneUrl = '';

  function openSceneModal(url, title) {
    activeSceneUrl = url;
    if (sceneTitle) sceneTitle.textContent = title || '3D 交互场景预览';
    if (sceneOpenLink) sceneOpenLink.href = url;
    if (sceneFrame) sceneFrame.src = url;
    sceneModal.classList.add('open');
    sceneModal.setAttribute('aria-hidden', 'false');
  }

  function closeSceneModal() {
    sceneModal.classList.remove('open');
    sceneModal.setAttribute('aria-hidden', 'true');
    activeSceneUrl = '';
    if (sceneFrame) sceneFrame.src = 'about:blank';
  }

  document.querySelectorAll('[data-scene-url]').forEach((btn) => {
    btn.addEventListener('click', () => {
      openSceneModal(btn.dataset.sceneUrl || '', btn.dataset.sceneTitle || '');
    });
  });
  if (sceneReloadBtn) {
    sceneReloadBtn.addEventListener('click', () => {
      if (sceneFrame && activeSceneUrl) {
        sceneFrame.src = 'about:blank';
        setTimeout(() => { if (activeSceneUrl) sceneFrame.src = activeSceneUrl; }, 30);
      }
    });
  }
  if (sceneCloseBtn) sceneCloseBtn.addEventListener('click', closeSceneModal);
  if (sceneModal) {
    sceneModal.addEventListener('click', (e) => {
      if (e.target === sceneModal) closeSceneModal();
    });
  }

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (sceneModal && sceneModal.classList.contains('open')) closeSceneModal();
      if (imgModal && imgModal.classList.contains('open')) closeLightbox();
    } else if (e.key === 'ArrowLeft') {
      stepLightbox(-1);
    } else if (e.key === 'ArrowRight') {
      stepLightbox(1);
    }
  });
})();
"""
