/* Offroad Semantic Segmentation: site behaviour.
   Vanilla JS, no build step. Charts are hand-written SVG sized to their container. */
(() => {
  'use strict';

  const D = window.DATA;
  const CURVES = window.CURVES;
  const SHARE = window.PIXEL_SHARE;
  const SAMPLES = window.SAMPLES || [];
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const fmt = (v, d = 3) => (v == null ? '—' : v.toFixed(d));
  const pct = (v, d = 1) => (v * 100).toFixed(d) + '%';
  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const css = (c) => `rgb(${c.rgb.join(',')})`;
  const C = D.classes;
  const PRESENT = D.order.filter((i) => !C[i].absent);
  let selected = 2; // M3

  /* ------------------------------------------------------------------ theme */
  $('#themeBtn').addEventListener('click', () => {
    const root = document.documentElement;
    const cur = root.dataset.theme || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
    const next = cur === 'dark' ? 'light' : 'dark';
    root.dataset.theme = next;
    try { localStorage.setItem('theme', next); } catch (e) { /* storage unavailable */ }
  });

  /* ------------------------------------------------------------------ smooth scroll */
  let lenis = null;
  if (window.Lenis && !RM) {
    lenis = new window.Lenis({ autoRaf: true, anchors: true, allowNestedScroll: true, stopInertiaOnNavigate: true, lerp: 0.12 });
  }

  /* ------------------------------------------------------------------ mobile menu */
  const nav = $('#nav');
  const menuBtn = $('#menuBtn');
  const setMenu = (open) => {
    nav.classList.toggle('is-open', open);
    menuBtn.setAttribute('aria-expanded', String(open));
    menuBtn.setAttribute('aria-label', open ? 'Close menu' : 'Open menu');
    if (lenis) open ? lenis.stop() : lenis.start();
  };
  menuBtn.addEventListener('click', () => setMenu(!nav.classList.contains('is-open')));
  nav.addEventListener('click', (e) => { if (e.target.closest('a')) setMenu(false); });
  addEventListener('keydown', (e) => { if (e.key === 'Escape' && nav.classList.contains('is-open')) { setMenu(false); menuBtn.focus(); } });

  /* ------------------------------------------------------------------ progress + active nav */
  const bar = $('#progress');
  let ticking = false;
  const onScroll = () => {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(() => {
      const max = document.documentElement.scrollHeight - innerHeight;
      bar.style.transform = `scaleX(${max > 0 ? Math.min(1, scrollY / max) : 0})`;
      ticking = false;
    });
  };
  addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  const navLinks = $$('.nav a');
  const navIO = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      navLinks.forEach((a) => a.classList.toggle('is-active', a.getAttribute('href') === '#' + e.target.id));
    }
  }, { rootMargin: '-45% 0px -50% 0px' });
  $$('main > section').forEach((s) => navIO.observe(s));

  /* ------------------------------------------------------------------ reveal + count-up */
  const countUp = (el) => {
    const target = parseFloat(el.dataset.count);
    const dec = +el.dataset.dec || 0;
    const show = (n) => (el.dataset.sep ? Math.round(n).toLocaleString('en-US') : n.toFixed(dec));
    if (RM) { el.textContent = show(target); return; }
    const t0 = performance.now();
    const step = (now) => {
      const k = Math.min(1, (now - t0) / 1500);
      el.textContent = show(target * (1 - Math.pow(1 - k, 4)));
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };

  const revealIO = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.classList.add('is-in');
      $$('[data-count]', e.target).forEach(countUp);
      revealIO.unobserve(e.target);
    }
  }, { rootMargin: '0px 0px -8% 0px', threshold: 0.06 });

  const observeReveal = (root = document) => {
    $$('[data-reveal]', root).forEach((el) => {
      const sibs = [...el.parentElement.children].filter((c) => c.hasAttribute('data-reveal'));
      const i = sibs.indexOf(el);
      if (i > 0) el.style.transitionDelay = Math.min(i * 70, 420) + 'ms';
      revealIO.observe(el);
    });
    $$('.sec__head, .chart, .board, .panel--cm', root).forEach((el) => revealIO.observe(el));
  };

  /* ------------------------------------------------------------------ tooltip */
  const tip = $('#tip');
  const placeTip = (x, y) => {
    const r = tip.getBoundingClientRect();
    let L = x + 16, T = y + 16;
    if (L + r.width > innerWidth - 8) L = x - r.width - 16;
    if (T + r.height > innerHeight - 8) T = y - r.height - 16;
    tip.style.transform = `translate(${Math.max(8, L)}px, ${Math.max(8, T)}px)`;
  };
  const showTip = (html, x, y) => { if (tip.innerHTML !== html) tip.innerHTML = html; tip.hidden = false; placeTip(x, y); };
  const hideTip = () => { tip.hidden = true; };
  const tipRow = (key, label, value) => `<div class="r"><span>${key ? `<i style="background:var(--${key})"></i>` : ''}${esc(label)}</span><span>${value}</span></div>`;
  addEventListener('scroll', hideTip, { passive: true });

  /* ------------------------------------------------------------------ table view helper */
  const tableView = (host, caption, head, rows) => {
    let d = host.nextElementSibling;
    if (!d || !d.classList.contains('tablev')) {
      d = document.createElement('details');
      d.className = 'tablev';
      host.after(d);
    }
    d.innerHTML = `<summary>View as table</summary><table><caption class="sr">${esc(caption)}</caption><thead><tr>${head.map((h) => `<th scope="col">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c, i) => (i ? `<td>${c}</td>` : `<th scope="row">${esc(c)}</th>`)).join('')}</tr>`).join('')}</tbody></table>`;
  };

  /* ------------------------------------------------------------------ grouped horizontal bars */
  function barsChart(el, cfg) {
    let rows = [];
    let refs = [];
    const render = () => {
      rows = cfg.rows();
      const W = Math.max(280, Math.round(el.clientWidth));
      const narrow = W < 520;
      const LW = narrow ? 98 : 126, R = 58, T = 24, rowH = narrow ? 30 : 32, bh = narrow ? 8 : 9, g = 2;
      const PW = W - LW - R;
      const H = T + rows.length * rowH + 2;
      const x = (v) => LW + (PW * v) / cfg.max;
      let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true" focusable="false">`;
      cfg.ticks.forEach((t) => {
        s += `<line class="grid" x1="${x(t) + 0.5}" x2="${x(t) + 0.5}" y1="${T - 6}" y2="${H}"/>`;
        s += `<text class="t-3" x="${x(t)}" y="${T - 11}" text-anchor="middle">${cfg.fmtTick(t)}</text>`;
      });
      s += `<line class="axis" x1="${LW + 0.5}" x2="${LW + 0.5}" y1="${T - 6}" y2="${H}"/>`;
      rows.forEach((r, i) => {
        const y = T + i * rowH;
        const by = y + (rowH - (2 * bh + g)) / 2;
        s += `<g class="row" data-i="${i}"><rect class="hit" x="0" y="${y}" width="${W}" height="${rowH}"/>`;
        s += `<text class="lbl" x="0" y="${y + rowH / 2 + 4}">${esc(r.label)}</text>`;
        ['a', 'b'].forEach((k, j) => {
          const yy = by + j * (bh + g);
          s += `<rect class="bar bar--${k}" x="${LW + 1}" y="${yy}" width="${PW}" height="${bh}" style="--s:${(r[k] || 0) / cfg.max}"/>`;
          s += `<text class="t-3 note" data-k="${k}" x="${LW + 6}" y="${yy + bh - 1}" style="font-size:10px">${esc(r[k] == null ? r['note' + k.toUpperCase()] || '' : '')}</text>`;
          s += `<text class="t-ink val" data-k="${k}" x="${x(r[k] || 0) + 6}" y="${yy + bh - 0.5}" style="font-size:10px">${cfg.label && cfg.label(r, k) ? cfg.fmtVal(r[k]) : ''}</text>`;
        });
        s += '</g>';
      });
      s += '</svg>';
      el.innerHTML = s;
      refs = $$('.row', el).map((g) => ({
        a: g.querySelector('.bar--a'), b: g.querySelector('.bar--b'),
        na: g.querySelector('.note[data-k="a"]'), nb: g.querySelector('.note[data-k="b"]'),
        va: g.querySelector('.val[data-k="a"]'), vb: g.querySelector('.val[data-k="b"]')
      }));
      el._x = x;
    };
    const update = () => {
      const next = cfg.rows();
      if (next.length !== rows.length || !refs.length) { render(); return; }
      rows = next;
      rows.forEach((r, i) => {
        const f = refs[i];
        ['a', 'b'].forEach((k) => {
          f[k].style.setProperty('--s', (r[k] || 0) / cfg.max);
          f['n' + k].textContent = r[k] == null ? r['note' + k.toUpperCase()] || '' : '';
          const show = cfg.label && cfg.label(r, k);
          f['v' + k].textContent = show ? cfg.fmtVal(r[k]) : '';
          f['v' + k].setAttribute('x', el._x(r[k] || 0) + 6);
        });
      });
    };
    el.addEventListener('pointermove', (e) => {
      const g = e.target.closest('.row');
      if (!g) return hideTip();
      showTip(rows[+g.dataset.i].tip, e.clientX, e.clientY);
    });
    el.addEventListener('pointerleave', hideTip);
    render();
    return { render, update };
  }

  /* ------------------------------------------------------------------ 01 · class list */
  $('#classList').innerHTML = D.order.map((i) => {
    const c = C[i];
    return `<li class="${c.absent ? 'is-absent' : ''}"><i style="background:${css(c)}"></i><span>${esc(c.name)}</span><small>${c.code} · id ${c.id} → ${i}${c.absent ? ' · absent in B' : ''}</small></li>`;
  }).join('');

  /* ------------------------------------------------------------------ 01 · pixel share */
  const sumA = SHARE.train.reduce((a, b) => a + b, 0);
  const sumB = SHARE.test.reduce((a, b) => a + b, 0);
  const shareRows = () => D.order.map((i) => {
    const a = SHARE.train[i] / sumA, b = SHARE.test[i] / sumB;
    const bTxt = SHARE.test[i] === 0 ? 'absent' : b < 0.001 ? pct(b, 4) : pct(b);
    return {
      key: i, label: C[i].name, a, b: SHARE.test[i] === 0 ? null : b, noteB: 'absent in env B',
      tip: `<b>${esc(C[i].name)}</b>${tipRow('a', 'Env A · train', pct(a, 2))}${tipRow('b', 'Env B · test', bTxt)}${tipRow('', 'Pixels in B', SHARE.test[i].toLocaleString('en-US'))}`
    };
  });
  const share = barsChart($('#chartShare'), {
    rows: shareRows, max: 0.45, ticks: [0, 0.1, 0.2, 0.3, 0.4], fmtTick: (t) => t * 100 + '%',
    fmtVal: (v) => pct(v), label: (r) => r.key === 7 || r.key === 8
  });
  tableView($('#chartShare'), 'Class pixel share', ['Class', 'Env A (train)', 'Env B (test)'],
    D.order.map((i) => [C[i].name, pct(SHARE.train[i] / sumA, 2), SHARE.test[i] ? pct(SHARE.test[i] / sumB, SHARE.test[i] / sumB < 0.001 ? 4 : 2) : 'absent']));

  /* ------------------------------------------------------------------ 02 · architecture */
  const flow = $('#archFlow');
  const detail = $('#archDetail');
  $$('li', flow).forEach((li) => li.insertAdjacentHTML('beforeend', '<i class="flow" aria-hidden="true"></i>'));
  const showArch = (k) => {
    const a = D.arch[k];
    $$('button', flow).forEach((b) => b.setAttribute('aria-selected', String(b.dataset.k === k)));
    detail.innerHTML = `<div class="fade"><h3>${esc(a.t)}</h3><p>${esc(a.p)}</p></div><div class="fade"><dl>${a.k.map(([dt, dd]) => `<div><dt>${esc(dt)}</dt><dd>${esc(dd)}</dd></div>`).join('')}</dl></div>`;
  };
  flow.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) showArch(b.dataset.k); });
  flow.addEventListener('keydown', (e) => {
    if (!['ArrowRight', 'ArrowLeft', 'ArrowDown', 'ArrowUp'].includes(e.key)) return;
    const btns = $$('button', flow);
    const i = btns.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    const n = btns[(i + (e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : btns.length - 1)) % btns.length];
    n.focus(); showArch(n.dataset.k);
  });
  $$('button', flow).forEach((b) => { b.id = 'arch-' + b.dataset.k; b.setAttribute('aria-controls', 'archDetail'); });
  showArch('backbone');

  /* ------------------------------------------------------------------ 03 · scoreboard */
  const board = $('#board tbody');
  const cell = (v, k, dec = 4) => `<div class="cell ${k ? 'is-' + k : ''}"><span class="${v == null ? 'na' : ''}">${fmt(v, dec)}</span><i style="--v:${v || 0}"></i></div>`;
  board.innerHTML = D.milestones.map((m, i) => `
    <tr data-i="${i}">
      <td><button class="ms" type="button" aria-pressed="false" style="text-align:left"><b>${m.label} · ${esc(m.name)}${m.record ? '<span class="flag">Result of record</span>' : ''}${m.negative ? '<span class="flag flag--neg">Negative result</span>' : ''}</b><small>${esc(m.desc)}</small></button></td>
      <td>${cell(m.val, 'a')}</td>
      <td>${cell(m.testPresent, 'b')}</td>
      <td>${cell(m.testAll, '')}</td>
      <td>${cell(m.acc, '')}</td>
    </tr>`).join('');
  board.addEventListener('click', (e) => { const tr = e.target.closest('tr'); if (tr) select(+tr.dataset.i); });

  /* ------------------------------------------------------------------ 03 · per-class */
  const pcRows = () => {
    const m = D.milestones[selected];
    return D.order.map((i) => {
      const a = m.valClass ? m.valClass[i] : null;
      const b = m.testClass[i];
      return {
        key: i, label: C[i].name, a, b,
        noteA: '',
        noteB: C[i].absent ? 'absent in env B' : '',
        tip: `<b>${esc(C[i].name)} · ${m.label}</b>${tipRow('a', 'Val · env A', fmt(a))}${tipRow('b', 'Test · env B', C[i].absent ? 'absent' : fmt(b))}`
      };
    });
  };
  const perClass = barsChart($('#chartClass'), {
    rows: pcRows, max: 1, ticks: [0, 0.25, 0.5, 0.75, 1], fmtTick: (t) => t.toFixed(2), fmtVal: (v) => fmt(v, 2)
  });

  /* ------------------------------------------------------------------ 03 · curves */
  const MS = D.milestones;
  const curvesEl = $('#chartCurves');
  const curveLegend = $('#curveLegend');
  let curveGeom = null;
  function renderCurves() {
    const W = Math.max(280, Math.round(curvesEl.clientWidth));
    const H = W < 520 ? 260 : 320;
    const L = 34, R = 76, T = 10, B = 28;
    const PW = W - L - R, PH = H - T - B;
    const x = (ep) => L + ((ep - 1) / 99) * PW;
    const y = (v) => T + (1 - v / 0.8) * PH;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true" focusable="false">`;
    [0, 0.2, 0.4, 0.6, 0.8].forEach((t) => {
      s += `<line class="${t ? 'grid' : 'axis'}" x1="${L}" x2="${L + PW}" y1="${Math.round(y(t)) + 0.5}" y2="${Math.round(y(t)) + 0.5}"/>`;
      s += `<text class="t-3" x="${L - 8}" y="${y(t) + 4}" text-anchor="end">${t.toFixed(1)}</text>`;
    });
    [1, 25, 50, 75, 100].forEach((ep) => { s += `<text class="t-3" x="${x(ep)}" y="${H - 8}" text-anchor="middle">${ep}</text>`; });
    s += `<text class="t-3" x="${L + PW}" y="${H - 8}" text-anchor="end" dx="${R - 4}">epoch</text>`;
    const order = MS.map((_, i) => i).filter((i) => i !== selected).concat(selected);
    order.forEach((i) => {
      const v = CURVES[MS[i].key].miou;
      const d = v.map((p, j) => `${j ? 'L' : 'M'}${x(j + 1).toFixed(1)},${y(p).toFixed(1)}`).join('');
      s += `<path class="series${i === selected ? ' is-sel' : ''}" pathLength="1" d="${d}"/>`;
    });
    // end labels, nudged only for the M3/M4 pair that ends at the same epoch
    MS.forEach((m, i) => {
      const v = CURVES[m.key].miou;
      const ex = x(v.length), ey = y(v[v.length - 1]);
      const dy = m.key === 'm3' ? -6 : m.key === 'm4' ? 13 : m.key === 'm2' ? 14 : 4;
      s += `<text class="${i === selected ? 't-ink' : 't-3'}" x="${ex + 6}" y="${ey + dy}">${m.label} ${v[v.length - 1].toFixed(3)}</text>`;
    });
    s += `<line class="cross" x1="0" x2="0" y1="${T}" y2="${T + PH}"/>`;
    MS.forEach((m, i) => { s += `<rect class="cdot" data-i="${i}" width="9" height="9" x="-4.5" y="-4.5" style="fill:${i === selected ? 'var(--a)' : 'var(--ink-3)'}"/>`; });
    s += `<rect class="hit" x="${L}" y="${T}" width="${PW}" height="${PH}" style="fill:transparent"/>`;
    s += '</svg>';
    curvesEl.innerHTML = s;
    curveGeom = { x, y, L, PW };
    curveLegend.innerHTML = MS.map((m, i) => `<span><i class="line-key" style="border-color:${i === selected ? 'var(--a)' : 'var(--ink-3)'}"></i>${m.label} · ${esc(m.name)}</span>`).join('');
  }
  curvesEl.addEventListener('pointermove', (e) => {
    if (!curveGeom) return;
    const svg = $('svg', curvesEl);
    const r = svg.getBoundingClientRect();
    const px = e.clientX - r.left;
    const { x, y, L, PW } = curveGeom;
    if (px < L - 4 || px > L + PW + 4) { curvesEl.classList.remove('is-hover'); return hideTip(); }
    const ep = Math.max(1, Math.min(100, Math.round(((px - L) / PW) * 99 + 1)));
    curvesEl.classList.add('is-hover');
    const cross = $('.cross', svg);
    cross.setAttribute('x1', x(ep)); cross.setAttribute('x2', x(ep));
    let html = `<b>Epoch ${ep}</b>`;
    $$('.cdot', svg).forEach((dot) => {
      const i = +dot.dataset.i;
      const v = CURVES[MS[i].key].miou[ep - 1];
      if (v == null) { dot.style.display = 'none'; return; }
      dot.style.display = '';
      dot.setAttribute('transform', `translate(${x(ep)},${y(v)})`);
    });
    MS.forEach((m, i) => {
      const v = CURVES[m.key].miou[ep - 1];
      html += tipRow(i === selected ? 'a' : 'ink-3', `${m.label} · ${m.name}`, v == null ? 'ended' : v.toFixed(4));
    });
    showTip(html, e.clientX, e.clientY);
  });
  curvesEl.addEventListener('pointerleave', () => { curvesEl.classList.remove('is-hover'); hideTip(); });
  renderCurves();
  tableView(curvesEl, 'Validation mIoU per epoch, every 10 epochs', ['Epoch', ...MS.map((m) => m.label)],
    [1, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100].map((ep) => [String(ep), ...MS.map((m) => fmt(CURVES[m.key].miou[ep - 1], 4))]));

  /* ------------------------------------------------------------------ select milestone */
  function select(i) {
    selected = i;
    $$('tr', board).forEach((tr, j) => {
      tr.classList.toggle('is-sel', j === i);
      $('.ms', tr).setAttribute('aria-pressed', String(j === i));
    });
    const m = MS[i];
    $('#pcTitle').textContent = `${m.label} · ${m.name}`;
    $('#pcSub').textContent = m.valClass
      ? 'Validation (env A) against test (env B). Classes ordered by their share of test pixels.'
      : 'M1 kept no per-class validation record; test only. Its evaluation also differs from later milestones.';
    perClass.update();
    tableView($('#chartClass'), `Per-class IoU, ${m.label}`, ['Class', 'Val (env A)', 'Test (env B)'],
      D.order.map((c) => [C[c].name, fmt(m.valClass ? m.valClass[c] : null), C[c].absent ? 'absent' : fmt(m.testClass[c])]));
    const wasIn = curvesEl.classList.contains('is-in');
    renderCurves();
    if (wasIn) $$('.series', curvesEl).forEach((p) => { p.style.transition = 'none'; requestAnimationFrame(() => { p.style.transition = ''; }); });
  }
  select(selected);

  /* ------------------------------------------------------------------ 03 · confusion matrix */
  const cm = $('#cm');
  (() => {
    let s = '<div class="h" aria-hidden="true"></div>';
    D.order.forEach((c) => { s += `<div class="h${C[c].absent ? ' is-abs' : ''}" title="${esc(C[c].name)}">${C[c].code}</div>`; });
    PRESENT.forEach((r, ri) => {
      s += `<div class="r">${esc(C[r].name)}</div>`;
      D.order.forEach((c, ci) => {
        const v = D.confusion[r][c];
        const cls = ['c', r === c ? 'is-diag' : '', v >= 0.7 ? 'is-dark' : '', v === 0 ? 'is-zero' : ''].join(' ');
        s += `<div class="${cls}" style="--v:${v};--d:${((ri * 10 + ci) * 12) / 1000}s" data-r="${r}" data-c="${c}"><span>${v ? v.toFixed(2).replace(/^0/, '') : '·'}</span></div>`;
      });
    });
    cm.innerHTML = s;
    cm.addEventListener('pointermove', (e) => {
      const d = e.target.closest('.c');
      if (!d) return hideTip();
      const r = +d.dataset.r, c = +d.dataset.c, v = D.confusion[r][c];
      showTip(`<b>${esc(C[r].name)} → ${esc(C[c].name)}</b>${tipRow('', 'Share of GT row', pct(v, 0))}${tipRow('', r === c ? 'Correct' : 'Confused as', esc(C[c].name))}`, e.clientX, e.clientY);
    });
    cm.addEventListener('pointerleave', hideTip);
    tableView(cm, 'M3 test confusion matrix, row-normalised', ['Ground truth', ...D.order.map((c) => C[c].code)],
      PRESENT.map((r) => [C[r].name, ...D.order.map((c) => D.confusion[r][c].toFixed(2))]));
  })();

  /* ------------------------------------------------------------------ 04 · dumbbell */
  const gapEl = $('#chartGap');
  const m3 = MS[2];
  const gapRows = PRESENT.map((i) => ({ i, a: m3.valClass[i], b: m3.testClass[i] })).sort((p, q) => (q.a - q.b) - (p.a - p.b));
  function renderGap() {
    const W = Math.max(280, Math.round(gapEl.clientWidth));
    const narrow = W < 520;
    const LW = narrow ? 92 : 120, R = 62, T = 24, rowH = 38;
    const PW = W - LW - R;
    const H = T + gapRows.length * rowH + 4;
    const x = (v) => LW + PW * v;
    let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true" focusable="false">`;
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      s += `<line class="grid" x1="${Math.round(x(t)) + 0.5}" x2="${Math.round(x(t)) + 0.5}" y1="${T - 6}" y2="${H}"/>`;
      s += `<text class="t-3" x="${x(t)}" y="${T - 11}" text-anchor="middle">${t.toFixed(2)}</text>`;
    });
    s += `<text class="t-3" x="${W}" y="${T - 11}" text-anchor="end">drop</text>`;
    gapRows.forEach((r, k) => {
      const cy = T + k * rowH + rowH / 2;
      const xa = x(r.a), xb = x(r.b), len = Math.abs(xa - xb);
      s += `<g class="row" data-k="${k}"><rect class="hit" x="0" y="${cy - rowH / 2}" width="${W}" height="${rowH}"/>`;
      s += `<text class="lbl" x="0" y="${cy + 4}">${esc(C[r.i].name)}</text>`;
      s += `<line class="gline" x1="${xb}" x2="${xa}" y1="${cy}" y2="${cy}"/>`;
      s += `<line class="gseg" x1="${xa}" x2="${xb}" y1="${cy}" y2="${cy}" style="--len:${len.toFixed(1)}"/>`;
      s += `<rect class="gdot gdot--a" x="${xa - 5}" y="${cy - 5}" width="10" height="10"/>`;
      s += `<rect class="gdot gdot--b" x="${xb - 5}" y="${cy - 5}" width="10" height="10" style="--dx:${(xa - xb).toFixed(1)}px"/>`;
      s += `<text class="t-ink" x="${W}" y="${cy + 4}" text-anchor="end">−${(r.a - r.b).toFixed(3)}</text>`;
      s += '</g>';
    });
    s += '</svg>';
    gapEl.innerHTML = s;
  }
  gapEl.addEventListener('pointermove', (e) => {
    const g = e.target.closest('.row');
    if (!g) return hideTip();
    const r = gapRows[+g.dataset.k];
    showTip(`<b>${esc(C[r.i].name)} · M3</b>${tipRow('a', 'Val · env A', fmt(r.a))}${tipRow('b', 'Test · env B', fmt(r.b, 4))}${tipRow('', 'Kept', pct(r.b / r.a, 1))}`, e.clientX, e.clientY);
  });
  gapEl.addEventListener('pointerleave', hideTip);
  renderGap();
  gapEl.insertAdjacentHTML('afterend', `<p class="foot mono" style="padding:12px 0 0;border:0">Absent from env B, val only: ${D.order.filter((i) => C[i].absent).map((i) => `${C[i].name} ${fmt(m3.valClass[i])}`).join(' · ')}</p>`);

  /* ------------------------------------------------------------------ 06 · M3 → M4 deltas */
  $('#delta').innerHTML = PRESENT.map((i) => {
    const a = MS[2].testClass[i], b = MS[3].testClass[i], d = b - a;
    return `<div class="${d >= 0 ? 'up' : 'down'}"><b>${esc(C[i].name)}</b><span>${d >= 0 ? '+' : '−'}${Math.abs(d).toFixed(3)}</span><small>${fmt(a)} → ${fmt(b)}</small></div>`;
  }).join('');

  /* ------------------------------------------------------------------ pixel probe */
  const PAL = C.map((c) => c.rgb);
  const pixCache = new Map();
  const pixels = (url) => {
    if (pixCache.has(url)) return pixCache.get(url);
    const p = new Promise((res) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        try {
          const cv = document.createElement('canvas');
          cv.width = 960; cv.height = 540;
          const cx = cv.getContext('2d', { willReadFrequently: true });
          cx.drawImage(img, 0, 0, 960, 540);
          res(cx.getImageData(0, 0, 960, 540).data);
        } catch (e) { res(null); }
      };
      img.onerror = () => res(null);
      img.src = url;
    });
    pixCache.set(url, p);
    return p;
  };
  const classAt = (data, px, py) => {
    if (!data) return -1;
    const o = (py * 960 + px) * 4;
    const r = data[o], g = data[o + 1], b = data[o + 2];
    let best = -1, bd = 1e9;
    PAL.forEach((c, i) => {
      const d = (c[0] - r) ** 2 + (c[1] - g) ** 2 + (c[2] - b) ** 2;
      if (d < bd) { bd = d; best = i; }
    });
    return bd < 3 * 48 * 48 ? best : -1;
  };

  function attachProbe(fig, getUrls) {
    const area = $('.compare', fig);
    const probe = $('.probe', area);
    const out = $('.readout', fig);
    const xy = $('.readout__xy', out);
    const [gtCell, prCell] = $$('.readout__cls', out);
    const write = (cellEl, ci) => {
      $('.sw', cellEl).style.background = ci >= 0 ? css(C[ci]) : 'transparent';
      $('b', cellEl).textContent = ci >= 0 ? C[ci].name : '—';
    };
    let data = { gt: null, pr: null };
    let token = 0;
    fig._loadProbe = () => {
      const t = ++token;
      const u = getUrls();
      Promise.all([pixels(u.gt), pixels(u.pr)]).then(([gt, pr]) => { if (t === token) data = { gt, pr }; });
    };
    fig._loadProbe();
    area.addEventListener('pointermove', (e) => {
      const r = area.getBoundingClientRect();
      const fx = (e.clientX - r.left) / r.width, fy = (e.clientY - r.top) / r.height;
      if (fx < 0 || fx >= 1 || fy < 0 || fy >= 1) return;
      probe.style.transform = `translate(${e.clientX - r.left}px, ${e.clientY - r.top}px)`;
      area.classList.add('is-probing');
      const px = Math.floor(fx * 960), py = Math.floor(fy * 540);
      xy.textContent = `x ${String(px).padStart(4, '0')} y ${String(py).padStart(4, '0')}`;
      const g = classAt(data.gt, px, py), p = classAt(data.pr, px, py);
      write(gtCell, g); write(prCell, p);
      out.classList.toggle('is-miss', g >= 0 && p >= 0 && g !== p);
    });
    area.addEventListener('pointerleave', () => area.classList.remove('is-probing'));
  }

  /* ------------------------------------------------------------------ compare slider */
  function attachCompare(area, { auto = false } = {}) {
    const handle = $('.compare__handle', area);
    let pos = 50, dragging = false, touched = false, raf = 0;
    const set = (p) => {
      pos = Math.max(0, Math.min(100, p));
      area.style.setProperty('--pos', pos + '%');
      handle.setAttribute('aria-valuenow', String(Math.round(pos)));
    };
    const fromEvent = (e) => { const r = area.getBoundingClientRect(); return ((e.clientX - r.left) / r.width) * 100; };
    const stop = () => { touched = true; cancelAnimationFrame(raf); };
    area.addEventListener('pointerdown', (e) => {
      if (area.dataset.mode && area.dataset.mode !== 'compare') return;
      stop(); dragging = true;
      area.setPointerCapture(e.pointerId);
      set(fromEvent(e));
    });
    area.addEventListener('pointermove', (e) => { if (dragging) set(fromEvent(e)); });
    const end = () => { dragging = false; };
    area.addEventListener('pointerup', end);
    area.addEventListener('pointercancel', end);
    handle.addEventListener('keydown', (e) => {
      const step = e.shiftKey ? 10 : 2;
      const map = { ArrowLeft: pos - step, ArrowDown: pos - step, ArrowRight: pos + step, ArrowUp: pos + step, Home: 0, End: 100 };
      if (e.key in map) { e.preventDefault(); stop(); set(map[e.key]); }
    });
    set(50);
    if (auto && !RM) {
      // a slow sweep until the visitor touches it, only while visible
      let t0 = 0, visible = false;
      const tick = (now) => {
        if (touched || !visible) return;
        if (!t0) t0 = now;
        set(50 + 26 * Math.sin((now - t0) / 1400));
        raf = requestAnimationFrame(tick);
      };
      new IntersectionObserver(([en]) => {
        visible = en.isIntersecting;
        if (visible && !touched) { t0 = 0; raf = requestAnimationFrame(tick); } else cancelAnimationFrame(raf);
      }).observe(area);
      area.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') stop(); });
      handle.addEventListener('focus', stop);
    }
    return { set };
  }

  /* ------------------------------------------------------------------ hero */
  const hero = $('#heroViewer');
  attachCompare($('.compare', hero), { auto: true });
  attachProbe(hero, () => ({ gt: '/assets/samples/0000060_gt.webp', pr: '/assets/samples/0000060_pr.webp' }));

  /* ------------------------------------------------------------------ 05 · gallery */
  const gal = $('#galViewer');
  const galArea = $('.compare', gal);
  const [imgIn, imgBase, imgTop] = ['.compare__in', '.compare__base', '.compare__top'].map((s) => $(s, galArea));
  const thumbs = $('#thumbs');
  let curSet = 'sample', cur = null;
  const MODES = {
    compare: ['Ground truth', 'Prediction · M3'],
    in: ['Input', ''],
    gt: ['Ground truth', ''],
    pr: ['Prediction · M3', ''],
    overlay: ['Prediction over input', '']
  };
  const url = (s, k) => `/assets/samples/${s.id}_${k}.webp`;
  const showSample = (s) => {
    cur = s;
    imgIn.src = url(s, 'in'); imgIn.alt = `Test image ${s.id}, input`;
    imgBase.src = url(s, 'gt'); imgBase.alt = `Test image ${s.id}, ground truth`;
    imgTop.src = url(s, 'pr'); imgTop.alt = `Test image ${s.id}, M3 prediction`;
    $('#galTitle').textContent = `Test image ${s.id}${s.iou != null ? ` · image mIoU ${s.iou.toFixed(3)}` : ''} · ${s.classes.length} classes present`;
    $$('button', thumbs).forEach((b) => b.setAttribute('aria-selected', String(b.dataset.id === s.id)));
    gal._loadProbe && gal._loadProbe();
  };
  const buildThumbs = () => {
    const list = SAMPLES.filter((s) => s.set === curSet);
    thumbs.innerHTML = list.map((s) => `<button type="button" role="option" aria-selected="false" data-id="${s.id}" aria-label="Test image ${s.id}${s.iou != null ? `, image mIoU ${s.iou.toFixed(3)}` : ''}"><img src="${url(s, 'in')}" width="960" height="540" loading="lazy" alt=""><small>${s.iou != null ? 'IoU ' + s.iou.toFixed(3) : s.id}</small></button>`).join('');
    if (list.length) showSample(list[0]);
  };
  thumbs.addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (b) showSample(SAMPLES.find((s) => s.id === b.dataset.id && s.set === curSet));
  });
  $('#setTabs').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    curSet = b.dataset.set;
    $$('button', $('#setTabs')).forEach((x) => x.setAttribute('aria-selected', String(x === b)));
    buildThumbs();
  });
  const setMode = (mode) => {
    galArea.dataset.mode = mode;
    $$('button', $('#modeTabs')).forEach((x) => x.setAttribute('aria-checked', String(x.dataset.mode === mode)));
    const [l, r] = MODES[mode];
    $('#galLeft').textContent = l;
    $('#galLeft').className = 'tag ' + (mode === 'pr' || mode === 'overlay' ? 'tag--b' : mode === 'in' ? 'tag--n' : '');
    $('#galRight').textContent = r;
    $('#galRight').hidden = !r;
  };
  $('#modeTabs').addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) setMode(b.dataset.mode); });
  attachCompare(galArea);
  buildThumbs();
  attachProbe(gal, () => ({ gt: url(cur, 'gt'), pr: url(cur, 'pr') }));
  setMode('compare');
  $('#miniLegend').innerHTML = D.order.map((i) => `<span class="${C[i].absent ? 'is-absent' : ''}"><i style="background:${css(C[i])}"></i>${esc(C[i].name)}</span>`).join('');

  /* ------------------------------------------------------------------ resize */
  let rz = 0, lastW = innerWidth;
  addEventListener('resize', () => {
    if (innerWidth === lastW) return;
    lastW = innerWidth;
    clearTimeout(rz);
    rz = setTimeout(() => { share.render(); perClass.render(); renderCurves(); renderGap(); }, 120);
  });

  observeReveal();
})();
