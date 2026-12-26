// Search, filters and sorting for the two pages. Every entry is an .dataset-card
// carrying data-<group> for each group of filters in the rail. Without this file
// the datasets are all still on the page.
(function () {
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var all = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var grid = $('#grid'), q = $('#q'), rail = $('#rail'), sort = $('#sort'), filters = $('#filters');
  var cards = all('.dataset-card', grid), what = $('#count').textContent.replace(/^\s*\d+\s*/, '');
  var chosen = {}, text = cards.map(function (c) { return c.textContent.toLowerCase(); });

  function apply() {
    var words = q.value.toLowerCase().split(/\s+/).filter(Boolean), shown = 0, on = 0;
    cards.forEach(function (c, i) {
      var ok = Object.keys(chosen).every(function (g) { return !chosen[g] || c.getAttribute('data-' + g) === chosen[g]; }) &&
        words.every(function (w) { return text[i].indexOf(w) > -1; });
      c.hidden = !ok;
      if (ok) shown++;
    });
    Object.keys(chosen).forEach(function (g) { if (chosen[g]) on++; });
    $('#count').innerHTML = '<strong>' + shown + '</strong>' + (shown === cards.length ? ' ' : ' of ' + cards.length + ' ') + what;
    $('#empty').hidden = shown > 0;
    $('#fcount').hidden = !on; $('#fcount').textContent = on;
    all('.chip', rail).forEach(function (b) {
      b.setAttribute('aria-pressed', String((chosen[b.getAttribute('data-group')] || '') === b.getAttribute('data-value')));
    });
  }
  function clear() { chosen = {}; q.value = ''; apply(); }

  rail.addEventListener('click', function (e) {
    var b = e.target.closest('.chip');
    if (!b) return;
    chosen[b.getAttribute('data-group')] = b.getAttribute('data-value');
    apply();
  });
  q.addEventListener('input', apply);
  $('#reset').addEventListener('click', function () { clear(); q.focus(); });
  filters.addEventListener('click', function () {
    var open = rail.classList.toggle('open');
    filters.setAttribute('aria-expanded', String(open));
  });
  if (sort) sort.addEventListener('change', function () {
    var by = sort.value, list = cards.slice();
    if (by === 'az') list.sort(function (a, b) { return $('h3', a).textContent.localeCompare($('h3', b).textContent); });
    else if (by) list.sort(function (a, b) { return b.getAttribute('data-' + by) - a.getAttribute('data-' + by); });
    list.forEach(function (c) { grid.appendChild(c); });
  });
  document.addEventListener('keydown', function (e) {
    if (e.key === '/' && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) { e.preventDefault(); q.focus(); }
  });

  // An address ending in #<dataset> opens that dataset, or its charts on the cookbook page.
  function open(card, jump) {
    if (card.hidden) clear();
    var d = $('details', card);
    if (d) d.open = true;
    if (jump) card.scrollIntoView();
  }
  function fromHash() {
    var id = decodeURIComponent(location.hash.slice(1));
    if (!id) return;
    var card = cards.filter(function (c) { return c.id === id; })[0];
    if (card) return open(card, true);
    if ($('.chip[data-group="dataset"][data-value="' + CSS.escape(id) + '"]', rail)) { clear(); chosen.dataset = id; apply(); }
  }
  addEventListener('hashchange', fromHash);
  $('#random').addEventListener('click', function () {
    var pool = cards.filter(function (c) { return !c.hidden; }), c = pool[Math.floor(Math.random() * pool.length)];
    if (!c) return;
    cards.forEach(function (o) { var d = $('details', o); if (d) d.open = false; });
    open(c, true);
    $('summary', c).focus({ preventScroll: true });
  });

  document.addEventListener('click', function (e) {
    var b = e.target.closest('.copy');
    if (!b) return;
    var t = b.getAttribute('data-copy') || $('pre', b.closest('details')).textContent;
    navigator.clipboard.writeText(t).then(function () { b.textContent = 'Copied'; }, function () { b.textContent = 'Select and copy'; });
    setTimeout(function () { b.textContent = 'Copy'; }, 1800);
  });
  apply(); fromHash();
})();
