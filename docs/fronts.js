// Index page, "Best by trip time" tab: each model's combined Pareto front over
// every published sequence (docs/data/<model>/fronts.json, built by fronts.py),
// or every model's front on one chart. Plotly loads only when the tab is first
// opened, so the gallery stays light.

const ALL = '*';
const HELP = {
  model: 'Step line: for each trip time, the most mass any sequence leaves (the combined front of ' +
         'this model). Coloured points: the sequences that win the widest time ranges; grey: other ' +
         'sequences\' own fronts. Click a point to open the trajectory.',
  all: 'One step line per model: for each trip time, the most mass that model leaves over every ' +
       'published sequence. Same launch and end orbit for all; chemical shows the entry interface ' +
       'unless the insertion box is ticked. Click a point to open the trajectory.',
};

const fronts = { models: [], loaded: {}, plotlyReady: null, bound: false };

// --- delta-V view and Isp --------------------------------------------------
// A chemical run's raw result is its total delta-V; the published mass fraction
// is that delta-V through the rocket equation at the model's Isp (350 s). The
// "show delta-V" box plots the delta-V itself, dV = Isp_model g0 ln(1 / fraction),
// which no Isp choice changes. The Isp box re-prices the same delta-V as mass
// left at another Isp, fraction' = exp(-dV / (Isp g0)); it applies to impulsive
// (chemical) models only, since a low-thrust trajectory is flown at its own Isp.
const G0 = 9.80665;
const DV_KEY = 'kyurem.showDeltaV', ISP_KEY = 'kyurem.deltaVIsp';
const stored = key => { try { return localStorage.getItem(key); } catch { return null; } };
const store = (key, value) => { try { localStorage.setItem(key, value); } catch { /* private mode */ } };
const showDeltaV = () => stored(DV_KEY) === '1';
function modelIsp(data) {
  const m = /Isp\s*([\d.,]+)\s*s|@\s*([\d.,]+)\s*s/.exec((data && data.counts) || '');
  const isp = m ? parseFloat((m[1] || m[2]).replace(/,/g, '')) : NaN;
  return { isp: Number.isFinite(isp) && isp > 0 ? isp : 350, impulsive: !m || !!m[1] };
}
const ownIsp = data => modelIsp(data).isp;
// The Isp the mass view is priced at: the typed one for a chemical model, else its own.
function ispOf(data) {
  const typed = parseFloat(stored(ISP_KEY));
  return modelIsp(data).impulsive && Number.isFinite(typed) && typed > 0 ? typed : ownIsp(data);
}
// "from 200 km LEO": the chemical model burns at a 200 km perigee of the C3 = 0 escape
// orbit, so starting from a 200 km circular orbit instead adds escape speed minus
// circular speed there to every chemical trajectory. Not applied to low-thrust models
// (they would spiral out, which the runs do not model) or to the mass view (still
// relative to the 20 t at Earth escape).
const LEO_KEY = 'kyurem.fromLeo';
const MU_EARTH = 398600.4418, R_LEO = 6378.0 + 200;                         // km^3/s^2, km
const LEO_DV = (Math.SQRT2 - 1) * Math.sqrt(MU_EARTH / R_LEO);              // km/s, about 3.22
const fromLeo = () => stored(LEO_KEY) === '1';
const leoAdds = data => fromLeo() && modelIsp(data).impulsive;
const dvOf = (f, data) => ownIsp(data) * G0 * Math.log(1 / f) / 1000 + (leoAdds(data) ? LEO_DV : 0);   // km/s
const fracAt = (f, data) => (f > 0 ? Math.pow(f, ownIsp(data) / ispOf(data)) : f);   // from C3 = 0 always
// What a published fraction is plotted as: km/s of delta-V, or percent of launch mass.
const yOf = (f, data) => (showDeltaV() ? dvOf(f, data) : 100 * fracAt(f, data));
const fmtY = (f, data) => (showDeltaV()
  ? (f > 0 && Number.isFinite(f) ? `${dvOf(f, data).toFixed(2)} km/s` : '—') : fmtPct(fracAt(f, data)));

function deltaVControls(holder, onChange) {
  const label = document.createElement('label');
  label.className = 'toggle';
  label.title = 'Plot the total delta-V of each trajectory instead of the mass left. It does not depend on the Isp box.';
  label.innerHTML = '<input type="checkbox"> show delta-V';
  const box = label.querySelector('input');
  box.checked = showDeltaV();
  const ispLabel = document.createElement('label');
  ispLabel.className = 'sub';
  ispLabel.title = 'Isp the chemical delta-V is priced at to get the mass left. Empty: the model\'s own Isp. ' +
                   'DFD models always use their own.';
  ispLabel.innerHTML = ' Isp <input type="text" inputmode="decimal" size="6" id="frontIsp"> s';
  const isp = ispLabel.querySelector('input');
  isp.value = stored(ISP_KEY) || '';
  const leoLabel = document.createElement('label');
  leoLabel.className = 'toggle';
  leoLabel.title = `Count chemical delta-V from a 200 km circular Earth orbit instead of Earth escape (C3 = 0): ` +
                   `adds ${LEO_DV.toFixed(2)} km/s. DFD models and the mass view are unchanged.`;
  leoLabel.innerHTML = '<input type="checkbox"> from 200 km LEO';
  const leo = leoLabel.querySelector('input');
  leo.checked = fromLeo();
  leo.onchange = () => { store(LEO_KEY, leo.checked ? '1' : '0'); onChange(); };
  const sync = () => { ispLabel.hidden = box.checked; leoLabel.hidden = !box.checked; };
  sync();       // Isp prices the mass view only; LEO start shifts the delta-V view only
  box.onchange = () => { store(DV_KEY, box.checked ? '1' : '0'); sync(); onChange(); };
  isp.onchange = () => { store(ISP_KEY, isp.value.trim()); onChange(); };
  holder.append(label, leoLabel, ispLabel);
}
function ispPlaceholder(choice, data) {
  const isp = document.getElementById('frontIsp');
  if (isp) isp.placeholder = choice === ALL ? 'own' : String(ownIsp(data));
}

function showTab(name) {
  document.querySelectorAll('.tabs a').forEach(a => a.classList.toggle('on', a.dataset.tab === name));
  document.querySelectorAll('section[data-panel]').forEach(s => { s.hidden = s.dataset.panel !== name; });
  if (name === 'fronts') openFronts();
}

const currentTab = () => (location.hash === '#fronts' ? 'fronts' : 'runs');
window.addEventListener('hashchange', () => showTab(currentTab()));
showTab(currentTab());

function loadPlotly() {
  if (!fronts.plotlyReady) {
    fronts.plotlyReady = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = 'vendor/plotly.min.js';
      script.onload = resolve;
      script.onerror = () => reject(new Error('could not load vendor/plotly.min.js'));
      document.head.appendChild(script);
    });
  }
  return fronts.plotlyReady;
}

async function openFronts() {
  const plot = document.getElementById('frontPlot');
  try {
    const [runs] = await Promise.all([loadJSON('data/index.json'), loadPlotly()]);
    if (!fronts.bound) {
      fronts.models = [...new Set(liveRuns(runs).map(run => run.model))]
        .sort((a, b) => modelRank(a) - modelRank(b) || a.localeCompare(b));   // gallery.js order
      const select = document.getElementById('frontModel');
      if (fronts.models.length > 1) select.add(new Option('all models', ALL));
      fronts.models.forEach(model => select.add(new Option(model, model)));
      const saved = sessionStorageGet('frontModel');
      if (saved && [ALL, ...fronts.models].includes(saved)) select.value = saved;
      select.onchange = () => { sessionStorageSet('frontModel', select.value); show(select.value); };
      if (liveRuns(runs).some(run => run.capture_toggle)) {
        const holder = document.createElement('span');
        select.closest('label').after(holder);
        captureToggle(holder, () => show(select.value));
      }
      const dvHolder = document.createElement('span');
      select.closest('.controls').querySelector('.spacer').before(dvHolder);
      deltaVControls(dvHolder, () => show(select.value));
      fronts.bound = true;
    }
    await show(document.getElementById('frontModel').value);
  } catch (error) {
    plot.innerHTML = `<p class="placeholder">Could not load the fronts (${error.message}).</p>`;
  }
}

function sessionStorageGet(key) { try { return sessionStorage.getItem(key); } catch { return null; } }
function sessionStorageSet(key, value) { try { sessionStorage.setItem(key, value); } catch { /* private mode */ } }

const years = d => d / 365.25;
const openUrl = (model, seq, id) => `sequence.html?model=${encodeURIComponent(model)}` +
  `&seq=${encodeURIComponent(seq)}&pt=${encodeURIComponent(id)}`;

async function loadFront(model) {
  if (!(model in fronts.loaded)) {
    const data = await loadJSON(`data/${model}/fronts.json`).catch(() => null);
    fronts.loaded[model] = data && normalise(data);
  }
  return fronts.loaded[model];
}

// fronts.json written before the fractions existed (cost-based): derive the
// in-orbit fraction from the propellant; no entry-interface front then.
function normalise(data) {
  const wet = data.wet_mass_kg || 20000;
  data.points.forEach(p => {
    if (p.frac_orbit === undefined && p.cost !== undefined) {
      p.frac_orbit = 1 - p.cost / wet;
      p.best_orbit = !!p.best;
      p.frac_arrival = null;
    }
  });
  return data;
}

// The fraction a model's front is drawn by, and the flag marking its combined front.
function viewOf(data) {
  const key = fractionKey(data);
  return { key, flag: key === 'frac_arrival' ? 'best_arrival' : 'best_orbit' };
}
const shownAs = data => (fractionKey(data) === 'frac_arrival' ? 'at entry interface' : 'in orbit');

// Clear a placeholder message, but never the live chart: Plotly keeps state on
// the element and would "update" a chart whose DOM had been removed.
function preparePlot() {
  const plot = document.getElementById('frontPlot');
  if (plot.querySelector('.placeholder')) plot.innerHTML = '';
  return plot;
}

// Plotly adds .on() to the element on its first plot, so bind after drawing.
function bindClicks(plot) {
  if (!plot.dataset.clickBound) {
    plot.on('plotly_click', event => {
      const [model, seq, id] = event.points[0].customdata || [];
      if (seq) location.href = openUrl(model, seq, id);
    });
    plot.dataset.clickBound = '1';
  }
}

function layoutFor(t, yTitle, extra = {}) {
  const dv = showDeltaV();
  return {
    paper_bgcolor: t.surface, plot_bgcolor: t.surface, font: { color: t.ink2 },
    margin: { l: 70, r: 10, t: 10, b: 50 }, hovermode: 'closest',
    xaxis: { title: 'Time of flight (years)', gridcolor: t.grid, zeroline: false },
    yaxis: { title: yTitle, gridcolor: t.grid, zeroline: false, ticksuffix: dv ? '' : ' %' },
    legend: { orientation: 'h', y: 1.08, x: 0 }, ...extra,
  };
}

async function show(choice) {
  document.getElementById('frontHelp').textContent = (choice === ALL ? HELP.all : HELP.model) +
    (showDeltaV() ? ' Delta-V view: the total delta-V of each trajectory; the least delta-V is the most mass left.' +
                     (fromLeo() ? ` Chemical delta-V counted from a 200 km circular Earth orbit (+${LEO_DV.toFixed(2)} km/s over ` +
                                  'Earth escape); DFD still from Earth escape.' : ' Counted from Earth escape (C3 = 0).')
                   : (ispOf({ counts: 'Isp 350 s' }) !== 350 ? ` Chemical mass re-priced at Isp ${ispOf({ counts: 'Isp 350 s' })} s.` : ''));
  return choice === ALL ? drawAll() : drawFronts(choice);
}

const hoverOf = (model, data, key) => p =>
  `<b>${model}</b> · ${p.seq}<br>${dvOf(p[key], data).toFixed(2)} km/s delta-V${leoAdds(data) ? ' from LEO' : ''}<br>${fmtPct(fracAt(p[key], data))} left ${shownAs(data)} (Isp ${ispOf(data).toLocaleString()} s)<br>${years(p.tof_days).toFixed(2)} yr` +
  (p.vinf_arrival != null ? `<br>arrival v∞ ${p.vinf_arrival.toFixed(2)} km/s` : '');

// Every model's combined front on one chart.
async function drawAll() {
  const t = theme();
  const loaded = (await Promise.all(fronts.models.map(loadFront)))
    .map((data, i) => [fronts.models[i], data]).filter(([, data]) => data);
  const plot = preparePlot();
  ispPlaceholder(ALL);
  const dv = showDeltaV();
  const traces = [], rows = [];
  loaded.forEach(([model, data], i) => {
    const { key, flag } = viewOf(data);
    const best = data.points.filter(p => p[flag] && p[key] != null).sort((a, b) => a.tof_days - b.tof_days);
    if (!best.length) return;
    const color = i < 3 ? t.cat[i] : t.catOther;
    traces.push({
      type: 'scatter', mode: 'lines+markers', name: `${model} (${shownAs(data)})`,
      x: best.map(p => years(p.tof_days)), y: best.map(p => yOf(p[key], data)),
      line: { shape: 'hv', color, width: 2 }, marker: { size: 6, color },
      customdata: best.map(p => [model, p.seq, p.id]), hoverinfo: 'text', text: best.map(hoverOf(model, data, key)),
    });
    const most = best.reduce((a, b) => (b[key] > a[key] ? b : a));
    const fastest = best[0];
    const cell = p => `${fmtY(p[key], data)} · ${years(p.tof_days).toFixed(1)} yr · ` +
                      `<a href="${openUrl(model, p.seq, p.id)}">${p.seq}</a>`;
    rows.push(`<tr><td><span class="swatch" style="background:${color}"></span>${model}</td>
      <td>${shownAs(data)}</td><td class="num">${cell(most)}</td><td class="num">${cell(fastest)}</td></tr>`);
  });
  Plotly.react(plot, traces, layoutFor(t, dv ? 'Delta-V (km/s)' : 'Mass left (% of launch)'), { displayModeBar: false, responsive: true });
  bindClicks(plot);
  document.getElementById('frontNote').textContent = `${traces.length} models`;
  document.getElementById('frontTable').innerHTML =
    `<tr><th>model</th><th>${dv ? 'delta-V' : 'mass left'}</th><th class="num">${dv ? 'least delta-V' : 'most left'}</th><th class="num">fastest</th></tr>${rows.join('')}`;
}

async function drawFronts(model) {
  const plot = document.getElementById('frontPlot');
  const table = document.getElementById('frontTable');
  const data = await loadFront(model);
  const { key, flag } = data ? viewOf(data) : {};
  ispPlaceholder(model, data);
  const dv = showDeltaV();
  const best = data ? data.points.filter(p => p[flag] && p[key] != null).sort((a, b) => a.tof_days - b.tof_days) : [];
  if (!best.length) {
    Plotly.purge(plot);
    plot.innerHTML = `<p class="placeholder">No combined front for <b>${model}</b> ${data ? shownAs(data) : ''} yet:
      republish its runs with <code>python orbit_planning/publish.py</code>.</p>`;
    table.innerHTML = '';
    document.getElementById('frontNote').textContent = '';
    return;
  }
  preparePlot();
  const t = theme();
  const rest = data.points.filter(p => !p[flag] && p[key] != null);

  // Which sequence wins where: contiguous stretches of the step line.
  const spans = [];
  best.forEach((p, i) => {
    const next = best[i + 1];
    const end = next ? next.tof_days : p.tof_days;
    const last = spans[spans.length - 1];
    if (last && last.seq === p.seq) { last.to = end; last.points.push(p); }
    else spans.push({ seq: p.seq, from: p.tof_days, to: end, points: [p] });
  });
  const won = {};
  spans.forEach(s => { won[s.seq] = (won[s.seq] || 0) + Math.max(s.to - s.from, 1); });
  // Colour only the three sequences that win the widest time ranges (the
  // all-pairs-safe slots for a scatter); every other winner is neutral and
  // named by its direct label and in the table, so identity never rests on hue.
  const ranked = Object.keys(won).sort((a, b) => won[b] - won[a]);
  const colorOf = seq => (ranked.indexOf(seq) < 3 ? t.cat[ranked.indexOf(seq)] : t.catOther);
  const hover = hoverOf(model, data, key);

  const traces = [{
    type: 'scattergl', mode: 'markers', name: "other sequences' fronts",
    x: rest.map(p => years(p.tof_days)), y: rest.map(p => yOf(p[key], data)),
    customdata: rest.map(p => [model, p.seq, p.id]), text: rest.map(hover), hoverinfo: 'text',
    marker: { size: 5, color: t.ink2, opacity: 0.22 },
  }, {
    type: 'scatter', mode: 'lines', name: dv ? 'least delta-V by trip time' : 'most left by trip time', line: { shape: 'hv', color: t.ink2, width: 1.5 },
    x: best.map(p => years(p.tof_days)), y: best.map(p => yOf(p[key], data)), hoverinfo: 'skip',
  }];
  const legendOrder = ranked.slice(0, 3);
  if (ranked.length > 3) legendOrder.push('other winners');
  legendOrder.forEach(group => {
    const pts = best.filter(p => (group === 'other winners' ? ranked.indexOf(p.seq) >= 3 : p.seq === group));
    traces.push({
      type: 'scatter', mode: 'markers', name: group,
      x: pts.map(p => years(p.tof_days)), y: pts.map(p => yOf(p[key], data)),
      customdata: pts.map(p => [model, p.seq, p.id]), text: pts.map(hover), hoverinfo: 'text',
      marker: { size: 10, color: group === 'other winners' ? t.catOther : colorOf(group),
                line: { width: 2, color: t.surface } },
    });
  });
  // Direct labels: one per winning stretch (the longest stretches if there are many).
  const labelled = spans.length > 12 ? [...spans].sort((a, b) => (b.to - b.from) - (a.to - a.from)).slice(0, 12) : spans;
  const annotations = labelled.map(s => ({
    x: years(s.points[0].tof_days), y: yOf(s.points[0][key], data), text: s.seq, showarrow: false,
    yshift: 14, xanchor: 'left', font: { size: 11, color: t.ink2 },
  }));

  Plotly.react(plot, traces, layoutFor(t, dv ? `Delta-V${leoAdds(data) ? ' from 200 km LEO' : ' from Earth escape'}, ${shownAs(data)} (km/s)`
                                   : `Mass left ${shownAs(data)} (% of launch)` +
                                     (ispOf(data) !== ownIsp(data) ? ` at Isp ${ispOf(data).toLocaleString()} s` : ''), { annotations }),
               { displayModeBar: false, responsive: true });
  bindClicks(plot);

  document.getElementById('frontNote').textContent =
    `${data.counts ? data.counts + ' · ' : ''}${data.runs.length} sequences · ${best.length} points on the front`;
  const rows = spans.map(s => {
    const most = s.points.reduce((a, b) => (b[key] > a[key] ? b : a));
    const range = s.from === s.to ? `${years(s.from).toFixed(1)} yr`
                                  : `${years(s.from).toFixed(1)}–${years(s.to).toFixed(1)} yr`;
    return `<tr><td><span class="swatch" style="background:${colorOf(s.seq)}"></span>${s.seq}</td>
      <td>${range}</td><td class="num">${fmtY(most[key], data)}</td>
      <td><a href="${openUrl(model, s.seq, most.id)}">open</a></td></tr>`;
  }).join('');
  table.innerHTML = `<tr><th>sequence</th><th>best for trip times</th><th class="num">${dv ? 'least delta-V there' : 'most left there'}</th><th></th></tr>${rows}`;
}
