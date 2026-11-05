// Index page: one card per published (model, sequence) run, grouped by sequence,
// with one column per model in a fixed order so models line up across rows.

// Known models first, in this order; anything else follows alphabetically.
const MODEL_ORDER = ['chem', 'dfd', 'dfd-1mw', 'nep'];
// Models that priced a different mission (free launch C3, other end orbit);
// hidden until publish.py drops them from index.json.
const RETIRED = ['capture', 'ballistic'];
const modelRank = m => (MODEL_ORDER.includes(m) ? MODEL_ORDER.indexOf(m) : MODEL_ORDER.length);
const liveRuns = runs => runs.filter(run => !RETIRED.includes(run.model));

// Best remaining mass fractions of a run; runs published before the fractions
// existed get the in-orbit one from their cheapest propellant.
function bestFractions(run) {
  const orbit = run.best_frac_orbit ?? (run.wet_mass_kg && run.cost_units === 'kg'
    ? 1 - run.best_cost / run.wet_mass_kg : null);
  const orbitYr = run.best_frac_orbit_tof_years ?? run.best_tof_years;
  return { arrival: run.best_frac_arrival, arrivalYr: run.best_frac_arrival_tof_years, orbit, orbitYr };
}

function cardStats(run) {
  const f = bestFractions(run);
  const yr = v => (v == null ? '' : ` · ${v.toFixed(1)} yr`);
  const orbit = `<div class="stat">most left in orbit: <b>${fmtPct(f.orbit)}</b>${yr(f.orbitYr)}</div>`;
  if (!run.capture_toggle) return orbit;
  return `<div class="stat">most left at entry interface: <b>${fmtPct(f.arrival)}</b>${yr(f.arrivalYr)}</div>` + orbit;
}

loadJSON('data/index.json').then(all => {
  const runs = liveRuns(all);
  const gallery = document.getElementById('gallery');
  if (!runs.length) {
    gallery.innerHTML = '<p class="placeholder">No runs published yet. Run batch.py, then publish.py.</p>';
    return;
  }
  const bySequence = {};
  runs.forEach(run => (bySequence[run.sequence] = bySequence[run.sequence] || []).push(run));
  // Simpler sequences (fewer flybys) first, then alphabetical.
  const order = Object.keys(bySequence).sort((a, b) => a.length - b.length || a.localeCompare(b));

  const models = [...new Set(runs.map(run => run.model))]
    .sort((a, b) => modelRank(a) - modelRank(b) || a.localeCompare(b));
  gallery.style.setProperty('--cols', models.length);

  gallery.innerHTML = '';
  const head = document.createElement('div');
  head.className = 'grid colhead';
  models.forEach(model => {
    const run = runs.find(r => r.model === model);
    const cell = document.createElement('div');
    cell.innerHTML = `<b>${model}</b><span class="counts">${run.counts || run.cost_label}</span>`;
    head.appendChild(cell);
  });
  gallery.appendChild(head);

  order.forEach(sequence => {
    const label = document.createElement('div');
    label.className = 'section-label';
    label.textContent = `${sequence}  ·  ${bySequence[sequence][0].labels.join(' → ')}`;
    gallery.appendChild(label);

    const grid = document.createElement('div');
    grid.className = 'grid';
    models.forEach(model => {
      const run = bySequence[sequence].find(r => r.model === model);
      if (!run) {
        const empty = document.createElement('div');
        empty.className = 'card empty';
        empty.textContent = `no ${model} run for ${sequence}`;
        grid.appendChild(empty);
        return;
      }
      const card = document.createElement('a');
      card.className = 'card';
      card.href = `sequence.html?model=${run.model}&seq=${run.sequence}`;
      card.innerHTML = `
        <div class="model">${run.model}</div>
        <div class="seq">${run.sequence}</div>
        ${cardStats(run)}
        <div class="stat">${fmtInt(run.n_points)} trajectories</div>`;
      grid.appendChild(card);
    });
    gallery.appendChild(grid);
  });
}).catch(error => {
  document.getElementById('gallery').innerHTML =
    `<p class="placeholder">Could not load <code>data/index.json</code> (${error.message}).<br>` +
    'On GitHub Pages this usually means <code>docs/data/</code> was not committed.</p>';
});
