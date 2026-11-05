// Helpers shared by index.html and sequence.html. Loaded before the page scripts.

const AU = 1.495978707e11;
const MJD2000_MS = Date.UTC(2000, 0, 1);

// Colours come from style.css tokens so the plots follow the page theme.
const cssVar = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const theme = () => ({
  surface: cssVar('--surface'), ink: cssVar('--ink'), ink2: cssVar('--ink-2'),
  grid: cssVar('--grid'), accent: cssVar('--accent'), accent2: cssVar('--accent-2'),
  thrust: [cssVar('--thrust-lo'), cssVar('--thrust-mid'), cssVar('--thrust-hi')],
  cat: [cssVar('--cat-1'), cssVar('--cat-2'), cssVar('--cat-3')], catOther: cssVar('--cat-other'),
});

// One formatting policy for the cost axis, whatever its units.
const fmtInt = value => Math.round(value).toLocaleString('en-US');
function fmtCost(value, units) {
  return units === 'm/s' ? `${(value / 1000).toFixed(2)} km/s` : `${fmtInt(value)} ${units}`;
}
const fmtKms = ms => `${(ms / 1000).toFixed(2)} km/s`;

const mjd2000ToDate = mjd => new Date(MJD2000_MS + mjd * 86400e3);
const mjd2000ToYear = mjd => 2000 + mjd / 365.25;
const isoDay = value => (value instanceof Date ? value.toISOString() : String(value || '')).slice(0, 10);

// Apply a 3x3 rotation matrix (rows) to a vector.
const rotate = (M, v) => M.map(row => row[0] * v[0] + row[1] * v[1] + row[2] * v[2]);

async function loadJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

// Fetch a file that publish.py gzipped. Servers that already decode it
// (Content-Encoding: gzip) hand back plain bytes, so check the gzip magic
// number before decompressing.
async function loadGz(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes[0] !== 0x1f || bytes[1] !== 0x8b) return bytes.buffer;
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

// One run's payload (see orbit_planning/sitedata.py): metadata in cloud.json,
// points as gzipped binary columns, trajectory descriptions as gzipped JSON.
// Runs still in the old single-file cloud.json are returned as they are.
async function loadCloud(dir) {
  const cloud = await loadJSON(`${dir}/cloud.json`);
  if (Array.isArray(cloud.points)) return cloud;
  const head = cloud.points_file;
  const [buffer, detail] = await Promise.all([
    loadGz(`${dir}/${head.name}`),
    loadGz(`${dir}/${cloud.detail_file}`).then(b => JSON.parse(new TextDecoder().decode(b))),
  ]);
  const types = { '<f8': Float64Array, '<f4': Float32Array, '<u4': Uint32Array, u1: Uint8Array };
  const cols = {};
  let offset = 0;
  head.columns.forEach(([name, dtype]) => {
    const Type = types[dtype];
    cols[name] = new Type(buffer, offset, head.n);
    offset += Type.BYTES_PER_ELEMENT * head.n;
  });
  const flag = head.flags;
  // Float columns only newer runs carry (remaining mass fractions, arrival v-infinity).
  const extra = ['frac_arrival', 'frac_orbit', 'vinf_arrival'].filter(name => cols[name]);
  const points = new Array(head.n);
  for (let i = 0; i < head.n; i++) {
    const f = cols.flags[i];
    const p = points[i] = {
      id: 'p' + String(cols.index[i]).padStart(5, '0'),
      cost: cols.cost[i], tof_days: cols.tof_days[i], launch_mjd2000: cols.launch_mjd2000[i],
      pareto: !!(f & flag.pareto), polished: !!(f & flag.polished), detail: !!(f & flag.detail),
    };
    extra.forEach(name => { p[name] = cols[name][i]; });
  }
  return { ...cloud, points, detail };
}

function download(name, text) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([text], { type: 'text/plain' }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

// --- remaining mass fraction ------------------------------------------------
// Every plot shows the fraction of the 20 t launch mass left. Chemical runs
// (capture_toggle) show it at the destination's entry interface by default,
// so a non-propulsive capture can be traded against the insertion burn; the
// "subtract orbit insertion" box shows it in the target orbit. DFD runs show
// the fraction in orbit only (their capture spiral is part of the design).
const CAPTURE_KEY = 'kyurem.subtractInsertion';
function subtractInsertion() { try { return localStorage.getItem(CAPTURE_KEY) === '1'; } catch { return false; } }
function setSubtractInsertion(on) { try { localStorage.setItem(CAPTURE_KEY, on ? '1' : '0'); } catch { /* private mode */ } }

// The fraction field a run's points are plotted by, under the current box.
const fractionKey = run => (run.capture_toggle && !subtractInsertion() ? 'frac_arrival' : 'frac_orbit');
const fractionLabel = (run, body = 'Neptune') => (fractionKey(run) === 'frac_arrival'
  ? `Mass left at ${body} entry interface (% of launch)` : `Mass left in ${body} orbit (% of launch)`);
const fmtPct = f => (f == null || !Number.isFinite(f) ? '—' : `${(100 * f).toFixed(1)} %`);

// Runs published before the fractions existed: the in-orbit fraction follows
// from the propellant (cost, kg) and the launch mass; the arrival one does not.
function fillFractions(points, run) {
  const wet = run.wet_mass_kg || 20000;
  points.forEach(p => {
    if (!Number.isFinite(p.frac_orbit) && run.cost_units === 'kg' && Number.isFinite(p.cost)) {
      p.frac_orbit = 1 - p.cost / wet;
    }
  });
}

// Ids of the points no other beats on both the fraction (higher) and time of flight.
function fractionFront(points, key) {
  const ids = new Set();
  let best = -Infinity;
  points.filter(p => Number.isFinite(p[key]))
    .sort((a, b) => a.tof_days - b.tof_days || b[key] - a[key])
    .forEach(p => { if (p[key] > best) { best = p[key]; ids.add(p.id); } });
  return ids;
}

// The "subtract orbit insertion" checkbox; calls onChange after a toggle.
function captureToggle(container, onChange) {
  const label = document.createElement('label');
  label.className = 'toggle';
  label.title = 'Off: mass at the entry interface, before any capture (to trade aerocapture or other ' +
                'non-propulsive capture). On: minus the propellant of the chemical periapsis burn ' +
                'into the target orbit.';
  label.innerHTML = '<input type="checkbox"> subtract orbit-insertion burn';
  const box = label.querySelector('input');
  box.checked = subtractInsertion();
  box.onchange = () => { setSubtractInsertion(box.checked); onChange(); };
  container.appendChild(label);
  return box;
}
