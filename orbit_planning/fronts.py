"""Build each model's combined front of remaining mass fraction across every sequence.

For one model, every published run's points are pooled and, for each
remaining mass fraction, the points no other sequence beats on both
fraction (higher) and time of flight (shorter) are flagged: for every trip
time, the most mass any sequence delivers. Two fractions, both of the 20 t
launch mass: ``frac_arrival`` (at the destination's entry interface, before
capture) and ``frac_orbit`` (in the target orbit). The site's "Best by trip
time" tab plots them from ``docs/data/<model>/fronts.json``.

It reads only the published runs under ``docs/data`` (via ``sitedata``), not
``results/``, and needs no SPICE kernels, so it runs anywhere::

    python orbit_planning/fronts.py              # every model in index.json
    python orbit_planning/fronts.py --models dfd

``publish.py`` runs it at the end of every publish.
"""
import argparse
import json
import math

import paths
import sitedata

# Background (non-winning) front points kept per run and fraction: enough to
# show each sequence's front shape without shipping thousands of points.
BACKGROUND_PER_RUN = 150
KEYS = ('frac_arrival', 'frac_orbit')


def front(points, key):
    """Return the points no other beats on both ``key`` (higher) and time of flight."""
    out, best = [], -math.inf
    for p in sorted((p for p in points if math.isfinite(p.get(key, math.nan))),
                    key=lambda p: (p['tof_days'], -p[key])):
        if p[key] > best:
            best = p[key]
            out.append(p)
    return out


def _thin(points, keep):
    """Keep at most ``keep`` points, evenly spread over time of flight."""
    if len(points) <= keep:
        return points
    points = sorted(points, key=lambda p: p['tof_days'])
    step = (len(points) - 1) / (keep - 1)
    return [points[round(k * step)] for k in range(keep)]


def build_model(model, runs):
    """Write ``docs/data/<model>/fronts.json`` from the model's published clouds.

    Args:
        model (str): Model name.
        runs (list[dict]): The model's ``index.json`` entries.

    Returns:
        dict or None: Summary (``model``, ``n_runs``, ``n_points``, ``n_best``
        per fraction, ``winners``), or ``None`` if no run had fractions.
    """
    kept, used, best = {}, [], {k: set() for k in KEYS}
    pooled = {k: [] for k in KEYS}
    for run in runs:
        cloud_path = paths.DOCS_DIR / run['path']
        if not cloud_path.is_file():
            continue
        _meta, points, _detail = sitedata.read_run(cloud_path.parent)
        wet = run.get('wet_mass_kg') or 20000.0
        records = []
        for p in points:
            rec = dict(seq=run['sequence'], id=p['id'], tof_days=p['tof_days'],
                       launch_mjd2000=p['launch_mjd2000'],
                       **{k: p.get(k, math.nan) for k in (*KEYS, 'vinf_arrival')})
            # runs published before the fractions existed: the in-orbit one
            # follows from the propellant, the entry-interface one does not
            if not math.isfinite(rec['frac_orbit']) and run.get('cost_units') == 'kg':
                rec['frac_orbit'] = 1.0 - p['cost'] / wet
            records.append(rec)
        per_run = {k: front(records, k) for k in KEYS}
        if not any(per_run.values()):
            continue
        used.append(dict(sequence=run['sequence'], labels=run['labels'],
                         n_front={k: len(v) for k, v in per_run.items()}))
        for k, pts in per_run.items():
            pooled[k] += pts
            for p in _thin(pts, BACKGROUND_PER_RUN):
                kept[(p['seq'], p['id'])] = p
    if not used:
        return None
    for k in KEYS:
        for p in front(pooled[k], k):
            best[k].add((p['seq'], p['id']))
            kept[(p['seq'], p['id'])] = p
    out_points = []
    for key, p in kept.items():
        rec = dict(p, tof_days=round(p['tof_days'], 3), launch_mjd2000=round(p['launch_mjd2000'], 4),
                   **{f"best_{k.split('_')[1]}": key in best[k] for k in KEYS})
        for k in (*KEYS, 'vinf_arrival'):
            rec[k] = round(p[k], 5) if math.isfinite(p[k]) else None
        out_points.append(rec)
    first = runs[0]
    out = dict(model=model, counts=first.get('counts'), capture_toggle=first.get('capture_toggle', False),
               wet_mass_kg=first.get('wet_mass_kg'), runs=used, points=out_points)
    target = paths.DOCS_DATA_DIR / model / 'fronts.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, separators=(',', ':')))
    winners = sorted({seq for seq, _ in best['frac_orbit']})
    return dict(model=model, n_runs=len(used), n_points=len(out_points),
                n_best={k: len(v) for k, v in best.items()}, winners=winners)


def build_all(models=None, log=print):
    """Build ``fronts.json`` for every model in ``docs/data/index.json``.

    Args:
        models (list[str], optional): Only these models. Defaults to None (all).
        log (Callable[[str], None], optional): Printer. Defaults to print.

    Returns:
        list[dict]: One ``build_model`` summary per model built.
    """
    index_path = paths.DOCS_DATA_DIR / 'index.json'
    if not index_path.is_file():
        log(f"no {index_path}; run publish.py first")
        return []
    by_model = {}
    for run in json.loads(index_path.read_text()):
        by_model.setdefault(run['model'], []).append(run)
    summaries = []
    for model, runs in sorted(by_model.items()):
        if models and model not in models:
            continue
        summary = build_model(model, runs)
        if summary is None:
            log(f"fronts {model}: no mass fractions (republish its runs with publish.py)")
            continue
        summaries.append(summary)
        log(f"fronts {model}: {summary['n_runs']} sequences, {summary['n_best']['frac_orbit']} points on "
            f"the combined in-orbit front, won by {', '.join(summary['winners'])}")
    return summaries


def main():
    """Rebuild the combined fronts from the published clouds."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--models', default=None, help='comma list; default: every published model')
    args = parser.parse_args()
    build_all(paths.csv_list(args.models) if args.models else None)


if __name__ == '__main__':
    main()
