"""Turn one low-thrust (DFD) trajectory into a plan STK Astrogator can fly.

The plan is a self-contained JSON file that ``scripts/stk_astrogator.py``
reads on the STK machine (it needs neither SPICE nor this repository there).
Everything is in Astrogator's default units and in ICRF/EME2000 axes:

* ``spacecraft``: wet, dry and fuel mass (kg), engine thrust (N) and Isp (s).
* ``initial_state``: an Earth-centred state at launch. The trajectory starts
  at Earth with C3 = 0 (the launcher's 20 t to escape), so the spacecraft is
  put on a parabolic escape orbit at a 200 km perigee, its escape direction
  along the first thrust direction, a few days before thrusting starts.
* ``legs``: per leg, the thrust history as constant-thrust finite burns. Each
  segment of the solution (impulse ``dv`` at the segment midpoint) becomes a
  full-thrust burn along ``dv``, centred on the midpoint, long enough for the
  same delta-v. Flown for real, those burns drift from the impulsive
  solution (by millions of km for months-long burns near the Sun), so each
  leg is then re-aimed: a least-squares shooting fit adjusts every burn's
  direction and length until the leg ends at the solution's position and
  velocity (Sun-only gravity, as the solution), continued from near-impulsive
  burns up to the real thrust so that even legs that start 10^9 km off
  converge.
* per flyby: the target. The periapsis position relative to the planet
  (planet-centred ICRF), rebuilt from the solution's incoming and outgoing
  v-infinity and flyby radius; also its radius, epoch, v-infinity and B-plane
  values for reference.
* ``arrival``: the destination periapsis radius to target (the target orbit's
  periapsis) and the solution's arrival v-infinity.

The report shows, per leg, how far the converted burns missed and how far
the re-aimed ones still miss (normally under a km), and the propellant
difference. What remains for Astrogator is full-ephemeris gravity: planets
pulling during the cruise, Earth's pull at departure, and real flyby
hyperbolae instead of patched conics.

Usage (in the repo environment, e.g. under WSL)::

    # a trajectory saved from the site ("full data (JSON)" export)
    python orbit_planning/astrogator_plan.py dfd_EJSN_p24014.json --out plan.json

    # or straight from raw results: the cheapest feasible point, or one by id
    python orbit_planning/astrogator_plan.py --model dfd --sequence EJSN --out plan.json
    python orbit_planning/astrogator_plan.py --model dfd --sequence EJSN --point p24014 --out plan.json
"""
import argparse
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pykep as pk
from scipy.integrate import solve_ivp

import mission
import paths
import trajectory

G0 = 9.80665
# Seconds TDB - UTC (32.184 s + 37 leap seconds, the count since 2017; leap
# seconds announced later would shift epochs by a few seconds, irrelevant here).
TDB_MINUS_UTC_S = 69.184
DEPARTURE_PERIGEE_ALT_KM = 200.0
LAUNCH_LEAD_DAYS = 2.0       # launch this long before the first burn starts
MIN_BURN_DV_MS = 0.5         # smaller Sims-Flanagan impulses are coasting segments
LETTER_OF = {b['label']: k for k, b in mission.BODIES.items()}


# ------------------------------------------------------------------ helpers --
def utcg(mjd2000):
    """Return an STK UTCG date string for a pykep (TDB) MJD2000 epoch."""
    t = mission.mjd2000_to_datetime(mjd2000) - dt.timedelta(seconds=TDB_MINUS_UTC_S)
    return t.strftime('%d %b %Y %H:%M:%S.') + f"{t.microsecond // 1000:03d}"


def eme(vec):
    """Rotate an ECLIPJ2000 vector into EME2000 (ICRF axes to well under an arcsecond)."""
    return trajectory.ECLIP_TO_EME @ np.asarray(vec, dtype=float)


def unit(vec):
    """Return ``vec`` normalised."""
    vec = np.asarray(vec, dtype=float)
    return vec / np.linalg.norm(vec)


def planet_state(label, mjd2000):
    """Return a planet's heliocentric ECLIPJ2000 position (m) and velocity (m/s)."""
    planet = mission.make_planet(LETTER_OF[label])
    r, v = planet.eph(pk.epoch(float(mjd2000), 'mjd2000'))
    return np.array(r), np.array(v)


def planet_mu(label):
    """Return a planet's GM (m^3/s^2)."""
    return mission.make_planet(LETTER_OF[label]).mu_self


def arc_end(arc):
    """Propagate one published ballistic arc to its end; return ``(r, v)``."""
    r, v = pk.propagate_lagrangian(arc['r_eclip_m'], arc['v_eclip_ms'],
                                   arc['dt_days'] * pk.DAY2SEC, arc['mu'])
    return np.array(r), np.array(v)


def leg_bounds(desc):
    """Return the epochs (MJD2000) where each leg starts and ends.

    Taken from the launch, flyby and arrival epochs (published to 1e-6 day),
    not by adding up ``tof_days`` (published to 1e-3 day).
    """
    return ([desc['launch']['epoch_mjd2000']] + [f['epoch_mjd2000'] for f in desc['flybys']]
            + [desc['arrival']['epoch_mjd2000']])


def leg_arcs(desc):
    """Split the description's arcs by leg (each leg's arcs start inside its span)."""
    bounds = leg_bounds(desc)
    return [[a for a in desc['arcs'] if lo - 1e-4 <= a['epoch_mjd2000'] < hi - 1e-4]
            for lo, hi in zip(bounds[:-1], bounds[1:])]


# --------------------------------------------------------------------- plan --
def leg_burns(leg, span_days, thrust_n, isp_s, m0):
    """Turn one leg's Sims-Flanagan impulses into finite burns.

    Each impulse ``dv`` at a segment midpoint becomes a full-thrust burn along
    ``dv`` centred on that midpoint and long enough to give the same delta-v
    from the mass left at that point (rocket equation).

    Args:
        leg (dict): ``describe()`` leg with ``impulses``.
        span_days (float): The leg's exact duration.
        thrust_n, isp_s (float): Engine.
        m0 (float): Mass at the start of the leg, kg.

    Returns:
        tuple[list[dict], float]: Burns (``center_s`` from the leg start,
        ``duration_s``, ``max_duration_s`` = the segment length, ECLIPJ2000
        unit ``direction``, ``dv_ms``) and the segment length in seconds.
    """
    imps = leg['impulses']
    seg_s = span_days * pk.DAY2SEC / len(imps)
    c = isp_s * G0
    mdot = thrust_n / c
    burns, mass = [], m0
    for j, imp in enumerate(imps):
        dv = np.array(imp['dv_ms'])
        mag = float(np.linalg.norm(dv))
        if mag < MIN_BURN_DV_MS:   # a coasting segment
            continue
        dur = mass * (1.0 - math.exp(-mag / c)) / mdot
        burns.append(dict(center_s=(j + 0.5) * seg_s, duration_s=dur, max_duration_s=seg_s,
                          direction=(dv / mag).tolist(), dv_ms=mag))
        mass -= mdot * dur
    return burns, seg_s


def burn_segments(burns, span_s):
    """Lay burns out as coast / burn segments filling ``span_s`` seconds."""
    segments, cursor = [], 0.0
    for b in sorted(burns, key=lambda b: b['center_s']):
        start = min(max(b['center_s'] - 0.5 * b['duration_s'], cursor), span_s)
        dur = min(b['duration_s'], span_s - start)    # never past the end of the leg
        if start > cursor:
            segments.append(dict(type='coast', duration_s=start - cursor))
        if dur > 0.0:
            segments.append(dict(type='burn', duration_s=dur, direction=list(b['direction']),
                                 center_s=start + 0.5 * dur))
        cursor = start + dur
    if span_s > cursor:
        segments.append(dict(type='coast', duration_s=span_s - cursor))
    return segments


def replay_leg(r0, v0, m0, segments, thrust_n, isp_s):
    """Fly a leg's coast / burn segments under the Sun alone; return the end state.

    Args:
        r0, v0 (array): Heliocentric ECLIPJ2000 start state, m and m/s.
        m0 (float): Start mass, kg.
        segments (list[dict]): ``burn_segments`` output.
        thrust_n, isp_s (float): Engine.

    Returns:
        tuple[np.ndarray, np.ndarray, float]: Final position, velocity and mass.
    """
    mu = pk.MU_SUN
    y = np.concatenate([r0, v0, [m0]])
    mdot = thrust_n / (isp_s * G0)
    for seg in segments:
        if seg['duration_s'] <= 0.0:
            continue
        if seg['type'] == 'coast':
            r, v = pk.propagate_lagrangian(y[:3], y[3:6], seg['duration_s'], mu)
            y = np.concatenate([r, v, [y[6]]])
            continue
        u = np.array(seg['direction'])

        def rhs(_t, s, u=u):
            r = s[:3]
            acc = -mu * r / np.linalg.norm(r) ** 3 + thrust_n / s[6] * u
            return np.concatenate([s[3:6], acc, [-mdot]])
        y = solve_ivp(rhs, (0.0, seg['duration_s']), y, method='DOP853',
                      rtol=1e-10, atol=1e-3).y[:, -1]
    return y[:3], y[3:6], float(y[6])


# Scales of the leg-end match: 1000 km of position weighs like 1 m/s of velocity.
POS_SCALE_M, VEL_SCALE_MS = 1e6, 1.0
# Continuation from near-impulsive burns (each lasting a fraction of its real
# length at proportionally higher thrust) up to the real engine: the first
# stretch, and the smallest step tried when a step does not converge.
STRETCH_START, STRETCH_MIN_STEP = 0.02, 0.005
# A leg whose converted burns already end this close is fitted directly.
DIRECT_FIT_KM = 2e6
CONVERGED_KM, CONVERGED_MS = 1.0, 0.01
STEP_OK_KM, STEP_OK_MS = 1000.0, 1.0       # a continuation step counts as converged


def _fit_burns(r0, v0, m0, burns, span_s, r_target, v_target, thrust_n, isp_s, stretch):
    """One least-squares fit of every burn's direction, length and centre.

    At ``stretch`` < 1 every burn lasts ``stretch`` times its length at
    ``thrust_n / stretch``: the same delta-v and propellant, closer to an
    impulse. Centres may move by half a segment either way and burns may run
    into neighbouring coasts (``burn_segments`` keeps them from overlapping).
    """
    from scipy.optimize import least_squares

    def apply(p):
        out = []
        for i, b in enumerate(burns):
            w, s, c = p[5 * i:5 * i + 3], p[5 * i + 3], p[5 * i + 4]
            out.append(dict(b, direction=unit(np.array(b['direction']) + w).tolist(),
                            duration_s=float(np.clip(b['duration_s'] * (1.0 + s), 0.0, span_s)),
                            center_s=float(np.clip(b['center_s'] + c * b['max_duration_s'], 0.0, span_s))))
        return out

    def shrink(bs):
        return [dict(b, duration_s=b['duration_s'] * stretch) for b in bs]

    def residual(p):
        r, v, _ = replay_leg(r0, v0, m0, burn_segments(shrink(apply(p)), span_s),
                             thrust_n / stretch, isp_s)
        return np.concatenate([(r - r_target) / POS_SCALE_M, (v - v_target) / VEL_SCALE_MS])

    p0 = np.zeros(5 * len(burns))
    lo = np.tile([-2.0, -2.0, -2.0, -0.95, -0.5], len(burns))
    hi = np.tile([2.0, 2.0, 2.0, 3.0, 0.5], len(burns))
    fit = least_squares(residual, p0, bounds=(lo, hi), x_scale=0.05, diff_step=1e-6,
                        xtol=1e-10, ftol=1e-10, gtol=1e-10, max_nfev=60)
    return apply(fit.x), float(np.linalg.norm(fit.fun[:3]) * POS_SCALE_M / 1e3), \
        float(np.linalg.norm(fit.fun[3:]) * VEL_SCALE_MS)


def correct_leg(r0, v0, m0, burns, span_s, r_target, v_target, thrust_n, isp_s):
    """Re-aim and re-time a leg's finite burns so it ends at the solution's state.

    The Sims-Flanagan solution lumps up to months of thrust into one impulse
    per segment; flown as real finite burns that drifts, by up to 10^9 km for
    long burns near the Sun, too far for a direct fit. So the fit is
    continued from near-impulsive burns (each shortened at proportionally
    higher thrust, where the impulsive solution is almost exact) up to the
    real engine, re-fitting every burn's direction, length and centre
    (Sun-only gravity) at each step and halving the step when one fails.

    Returns:
        tuple[list[dict], float, float, bool]: The corrected burns (or, when
        the fit does not converge, the burns as converted), the remaining
        position (km) and velocity (m/s) miss, and whether it converged.
    """
    def miss(bs):
        r, v, _ = replay_leg(r0, v0, m0, burn_segments(bs, span_s), thrust_n, isp_s)
        return float(np.linalg.norm(r - r_target)) / 1e3, float(np.linalg.norm(v - v_target))

    if not burns:
        return (burns, *miss(burns), True)
    args = (r0, v0, m0)
    tail = (span_s, r_target, v_target, thrust_n, isp_s)
    r, _, _ = replay_leg(r0, v0, m0, burn_segments(burns, span_s), thrust_n, isp_s)
    if np.linalg.norm(r - r_target) / 1e3 < DIRECT_FIT_KM:
        fitted, miss_km, dv_ms = _fit_burns(*args, burns, *tail, 1.0)
        if miss_km < CONVERGED_KM and dv_ms < CONVERGED_MS:
            return fitted, miss_km, dv_ms, True
    good, done = burns, 0.0
    step = STRETCH_START
    miss_km = dv_ms = float('inf')
    while done < 1.0 and step >= STRETCH_MIN_STEP:
        stretch = min(1.0, done + step)
        trial, miss_km, dv_ms = _fit_burns(*args, good, *tail, stretch)
        if miss_km < STEP_OK_KM and dv_ms < STEP_OK_MS:
            good, done = trial, stretch
            step *= 2.0
        else:
            step /= 2.0
    if done < 1.0:    # the real engine cannot fly this leg as the solution has it
        return (burns, *miss(burns), False)
    good, miss_km, dv_ms = _fit_burns(*args, good, *tail, 1.0)   # polish at full thrust
    return good, miss_km, dv_ms, miss_km < STEP_OK_KM and dv_ms < STEP_OK_MS


def flyby_target(label, epoch, v_in_helio, v_out_helio, rp_m):
    """Rebuild one flyby hyperbola from the solution's velocities and radius.

    Args:
        label (str): Planet name.
        epoch (float): Flyby epoch, MJD2000.
        v_in_helio, v_out_helio (array): Heliocentric ECLIPJ2000 velocity before
            and after the flyby, m/s.
        rp_m (float): Flyby periapsis radius, m.

    Returns:
        dict: Periapsis position and velocity relative to the planet (km, km/s,
        ICRF/EME2000), radius, v-infinity in and out, turning angle and the one
        the radius implies, and the B-plane (T = S x Z_ICRF) components.
    """
    _, vp = planet_state(label, epoch)
    vin, vout = v_in_helio - vp, v_out_helio - vp
    mu = planet_mu(label)
    vinf = 0.5 * (np.linalg.norm(vin) + np.linalg.norm(vout))
    turn = math.degrees(math.acos(np.clip(np.dot(unit(vin), unit(vout)), -1.0, 1.0)))
    implied = math.degrees(2.0 * math.asin(1.0 / (1.0 + rp_m * vinf ** 2 / mu)))
    r_hat = -unit(unit(vout) - unit(vin))           # periapsis points away from the bend
    v_hat = unit(unit(vin) + unit(vout))
    rp_vec = eme(rp_m * r_hat)
    vp_vec = eme(math.sqrt(vinf ** 2 + 2.0 * mu / rp_m) * v_hat)
    s_hat = unit(eme(vin))
    t_hat = unit(np.cross(s_hat, [0.0, 0.0, 1.0]))
    r_ax = np.cross(s_hat, t_hat)
    out_perp = eme(unit(vout)) - np.dot(eme(unit(vout)), s_hat) * s_hat
    b_mag = rp_m * math.sqrt(1.0 + 2.0 * mu / (rp_m * vinf ** 2))
    b_vec = -b_mag * unit(out_perp)
    return dict(body=label, epoch_mjd2000=epoch, epoch_utcg=utcg(epoch),
                periapsis_km=(rp_vec / 1e3).tolist(), periapsis_velocity_kms=(vp_vec / 1e3).tolist(),
                periapsis_radius_km=rp_m / 1e3,
                vinf_in_kms=float(np.linalg.norm(vin)) / 1e3, vinf_out_kms=float(np.linalg.norm(vout)) / 1e3,
                turn_deg=turn, turn_implied_by_radius_deg=implied,
                b_dot_t_km=float(np.dot(b_vec, t_hat)) / 1e3, b_dot_r_km=float(np.dot(b_vec, r_ax)) / 1e3)


def departure_state(first_burn, launch_mjd2000):
    """Earth-centred parabolic (C3 = 0) state at a 200 km perigee, escaping along the first burn.

    Args:
        first_burn (dict): The first burn segment (``direction`` in ICRF axes).
        launch_mjd2000 (float): Launch epoch.

    Returns:
        dict: ``central_body``, ``epoch_utcg``, ``r_km`` and ``v_kms`` (ICRF axes).
    """
    mu = pk.MU_EARTH
    rp = mission.BODIES['E']['radius'] + DEPARTURE_PERIGEE_ALT_KM * 1e3
    u = unit(first_burn['direction'])
    r_hat = -u                                       # a parabola leaves opposite its perigee
    _, v_earth = planet_state('Earth', launch_mjd2000)
    w = unit(eme(v_earth))
    v_hat = w - np.dot(w, r_hat) * r_hat
    v_hat = unit(v_hat if np.linalg.norm(v_hat) > 1e-6 else np.cross(r_hat, [0.0, 0.0, 1.0]))
    return dict(central_body='Earth', epoch_mjd2000=launch_mjd2000, epoch_utcg=utcg(launch_mjd2000),
                r_km=(rp * r_hat / 1e3).tolist(), v_kms=(math.sqrt(2.0 * mu / rp) * v_hat / 1e3).tolist(),
                perigee_altitude_km=DEPARTURE_PERIGEE_ALT_KM,
                note='C3 = 0 parabola; escape direction along the first thrust direction')


def build_plan(desc, source):
    """Build the Astrogator plan of one low-thrust trajectory description.

    Args:
        desc (dict): ``trajectory.describe()`` output of a low-thrust model.
        source (dict): Provenance recorded in the plan.

    Returns:
        tuple[dict, list[str]]: The plan and the check report lines.
    """
    if 'lowthrust' not in desc:
        raise ValueError("not a low-thrust trajectory: the plan is for the dfd models")
    lt, sc = desc['lowthrust'], desc['lowthrust']['spacecraft']
    thrust, isp = sc['thrust_n'], sc['isp_s']
    wet, dry = lt['wet_mass_kg'], sc['min_final_mass_kg']
    labels = [desc['legs'][0]['from']] + [leg['to'] for leg in desc['legs']]
    arcs_by_leg = leg_arcs(desc)
    bounds = leg_bounds(desc)
    report, legs = [], []
    mass = wet
    for k, (leg, arcs) in enumerate(zip(desc['legs'], arcs_by_leg)):
        t_leg, t_next = bounds[k], bounds[k + 1]
        span_s = (t_next - t_leg) * pk.DAY2SEC
        burns, _ = leg_burns(leg, t_next - t_leg, thrust, isp, mass)
        r0, v0 = np.array(arcs[0]['r_eclip_m']), np.array(arcs[0]['v_eclip_ms'])
        r_sol, v_sol = arc_end(arcs[-1])
        r_raw, v_raw, _ = replay_leg(r0, v0, mass, burn_segments(burns, span_s), thrust, isp)
        raw_km = float(np.linalg.norm(r_raw - r_sol)) / 1e3
        burns, miss_km, dv_miss, ok = correct_leg(r0, v0, mass, burns, span_s, r_sol, v_sol, thrust, isp)
        segments = burn_segments(burns, span_s)
        _, _, m_end = replay_leg(r0, v0, mass, segments, thrust, isp)
        burn_s = sum(b['duration_s'] for b in burns)
        seg_days = (t_next - t_leg) / len(leg['impulses'])
        if ok:
            report.append(f"leg {k + 1} {leg['from']} -> {leg['to']}: {len(burns)} burns, {burn_s / 86400:.0f} d "
                          f"thrusting; finite burns as converted miss the solution's end by {raw_km:,.0f} km, "
                          f"after re-aiming {miss_km:,.1f} km / {dv_miss:.2f} m/s; mass {m_end:,.0f} kg "
                          f"(solution {lt['leg_end_mass_kg'][k]:,.0f})")
        else:
            report.append(f"leg {k + 1} {leg['from']} -> {leg['to']}: NOT REPRODUCIBLE with finite burns: "
                          f"the solution's {seg_days:.0f}-day segments lump too much thrust into one impulse "
                          f"(converted burns miss by {raw_km:,.0f} km and re-aiming does not converge). "
                          f"Pick another trajectory; this leg is written as converted, unreliable.")
        for seg in segments:
            if seg['type'] == 'burn':
                seg['center_mjd2000'] = t_leg + seg.pop('center_s') / pk.DAY2SEC
                seg['direction'] = eme(seg['direction']).tolist()
        entry = dict(name=f"Leg {k + 1} {leg['from']}-{leg['to']}", from_body=leg['from'], to_body=leg['to'],
                     start_mjd2000=t_leg, start_utcg=utcg(t_leg), tof_days=t_next - t_leg,
                     segments=segments, end_mass_kg=m_end, reproduced=ok,
                     replay_miss_km=miss_km, replay_dv_miss_ms=dv_miss)
        if k + 1 < len(desc['legs']):
            v_next = np.array(arcs_by_leg[k + 1][0]['v_eclip_ms'])
            fb = desc['flybys'][k]
            target = flyby_target(leg['to'], t_next, v_sol, v_next, fb['rp_m'])
            entry['flyby'] = target
            report.append(f"  flyby {leg['to']}: rp {target['periapsis_radius_km']:,.0f} km, v-inf "
                          f"{target['vinf_in_kms']:.3f} in / {target['vinf_out_kms']:.3f} out km/s, turn "
                          f"{target['turn_deg']:.3f} deg (radius implies {target['turn_implied_by_radius_deg']:.3f})")
        legs.append(entry)
        mass = m_end

    first_burn = next(s for s in legs[0]['segments'] if s['type'] == 'burn')
    burn_start = first_burn['center_mjd2000'] - 0.5 * first_burn['duration_s'] / pk.DAY2SEC
    launch = burn_start - LAUNCH_LEAD_DAYS
    # leg 1 in Astrogator starts at launch: drop the solution's coast before the
    # first burn (the solution sits at Earth's centre then) and coast the lead days
    segs0 = legs[0]['segments']
    while segs0 and segs0[0]['type'] == 'coast':
        segs0.pop(0)
    segs0.insert(0, dict(type='coast', duration_s=LAUNCH_LEAD_DAYS * pk.DAY2SEC))
    legs[0]['start_mjd2000'], legs[0]['start_utcg'] = launch, utcg(launch)

    arrival = desc['arrival']
    dest_label = labels[-1]
    plan = dict(
        format='kyurem-astrogator-plan/1',
        source=source,
        units=dict(distance='km', velocity='km/s', time='s', mass='kg', thrust='N', isp='s',
                   epochs='UTCG strings (TDB - 69.184 s); *_mjd2000 fields are pykep TDB',
                   axes='ICRF / EME2000 for every vector'),
        spacecraft=dict(wet_mass_kg=wet, dry_mass_kg=dry, fuel_mass_kg=wet - dry,
                        thrust_n=thrust, isp_s=isp, engine=sc.get('engine')),
        sequence=labels,
        initial_state=departure_state(first_burn, launch),
        legs=legs,
        arrival=dict(body=dest_label, epoch_utcg=utcg(arrival['epoch_mjd2000']),
                     periapsis_radius_km=arrival['orbit_periapsis_km'],
                     target_orbit_apoapsis_km=arrival['orbit_apoapsis_km'],
                     vinf_kms=arrival['vinf_ms'] / 1e3,
                     note='the low-thrust capture spiral is not part of the plan; '
                          f"the solution spends {arrival.get('capture_spiral_days', 0):.0f} d and "
                          f"{arrival.get('capture_dv_ms', 0):.0f} m/s on it"),
        solution=dict(propagation='Sun-only Sims-Flanagan with patched-conic flybys',
                      propellant_kg=lt['propellant_kg'], final_mass_kg=lt['final_mass_kg'],
                      tof_days=desc['totals']['tof_days']),
    )
    return plan, report


def load_description(args):
    """Return ``(description, source)`` from a site JSON export or from raw results."""
    if args.json:
        desc = json.loads(Path(args.json).read_text())
        return desc, dict(file=str(args.json))
    raw = json.loads(paths.results_path(args.model, args.sequence, 'pareto.json').read_text())
    points = list(enumerate(raw['points']))
    if args.point:
        idx = int(args.point.lstrip('p'))
        chosen = points[idx][1]
    else:
        feasible = [(i, p) for i, p in points if p.get('feasible', True)]
        idx, chosen = min(feasible, key=lambda ip: ip[1]['cost'])
    desc = trajectory.describe(args.model, args.sequence, chosen['x'])
    return desc, dict(model=args.model, sequence=args.sequence, point=f"p{idx:05d}",
                      cost=chosen['cost'], tof_days=chosen['tof_days'])


def main():
    """Write the plan and print the checks."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('json', nargs='?', help='a trajectory JSON exported from the site')
    parser.add_argument('--model', default='dfd')
    parser.add_argument('--sequence', help='with --model: read results/<model>/<sequence>/pareto.json')
    parser.add_argument('--point', help='point id (p00042); default: the cheapest feasible point')
    parser.add_argument('--out', default='astrogator_plan.json')
    args = parser.parse_args()
    if not args.json and not args.sequence:
        parser.error('give a site JSON export or --sequence')
    desc, source = load_description(args)
    plan, report = build_plan(desc, source)
    print('\n'.join(report))
    bad = [leg['name'] for leg in plan['legs'] if not leg['reproduced']]
    if bad:
        print(f"WARNING: {', '.join(bad)} could not be reproduced with finite burns; "
              "Astrogator will not close this plan. Choose another point (the report says why).")
    worst = max(leg['replay_miss_km'] for leg in plan['legs'])
    print(f"worst leg-end miss after re-aiming: {worst:,.1f} km (Sun-only); "
          f"final mass {plan['legs'][-1]['end_mass_kg']:,.0f} kg before the capture spiral "
          f"(solution {desc['lowthrust']['arrival_mass_kg']:,.0f})")
    Path(args.out).write_text(json.dumps(plan, indent=1))
    n_seg = sum(len(leg['segments']) for leg in plan['legs'])
    print(f"wrote {args.out}: {len(plan['legs'])} legs, {n_seg} segments, launch "
          f"{plan['initial_state']['epoch_utcg']}")


if __name__ == '__main__':
    main()
