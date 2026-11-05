"""Build and fly an Astrogator mission from a Kyurem plan (STK 13, PySTK).

Runs on the Windows machine with STK 13 and its Python API (``ansys.stk.core``):
install the ``ansys_stk_core-*.whl`` that ships with STK (search the STK
install folder for it) with ``pip install <path to the .whl>``.
It needs only the plan file written by ``orbit_planning/astrogator_plan.py``
(under WSL), not this repository or SPICE.

What it builds, in one scenario:

* an engine model "<engine>" (Constant Thrust and Isp: the plan's thrust, Isp);
* satellite "DFD" with the Astrogator propagator;
* an Initial State: the launcher's C3 = 0 parabola at a 200 km Earth perigee,
  with the plan's dry and fuel mass;
* one Target Sequence per leg: the plan's coasts (Propagate) and finite burns
  (Maneuver, thrust vector fixed in ICRF axes), all on a full-ephemeris
  heliocentric propagator; the leg ends at periapsis about the next body.
  Its Differential Corrector varies the thrust direction of the leg's last
  ``--controls`` burns to put that periapsis where the plan's flyby has it
  (x, y, z relative to the planet, ICRF axes); the last leg targets the
  destination periapsis radius (the target orbit's periapsis).

Usage (Windows, in the Python that has ansys.stk.core)::

    python stk_astrogator.py plan.json                    # build, target every leg, save
    python stk_astrogator.py plan.json --mode nominal     # build and fly the plan without targeting
    python stk_astrogator.py plan.json --mode once        # one pass of the targeters: report the misses
    python stk_astrogator.py plan.json --attach           # use an STK that is already open

The plan file can sit in WSL; Windows sees it as
``\\\\wsl.localhost\\<distro>\\home\\<user>\\...\\plan.json``.

STK object-model names that differ between installs (axes and coordinate
system names, result names) are tried from a short list and the one used is
printed; if none works the script stops and prints what STK offers.
"""
import argparse
import json
import sys
import time
from pathlib import Path

from ansys.stk.core.stkdesktop import STKDesktop
from ansys.stk.core.stkobjects import Component, PropagatorType, STKObjectType
from ansys.stk.core.stkobjects.astrogator import (
    AttitudeControl, ControlManeuver, ElementSetType, EngineConstant, ManeuverType,
    ProfileMode, PropulsionMethod, SegmentType, StateCalcCartesianElem, StateCalcRadOfPeriapsis,
    TargetSequenceAction)

PROPAGATORS = ('Heliocentric', 'Sun Point Mass')   # first one STK has is used
AXES = ('CentralBody/Sun ICRF', 'CentralBody/Earth ICRF', 'CentralBody/Sun Inertial',
        'CentralBody/Earth Inertial')
FRAME = ('CentralBody/{body} ICRF', 'CentralBody/{body} Inertial')


def log(msg):
    """Print immediately."""
    print(msg, flush=True)


def first_that_works(label, options, apply):
    """Call ``apply(option)`` for each option until one does not raise; return it."""
    errors = []
    for option in options:
        try:
            apply(option)
            return option
        except Exception as exc:   # STK raises COM-style errors for unknown names
            errors.append(f"{option}: {exc}")
    raise RuntimeError(f"no {label} worked:\n  " + "\n  ".join(errors))


def component_names(folder):
    """List the component names in an Astrogator component-browser folder."""
    return [folder.item(i).name for i in range(folder.count)]


# ----------------------------------------------------------------- scenario --
def setup_scenario(root, plan, name):
    """Create the scenario, set units and its time period."""
    try:
        root.close_scenario()
    except Exception:
        pass
    root.new_scenario(name)
    units = root.units_preferences
    for dim, unit in (('DateFormat', 'UTCG'), ('DistanceUnit', 'km'), ('TimeUnit', 'sec'),
                      ('MassUnit', 'kg'), ('ForceUnit', 'N')):
        try:
            units.set_current_unit(dim, unit)
        except Exception as exc:
            log(f"  (unit {dim}={unit} not set: {exc})")
    scenario = root.current_scenario
    start = plan['initial_state']['epoch_utcg']
    stop = plan['arrival']['epoch_utcg']
    scenario.set_time_period(start, stop)
    # a year of margin at the end: the flown arrival drifts from the plan's
    try:
        root.execute_command(f'SetAnalysisTimePeriod * "{start}" "+31536000.0"')
    except Exception:
        pass
    return scenario


def make_engine(scenario, sc):
    """Create (or replace) the constant thrust / Isp engine model; return its name."""
    comps = scenario.component_directory.get_components(Component.ASTROGATOR)
    engines = comps.get_folder('Engine Models')
    name = f"Kyurem {sc.get('engine') or 'engine'}"
    if name in component_names(engines):
        engines.remove(name)
    engine = EngineConstant(engines.duplicate_component('Constant Thrust and Isp', name))
    engine.thrust = sc['thrust_n']
    engine.isp = sc['isp_s']
    log(f"engine '{name}': {sc['thrust_n']} N, Isp {sc['isp_s']} s")
    return name


def pick_propagator(scenario):
    """Return the first available propagator of ``PROPAGATORS``."""
    comps = scenario.component_directory.get_components(Component.ASTROGATOR)
    have = component_names(comps.get_folder('Propagators'))
    for name in PROPAGATORS:
        if name in have:
            if name != PROPAGATORS[0]:
                log(f"WARNING: '{PROPAGATORS[0]}' not found; using '{name}' (no planet gravity)")
            return name
    raise RuntimeError(f"none of {PROPAGATORS} in Propagators: {have}")


# --------------------------------------------------------------------- MCS --
def initial_state(mcs, plan):
    """Insert the Initial State: C3 = 0 departure with the plan's masses."""
    st, sc = plan['initial_state'], plan['spacecraft']
    seg = mcs.insert(SegmentType.INITIAL_STATE, 'Launch C3=0', '-')
    used = first_that_works('initial-state coordinate system',
                            [f.format(body=st['central_body']) for f in FRAME],
                            lambda name: setattr(seg, 'coord_system_name', name))
    seg.orbit_epoch = st['epoch_utcg']
    seg.set_element_type(ElementSetType.CARTESIAN)
    el = seg.element
    el.x, el.y, el.z = st['r_km']
    el.vx, el.vy, el.vz = st['v_kms']
    seg.spacecraft_parameters.dry_mass = sc['dry_mass_kg']
    tank = seg.fuel_tank
    tank.maximum_fuel_mass = sc['fuel_mass_kg'] * 1.001
    tank.fuel_mass = sc['fuel_mass_kg']
    log(f"initial state in {used}: {st['epoch_utcg']}, dry {sc['dry_mass_kg']} kg + fuel {sc['fuel_mass_kg']} kg")
    return seg


def coast(parent, name, propagator, seconds):
    """Insert a Propagate segment of a fixed duration."""
    seg = parent.segments.insert(SegmentType.PROPAGATE, name, '-')
    seg.propagator_name = propagator
    seg.enable_max_propagation_time = False
    seg.stopping_conditions['Duration'].properties.trip = seconds
    return seg


def burn(parent, name, propagator, engine, seconds, direction, state):
    """Insert a finite Maneuver along a fixed ICRF direction for ``seconds``."""
    seg = parent.segments.insert(SegmentType.MANEUVER, name, '-')
    seg.set_maneuver_type(ManeuverType.FINITE)
    man = seg.maneuver
    man.set_attitude_control_type(AttitudeControl.THRUST_VECTOR)
    att = man.attitude_control
    if state.get('axes') is None:
        state['axes'] = first_that_works('thrust axes', AXES,
                                         lambda a: setattr(att, 'thrust_axes_name', a))
        log(f"thrust axes: {state['axes']}")
    else:
        att.thrust_axes_name = state['axes']
    att.thrust_vector.assign_xyz(*direction)
    man.set_propulsion_method(PropulsionMethod.ENGINE_MODEL, engine)
    prop = man.propagator
    prop.propagator_name = propagator
    prop.enable_max_propagation_time = False
    prop.stopping_conditions['Duration'].properties.trip = seconds
    return seg


def end_at_periapsis(seg, body, cap_seconds):
    """Make a Propagate segment stop at periapsis about ``body`` (or after ``cap_seconds``)."""
    seg.stopping_conditions['Duration'].properties.trip = cap_seconds
    stop = seg.stopping_conditions.add('Periapsis')
    stop.properties.central_body_name = body


def add_periapsis_xyz(seg, body, state):
    """Add x, y, z relative to ``body`` (ICRF-aligned) as results of ``seg``; return their names."""
    names = []
    for axis in ('X', 'Y', 'Z'):
        calc = StateCalcCartesianElem(seg.results.add(f'Cartesian Elems/{axis}'))
        if state.get(f'frame_{body}') is None:
            state[f'frame_{body}'] = first_that_works(
                f'{body} coordinate system', [f.format(body=body) for f in FRAME],
                lambda name: setattr(calc, 'coord_system_name', name))
            log(f"{body} frame: {state[f'frame_{body}']}")
        else:
            calc.coord_system_name = state[f'frame_{body}']
        names.append(axis)
    return names


def add_periapsis_radius(seg, body):
    """Add the radius of periapsis about ``body`` as a result of ``seg``."""
    calc = StateCalcRadOfPeriapsis(seg.results.add('Keplerian Elems/Radius of Periapsis'))
    calc.central_body_name = body


def configure_targeter(ts, control_segments, end_segment, targets, tol_km, mode):
    """Enable the leg's controls and results in its Differential Corrector.

    Args:
        ts: The leg's Target Sequence.
        control_segments (list[str]): Burn segment names whose thrust vector varies.
        end_segment (str): The segment the results are evaluated at.
        targets (list[tuple[str, float]]): ``(result name, desired km)``.
        tol_km (float): Tolerance on every result.
        mode (str): ``iterate`` or ``once``.

    Returns:
        object: The Differential Corrector profile.
    """
    dc = ts.profiles['Differential Corrector']
    dc.mode = ProfileMode.ITERATE if mode == 'iterate' else ProfileMode.RUN_ONCE
    dc.max_iterations = 60
    n_ctrl = 0
    for i in range(dc.control_parameters.count):
        ctrl = dc.control_parameters.item(i)
        if ctrl.parent_name in control_segments:
            ctrl.enable = True
            ctrl.perturbation = 1e-4
            ctrl.max_step = 0.05
            n_ctrl += 1
    wanted = dict(targets)
    found = []
    for i in range(dc.results.count):
        res = dc.results.item(i)
        if res.parent_name != end_segment:
            continue
        key = next((k for k in wanted if res.name.strip().lower().endswith(k.lower())), None)
        if key is None:
            continue
        res.enable = True
        res.desired_value = wanted[key]
        res.tolerance = tol_km
        found.append(res.name)
    if n_ctrl == 0 or len(found) != len(targets):
        names = [f"{dc.results.item(i).parent_name}/{dc.results.item(i).name}" for i in range(dc.results.count)]
        raise RuntimeError(f"{ts.name}: {n_ctrl} controls, results {found} of {[t[0] for t in targets]}; "
                           f"available results: {names}")
    log(f"  targeter: {n_ctrl} controls on {control_segments}, results {found}")
    return dc


def build_leg(mcs, k, leg, plan, propagator, engine, args, state):
    """Insert one leg as a Target Sequence; return ``(target sequence, profile or None)``."""
    final = k == len(plan['legs']) - 1
    to_body = plan['arrival']['body'] if final else leg['flyby']['body']
    ts = mcs.insert(SegmentType.TARGET_SEQUENCE, leg['name'], '-')
    ts.continue_on_failure = True
    segs = list(leg['segments'])
    if segs[-1]['type'] != 'coast':
        segs.append(dict(type='coast', duration_s=0.0))
    burn_names, last = [], None
    for i, s in enumerate(segs):
        name = f"L{k + 1} {'burn' if s['type'] == 'burn' else 'coast'} {i + 1}"
        if s['type'] == 'burn':
            burn(ts, name, propagator, engine, s['duration_s'], s['direction'], state)
            burn_names.append(name)
        else:
            last = coast(ts, name, propagator, max(s['duration_s'], 1.0))
            last_name = name
    # the leg ends at periapsis about the next body (capped at the plan's coast + 120 d)
    end_at_periapsis(last, to_body, segs[-1]['duration_s'] + 120 * 86400.0)
    if final:
        add_periapsis_radius(last, to_body)
        targets = [('Radius of Periapsis', plan['arrival']['periapsis_radius_km'])]
    else:
        add_periapsis_xyz(last, to_body, state)
        x, y, z = leg['flyby']['periapsis_km']
        targets = [('X', x), ('Y', y), ('Z', z)]
    controls = burn_names[-args.controls:]
    for name in controls:
        seg = ts.segments.item(name)
        for axis in (ControlManeuver.FINITE_CARTESIAN_X, ControlManeuver.FINITE_CARTESIAN_Y,
                     ControlManeuver.FINITE_CARTESIAN_Z):
            seg.enable_control_parameter(axis)
    log(f"{leg['name']}: {len(segs)} segments ({len(burn_names)} burns), ends at {to_body} periapsis")
    dc = None
    if args.mode != 'nominal' and controls:
        dc = configure_targeter(ts, controls, last_name, targets, args.tol_km, args.mode)
        ts.action = TargetSequenceAction.RUN_ACTIVE_PROFILES
    else:
        ts.action = TargetSequenceAction.RUN_NOMINAL_SEQUENCE
    return ts, dc, targets


def report(legs):
    """Print each leg's targeter results."""
    log("\nresults (desired / achieved / difference, km):")
    for ts, dc, targets in legs:
        if dc is None:
            log(f"  {ts.name}: not targeted")
            continue
        for i in range(dc.results.count):
            res = dc.results.item(i)
            if res.enable:
                log(f"  {ts.name:24s} {res.name:22s} {float(res.desired_value):14,.1f} "
                    f"{float(res.current_value):14,.1f} {float(res.difference):12,.1f}")


def main():
    """Build the scenario from the plan, run it, report and save."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('plan', help='plan JSON from orbit_planning/astrogator_plan.py')
    parser.add_argument('--mode', choices=('iterate', 'once', 'nominal'), default='iterate')
    parser.add_argument('--controls', type=int, default=3,
                        help='burns per leg whose thrust direction the targeter varies (the last N)')
    parser.add_argument('--tol-km', type=float, default=100.0, dest='tol_km')
    parser.add_argument('--attach', action='store_true', help='attach to a running STK instead of starting one')
    parser.add_argument('--save', default=None, help='scenario file (.sc) to save; default next to the plan')
    args = parser.parse_args()

    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text())
    if plan.get('format') != 'kyurem-astrogator-plan/1':
        sys.exit(f"{plan_path} is not a Kyurem Astrogator plan")
    src = plan.get('source', {})
    log(f"plan {plan_path.name}: {'-'.join(plan['sequence'])}, {len(plan['legs'])} legs, source {src}")
    bad = [leg['name'] for leg in plan['legs'] if not leg.get('reproduced', True)]
    if bad:
        log(f"WARNING: {', '.join(bad)} could not be reproduced with finite burns when the plan was "
            "made; targeting is unlikely to converge. Building anyway.")

    stk = STKDesktop.attach_to_application() if args.attach else \
        STKDesktop.start_application(visible=True, user_control=True)
    root = stk.root
    name = f"Kyurem_{''.join(l[0] for l in plan['sequence'])}"
    scenario = setup_scenario(root, plan, name)
    engine = make_engine(scenario, plan['spacecraft'])
    propagator = pick_propagator(scenario)
    log(f"propagator: {propagator}")

    sat = scenario.children.new_on_central_body(STKObjectType.SATELLITE, 'DFD', 'Sun')
    sat.set_propagator_type(PropagatorType.ASTROGATOR)
    driver = sat.propagator
    mcs = driver.main_sequence
    mcs.remove_all()
    initial_state(mcs, plan)
    state, legs = {}, []
    for k, leg in enumerate(plan['legs']):
        legs.append(build_leg(mcs, k, leg, plan, propagator, engine, args, state))

    log(f"\nrunning the MCS ({args.mode}); targeting can take a while ...")
    t0 = time.time()
    driver.run_mcs()
    log(f"run finished in {time.time() - t0:.0f} s")
    report(legs)
    if args.mode == 'iterate':
        driver.apply_all_profile_changes()
        log("applied the targeters' corrections to the segments")
    out = Path(args.save) if args.save else plan_path.with_suffix('').with_name(name + '.sc')
    try:
        root.save_scenario_as(str(out))
        log(f"saved {out}")
    except Exception as exc:
        log(f"could not save the scenario ({exc}); save it from STK")


if __name__ == '__main__':
    main()
