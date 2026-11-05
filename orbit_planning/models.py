"""Define the propulsion and objective models behind the shared search pipeline.

A ``Model`` holds everything model-specific: how to build its pykep UDP,
decode a decision vector and read the headline cost, plus the provenance
stamped into ``results/<model>/<sequence>/``.

Every published model flies the same mission and is priced the same way:
20 t delivered to Earth escape (C3 = 0), ending in the destination's
``target_orbit``; the cost is the propellant (kg) burned on the way.

* ``chem``: chemical, Isp 350 s. pykep's ``mga_1dsm`` trajectory (one
  deep-space maneuver per leg, unpowered flybys); propellant for a perigee
  departure burn, the deep-space maneuvers and one periapsis insertion burn.
* ``dfd`` / ``dfd-1mw``: Direct Fusion Drive, continuous thrust. A
  Sims-Flanagan gravity-assist problem (``lowthrust.MgaLowThrust``);
  propellant for the cruise thrust and a low-thrust capture spiral.
* ``nep``: a constrained Sims-Flanagan ``mga_lt_nep`` kept as a GMAT seed; it
  has no decoder and is not published.

Constrained models (``nep``, ``dfd``) are searched in two forms: the global
archipelago sees the constraints folded into a penalty, and the local polish
(``search.polish``) sees the true constrained problem.

For every model ``x[0]`` is the launch epoch in MJD2000, the only gene code
outside this module may read; every other gene is reached through
``Model.decode``.
"""
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import pygmo as pg
import pykep as pk

import lowthrust
import mission
import paths

# Decision-vector contract. For every model x[0] is the launch epoch in
# MJD2000 (both pykep UDPs put t0 first); that is the only gene any code
# outside this module may read. Everything else is model-private and reached
# through ``Model.decode``:
#   chem      (mga_1dsm) [t0, u, v, vinf, eta1, a1] + [beta, rp/rP, eta, a] per further
#             leg + [T]; two ballistic arcs per leg (coast to the DSM, then the
#             Lambert arc).
#   dfd       [t0, T, a1 .. an, ...]; see lowthrust.py (Layout) for the rest.


class SafeUDP:
    """Wrap a pykep UDP so a failed fitness evaluation returns a penalty vector.

    Global samplers and COBYLA probe vectors beyond kernel coverage or valid
    conics; the penalty keeps one such query from ending the run.
    """

    # Far above any real cost (m/s or kg) yet small enough that pygmo's
    # penalty methods do not overflow when they combine it.
    PENALTY = 1e6

    def __init__(self, udp):
        """Wrap a pykep UDP and cache its dimensions and bounds."""
        self._udp = udp
        prob = pg.problem(udp)
        self._nobj, self._nec, self._nic = prob.get_nobj(), prob.get_nec(), prob.get_nic()
        self._bounds = prob.get_bounds()

    def fitness(self, x):
        """Return the wrapped fitness, or a uniform ``PENALTY`` vector on any failure."""
        try:
            f = self._udp.fitness(x)
            if any(v != v or abs(v) == float('inf') for v in f):
                raise ValueError('non-finite fitness')
            return f
        except Exception:
            return [self.PENALTY] * (self._nobj + self._nec + self._nic)

    def get_bounds(self):
        """Return the bounds of the wrapped problem."""
        return self._bounds

    def gradient(self, x):
        """Return a central-difference gradient of the full fitness vector.

        Only gradient-based local solvers (``slsqp``) call this; the pykep
        problems expose no analytic gradient. The step is relative to each
        gene, so epochs (~1e4 days) and throttles (~1) are both resolved.
        """
        return pg.estimate_gradient(self.fitness, x, dx=1e-7)

    def get_name(self):
        """Return the wrapped problem's name, when it has one."""
        return getattr(self._udp, 'get_name', lambda: type(self._udp).__name__)()

    def get_nobj(self):
        """Return the number of objectives of the wrapped problem."""
        return self._nobj

    def get_nec(self):
        """Return the number of equality constraints of the wrapped problem."""
        return self._nec

    def get_nic(self):
        """Return the number of inequality constraints of the wrapped problem."""
        return self._nic


@dataclass(frozen=True)
class Decoded:
    """Hold a decision vector decoded into model-neutral terms.

    Args:
        leg_tof_days (list[float]): Time of flight of each leg, in days.
        leg_dsm_ms (list[float]): Deep-space maneuver of each leg, in m/s; empty
            when the model has none.
        flyby_mismatch_ms (list[float]): Velocity change per flyby that a burn
            must supply, in m/s; empty when the model's flybys are consistent by
            construction.
        lamberts (list[pykep.lambert_problem]): Lambert solution of each leg.
        arc_states (list[tuple]): ``(r, v)`` at the start of each ballistic arc,
            heliocentric ECLIPJ2000, in m and m/s.
        arc_epochs (list[float]): MJD2000 epoch of each arc start.
        capture_dv_ms (Optional[float]): Insertion burn at the destination in
            m/s, or ``None`` for a flyby arrival.
        flyby_rp_radii (list[float], optional): Periapsis of each flyby in planet
            radii, when the model has it as a gene. Defaults to None.
        flyby_beta_rad (list[float], optional): Plane rotation angle of each
            flyby in radians, when the model has it as a gene. Defaults to None.
        vinf_dep_vec, vinf_arr_vec (list[float], optional): Departure and
            arrival v-infinity vectors, when the model has them directly.
        lowthrust (dict, optional): Low-thrust masses, capture and impulses.
        chemical (dict, optional): Chemical burns, masses and Isp.
    """
    leg_tof_days: list
    leg_dsm_ms: list
    flyby_mismatch_ms: list
    lamberts: list
    arc_states: list
    arc_epochs: list
    capture_dv_ms: Optional[float]
    flyby_rp_radii: Optional[list] = None
    flyby_beta_rad: Optional[list] = None
    vinf_dep_vec: Optional[list] = None
    vinf_arr_vec: Optional[list] = None
    lowthrust: Optional[dict] = None
    chemical: Optional[dict] = None


@dataclass(frozen=True)
class Model:
    """Describe one propulsion and objective model.

    Args:
        name (str): CLI name for ``--model`` and the results directory.
        label (str): Plain-language name of the cost axis.
        counts (str): What the cost includes, in one short line (site column
            header).
        units (str): Units of the cost axis.
        blurb (str): One-line description shown on the site.
        objective (dict): Provenance recorded into every result file.
        build (Callable[[mission.Setup, bool], object]): Builds the pykep UDP
            from a ``Setup`` and a multi-objective flag.
        decode (Callable[[object, Sequence[float]], Decoded], optional): Decodes
            ``(udp, x)``; ``None`` marks the model as not decodable, so
            ``publish.py`` skips it and ``trajectory.describe`` refuses it.
            Defaults to None.
        cost_of (Callable[[Sequence[float]], float], optional): Headline cost from
            a fitness vector. Defaults to the first fitness element.
        constrained (bool, optional): Whether ``problem()`` folds the UDP's
            constraints into a penalty for the global search. Defaults to False.
        penalty (str, optional): ``pg.unconstrain`` method used for that fold:
            ``kuri`` or ``weighted``. Defaults to ``kuri``.
        local (str, optional): Local solver of the MBH polish: ``cobyla``,
            ``slsqp`` or ``ipopt`` (see ``search.local_algorithm``). Defaults
            to ``cobyla``.
        polish_scale (float, optional): When set, the polish solves on the unit
            box with the objective divided by this (see ``search.UnitBox``);
            ``None`` polishes the raw problem. Defaults to None.
        tof_days (list[float], optional): Default ``[min, max]`` total time of
            flight; ``None`` uses ``mission.MISSION_TOF_DAYS``. Defaults to None.
        launch_vinf_kms (list[float], optional): Departure v-infinity bounds
            recorded in result headers. Defaults to None.
        assumptions (dict, optional): Spacecraft / engine record stored with
            every result. Defaults to None.
        polish_band (float, optional): Default fractional cruise-time band a
            Pareto polish pins each seed to (``pareto.py --polish-band``).
            Defaults to 0.03.
        polish_pad_days (float, optional): Default launch-date half-window of
            that polish (``--polish-pad-days``). Defaults to 45 days.
        capture_toggle (bool, optional): Whether the site offers the mass
            fraction both before and after capture (a propulsive capture that
            a non-propulsive one could replace). Defaults to False: the
            fraction in orbit only.
    """
    name: str
    label: str
    counts: str
    units: str
    blurb: str
    objective: dict
    build: Callable[[mission.Setup, bool], object]
    decode: Optional[Callable[[object, Sequence[float]], Decoded]] = None
    cost_of: Callable[[Sequence[float]], float] = field(default=lambda f: float(f[0]))
    constrained: bool = False
    penalty: str = 'kuri'
    local: str = 'cobyla'
    polish_scale: Optional[float] = None
    tof_days: Optional[list] = None
    launch_vinf_kms: Optional[list] = None
    assumptions: Optional[dict] = None
    polish_band: float = 0.03
    polish_pad_days: float = 45.0
    capture_toggle: bool = False


# -------------------------------------------------------------------- chem --
# Chemical spacecraft. Same launch as every model (mission.LAUNCH_*): 20 t at
# Earth escape. Every burn after that comes out of the 20 t at this Isp.
CHEM = dict(
    isp_s=350.0,
    wet_mass_kg=mission.LAUNCH_MASS_KG,
    departure_perigee_alt_km=200.0,   # departure burn at perigee of the escape orbit
    vinf_max_kms=12.0,                # bound on the departure v-infinity gene
)
G0 = 9.80665


def chem_propellant_kg(dv_ms):
    """Return the propellant that ``dv_ms`` of chemical burns takes out of the 20 t."""
    return float(CHEM['wet_mass_kg'] * (1.0 - np.exp(-dv_ms / (CHEM['isp_s'] * G0))))


def perigee_burn_ms(vinf_ms, mu, r_perigee):
    """Return the perigee burn that turns an escape (C3 = 0) orbit into ``vinf``.

    Burning at perigee gains the speed the well adds (Oberth effect), so the
    burn is ``sqrt(vinf^2 + v_esc^2) - v_esc``, well below ``vinf``.
    """
    v_esc = np.sqrt(2.0 * mu / r_perigee)
    return float(np.sqrt(vinf_ms ** 2 + v_esc ** 2) - v_esc)


def insertion_burn_ms(vinf_ms, mu, r_periapsis, r_apoapsis):
    """Return the periapsis burn from an arrival hyperbola into an ellipse."""
    v_hyperbola = np.sqrt(vinf_ms ** 2 + 2.0 * mu / r_periapsis)
    v_ellipse = np.sqrt(2.0 * mu / r_periapsis - 2.0 * mu / (r_periapsis + r_apoapsis))
    return float(v_hyperbola - v_ellipse)


class ChemUDP:
    """Chemical gravity-assist trajectory into the target orbit, priced in propellant.

    The trajectory is pykep's ``mga_1dsm`` (one deep-space maneuver per leg,
    unpowered flybys; same decision vector). Its built-in costs are replaced:

    * departure: the launcher leaves 20 t at C3 = 0; the spacecraft burns at a
      200 km perigee to reach the departure v-infinity gene (``x[3]``);
    * deep-space maneuvers: as pykep computes them;
    * insertion: one periapsis burn from the arrival hyperbola into the
      destination's ``target_orbit``.

    Each burn is taken from the mass left by the previous one (rocket equation
    at ``CHEM['isp_s']``), so the propellant is a monotonic function of the
    total delta-v. The search objective is that total delta-v (m/s): it ranks
    trajectories exactly as propellant does, but does not flatten out near
    the full 20 t for poor ones. The model's ``cost_of`` reports it as
    propellant (kg). With ``multi_objective`` the second objective is the time
    of flight (days).
    """

    def __init__(self, setup, multi_objective):
        """Build the trajectory problem for a ``mission.Setup``."""
        self.inner = pk.trajopt.mga_1dsm(
            seq=setup.planets, t0=setup.window, tof=setup.tof_days, tof_encoding='alpha',
            vinf=[0.0, CHEM['vinf_max_kms']],
            add_vinf_dep=False,    # priced here as a perigee burn
            add_vinf_arr=True,     # last element of the dv list = arrival vinf
            multi_objective=False, orbit_insertion=False)
        self.multi_objective = multi_objective
        earth, dest = setup.planets[0], setup.planets[-1]
        orbit = setup.destination['target_orbit']
        self.mu_earth = earth.mu_self
        self.r_perigee = earth.radius + CHEM['departure_perigee_alt_km'] * 1e3
        self.mu_dest = dest.mu_self
        self.r_periapsis = orbit['periapsis_radii'] * dest.radius
        self.r_apoapsis = orbit['apoapsis_km'] * 1e3

    def budget(self, x):
        """Return the burns of a decision vector and the trajectory pykep built.

        Returns:
            dict: ``burns`` (``kind``, ``leg``, ``epoch_mjd2000``, ``dv_ms``,
            ``propellant_kg``, ``mass_after_kg`` per burn, in order),
            ``vinf_dep_ms``, ``vinf_arr_ms``, ``propellant_kg``,
            ``final_mass_kg``, plus pykep's ``dv``, ``lamberts``, ``tof``,
            ``arcs`` and ``epochs``.
        """
        dv, lamberts, tof, arcs, epochs = self.inner._compute_dvs(x)
        vinf_arr = float(dv[-1])
        plan = [('departure', None, epochs[0],
                 perigee_burn_ms(x[3], self.mu_earth, self.r_perigee))]
        plan += [('dsm', i, epochs[2 * i + 1], float(d)) for i, d in enumerate(dv[:-1])]
        plan.append(('insertion', None, epochs[0] + sum(tof),
                     insertion_burn_ms(vinf_arr, self.mu_dest, self.r_periapsis, self.r_apoapsis)))
        mass, burns = CHEM['wet_mass_kg'], []
        for kind, leg, epoch, burn in plan:
            after = mass * np.exp(-burn / (CHEM['isp_s'] * G0))
            burns.append(dict(kind=kind, leg=leg, epoch_mjd2000=float(epoch), dv_ms=burn,
                              propellant_kg=float(mass - after), mass_after_kg=float(after)))
            mass = after
        return dict(burns=burns, vinf_dep_ms=float(x[3]), vinf_arr_ms=vinf_arr,
                    dv_ms=float(sum(burn for _, _, _, burn in plan)),
                    propellant_kg=float(CHEM['wet_mass_kg'] - mass), final_mass_kg=float(mass),
                    dv=dv, lamberts=lamberts, tof=tof, arcs=arcs, epochs=epochs)

    def fitness(self, x):
        """Return ``[total_dv_ms]`` or ``[total_dv_ms, tof_days]``."""
        b = self.budget(x)
        return [b['dv_ms'], float(sum(b['tof']))] if self.multi_objective else [b['dv_ms']]

    def get_bounds(self):
        """Return the ``mga_1dsm`` bounds."""
        return self.inner.get_bounds()

    def get_nobj(self):
        """Return 2 for the multi-objective form, else 1."""
        return 2 if self.multi_objective else 1

    def get_name(self):
        """Return the problem name."""
        return 'chemical mga_1dsm into the target orbit'


def _build_chem(setup, multi_objective):
    """Build ``ChemUDP`` for a ``mission.Setup``."""
    return ChemUDP(setup, multi_objective)


def _decode_chem(udp, x):
    """Decode a ``ChemUDP`` decision vector.

    Flyby ``i`` has its plane angle at gene ``6 + 4i`` and its periapsis ratio
    at gene ``7 + 4i``.
    """
    b = udp.budget(x)
    n_flybys = len(udp.inner._seq) - 2
    return Decoded(
        leg_tof_days=[float(t) for t in b['tof']],
        leg_dsm_ms=[float(d) for d in b['dv'][:-1]],
        flyby_mismatch_ms=[],
        lamberts=b['lamberts'],
        arc_states=b['arcs'],
        arc_epochs=[float(e) for e in b['epochs']],
        capture_dv_ms=b['burns'][-1]['dv_ms'],
        flyby_rp_radii=[float(x[7 + 4 * i]) for i in range(n_flybys)],
        flyby_beta_rad=[float(x[6 + 4 * i]) for i in range(n_flybys)],
        chemical=dict(isp_s=CHEM['isp_s'], wet_mass_kg=CHEM['wet_mass_kg'],
                      departure_perigee_alt_km=CHEM['departure_perigee_alt_km'],
                      burns=b['burns'], propellant_kg=b['propellant_kg'],
                      final_mass_kg=b['final_mass_kg']),
    )


# --------------------------------------------------------------------- nep --
NEP_PARAMS = dict(Tmax=1.0, Isp=3500.0, wet_mass=4000.0,
                  vinf_dep=4.0, vinf_arr=6.0, fb_rel_vel=8.0, n_seg=10)


def _build_nep(setup, multi_objective):
    """Build the 40 kWe nuclear-electric Sims-Flanagan ``mga_lt_nep`` problem.

    Each leg has its own time-of-flight bounds, from 30 days to the mission cap.
    The problem carries match-point constraints, so its ``Model`` sets
    ``constrained``.

    Args:
        setup (mission.Setup): Resolved sequence and bounds.
        multi_objective (bool): Make the fitness ``(-final_mass, tof)``.

    Returns:
        pykep.trajopt.mga_lt_nep: The UDP.
    """
    n_legs = len(setup.planets) - 1
    return pk.trajopt.mga_lt_nep(
        seq=setup.planets,
        n_seg=[NEP_PARAMS['n_seg']] * n_legs,
        t0=[setup.window[0].mjd2000, setup.window[1].mjd2000],
        tof=[[30.0, setup.tof_days[1]]] * n_legs,
        vinf_dep=NEP_PARAMS['vinf_dep'],
        vinf_arr=NEP_PARAMS['vinf_arr'],
        mass=[NEP_PARAMS['wet_mass'], NEP_PARAMS['wet_mass']],
        Tmax=NEP_PARAMS['Tmax'],
        Isp=NEP_PARAMS['Isp'],
        fb_rel_vel=NEP_PARAMS['fb_rel_vel'],
        multi_objective=multi_objective,
        high_fidelity=False,
    )


# --------------------------------------------------------------------- dfd --
# Direct Fusion Drive spacecraft. Edit these (or add a preset to
# lowthrust.ENGINES) to change the vehicle; every result file records them.
DFD_SPACECRAFT = {
    name: lowthrust.Spacecraft(
        engine=lowthrust.ENGINES[engine],
        wet_mass_kg=mission.LAUNCH_MASS_KG,   # launcher: 20 t to Earth escape
        min_final_mass_kg=10000.0,  # everything that is not propellant
        launch_c3_km2s2=mission.LAUNCH_C3_KM2S2,   # C3 = 0: no launch v-infinity genes
        n_seg=10,                   # Sims-Flanagan segments per leg
        flyby_vinf_max_kms=20.0,
        arrival_vinf_max_kms=4.0,   # top of the capture table; arrivals end up slow
        periapsis_radii=mission.BODIES['N']['target_orbit']['periapsis_radii'],
        apoapsis_km=mission.BODIES['N']['target_orbit']['apoapsis_km'],
        capture_eta=0.2,            # Q-law coasting cut: 0 = fastest, more = less propellant
        capture_kswitch=5.0,
        high_fidelity=False)
    for name, engine in (('dfd', 'dfd-2mw'), ('dfd-1mw', 'dfd-1mw'))}

# Total cruise bounds for the fusion models (1.9 .. 15 yr); the capture spiral
# comes on top. Far shorter than the chemical model's 8-33 yr.
DFD_TOF_DAYS = [700.0, 5500.0]


def _build_dfd(name):
    """Return a builder of the Sims-Flanagan DFD problem for one spacecraft preset."""
    def build(setup, multi_objective):
        """Build ``lowthrust.MgaLowThrust`` for a ``mission.Setup``.

        The capture table is built on first use (a few minutes, in parallel)
        and cached under ``results/cache/``; later builds load it.
        """
        sc, dest = DFD_SPACECRAFT[name], setup.planets[-1]
        table = lowthrust.capture_table(sc, dest.mu_self, dest.radius,
                                        cache_dir=paths.RESULTS_DIR / 'cache')
        return lowthrust.MgaLowThrust(
            setup.planets, sc,
            t0=[setup.window[0].mjd2000, setup.window[1].mjd2000],
            tof_days=setup.tof_days, multi_objective=multi_objective, table=table)
    return build


def _decode_dfd(udp, x):
    """Decode a ``MgaLowThrust`` decision vector.

    Every Sims-Flanagan sub-arc (impulse to impulse) becomes one ballistic arc,
    so the site's Kepler propagator draws the thrusting trajectory unchanged.

    Args:
        udp (lowthrust.MgaLowThrust): The UDP the vector belongs to.
        x (Sequence[float]): Decision vector.

    Returns:
        Decoded: The decoded trajectory; ``leg_dsm_ms`` holds each leg's total
        thrust delta-v and ``lowthrust`` the capture, masses, residuals and
        per-impulse history.
    """
    b = udp.boundary_states(x)
    segs = udp.segments(x)
    cap = udp.capture(x, b)
    f = udp.fitness(x)
    n_eq = udp.get_nec()
    eq, ineq = np.array(f[udp.get_nobj():udp.get_nobj() + n_eq]), np.array(f[udp.get_nobj() + n_eq:])
    arcs = [a for s in segs for a in s['arcs']]
    sc = udp.sc
    return Decoded(
        leg_tof_days=[float(d) for d in b['durations']],
        leg_dsm_ms=[s['dv_ms'] for s in segs],
        flyby_mismatch_ms=[],
        lamberts=[],
        arc_states=[(a['r'].tolist(), a['v'].tolist()) for a in arcs],
        arc_epochs=[float(a['epoch_mjd2000']) for a in arcs],
        capture_dv_ms=cap['dv_ms'],
        flyby_rp_radii=[fb['rp_radii'] for fb in b['flybys']],
        flyby_beta_rad=[fb['beta_rad'] for fb in b['flybys']],
        vinf_dep_vec=b['vinf_dep'].tolist(),
        vinf_arr_vec=b['vinf_arr'].tolist(),
        lowthrust=dict(
            spacecraft=sc.record(),
            wet_mass_kg=sc.wet_mass_kg,
            arrival_mass_kg=float(b['end'][-1][2]),
            final_mass_kg=cap['final_mass_kg'],
            propellant_kg=sc.wet_mass_kg - cap['final_mass_kg'],
            cruise_propellant_kg=sc.wet_mass_kg - float(b['end'][-1][2]),
            leg_end_mass_kg=[float(e[2]) for e in b['end']],
            flyby_vinf_in_ms=[float(np.linalg.norm(fb['vinf_in'])) for fb in b['flybys']],
            capture=dict(cap, periapsis_radii=sc.periapsis_radii,
                         periapsis_km=sc.periapsis_radii * udp.planets[-1].radius / 1e3,
                         apoapsis_km=sc.apoapsis_km),
            max_eq_residual=float(np.max(np.abs(eq))) if len(eq) else 0.0,
            max_ineq_violation=float(max(0.0, np.max(ineq))) if len(ineq) else 0.0,
            leg_end_miss_km=[s['end_miss_m'] / 1e3 for s in segs],
            impulses=[[dict(epoch_mjd2000=p['epoch_mjd2000'], dv_ms=p['dv'].tolist(),
                            mass_kg=p['mass_kg'], throttle=p['throttle'])
                       for p in s['impulses']] for s in segs]),
    )


# ---------------------------------------------------------------- registry --
# ``objective`` is the model's own provenance; the destination's target orbit
# is recorded per run by ``search.run_settings`` since it belongs to the body.
_TARGET = mission.BODIES['N']['target_orbit']
_ORBIT = (f"{_TARGET['periapsis_radii'] * mission.BODIES['N']['radius'] / 1e3:,.0f} x "
          f"{_TARGET['apoapsis_km']:,.0f} km Neptune orbit")
MODELS = {m.name: m for m in (
    Model(name='chem',
          label='Propellant',
          counts=f"departure burn + deep-space maneuvers + insertion, Isp {CHEM['isp_s']:g} s",
          units='kg',
          blurb=(f"Chemical, Isp {CHEM['isp_s']:g} s, {CHEM['wet_mass_kg'] / 1000:g} t at Earth escape: "
                 f"burn at {CHEM['departure_perigee_alt_km']:g} km perigee, one deep-space maneuver per leg, "
                 f"unpowered flybys, periapsis burn into a {_ORBIT}"),
          objective=dict(kind='chemical_propellant', **CHEM),
          build=_build_chem, decode=_decode_chem,
          cost_of=lambda f: chem_propellant_kg(f[0]),   # the search minimises total delta-v
          launch_vinf_kms=[0.0, CHEM['vinf_max_kms']], capture_toggle=True,
          assumptions=dict(CHEM)),
    Model(name='nep',
          label='Propellant mass',
          counts='GMAT seed only',
          units='kg',
          blurb='40 kWe nuclear-electric propulsion (low thrust); GMAT seed only',
          objective=dict(kind='max_final_mass', **NEP_PARAMS),
          build=_build_nep, constrained=True,
          launch_vinf_kms=[0.0, NEP_PARAMS['vinf_dep']],
          cost_of=lambda f: float(NEP_PARAMS['wet_mass'] + f[0])),
    *(Model(name=name,
            label='Propellant',
            counts=f"cruise thrust + capture spiral, {sc.engine.thrust_n:g} N @ {sc.engine.isp_s:,.0f} s",
            units='kg',
            blurb=(f"Direct Fusion Drive {sc.engine.thrust_n:g} N @ {sc.engine.isp_s:,.0f} s, "
                   f"{sc.wet_mass_kg / 1000:g} t at Earth escape: continuous thrust (Sims-Flanagan) "
                   f"with unpowered flybys, low-thrust spiral into a {_ORBIT}"),
            objective=dict(kind='lowthrust_capture_propellant', **sc.record()),
            build=_build_dfd(name), decode=_decode_dfd,
            constrained=True, penalty='weighted', local='ipopt', polish_scale=sc.wet_mass_kg,
            # Seeds from the penalised search are infeasible, and the nearest
            # feasible trajectory can need a different launch date or a longer
            # trip: pin them loosely (chemical seeds are already trajectories).
            polish_band=0.20, polish_pad_days=180.0,
            tof_days=DFD_TOF_DAYS,
            launch_vinf_kms=[0.0, sc.launch_c3_km2s2 ** 0.5],
            assumptions=sc.record())
      for name, sc in DFD_SPACECRAFT.items()),
)}

# Constraint tolerance for constrained models: match-point residuals are
# non-dimensional, so 1e-5 is ~1500 km and ~0.3 m/s at a match point: far
# below what a trajectory-correction manoeuvre or a higher-fidelity re-solve
# removes anyway. Every point also records its actual residual (``violation``)
# for stricter filtering later.
C_TOL = 1e-5

# ``weighted`` penalty weight per constraint: a residual of 1e-3 AU costs
# ~100 kg of the propellant objective, steep enough to drive the global search
# towards feasibility, shallow enough not to flatten the objective.
PENALTY_WEIGHT = 1e5


def get(name):
    """Look up a model by name.

    Args:
        name (str): Model name.

    Returns:
        Model: The registered model.

    Raises:
        ValueError: If ``name`` is not in ``MODELS``.
    """
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name]


def build(name, sequence, launch_window=None, tof_days=None, multi_objective=False):
    """Build the raw pykep UDP for a model and sequence.

    Args:
        name (str): Model name.
        sequence (str): Sequence string, such as ``"EVEEJN"``.
        launch_window (list[pykep.epoch], optional): ``[start, end]`` launch
            window override. Defaults to None.
        tof_days (list[float], optional): ``[min, max]`` total time-of-flight
            override in days. Defaults to None.
        multi_objective (bool, optional): Make the fitness ``(cost, tof)``.
            Defaults to False.

    Returns:
        object: The unwrapped UDP (``ChemUDP``, ``MgaLowThrust`` or
        ``mga_lt_nep``); ``problem()`` gives an optimiser-ready version.
    """
    model = get(name)
    setup = mission.resolve_bounds(sequence, launch_window,
                                   tof_days if tof_days is not None else model.tof_days)
    return model.build(setup, multi_objective)


def tof_bounds(name):
    """Return the default ``[min, max]`` total time of flight of a model, in days."""
    return get(name).tof_days or mission.MISSION_TOF_DAYS


def problem(name, sequence, launch_window=None, tof_days=None, multi_objective=False,
            constrained=False):
    """Build an optimiser-ready ``pg.problem`` for a model and sequence.

    The UDP is wrapped in ``SafeUDP``. A constrained model's constraints are
    folded into a penalty with ``pg.unconstrain`` (the form the global
    archipelago searches), unless ``constrained`` asks for the true problem
    (the form the local polish solves).

    Args:
        name (str): Model name.
        sequence (str): Sequence string.
        launch_window (list[pykep.epoch], optional): ``[start, end]`` launch
            window override. Defaults to None.
        tof_days (list[float], optional): ``[min, max]`` total time-of-flight
            override in days. Defaults to None.
        multi_objective (bool, optional): Make the fitness ``(cost, tof)``.
            Defaults to False.
        constrained (bool, optional): Keep a constrained model's constraints
            (with ``C_TOL``) instead of folding them into a penalty; no effect on
            unconstrained models. Defaults to False.

    Returns:
        pygmo.problem: The problem, ready for any pygmo algorithm.
    """
    model = get(name)
    udp = SafeUDP(build(name, sequence, launch_window, tof_days, multi_objective))
    prob = pg.problem(udp)
    if not model.constrained:
        return prob
    if constrained:
        prob.c_tol = [C_TOL] * (prob.get_nec() + prob.get_nic())
        return prob
    if model.penalty == 'weighted':
        n_c = prob.get_nec() + prob.get_nic()
        return pg.problem(pg.unconstrain(prob, method='weighted', weights=[PENALTY_WEIGHT] * n_c))
    return pg.problem(pg.unconstrain(prob, method=model.penalty))


def evaluator(name, sequence, launch_window=None, tof_days=None):
    """Return a scorer of decision vectors on the true problem.

    Args:
        name (str): Model name.
        sequence (str): Sequence string.
        launch_window (list[pykep.epoch], optional): Launch window override.
            Defaults to None.
        tof_days (list[float], optional): Time-of-flight override. Defaults to
            None.

    Returns:
        Callable[[Sequence[float]], dict]: Maps ``x`` to ``cost`` (the model's
        headline cost), ``tof_days`` (the second objective of the
        multi-objective form), ``cruise_days`` (launch to arrival, without a
        low-thrust capture spiral), ``feasible`` and ``violation`` (largest
        constraint violation, 0 when unconstrained).
    """
    model = get(name)
    prob = problem(name, sequence, launch_window, tof_days, multi_objective=True,
                   constrained=True)
    udp = build(name, sequence, launch_window, tof_days, multi_objective=True)
    n_eq, n_obj = prob.get_nec(), prob.get_nobj()

    def score(x):
        """Score one decision vector."""
        f = prob.fitness(x)
        eq = [abs(c) for c in f[n_obj:n_obj + n_eq]]
        ineq = [max(0.0, c) for c in f[n_obj + n_eq:]]
        cruise = (float(sum(udp.leg_times(x)[1])) if hasattr(udp, 'leg_times')
                  else float(f[1]))
        return dict(cost=model.cost_of(f), tof_days=float(f[1]), cruise_days=cruise,
                    feasible=bool(prob.feasibility_f(f)) if (eq or ineq) else True,
                    violation=float(max(eq + ineq, default=0.0)))
    return score


def evaluate(name, sequence, x, launch_window=None, tof_days=None):
    """Score one decision vector on the true problem (see ``evaluator``)."""
    return evaluator(name, sequence, launch_window, tof_days)(x)


def fraction_evaluator(name, sequence):
    """Return a function giving a decision vector's remaining mass fractions.

    The fractions are of the launch mass (20 t at Earth escape):

    * ``frac_arrival``: what is left on arrival at the destination's entry
      interface, before any capture (chemical: before the insertion burn, so
      a non-propulsive capture such as aerocapture can be traded against it;
      DFD: the same as ``frac_orbit``, the capture spiral being part of the
      low-thrust design);
    * ``frac_orbit``: what is left in the target orbit;
    * ``vinf_arrival_kms``: arrival v-infinity, which sets the entry speed.

    Args:
        name (str): A decodable model with a mass budget (``chem``, ``dfd``,
            ``dfd-1mw``).
        sequence (str): Sequence string.

    Returns:
        Callable[[Sequence[float]], dict]: Maps ``x`` to the three values, or to
        NaNs when the vector cannot be evaluated.
    """
    udp = build(name, sequence)
    nan = dict(frac_arrival=float('nan'), frac_orbit=float('nan'), vinf_arrival_kms=float('nan'))
    if isinstance(udp, ChemUDP):
        def fractions(x):
            """Fractions from the chemical burn budget."""
            try:
                b = udp.budget(list(x))
            except Exception:
                return nan
            wet, ins = CHEM['wet_mass_kg'], b['burns'][-1]
            return dict(frac_arrival=(ins['mass_after_kg'] + ins['propellant_kg']) / wet,
                        frac_orbit=ins['mass_after_kg'] / wet, vinf_arrival_kms=b['vinf_arr_ms'] / 1e3)
        return fractions
    if isinstance(udp, lowthrust.MgaLowThrust):
        def fractions(x):
            """Fraction from the low-thrust capture table (spiral included)."""
            try:
                cap = udp.capture(list(x))
            except Exception:
                return nan
            frac = cap['final_mass_kg'] / udp.sc.wet_mass_kg
            return dict(frac_arrival=frac, frac_orbit=frac, vinf_arrival_kms=cap['vinf_ms'] / 1e3)
        return fractions
    raise ValueError(f"model {name!r} has no mass budget")
