"""
v1.1b — credit-assignment fixes, a generalizing option scorer, and calibration.

Implements poc/preregister/v11b_credit_scorer_calibration.yaml, committed as 919dd72 BEFORE any v1.1b
run. Nothing here re-tunes v1.1; its verdict (H-NOADV) stands.

Arms (same seeds, same task stream, one table):
  A0 random | A1 no-op (id) | A2 best-fixed (post-hoc max over 8 fixed actions)
  A3 bandit (shipped)      : TUFEAgent(exact_addressing=False), new flags off
  A4 state-dependent (v1.1): TUFEAgent(exact_addressing=True),  new flags off
  B1 A4 + fix_effect | B2 A4 + fix_reinforce | B3 A4 + both fixes
  S1 B3 with the exact stage replaced by the scorer                  <- MAIN ARM
  C-SCORER-ONLY   the scorer alone, no pivots: argmax P, 10% uniform exploration
  C-FROZEN-RANDOM S1 with the scorer replaced by a fixed random bucket-state -> action map (no learning),
                  firing through the same 0.8 gate; its fire-viable rate is the OC-9 background rho.

Implementation choices the pre-registration leaves open (documented, not tuned):
  * Task stream: constructing a TUFEAgent runs estimate_consensability, which consumes 100 tasks from the
    domain. C-SCORER-ONLY makes the same call first so it sees the same stream as the agent arms. A0-A2
    use the stream from task 1, exactly as in v1.1.
  * effect_observation returns [result, b, target] of THIS task to every observer; result inf/None -> 0.
  * L2 is applied to the weights in each sparse SGD update.
  * C-FROZEN-RANDOM: the map key is the 3-observer bucket tuple (what the scorer sees); actions are drawn
    from np.random.default_rng(seed + 7_000) on first visit.
  * I-BAND: a state is UNIQUE when exactly one op in the task's op pool (add, sub, mul) hits the target,
    SHARED when two or more do (e.g. a=b=2: add and mul).
  * I-BRIER components: 'stage' = exact-stage or scorer fire (p = v/n or P), 'pivot' = confirmed-pivot path
    (p = clip(strength)), 'scorer' = the scorer's P for the chosen action on EVERY cycle (S1 and
    C-SCORER-ONLY); P-CALIBRATED uses S1's 'scorer' component.

Run: python poc/v11b_credit_scorer_calibration.py   (writes poc/v11b_results.json)
"""

import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tufe.engine import TUFEAgent, OptionScorer  # noqa: E402
from tufe.observers import estimate_consensability  # noqa: E402
from v11_state_dependent_pivot import (ArithmeticObservableDomain, OPS, N_OPS, ID_ACTION,  # noqa: E402
                                       state_conditional_headroom, _json_default)

PREREG_COMMIT = '919dd72'
SEEDS_MAIN = list(range(100, 110))
SEEDS_ANCHOR = [42, 43, 44, 45, 46]
CYCLES = 20000
HEADROOM_MIN, ADV_MARGIN, EXCESS_MARGIN, BSS_MIN = 0.15, 0.10, 0.05, 0.10
ANCHOR_FIELDS = ['viability_rate', 'confirmed_pivots', 'feasible_volume', 'exact_fires', 'fire_viable_rate']


class EffectDomain(ArithmeticObservableDomain):
    """ArithmeticObservableDomain plus the optional effect_observation hook (D2).
    The task stream (self.rng calls) is unchanged."""

    def act(self, action_id):
        if self._task is None:
            self._gen()
        t = self._task
        try:
            res = OPS.get(action_id, OPS[ID_ACTION])[1](t['a'], t['b'])
            if res is None or not np.isfinite(res):
                res = 0
        except Exception:
            res = 0
        r = super().act(action_id)
        r.metadata['effect'] = [res, t['b'], t['target']]
        return r

    def effect_observation(self, result):
        eff = result.metadata['effect']
        return {'magnitude': eff, 'symbolic': eff, 'targetmag': eff}


def buckets_of(dom, raw):
    out = []
    for spec in dom.observers():
        v = raw.get(spec.name)
        out.append(spec.discretize(v) if v is not None else 'b00')
    return out


def band_of(task, pool=(0, 1, 2)):
    hits = 0
    for op in pool:
        try:
            hits += abs(OPS[op][1](task['a'], task['b']) - task['target']) < 1e-6
        except Exception:
            pass
    return 'unique' if hits == 1 else 'shared'


# ---------------- design check: bucket-level headroom ----------------
def bucket_headroom(seed, n=100000):
    """P-HEADROOM-BUCKET: best action per 3-observer bucket tuple (oracle, diagnostic only) - best fixed."""
    dom = ArithmeticObservableDomain(seed=seed)
    per_action = np.zeros(N_OPS)
    table: dict[tuple, np.ndarray] = {}
    for _ in range(n):
        dom._gen()
        t = dom._task
        key = tuple(buckets_of(dom, {k: [t['a'], t['b'], t['target']]
                                     for k in ('magnitude', 'symbolic', 'targetmag')}))
        row = table.setdefault(key, np.zeros(N_OPS))
        for aid, (_, fn) in OPS.items():
            try:
                if abs(fn(t['a'], t['b']) - t['target']) < 1e-6:
                    row[aid] += 1
                    per_action[aid] += 1
            except Exception:
                pass
    oracle = sum(r.max() for r in table.values()) / n
    best = per_action.max() / n
    return float(oracle - best), float(oracle), float(best), len(table)


# ---------------- arms ----------------
def run_fixed(seed, cycles, fn):
    dom = ArithmeticObservableDomain(seed=seed)
    rng = np.random.default_rng(1000 + seed)
    v = 0
    for _ in range(cycles):
        r = dom.act(fn(rng))
        v += int(dom.assess_viability(r.post_state))
    return v / cycles


class FrozenRandomAgent(TUFEAgent):
    """C-FROZEN-RANDOM: the stage is a fixed random bucket-state -> action map, no learning."""

    def __init__(self, domain, seed, **kw):
        super().__init__(domain, seed=seed, **kw)
        self._map_rng = np.random.default_rng(seed + 7_000)
        self._map: dict[tuple, int] = {}

    def choose_action(self, obs_buckets, state_key=None):
        key = tuple(obs_buckets)
        if key not in self._map:
            self._map[key] = int(self._map_rng.integers(0, self.domain.action_space_size()))
        if self.rng.random() < 0.8:
            self.exact_fires += 1
            self._exact_fire_pending = True
            self.last_claims = []
            return self._map[key]
        return super().choose_action(obs_buckets, state_key)


def run_tufe(seed, cycles, cls=TUFEAgent, log=False, **flags):
    dom = EffectDomain(seed=seed)
    agent = cls(dom, seed=seed, **flags)
    claims, bands = [], {'unique': [0, 0], 'shared': [0, 0]}
    for _ in range(cycles):
        dom.observe()                               # generates the task if needed; no extra rng use
        band = band_of(dom._task)
        before = agent.viable_cycles
        agent.run_cycle()
        viable = agent.viable_cycles > before
        bands[band][0] += 1
        bands[band][1] += viable
        if log:
            for comp, p in agent.last_claims:
                claims.append((comp, p, int(viable), band))
    fires, fv = agent.exact_fires, agent.exact_fire_viable
    out = {
        'viability_rate': float(agent.viable_cycles / max(agent.total_cycles, 1)),
        'confirmed_pivots': int(len(agent.knowledge.get_confirmed())),
        'feasible_volume': int(agent.feasible_space.stats()['current_volume']),
        'exact_fires': int(fires),
        'fire_viable_rate': (float(fv / fires) if fires else None),
        'fire_rate': fires / cycles,
        'band_viability': {b: (v / n if n else None) for b, (n, v) in bands.items()},
        'band_share': {b: n / cycles for b, (n, _) in bands.items()},
    }
    return out, claims


def run_scorer_only(seed, cycles):
    dom = EffectDomain(seed=seed)
    estimate_consensability(dom, n_samples=100, seed=seed)   # same task stream as the agent arms
    rng = np.random.default_rng(seed)
    sc = OptionScorer(len(dom.observers()), 16, N_OPS)
    viable_n = fires = fire_v = 0
    claims, bands = [], {'unique': [0, 0], 'shared': [0, 0]}
    for _ in range(cycles):
        raw = dom.observe()
        band = band_of(dom._task)
        b = buckets_of(dom, raw)
        p = sc.probs(b)
        if rng.random() < 0.10:
            a, fired = int(rng.integers(0, N_OPS)), False
        else:
            a, fired = int(np.argmax(p)), True
        r = dom.act(a)
        v = bool(dom.assess_viability(r.post_state))
        claims.append(('scorer', float(p[a]), int(v), band))
        if fired:
            fires += 1
            fire_v += v
            claims.append(('stage', float(p[a]), int(v), band))
        sc.update(b, a, v)
        viable_n += v
        bands[band][0] += 1
        bands[band][1] += v
    return {'viability_rate': viable_n / cycles, 'exact_fires': fires,
            'fire_viable_rate': fire_v / fires if fires else None, 'fire_rate': fires / cycles,
            'band_viability': {k: (v / n if n else None) for k, (n, v) in bands.items()},
            'band_share': {k: n / cycles for k, (n, _) in bands.items()}}, claims


ARMS = {
    'A3_bandit': dict(exact_addressing=False),
    'A4_state_dependent': dict(exact_addressing=True),
    'B1_fix_effect': dict(exact_addressing=True, fix_effect=True),
    'B2_fix_reinforce': dict(exact_addressing=True, fix_reinforce=True),
    'B3_both_fixes': dict(exact_addressing=True, fix_effect=True, fix_reinforce=True),
    'S1_scorer_plus_fixes': dict(fix_effect=True, fix_reinforce=True, scorer=True),
}


def brier(claims):
    """Brier, base-rate Brier, BSS and a 10-bin reliability table for (p, y) pairs."""
    if not claims:
        return None
    p = np.array([c[0] for c in claims])
    y = np.array([c[1] for c in claims], float)
    b = float(np.mean((p - y) ** 2))
    base = float(np.mean((y.mean() - y) ** 2))
    bins = []
    for i in range(10):
        m = (p >= i / 10) & ((p < (i + 1) / 10) if i < 9 else (p <= 1.0))
        if m.any():
            bins.append({'bin': f'{i / 10:.1f}-{(i + 1) / 10:.1f}', 'n': int(m.sum()),
                         'mean_p': round(float(p[m].mean()), 4), 'viable_rate': round(float(y[m].mean()), 4)})
    return {'n': int(len(p)), 'brier': round(b, 5), 'brier_base': round(base, 5),
            'bss': (round(1 - b / base, 4) if base > 0 else None), 'reliability': bins}


def seed_job(seed):
    t0 = time.time()
    res = {
        'A0_random': run_fixed(seed, CYCLES, lambda r: int(r.integers(0, N_OPS))),
        'A1_noop': run_fixed(seed, CYCLES, lambda r: ID_ACTION),
    }
    fixed = [run_fixed(seed, CYCLES, lambda r, a=a: a) for a in range(N_OPS)]
    res['A2_best_fixed'], res['A2_best_action'] = max(fixed), int(np.argmax(fixed))
    cal = {}
    for name, flags in ARMS.items():
        res[name], claims = run_tufe(seed, CYCLES, log=True, **flags)
        cal[name] = claims
    res['C_scorer_only'], cal['C_scorer_only'] = run_scorer_only(seed, CYCLES)
    res['C_frozen_random'], _ = run_tufe(seed, CYCLES, cls=FrozenRandomAgent,
                                         fix_effect=True, fix_reinforce=True)
    res['_seconds'] = round(time.time() - t0, 1)
    return seed, res, cal


def anchor_job(seed):
    return seed, {name: run_tufe(seed, CYCLES, **ARMS[name])[0] for name in ('A3_bandit', 'A4_state_dependent')}


def main():
    print('=' * 72)
    print(f'v1.1b CREDIT FIXES + SCORER + CALIBRATION   (prereg commit {PREREG_COMMIT})')
    print('=' * 72)

    # ---- R-ANCHOR (regression) ----
    ref = json.loads((Path(__file__).parent / 'v11_results.json').read_text())['per_seed']
    with Pool(5) as pool:
        anchors = dict(pool.map(anchor_job, SEEDS_ANCHOR))
    mism = []
    for s in SEEDS_ANCHOR:
        for arm in ('A3_bandit', 'A4_state_dependent'):
            for f in ANCHOR_FIELDS:
                if anchors[s][arm][f] != ref[str(s)][arm][f]:
                    mism.append((s, arm, f, anchors[s][arm][f], ref[str(s)][arm][f]))
    r_anchor = not mism
    print(f'\n[R-ANCHOR] A3/A4 on seeds {SEEDS_ANCHOR} vs v11_results.json: '
          f'{"PASS (all fields identical)" if r_anchor else "FAIL"}')
    if mism:
        for m in mism:
            print('   mismatch', m)
        print('STOP: fix the code, do not report v1.1b.')
        return

    # ---- design checks on the run seeds ----
    hr, oracle, best = state_conditional_headroom(SEEDS_MAIN[0], n=100000)
    bhr, boracle, bbest, nstates = bucket_headroom(SEEDS_MAIN[0])
    p_head, p_head_b = hr >= HEADROOM_MIN, bhr >= HEADROOM_MIN
    print(f'[P-HEADROOM]        seed {SEEDS_MAIN[0]}: {hr:.4f} (oracle {oracle:.3f}, best fixed {best:.3f}) '
          f'-> {"PASS" if p_head else "FAIL"}')
    print(f'[P-HEADROOM-BUCKET] seed {SEEDS_MAIN[0]}: {bhr:.4f} (bucket oracle {boracle:.3f}, best fixed '
          f'{bbest:.3f}, {nstates} bucket states; design-time value 0.5593) -> {"PASS" if p_head_b else "FAIL"}')
    if not (p_head and p_head_b):
        print('VOID (K-DISCRIMINATES): the task cannot separate the arms. STOP.')
        return

    # ---- main runs ----
    t0 = time.time()
    with Pool(min(10, len(SEEDS_MAIN))) as pool:
        out = pool.map(seed_job, SEEDS_MAIN)
    per_seed = {s: r for s, r, _ in out}
    cal_all: dict[str, list] = {}
    for _, _, cal in out:
        for arm, claims in cal.items():
            cal_all.setdefault(arm, []).extend(claims)
    print(f'\nmain runs: {len(SEEDS_MAIN)} seeds x {CYCLES} cycles in {time.time() - t0:.0f} s')

    def vr(arm, s):
        x = per_seed[s][arm]
        return x if isinstance(x, float) else x['viability_rate']

    order = ['A0_random', 'A1_noop', 'A2_best_fixed', 'A3_bandit', 'A4_state_dependent', 'B1_fix_effect',
             'B2_fix_reinforce', 'B3_both_fixes', 'S1_scorer_plus_fixes', 'C_scorer_only', 'C_frozen_random']
    agg = {}
    print('\n' + '=' * 72)
    print(f'{"arm":24} {"viability":>16} {"fire rate":>10} {"fire-viable":>12} {"unique":>8} {"shared":>8}')
    for arm in order:
        vals = [vr(arm, s) for s in SEEDS_MAIN]
        row = {'mean': float(np.mean(vals)), 'sd': float(np.std(vals))}
        if isinstance(per_seed[SEEDS_MAIN[0]][arm], dict):
            d = [per_seed[s][arm] for s in SEEDS_MAIN]
            fr = [x['fire_viable_rate'] for x in d if x['fire_viable_rate'] is not None]
            row.update(fire_rate=float(np.mean([x['fire_rate'] for x in d])),
                       fire_viable=(float(np.mean(fr)) if fr else None),
                       unique=float(np.mean([x['band_viability']['unique'] for x in d])),
                       shared=float(np.mean([x['band_viability']['shared'] for x in d])))
        agg[arm] = row
        fmt = lambda v: f'{v:.3f}' if isinstance(v, float) else '-'
        print(f'{arm:24} {row["mean"]:.3f} ± {row["sd"]:.3f}   {fmt(row.get("fire_rate")):>8} '
              f'{fmt(row.get("fire_viable")):>12} {fmt(row.get("unique")):>8} {fmt(row.get("shared")):>8}')
    share = np.mean([per_seed[s]['A4_state_dependent']['band_share']['unique'] for s in SEEDS_MAIN])
    print(f'(band shares: unique {share:.3f}, shared {1 - share:.3f})')

    # ---- I-BRIER / I-BAND ----
    calib = {}
    print('\n[I-BRIER] Brier skill score = 1 - Brier / Brier(base rate). Positive = better than the base rate.')
    for arm, claims in cal_all.items():
        comps = sorted({c[0] for c in claims})
        calib[arm] = {}
        for comp in comps:
            cc = [(p, y) for c, p, y, _ in claims if c == comp]
            entry = brier(cc)
            entry['by_band'] = {b: brier([(p, y) for c, p, y, bb in claims if c == comp and bb == b])
                                for b in ('unique', 'shared')}
            calib[arm][comp] = entry
            bands = ' '.join(f'{b}={entry["by_band"][b]["bss"]}' for b in ('unique', 'shared')
                             if entry['by_band'][b])
            print(f'  {arm:22} {comp:7} n={entry["n"]:>7} Brier={entry["brier"]:.4f} '
                  f'base={entry["brier_base"]:.4f} BSS={entry["bss"]}  [{bands}]')

    # ---- predictions ----
    m = {k: v['mean'] for k, v in agg.items()}
    s1 = m['S1_scorer_plus_fixes']
    rho = agg['C_frozen_random']['fire_viable']
    s1_fv = agg['S1_scorer_plus_fixes']['fire_viable']
    excess = (s1_fv - rho) if (s1_fv is not None and rho is not None) else None
    s1_bss = calib['S1_scorer_plus_fixes']['scorer']['bss']
    P = {
        'P_BANDIT_CEILING': s1 - m['A2_best_fixed'] >= ADV_MARGIN,
        'P_ALL_BASELINES': all(s1 - m[a] >= ADV_MARGIN for a in
                               ('A0_random', 'A1_noop', 'A2_best_fixed', 'A3_bandit', 'A4_state_dependent')),
        'P_PIVOTS_ADD': s1 - m['C_scorer_only'] >= ADV_MARGIN / 2,
        'P_EXCESS': excess is not None and excess >= EXCESS_MARGIN,
        'P_CALIBRATED': s1_bss is not None and s1_bss >= BSS_MIN,
        'P_FIX': m['B3_both_fixes'] - m['A4_state_dependent'] >= ADV_MARGIN / 2,
        'P_COVERAGE': agg['S1_scorer_plus_fixes']['fire_rate'] > agg['A4_state_dependent']['fire_rate'],
    }
    print('\n[PREDICTIONS]')
    print(f'  P-BANDIT-CEILING  S1 - A2 = {s1 - m["A2_best_fixed"]:+.3f} (>= {ADV_MARGIN})')
    print(f'  P-ALL-BASELINES   min margin = '
          f'{min(s1 - m[a] for a in ("A0_random", "A1_noop", "A2_best_fixed", "A3_bandit", "A4_state_dependent")):+.3f}')
    print(f'  P-PIVOTS-ADD      S1 - C-SCORER-ONLY = {s1 - m["C_scorer_only"]:+.3f} (>= {ADV_MARGIN / 2})')
    print(f'  P-EXCESS          S1 fire-viable {s1_fv} - rho {rho} = {excess} (>= {EXCESS_MARGIN})')
    print(f'  P-CALIBRATED      S1 scorer BSS = {s1_bss} (>= {BSS_MIN})')
    print(f'  P-FIX             B3 - A4 = {m["B3_both_fixes"] - m["A4_state_dependent"]:+.3f} (>= {ADV_MARGIN / 2})')
    print(f'  P-COVERAGE        S1 fire rate {agg["S1_scorer_plus_fixes"]["fire_rate"]:.3f} vs A4 '
          f'{agg["A4_state_dependent"]["fire_rate"]:.3f}')
    for k, v in P.items():
        print(f'    {k:18} {"PASS" if v else "FAIL"}')

    b3_ceiling = m['B3_both_fixes'] - m['A2_best_fixed'] >= ADV_MARGIN
    core = P['P_BANDIT_CEILING'] and P['P_ALL_BASELINES'] and P['P_PIVOTS_ADD'] and P['P_EXCESS']
    if core:
        verdict = 'H-PIVOT-WINS'
    elif P['P_BANDIT_CEILING'] and not P['P_PIVOTS_ADD']:
        verdict = 'H-SCORER-NOT-PIVOT'
    elif P['P_BANDIT_CEILING']:
        verdict = 'H-PARTIAL'
    else:
        verdict = 'H-NOADV'
    extra = ['H-FIX-ONLY'] if b3_ceiling else []
    print(f'\n  VERDICT: {verdict}' + (f' (+ {", ".join(extra)}: B3 alone clears the bandit ceiling)' if extra else ''))

    result = {
        'study': 'v11b_credit_scorer_calibration', 'prereg_commit': PREREG_COMMIT,
        'seeds_main': SEEDS_MAIN, 'seeds_anchor': SEEDS_ANCHOR, 'cycles': CYCLES,
        'R_ANCHOR': r_anchor,
        'design_checks': {'P_HEADROOM': hr, 'P_HEADROOM_BUCKET': bhr, 'bucket_oracle': boracle,
                          'best_fixed': bbest, 'bucket_states': nstates},
        'aggregate': agg, 'calibration': calib, 'oc9': {'rho_frozen_random': rho, 'excess': excess},
        'predictions': P, 'verdict': verdict, 'also': extra,
        'per_seed': {str(s): per_seed[s] for s in SEEDS_MAIN},
    }
    path = Path(__file__).parent / 'v11b_results.json'
    path.write_text(json.dumps(result, indent=2, default=_json_default))
    print(f'\n  wrote {path.name}')


if __name__ == '__main__':
    main()
