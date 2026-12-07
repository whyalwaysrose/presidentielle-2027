"""Does ONE front republicain fit every opponent, or does it depend on who?

THE QUESTION
------------
`delta` is a single number: the extra reluctance to transfer to the RN,
shared across every duel the model sees. That is a strong claim. The
intuition behind the front republicain is that its force comes from the
alternative being broadly acceptable - 2022's measured -3.8 points came with
a centrist incumbent on the other side of the ballot, the easiest case there
is. A far-left alternative is the hardest.

The published forecast makes the opposite claim. Its second-round diagnostic
currently departs from the runoff polls by -7.7 points against the RN when
the opponent is Melenchon and only -2.1 when it is Lisnard. If that ordering
is wrong, the headline is wrong, because Melenchon is in the most likely
runoff and the correction there is the largest the model makes.

WHAT CAN ACTUALLY SETTLE IT
---------------------------
The 2024 legislative duels, which are the only large body of real RN runoffs
this project has. 317 of them, with opponents spanning the Nouveau Front
populaire, the presidential centre and the mainstream right. If one shared
delta is adequate, the model's residuals should show no systematic pattern
when grouped by WHO the opponent was. If the residuals are signed by
opponent family - over-predicting the RN against the left, say, and
under-predicting it against the right - then delta is standing in for
something that varies, and the single number is buying fit in the middle at
the cost of both ends.

This does not refit anything per group. Grouping residuals is the test;
fitting a delta per family would guarantee the appearance of a better fit and
prove nothing.

NOT AN EXACT REPLICA OF THE PUBLISHED FIT, and the difference is worth
stating. `cmd_run` feeds the runoff model `_reference_shares` - first-round
shares under a reference field, drawn from the posterior - where this feeds it
the marginal medians out of forecast.json, and it samples 1000 draws at
target_accept 0.92 against 500 here. Delta's LEVEL differs as a result (0.04
here against the 0.09 published), so do not quote it from this script.

The grouping result survives that, because a duel's prediction is driven by
its own 2024 inputs - the opponent's bloc mixture, the eliminated first-round
vote, each finalist's own share - and the 2027 shares reach it only through
the shared parameters. What is being asked here is whether the residuals lean
one way against the left and the other against the centre, and that comparison
is internal to a single fit.

Run:  python scripts/check_delta_by_opponent.py
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from presidentielle.calibration import load_results  # noqa: E402
from presidentielle.config import load_model_config, load_roster  # noqa: E402
from presidentielle.data import legislatives_2024, polls, surveys  # noqa: E402
from presidentielle.data.transfers import load as load_transfers  # noqa: E402
from presidentielle.model.design import build_model_data  # noqa: E402
from presidentielle.model.runoff import build_runoff_data, build_runoff_model  # noqa: E402

FORECAST = ROOT / "site" / "data" / "forecast.json"

# Ministry nuance codes grouped into the families a reader would recognise.
# UG is the Nouveau Front populaire joint nomination; the rest are read from
# the opponent's own code.
FAMILY = {
    "UG": "left (NFP)", "LFI": "left (NFP)", "SOC": "left (NFP)",
    "ECO": "left (NFP)", "COM": "left (NFP)", "RDG": "left (NFP)",
    "ENS": "centre", "MDM": "centre", "HOR": "centre", "UDI": "centre",
    "DVC": "centre",
    "LR": "right", "DVD": "right", "UXD": "right", "DSV": "right",
    "DVG": "left (other)", "DIV": "other", "REG": "other",
}


def main() -> int:
    import pymc as pm

    cfg = load_model_config()
    roster = load_roster()
    hyps, _ = polls.load(roster=roster, history_start=cfg.polls.history_start)
    weighted = surveys.weight(hyps, exponent=cfg.observation.survey_weight_exponent)
    data = build_model_data(weighted, cfg=cfg, roster=roster)

    if not FORECAST.exists():
        sys.exit("run `presidentielle run` first - this needs its first-round shares")
    fc = json.loads(FORECAST.read_text(encoding="utf-8"))
    med = {c["id"]: (c["share"]["q50"] or 0.0) for c in fc["candidats"]}
    r1 = np.array([med.get(c, 0.0) for c in data.candidate_ids])

    rdata = build_runoff_data(
        data.runoffs, candidate_ids=data.candidate_ids, bloc_keys=data.bloc_keys,
        candidate_bloc=data.candidate_bloc, r1_shares=r1, roster=roster,
    )
    transfers, _ = load_transfers(results=load_results())
    duels = legislatives_2024.build(data.bloc_keys)

    model = build_runoff_model(
        rdata, cfg, data.bloc_keys, transfers=transfers, duels_2024=duels
    )

    # SEVERAL SEEDS, because the other half of the identification question is
    # whether delta's LEVEL is pinned down at all. METHODOLOGY.md says gamma
    # and the legislative shift are partly interchangeable; if the same data
    # and the same model put delta in a different place from one seed to the
    # next, that is the ridge showing, and no single reported value should be
    # quoted as though it were measured.
    import arviz as az

    fits = []
    for seed in (1, 2, 3):
        print(f"fitting on {len(duels)} duels, seed {seed} ...", file=sys.stderr)
        with model:
            idata = pm.sample(
                draws=500, tune=500, chains=4, progressbar=False,
                random_seed=seed, nuts_sampler="nutpie",
            )
        post = idata.posterior
        summary = az.summary(idata, var_names=["delta_front_republicain"])
        fits.append({
            "seed": seed,
            "delta": float(post["delta_front_republicain"].mean()),
            "shift": (float(post["ajustement_legislatif"].mean())
                      if "ajustement_legislatif" in post else None),
            "rhat": float(summary["r_hat"].max()),
            "ess": float(summary["ess_bulk"].min()),
            "idata": idata,
        })

    print()
    print("DELTA ACROSS SEEDS - the same data and the same model each time")
    print(f"  {'seed':>5} {'delta':>8} {'leg. shift':>11} {'r-hat':>7} {'ESS':>7}")
    for f in fits:
        shift = "-" if f["shift"] is None else f"{f['shift']:+.3f}"
        print(f"  {f['seed']:5d} {f['delta']:+8.3f} {shift:>11} "
              f"{f['rhat']:7.3f} {f['ess']:7.0f}")
    spread = max(f["delta"] for f in fits) - min(f["delta"] for f in fits)
    print(f"  spread in delta across seeds: {spread:.3f}")

    # Residuals from the first fit; the grouping question does not depend on
    # which seed, and mixing them would only blur it.
    post = fits[0]["idata"].posterior
    pred = post["mu_duels"].mean(("chain", "draw")).values
    resid = pred - duels.y          # positive: model gives the RN MORE than it got
    print()
    print("RESIDUALS ON THE 2024 DUELS, by who the RN was facing")
    print("positive = the model gives the RN a bigger share than it actually got")
    print()
    print(f"  {'opponent':16} {'n':>4} {'actual RN':>10} {'model':>8} {'bias':>8} {'MAE':>7}")
    groups = collections.defaultdict(list)
    for i, nuance in enumerate(duels.opp_nuance):
        groups[FAMILY.get(nuance, f"other ({nuance})")].append(i)
    for name, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(idx) < 5:
            continue
        a = np.array(idx)
        print(f"  {name:16} {len(idx):4d} {100 * duels.y[a].mean():9.1f}% "
              f"{100 * pred[a].mean():7.1f}% {100 * resid[a].mean():+7.1f} "
              f"{100 * np.abs(resid[a]).mean():6.1f}")
    print()
    print(f"  {'ALL':16} {len(resid):4d} {100 * duels.y.mean():9.1f}% "
          f"{100 * pred.mean():7.1f}% {100 * resid.mean():+7.1f} "
          f"{100 * np.abs(resid).mean():6.1f}")

    # The question in one number: does the bias differ between facing the left
    # and facing the rest? A shared delta says it should not.
    left = np.array([i for i, n in enumerate(duels.opp_nuance)
                     if FAMILY.get(n, "").startswith("left")])
    rest = np.array([i for i in range(len(resid)) if i not in set(left.tolist())])
    if len(left) >= 5 and len(rest) >= 5:
        gap = resid[left].mean() - resid[rest].mean()
        se = np.sqrt(resid[left].var(ddof=1) / len(left)
                     + resid[rest].var(ddof=1) / len(rest))
        print()
        print(f"bias facing the left  {100 * resid[left].mean():+.2f} pts (n={len(left)})")
        print(f"bias facing the rest  {100 * resid[rest].mean():+.2f} pts (n={len(rest)})")
        print(f"difference            {100 * gap:+.2f} pts, {abs(gap / se):.1f} standard errors")
        print()
        if abs(gap / se) < 2:
            print("=> no evidence that one delta is inadequate: the residuals do not")
            print("   separate by opponent family. The ordering in the second-round")
            print("   diagnostic comes from the geometry, not from a misfitted delta.")
        else:
            print("=> the residuals DO separate by opponent family. A single shared")
            print("   delta is absorbing something that varies with who the RN faces,")
            print("   and the duel corrections should not be read as independent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
