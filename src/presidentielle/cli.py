"""Command line entry point.

    presidentielle fetch      refresh the cached poll file
    presidentielle audit      what the data contains, and what was skipped
    presidentielle run        fit, simulate, write site/data/forecast.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys

# PyTensor looks for a C++ compiler it does not need here; sampling goes
# through nutpie (Numba). Set before the scientific stack is imported.
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=")

import numpy as np  # noqa: E402

from . import paths  # noqa: E402
from .config import load_model_config, load_roster  # noqa: E402
from .data import polls, surveys  # noqa: E402

log = logging.getLogger("presidentielle")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)-7s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def _load(cfg, roster, *, force: bool = False):
    hyps, skipped = polls.load(
        roster=roster, history_start=cfg.polls.history_start, force=force
    )
    weighted = surveys.weight(hyps, exponent=cfg.observation.survey_weight_exponent)
    return hyps, weighted, skipped


def _candidacy_facts(cfg, as_of, *, quiet: bool = False):
    """Ballot probabilities implied by declared candidacies and withdrawals.

    Returns (overrides, notes). Missing or unreadable data is not fatal - the
    forecast falls back to the testing-frequency proxy - but it IS reported,
    because a silently absent withdrawal would leave someone on the ballot who
    has stood down.
    """
    from .data.candidacies import hard_overrides, load

    try:
        candidacies = load()
    except Exception as exc:  # noqa: BLE001 - fall back, but say so
        log.warning("no candidacy data (%s); using testing frequency alone", exc)
        return {}, []
    facts, notes = hard_overrides(
        candidacies, as_of=as_of, declared_floor=cfg.field_.declared_floor
    )
    if notes and not quiet:
        for line in notes:
            log.info("candidacy: %s", line)
    return facts, notes


def cmd_fetch(args) -> int:
    cfg = load_model_config()
    roster = load_roster()
    hyps, weighted, skipped = _load(cfg, roster, force=True)
    try:
        from .data.candidacies import fetch as fetch_candidacies

        fetch_candidacies(force=True)
        print("refreshed candidats.csv (declarations and withdrawals)")
    except Exception as exc:  # noqa: BLE001
        print(f"warning: could not refresh candidats.csv ({exc})")
    # Compare the feed with the Commission des sondages. Downloads and reads
    # any notice the feed lacks, once; the verdicts are cached and committed,
    # so `audit` and `run` can report without touching the network. Never
    # fatal: a missing poll is upstream's problem, not a reason to stop.
    try:
        from .data import commission

        commission.fetch_catalog()
        report = commission.check(
            commission.feed_filenames(),
            as_of=dt.date.today(),
            since=cfg.polls.history_start,
        )
        print(f"Commission catalog: {report.notices_considered} presidential notices, "
              f"{report.in_feed} in the feed, "
              f"{len(report.missing_vote)} unreviewed gap(s)")
    except Exception as exc:  # noqa: BLE001
        print(f"warning: could not check the Commission catalog ({exc})")
    s = surveys.summarise(weighted)
    print(f"{s['surveys']} surveys, {s['hypotheses']} hypotheses "
          f"({s['hypotheses_tour1']} first round, {s['hypotheses_tour2']} second)")
    print(f"latest: {s['date_max']}")
    if skipped:
        print(f"{len(skipped)} record(s) skipped:")
        for line in skipped:
            print("  ", line)
    return 0


def _write_parties(forecast: dict | None = None) -> dict:
    """Write `site/data/partis.json` - each party's record and principles.

    Given the run's forecast, each party's line also carries its leading 2027
    candidate and that candidate's projected share, so the history runs to the
    present rather than stopping in 2022.
    """
    import json as _json

    from . import parties
    from .outputs import write_json

    if forecast is None:
        published = paths.SITE_DATA / "forecast.json"
        if published.exists():
            forecast = _json.loads(published.read_text(encoding="utf-8"))
    payload = parties.build(forecast=forecast)
    paths.ensure_dirs()
    write_json(payload, paths.SITE_DATA / "partis.json")
    return payload


def cmd_partis(args) -> int:
    """Rebuild the party section without refitting the model.

    Both series are printed, because the second one is the point: a party's
    European score and its presidential score can differ by a factor of three,
    and an operator who sees only one row cannot tell a bad mapping from a real
    divergence.
    """
    payload = _write_parties()
    stood = [p for p in payload["partis"] if p["resultats"]]
    euro = [p for p in payload["partis"] if p["europeennes"]]
    years = payload["elections_europeennes"]
    print(f"{len(payload['partis'])} parties, {len(stood)} with a presidential record, "
          f"across {len(payload['elections'])} elections "
          f"({payload['elections'][0]['annee']}-{payload['elections'][-1]['annee']})")
    print(f"{len(euro)} with a European record, across {len(years)} elections "
          f"({years[0]['annee']}-{years[-1]['annee']})")
    for p in payload["partis"]:
        record = "  ".join(
            f"{r['annee']} {100 * r['part']:.1f}%" for r in p["resultats"]
        ) or "never contested a presidential election"
        print(f"  {p['nom'][:32]:33} P  {record}")
        series = "  ".join(
            f"{r['annee']} {100 * r['part']:.1f}%" for r in p["europeennes"]
        )
        if series:
            print(f"  {'':33} E  {series}")
        # The note is what distinguishes "did not stand" from "cannot be
        # separated from another party's nuance code", so it prints too.
        note = (p.get("europeennes_note") or {}).get("en")
        if note and len(p["europeennes"]) < len(years):
            print(f"  {'':33} .. {note}")
    return 0


def cmd_audit(args) -> int:
    cfg = load_model_config()
    roster = load_roster()
    hyps, weighted, skipped = _load(cfg, roster)
    from .model.field import build_ballot_model

    s = surveys.summarise(weighted)
    as_of = max(h.fin for h in hyps)
    print(f"as of {as_of} - {(cfg.election.premier_tour - as_of).days} days to the first round")
    print(f"{s['surveys']} surveys -> {s['hypotheses_tour1']} first-round hypotheses")
    print(f"raw sample {s['raw_sample_tour1']:,} -> effective {s['effective_sample_tour1']:,}")
    print(f"instituts: {', '.join(s['instituts'])}")
    print()

    facts, fact_notes = _candidacy_facts(cfg, as_of, quiet=True)
    ballot = build_ballot_model(
        hyps, cfg=cfg, roster=roster, as_of=as_of, facts=facts
    )
    if fact_notes:
        print("Declared candidacies and withdrawals (these beat the frequency proxy):")
        ignored = {roster.candidats[c].nom for c in ballot.uncorroborated}
        for line in fact_notes:
            name = line.split(":", 1)[0]
            suffix = "   [IGNORED: polling does not corroborate]" if name in ignored else ""
            print(f"  {line}{suffix}")
        print()
        _print_near_threshold(cfg, roster, hyps, as_of, facts)
    print("Ballot arbitrations (mutually exclusive candidacies):")
    for a in ballot.arbitrations:
        opts = ", ".join(
            f"{roster.candidats[c].nom} {p:.0%}"
            for c, p in zip(a.options, a.probabilities, strict=True)
        )
        print(f"  {a.bloc:16s} {opts}, none {a.p_none:.0%}")
    print()
    print("Independent candidacies (P on the ballot):")
    for cid, p in sorted(ballot.independent.items(), key=lambda kv: -kv[1]):
        if p >= 0.01:
            print(f"  {roster.candidats[cid].nom:28s} {p:5.0%}")

    if skipped:
        print()
        print(f"{len(skipped)} record(s) skipped:")
        for line in skipped:
            print("  ", line)

    _print_commission_coverage(cfg)
    _print_party_reviews()
    return 0


def _print_near_threshold(cfg, roster, hyps, as_of, facts) -> None:
    """Declared candidates sitting close to the corroboration line.

    A WARNING, never a failure, for the same reason the party summaries are:
    one candidate near an asserted line is a reason to look, not a reason to
    stop publishing a forecast. It used to fail the test suite, which failed
    the daily run, which left the site serving a month-old forecast while
    Lisnard crossed the line on his own.

    It fires most often on a DECLARATION YOUNGER THAN THE HALF-LIFE: 45 days
    of decay still contain the polls taken before anyone had heard the
    candidate was standing, so a real declaration reads as under-corroborated
    on its way up. Villepin declared on 2026-11-20 and read 0.21 a fortnight
    later while already being tested in a third of November's fields. Expect
    this to fire repeatedly as the field forms, and to resolve itself most
    times it does.

    When it does NOT resolve - a candidate parked beside the line for weeks -
    that is the case the line should not be deciding, and it belongs in
    `field.overrides` with a source.
    """
    from .model.field import build_ballot_model

    threshold = cfg.field_.declaration_corroboration
    plain = build_ballot_model(hyps, cfg=cfg, roster=roster, as_of=as_of, facts=None)
    pinned = set(cfg.field_.overrides or {})

    near = []
    for cid, value in (facts or {}).items():
        if value <= 0 or cid in pinned:
            continue
        p = plain.independent.get(cid)
        if p is None:
            for arb in plain.arbitrations:
                if cid in arb.options:
                    p = arb.probabilities[arb.options.index(cid)]
                    break
        if p is not None and abs(p - threshold) < NEAR_THRESHOLD_BAND:
            near.append((roster.candidats[cid].nom, p))

    if not near:
        return
    print(f"{len(near)} declared candidate(s) within {NEAR_THRESHOLD_BAND} of the "
          f"{threshold} corroboration line - the line is deciding their place on "
          "the ballot. Usually a declaration still being picked up; if one stays "
          "here, settle it in field.overrides:")
    for nom, p in sorted(near, key=lambda kv: -kv[1]):
        print(f"  {nom} tested at {p:.2f}")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for nom, p in near:
            print(f"::warning title=Candidate near the corroboration line::{nom} "
                  f"tested at {p:.2f}, threshold {threshold}")
    print()


def _print_party_reviews() -> None:
    """Party summaries nobody has re-read lately.

    A WARNING, never a failure: a stale description of a party is a reason to
    look at it, not a reason to stop publishing a forecast. It matters most
    between January and March 2027, when manifestos actually appear and
    `source: positions` should start becoming `source: programme`.
    """
    from . import parties

    try:
        payload = parties.build()
    except Exception as exc:  # noqa: BLE001
        print(f"\nwarning: could not read the party section ({exc})")
        return
    stale = [p for p in payload["partis"] if p["principes"].get("perime")]
    print()
    if not stale:
        print(f"Party summaries: all {len(payload['partis'])} checked within "
              f"{parties.STALE_AFTER_DAYS} days.")
        return
    print(f"{len(stale)} party summary/-ies not checked for over "
          f"{parties.STALE_AFTER_DAYS} days - re-read them against what the "
          "party now publishes, then update `revu` in config/partis.yaml:")
    for party in stale:
        print(f"  {party['nom']} (last checked {party['principes']['revu']})")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for party in stale:
            print(f"::notice title=Party summary needs re-reading::{party['nom']} "
                  f"(last checked {party['principes']['revu']})")


def _commission_coverage(cfg):
    """The feed-versus-Commission report, from cached verdicts only.

    `fetch` does the downloading; this never touches the network, so `audit`
    and `run` behave the same offline as on CI. Returns None if the catalog has
    never been fetched.
    """
    from .data import commission

    if not commission.CATALOG_FILE.exists():
        return None
    return commission.check(
        commission.feed_filenames(),
        as_of=dt.date.today(),
        since=cfg.polls.history_start,
        download=False,
    )


def _print_commission_coverage(cfg) -> None:
    from .data import commission

    report = _commission_coverage(cfg)
    print()
    if report is None:
        print("Commission catalog not fetched - run `presidentielle fetch`.")
        return
    print(f"Commission des sondages: {report.notices_considered} presidential notices "
          f"since {cfg.polls.history_start}, {report.in_feed} in the feed "
          f"(latest notice {report.latest_notice}).")
    lines = report.lines()
    if not lines:
        print("  every voting-intention notice is in the feed")
    for line in lines:
        print(f"  {line}")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        for cmd in commission.github_annotations(report):
            print(cmd)


def cmd_calibrate(args) -> int:
    """Fit the election-day error against the 2022 cycle."""
    from .calibration import calibrate

    cfg = load_model_config()
    res = calibrate()

    print("2022 first round, each institute's final poll within 14 days of the vote")
    print(f"  {res.n_polls} polls, {res.n_institutes} institutes, "
          f"{res.n_observations} candidate observations")
    print()
    print(f"  log-share error SD        {res.log_error_sd:.4f}")
    print(f"  mean signed log error     {res.mean_signed_log_error:+.4f}  "
          f"(a whole-field bias would show here)")
    print(f"  within-bloc correlation   {res.bloc_error_corr:.3f}")
    print()
    print("  largest average misses (log scale, + means the polls over-read):")
    for name, err in res.worst:
        print(f"    {name:16s} {err:+.3f}")
    print()
    print("FITTED VALUES for config/model.yaml -> election_day_error:")
    print(f"  r1_share_error_sd: {res.r1_share_error_sd:.4f}")
    print(f"  bloc_error_corr:   {res.bloc_error_corr:.3f}")
    if res.r2_error_points is not None:
        print()
        print(f"  second round: {res.r2_n_polls} final polls, mean miss on the "
              f"winner's share {res.r2_error_points:+.2f} points.")
        print("  ONE cycle and ONE matchup - reported, not fitted. r2_margin_error_sd")
        print("  stays a prior until a second cycle is available.")
    print()
    cur = cfg.election_day_error
    drift = abs(cur.r1_share_error_sd - res.r1_share_error_sd)
    print(f"config currently has r1_share_error_sd: {cur.r1_share_error_sd:.4f} "
          f"({'matches' if drift < 5e-4 else 'DIFFERS from'} the fit)")
    return 0


# The geometry parameters, the ones a stuck chain scrambles. sigma terms and
# the non-centred z's are excluded: they are nuisance and converge regardless.
RUNOFF_GEOMETRY = ["positions", "gamma", "abstain", "delta_front_republicain"]
RUNOFF_MAX_RHAT = 1.05
RUNOFF_MIN_ESS = 200
# Co-prime-ish stride, so retries land nowhere near each other.
RUNOFF_SEED_STRIDE = 7919
# How close to the corroboration threshold is close enough to mention.
NEAR_THRESHOLD_BAND = 0.10


def runoff_convergence(idata) -> tuple[float, float]:
    """(max r-hat, min bulk ESS) over the runoff model's geometry."""
    import arviz

    summary = arviz.summary(idata, var_names=RUNOFF_GEOMETRY)
    return float(summary["r_hat"].max()), float(summary["ess_bulk"].min())


def fit_until_converged(fit, check, first_seed: int, max_attempts: int = 3):
    """Fit, and refit with another seed while a chain is stuck.

    Separated from `cmd_run` so the RETRY ITSELF can be tested. An untested
    retry that silently never retries would reproduce the bug it exists to
    cover, which is how the failure notifier in `daily.yml` came to be half
    blind.

    Returns the last fit and the log of every attempt - which is published, so
    a retry is visible rather than hidden.
    """
    attempts: list[dict] = []
    idata = None
    for attempt in range(max_attempts):
        seed = first_seed + attempt * RUNOFF_SEED_STRIDE
        idata = fit(seed)
        rhat, ess = check(idata)
        attempts.append({"seed": seed, "rhat": round(rhat, 3), "ess": int(ess)})
        if rhat <= RUNOFF_MAX_RHAT and ess >= RUNOFF_MIN_ESS:
            if attempt:
                log.info("runoff fit converged on attempt %d (seed %d)",
                         attempt + 1, seed)
            break
        log.warning(
            "runoff fit did not converge (r-hat %.3f, bulk ESS %d) - a chain is "
            "stuck, which happens about one run in ten; retrying with another seed",
            rhat, ess,
        )
    return idata, attempts


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 2


def cmd_backtest(args) -> int:
    """Run the pipeline on the 2022 cycle and score it on the real result."""
    import datetime as _dt

    import arviz as az
    import numpy as _np

    from .backtest import (
        R1_2022,
        config_for_2022,
        load_archive,
        load_roster_2022,
        parse_nsppolls,
        score,
    )
    from .calibration import load_results
    from .data.surveys import weight as weight_surveys
    from .model.design import build_model_data
    from .model.field import build_ballot_model, draw_fields
    from .model.hierarchical import build_model, sample
    from .model.runoff import build_runoff_data, build_runoff_model
    from .model.simulate import simulate

    as_of = _dt.date.fromisoformat(args.as_of)
    if as_of >= R1_2022:
        return _fail(f"--as-of must be before the 2022 first round ({R1_2022})")

    cfg = load_model_config()
    if args.draws:
        from dataclasses import replace

        cfg = replace(
            cfg,
            sampling=replace(
                cfg.sampling, draws=args.draws, tune=args.draws,
                chains=2, sims_per_draw=4,
            ),
        )
        log.warning("SMOKE TEST: draws=%d", args.draws)

    if args.weight_exponent is not None:
        # For fitting the exponent itself: every other setting is held fixed so
        # the arms differ only in this. See scripts/fit_survey_weight.py.
        from dataclasses import replace

        cfg = replace(
            cfg,
            observation=replace(
                cfg.observation, survey_weight_exponent=args.weight_exponent
            ),
        )
        log.info("survey_weight_exponent overridden to %.2f", args.weight_exponent)

    history_start = _dt.date.fromisoformat(args.history_start)
    cfg = config_for_2022(cfg, history_start)
    roster = load_roster_2022()

    hyps, skipped = parse_nsppolls(
        load_archive(), roster=roster, as_of=as_of, history_start=history_start
    )
    if skipped:
        log.info("%d hypotheses skipped (unrecognised candidate)", len(skipped))
    first = [h for h in hyps if h.tour == 1]
    if len(first) < 20:
        return _fail(f"only {len(first)} first-round hypotheses before {as_of}")

    weighted = weight_surveys(hyps, exponent=cfg.observation.survey_weight_exponent)
    data = build_model_data(weighted, cfg=cfg, roster=roster)

    print(f"backtest as of {as_of} - {(R1_2022 - as_of).days} days before the vote")
    print(
        f"  {len(first)} first-round hypotheses, "
        f"{len({h.survey_key for h in first})} surveys, "
        f"{len(data.institut_names)} institutes"
    )
    print()

    model = build_model(data, cfg)
    idata = sample(model, cfg, progressbar=not args.quiet)
    post = idata.posterior
    strength_draws = post["strength_election"].stack(d=("chain", "draw")).values.T
    lambda_draws = post["lambda_bloc"].stack(d=("chain", "draw")).values.T

    # NO LOOKAHEAD here either: only declarations and withdrawals dated on or
    # before the cutoff are applied. The 2022 roster uses its own ids, so in
    # practice nothing matches and the backtest runs on the frequency proxy
    # alone - which is honest, since no equivalent candidacy feed exists for
    # 2022.
    bt_facts, _ = _candidacy_facts(cfg, as_of, quiet=True)
    bt_facts = {k: v for k, v in bt_facts.items() if k in set(data.candidate_ids)}
    ballot = build_ballot_model(
        hyps, cfg=cfg, roster=roster, as_of=as_of, facts=bt_facts
    )
    reference = _reference_field(ballot, data.candidate_ids)
    ref_shares = _reference_shares(
        reference, ballot, data, strength_draws, lambda_draws
    )

    # NO LOOKAHEAD. The 2022 measured transfers were published during the April
    # campaign, so a forecast dated before it cannot use them. The runoff here
    # is the unanchored model, and therefore weaker than what runs in production.
    #
    # The 2024 legislative duels are excluded for the same reason and far more
    # plainly: they happened two years AFTER the election being replayed.
    # `duels_2024` is left at its default of None below deliberately - this is
    # not an omission to be tidied up into matching the production call.
    rdata = build_runoff_data(
        data.runoffs,
        candidate_ids=data.candidate_ids,
        bloc_keys=data.bloc_keys,
        candidate_bloc=data.candidate_bloc,
        r1_shares=ref_shares,
        roster=roster,
    )
    rmodel = build_runoff_model(rdata, cfg, data.bloc_keys, transfers=None)
    import pymc as pm

    with rmodel:
        ridata = pm.sample(
            draws=cfg.sampling.draws,
            tune=cfg.sampling.tune,
            chains=cfg.sampling.chains,
            target_accept=cfg.sampling.target_accept,
            random_seed=cfg.sampling.seed + 2,
            progressbar=not args.quiet,
            nuts_sampler="nutpie",
        )
    rp = ridata.posterior
    runoff_draws = {
        "positions": rp["positions"].stack(d=("chain", "draw")).values.T,
        "gamma": rp["gamma"].stack(d=("chain", "draw")).values,
        "delta": rp["delta_front_republicain"].stack(d=("chain", "draw")).values,
        "abstain": rp["abstain"].stack(d=("chain", "draw")).values.T,
    }

    rng = _np.random.default_rng(cfg.sampling.seed)
    n_sims = strength_draws.shape[0] * cfg.sampling.sims_per_draw
    fields = draw_fields(ballot, data.candidate_ids, n_sims, rng)
    result = simulate(
        strength_draws=strength_draws,
        lambda_draws=lambda_draws,
        runoff_draws=runoff_draws,
        fields=fields,
        candidate_bloc=data.candidate_bloc,
        n_blocs=data.n_blocs,
        rn_index=data.bloc_keys.index("rn"),
        cfg=cfg,
        rng=rng,
        candidate_ids=data.candidate_ids,
    )

    sc = score(result, roster, load_results(), as_of)
    sc.n_polls = len({h.survey_key for h in first})
    sc.n_hypotheses = len(first)

    print(f"{'candidate':24s} {'actual':>7s} {'forecast':>9s} {'90% interval':>18s}  in90")
    for r in sc.rows:
        mark = "yes" if r["inside_90"] else "NO"
        print(
            f"  {r['nom']:22s} {100 * r['actual']:6.2f}% {100 * r['q50']:8.2f}% "
            f"  [{100 * r['q05']:5.1f}%, {100 * r['q95']:5.1f}%]  {mark}"
        )
    print()
    print(f"  median absolute error   {sc.mae_points:.2f} points")
    print(f"  CRPS                    {sc.crps_points:.3f} points  (lower is better)")
    print(f"  90% interval coverage   {sc.coverage_90:.0%}  (nominal 90%)")
    print(f"  50% interval coverage   {sc.coverage_50:.0%}  (nominal 50%)")
    print()
    print("  the two who actually reached the runoff:")
    for cid, p in sc.p_qualify_actual.items():
        print(f"    {roster.candidats[cid].nom:22s} P(round 2) = {p:.0%}")
    print(f"  P(Macron elected) = {sc.p_win_actual:.0%}   (he was)")
    top2 = ", ".join(roster.candidats[c].nom for c in sc.predicted_top2)
    print(f"  model's own top two: {top2}")
    print()
    rhat = float(
        az.rhat(idata, var_names=["strength_election"])["strength_election"].max()
    )
    print(f"  max R-hat {rhat:.3f}")
    print()
    print("  CAVEAT: the random-walk scale and the election-day error are both")
    print("  fitted on this same cycle, so interval coverage here is partly")
    print("  circular. What is NOT circular: the point predictions, the ballot")
    print("  simulation, and which pair the model puts into the runoff.")

    if args.json:
        from pathlib import Path

        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(sc.as_dict(), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        print(f"  wrote {out}")
    return 0


def cmd_run(args) -> int:
    import arviz as az

    from . import changes, history, trackrecord
    from . import scenarios as scenarios_mod
    from .calibration import load_results
    from .commentary import write_commentary
    from .data import legislatives_2024
    from .data.transfers import load as load_transfers
    from .model.design import build_model_data
    from .model.field import build_ballot_model, draw_fields, fixed_field
    from .model.hierarchical import build_model, sample
    from .model.runoff import build_runoff_data, build_runoff_model
    from .model.simulate import simulate
    from .outputs import build_forecast, model_fingerprint, write_json

    paths.ensure_dirs()
    # Read the previous archive first: write_json below adds a new file to
    # the same directory, and 'most recent run' would then mean this one.
    previous = changes.previous_run(paths.RUNS)
    cfg = load_model_config()
    if getattr(args, "seed", None):
        # Same data, different randomness. The point is to see how much of a
        # change between two runs is the model and how much is the sampler and
        # the simulation; a published run never passes this.
        from dataclasses import replace as _replace
        cfg = _replace(cfg, sampling=_replace(cfg.sampling, seed=args.seed))
        log.warning("SEED OVERRIDE: %d - for reproducibility checks", args.seed)
    if args.draws:
        # Smoke-test override. Never used for a published run: the workflow
        # calls `run` with no overrides so the config alone decides.
        from dataclasses import replace
        cfg = replace(cfg, sampling=replace(cfg.sampling, draws=args.draws,
                                            tune=args.draws, chains=2,
                                            sims_per_draw=4))
        log.warning("SMOKE TEST: draws=%d, results are not publishable", args.draws)
    roster = load_roster()
    hyps, weighted, skipped = _load(cfg, roster, force=args.refresh)
    if skipped and not args.allow_skipped:
        # FAILS CLOSED, and deliberately louder than the roster itself.
        #
        # Skipping a hypothesis is the safe response to an unknown candidate -
        # far better than guessing a bloc, which would corrupt the substitution
        # structure. But safe is not the same as acceptable: it silently
        # narrows the evidence, and a forecast published on a narrowed field
        # looks exactly like one published on the full field.
        #
        # This happened. Karim Bouamrane first appeared in an OpinionWay survey
        # on 2026-09-09; the run of 2026-09-13 skipped three hypotheses, warned
        # in its logs, published anyway, and nothing failed until the NEXT day's
        # test caught it. Two days of forecasts were computed on a field the
        # roster could not fully read.
        #
        # Stale but correct beats fresh but quietly wrong: the site keeps
        # serving the last good forecast while this is fixed.
        print(
            f"error: {len(skipped)} record(s) could not be read, so the forecast "
            "would be built on a narrowed field:",
            file=sys.stderr,
        )
        for line in skipped:
            print(f"  {line}", file=sys.stderr)
        print(
            "\nAdd the candidate(s) to config/candidats_2027.yaml with their bloc. "
            "To publish anyway, knowing the field is incomplete, pass --allow-skipped.",
            file=sys.stderr,
        )
        return 2
    data = build_model_data(weighted, cfg=cfg, roster=roster)
    as_of = max(h.fin for h in hyps)

    log.info("fitting first-round model")
    model = build_model(data, cfg)
    idata = sample(model, cfg, progressbar=not args.quiet)

    post = idata.posterior
    strength_draws = post["strength_election"].stack(d=("chain", "draw")).values.T
    lambda_draws = post["lambda_bloc"].stack(d=("chain", "draw")).values.T
    log.info("posterior: %d draws", strength_draws.shape[0])

    # Runoff stage, on posterior-mean first-round shares under the reference
    # ballot (see runoff.py on why two stages is acceptable here).
    facts, fact_notes = _candidacy_facts(cfg, as_of)
    ballot = build_ballot_model(
        hyps, cfg=cfg, roster=roster, as_of=as_of, facts=facts
    )
    reference = _reference_field(ballot, data.candidate_ids)
    ref_shares = _reference_shares(
        reference, ballot, data, strength_draws, lambda_draws
    )

    log.info("fitting runoff transfer model on %d hypotheses", len(data.runoffs))
    rdata = build_runoff_data(
        data.runoffs,
        candidate_ids=data.candidate_ids,
        bloc_keys=data.bloc_keys,
        candidate_bloc=data.candidate_bloc,
        r1_shares=ref_shares,
        roster=roster,
    )
    # Anchor the transfer model on the 2022 measurements. Without them the
    # front republicain is estimated only from hypothetical 2027 matchups.
    try:
        transfers, t_skipped = load_transfers(results=load_results())
        for line in t_skipped:
            log.warning("2022 transfers: %s", line)
        log.info("anchoring runoff on %d measured 2022 transfers", len(transfers))
    except FileNotFoundError as exc:
        log.warning("no 2022 transfers (%s); runoff rests on 2027 polls alone", exc)
        transfers = None

    # And on the 2024 legislative duels, the most recent real measurement of
    # anti-RN transfer there is. Partially pooled, not pooled: see runoff.py on
    # why a legislative election is not allowed to set a presidential level.
    duels_2024 = None
    if cfg.second_tour.legislatives_2024:
        try:
            duels_2024 = legislatives_2024.build(data.bloc_keys)
            for line in duels_2024.dropped:
                log.info("2024 duels: dropped %s", line)
            log.info(
                "anchoring runoff on %d measured 2024 legislative duels "
                "(%.1f%% of first-round vote unplaceable)",
                len(duels_2024), 100 * duels_2024.unmapped_share,
            )
        except (FileNotFoundError, ValueError) as exc:
            # Not fatal: the forecast stood on 2022 and the 2027 polls before
            # this data existed and still can. But it must be visible, because
            # the alternative is a quietly different model.
            log.warning("no 2024 duels (%s); runoff rests on 2022 and 2027", exc)

    # RETRY ON A STUCK CHAIN, with the evidence for why that is legitimate.
    #
    # About one run in ten, one chain of four wanders into high gamma during
    # warm-up, the proximity softmax saturates, its gradients flatten and it
    # can no longer move bloc positions back past one another. Measured on
    # 2026-10-09 (`scripts/check_runoff_convergence.py`): three chains at gamma
    # 3.72 and one stuck at 12.04, with the left-right axis SCRAMBLED - the
    # radical left placed right of the socialists, the mainstream right left of
    # the centre.
    #
    # That is not a rival explanation of the data. The stuck chain fits 21 log
    # units worse - about a billion times less likely - and sits roughly 8
    # sigma from its own prior. It is a chain that cannot get out, not a mode
    # worth averaging over, so re-running past it is not seed-shopping.
    #
    # SINCE FIXED AT THE SOURCE: `positions` is now drawn with an `ordered`
    # transform (see runoff.py), which took the miss rate from 1 in 10 to 0 in
    # 10 and roughly doubled bulk ESS. This retry is kept as a backstop and
    # should essentially never fire; if it starts firing, something else has
    # changed. `initvals` remain useless - nutpie ignores them.
    #
    # Each attempt is logged and the count is published. If every attempt
    # misses, the run still fails closed below.
    import pymc as pm

    def _fit(seed: int):
        rmodel = build_runoff_model(
            rdata, cfg, data.bloc_keys, transfers=transfers, duels_2024=duels_2024
        )
        with rmodel:
            return pm.sample(
                draws=cfg.sampling.draws,
                tune=cfg.sampling.tune,
                chains=cfg.sampling.chains,
                target_accept=cfg.sampling.target_accept,
                random_seed=seed,
                progressbar=not args.quiet,
                nuts_sampler="nutpie",
            )

    ridata, attempts = fit_until_converged(_fit, runoff_convergence, cfg.sampling.seed + 1)
    rp = ridata.posterior
    # Does the transfer model reproduce the runoffs it was fitted to? This is
    # the check that matters most for P(win): the runoff decides the
    # presidency, and a transfer model that misses the tested matchups is
    # asserting something the polls contradict.
    _mu = rp["mu"].mean(("chain", "draw")).values
    _resid = _mu - rdata.y
    _worst = int(np.argmax(np.abs(_resid)))
    # And did the runoff model CONVERGE? `max_rhat` above covers only the
    # first-round model, so the transfer fit - which decides P(win) - was
    # published for weeks with nobody looking. A bad fit here moves the
    # headline while nothing else on the page looks wrong: goodness of fit
    # does NOT catch it, because the stuck chain's MAE is unremarkable.
    _rsum = az.summary(ridata, var_names=RUNOFF_GEOMETRY)
    runoff_fit = {
        "mae_points": round(float(np.abs(_resid).mean()) * 100, 2),
        "bias_points": round(float(_resid.mean()) * 100, 2),
        "worst_matchup": rdata.labels[_worst],
        "worst_error_points": round(float(_resid[_worst]) * 100, 2),
        "max_rhat": round(float(_rsum["r_hat"].max()), 3),
        "min_ess_bulk": int(_rsum["ess_bulk"].min()),
        # Published so a retry is visible rather than hidden: more than one
        # entry means a chain got stuck and the fit was re-run.
        "tentatives": attempts,
    }
    # The same thresholds the retry uses, so the two cannot drift apart and
    # leave a run retrying three times and then publishing anyway.
    if (runoff_fit["max_rhat"] > RUNOFF_MAX_RHAT
            or runoff_fit["min_ess_bulk"] < RUNOFF_MIN_ESS):
        # FAILS CLOSED, like an unreadable roster. This fit is bimodal across
        # seeds - see runoff.py - and a run that lands in the second mode
        # reports a materially different P(win) while every other number on the
        # page looks entirely normal. MAE does not catch it. Publishing anyway
        # would put a probability on a public page that the model does not
        # actually support.
        print(
            f"error: the runoff transfer model did not converge "
            f"(r-hat {runoff_fit['max_rhat']}, bulk ESS "
            f"{runoff_fit['min_ess_bulk']}).\n"
            "P(win) rests entirely on this fit, and a bad one is invisible in "
            "every other figure.\n"
            "Re-run - this is seed-dependent and usually clears. To publish "
            "anyway, knowing the probabilities are unreliable, pass "
            "--allow-unconverged.",
            file=sys.stderr,
        )
        if not args.allow_unconverged:
            return 2
    log.info(
        "runoff fit: MAE %.2f pts, bias %+.2f pts, worst %s %+.1f pts",
        runoff_fit["mae_points"], runoff_fit["bias_points"],
        runoff_fit["worst_matchup"], runoff_fit["worst_error_points"],
    )
    runoff_draws = {
        "positions": rp["positions"].stack(d=("chain", "draw")).values.T,
        "gamma": rp["gamma"].stack(d=("chain", "draw")).values,
        "delta": rp["delta_front_republicain"].stack(d=("chain", "draw")).values,
        "abstain": rp["abstain"].stack(d=("chain", "draw")).values.T,
    }

    rng = np.random.default_rng(cfg.sampling.seed)
    n_sims = strength_draws.shape[0] * cfg.sampling.sims_per_draw

    if args.scenario:
        fields = fixed_field(data.candidate_ids, args.scenario.split(","), n_sims)
        scenario_name = args.scenario
    else:
        fields = draw_fields(ballot, data.candidate_ids, n_sims, rng)
        scenario_name = "modele"

    log.info("simulating %d worlds", n_sims)
    result = simulate(
        strength_draws=strength_draws,
        lambda_draws=lambda_draws,
        runoff_draws=runoff_draws,
        fields=fields,
        candidate_bloc=data.candidate_bloc,
        n_blocs=data.n_blocs,
        rn_index=data.bloc_keys.index("rn"),
        cfg=cfg,
        rng=rng,
        candidate_ids=data.candidate_ids,
    )

    def _simulate_field(fields_, rng_):
        return simulate(
            strength_draws=strength_draws,
            lambda_draws=lambda_draws,
            runoff_draws=runoff_draws,
            fields=fields_,
            candidate_bloc=data.candidate_bloc,
            n_blocs=data.n_blocs,
            rn_index=data.bloc_keys.index("rn"),
            cfg=cfg,
            rng=rng_,
            candidate_ids=data.candidate_ids,
        )

    # Named ballots need no refit - the field is applied after sampling - so
    # these cost one extra simulation pass each, not another 45 minutes.
    scenario_defs = scenarios_mod.load()
    scenarios_mod.validate(scenario_defs, roster)
    scenario_out = scenarios_mod.run_all(
        scenario_defs,
        reference=reference,
        candidate_ids=data.candidate_ids,
        roster=roster,
        simulate_fn=_simulate_field,
        n_sims=n_sims,
        seed=cfg.sampling.seed,
    )

    trend = _build_trend(post, reference, data, cfg)
    summary = surveys.summarise(weighted)
    recent = _recent_polls(hyps, roster, limit=12)

    diag = {
        "min_ess_bulk": float(az.ess(idata, var_names=["strength_election"])
                              ["strength_election"].min()),
        "max_rhat": float(az.rhat(idata, var_names=["strength_election"])
                          ["strength_election"].max()),
        "lambda_bloc": {
            b: round(float(post["lambda_bloc"].mean(("chain", "draw")).values[i]), 3)
            for i, b in enumerate(data.bloc_keys)
        },
        "delta_front_republicain": round(float(rp["delta_front_republicain"].mean()), 3),
        "n_transferts_2022": 0 if transfers is None else len(transfers),
        "n_duels_2024": 0 if duels_2024 is None else len(duels_2024),
        "delta_legislatif": (
            round(float(rp["delta_legislatif"].mean()), 3)
            if "delta_legislatif" in rp else None
        ),
        "gamma_legislatif_ratio": (
            round(float((rp["gamma_2024"] / rp["gamma"]).mean()), 3)
            if "gamma_2024" in rp else None
        ),
        "candidacy_facts": fact_notes,
        "runoff_fit": runoff_fit,
        "sigma_excess": round(float(post["sigma_excess"].mean()), 4),
        # Posterior walk scales, back on a per-day basis so they can be
        # compared directly with the fitted 0.0142 from fit_walk_scale.py.
        # Pinned scales are not in the posterior; report the config value so
        # the diagnostic line means the same thing either way.
        "sigma_cand_per_day": (
            cfg.latent.rw_sd_per_day_prior
            if cfg.latent.pin_walk_scales
            else round(float(post["sigma_cand"].mean()) / np.sqrt(cfg.grid_days), 4)
        ),
        "sigma_bloc_per_day": (
            cfg.latent.bloc_rw_sd_per_day_prior
            if cfg.latent.pin_walk_scales
            else round(float(post["sigma_bloc"].mean()) / np.sqrt(cfg.grid_days), 4)
        ),
        "walk_scales_pinned": cfg.latent.pin_walk_scales,
        "skipped_records": len(skipped),
        "skipped_detail": skipped,
        "n_first_round_hypotheses": data.meta["n_first_round_hypotheses"],
        "n_second_round_hypotheses": data.meta["n_second_round_hypotheses"],
        "pinned_blocs": data.meta["unidentified_blocs"],
    }

    fingerprint = model_fingerprint(
        paths.MODEL_CONFIG,
        [
            paths.ROOT / "src/presidentielle/model/hierarchical.py",
            paths.ROOT / "src/presidentielle/model/simulate.py",
            paths.ROOT / "src/presidentielle/model/runoff.py",
            paths.ROOT / "src/presidentielle/model/field.py",
        ],
    )

    payload = build_forecast(
        result=result,
        roster=roster,
        cfg=cfg,
        ballot=ballot,
        trend=trend,
        poll_summary={k: str(v) if isinstance(v, dt.date) else v for k, v in summary.items()},
        recent_polls=recent,
        diagnostics=diag,
        fingerprint=fingerprint,
        as_of=as_of,
        scenario=scenario_name,
    )
    payload["scenarios"] = scenario_out
    payload["palmares"] = trackrecord.build()
    payload["historique"] = history.build()
    comparison = changes.compare(payload, previous)
    payload["changement"] = {
        **comparison.as_dict(),
        "texte": changes.describe(comparison, payload),
    }
    payload["commentaire"] = write_commentary(payload, roster)
    # Which published polls this forecast does NOT include, so the gap travels
    # with the numbers instead of living only in a CI log.
    coverage = _commission_coverage(cfg)
    payload["diagnostics"]["couverture_commission"] = (
        coverage.as_dict() if coverage else None
    )
    # How far the transfer model has moved each duel away from the runoff
    # polls, in points. The single biggest judgement in the forecast, and
    # until this it could only be inferred from a win probability.
    from . import secondround

    transfers = secondround.compare(
        payload["duels"], roster, hyps, as_of=as_of
    )
    payload["diagnostics"]["second_tour"] = secondround.as_dict(transfers)

    write_json(payload, paths.SITE_DATA / "forecast.json")
    # The party records are static - they change when a config changes, not
    # when the model runs - but they are rewritten here so the published pair
    # can never be out of step with each other. It is a small file.
    _write_parties(payload)
    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    write_json(payload, paths.RUNS / f"{stamp}.json")

    print()
    change_text = payload["changement"]["texte"]["en"]
    if change_text:
        print(change_text)
    print(f"as of {as_of} - {payload['election']['jours_restants']} days out")
    print(f"{'candidate':26s} {'P(ballot)':>10s} {'P(round 2)':>11s} {'P(win)':>8s}  first round")
    for c in payload["candidats"][:9]:
        q = c["share"]
        print(
            f"  {c['nom']:24s} {c['p_standing']:9.0%} {c['p_qualify']:10.0%} "
            f"{c['p_win']:7.0%}   {q['q50']:.1%} [{q['q05']:.1%}-{q['q95']:.1%}]"
        )
    print()
    print("most likely runoffs:")
    for d in payload["duels"][:5]:
        print(f"  {d['nom_a']} vs {d['nom_b']}: {d['p_matchup']:.0%} likely, "
              f"{d['nom_a']} wins {d['p_a_wins']:.0%}, "
              f"{d['nom_a']} on {d['part_a']:.1%}")
    print()
    print("second round, model against the polls it departs from:")
    for line in transfers.lines():
        print(f"  {line}")
    print()
    print(f"max R-hat {diag['max_rhat']:.3f}, min ESS {diag['min_ess_bulk']:.0f}")
    return 0


def _reference_field(ballot, candidate_ids: list[str]) -> np.ndarray:
    """The single most likely ballot: each arbitration's favourite, plus every
    independent candidacy more likely than not."""
    present = {c for c, p in ballot.independent.items() if p >= 0.5}
    for arb in ballot.arbitrations:
        best = max(
            zip(arb.options, arb.probabilities, strict=True), key=lambda kv: kv[1]
        )
        if best[1] >= arb.p_none:
            present.add(best[0])
    row = np.array([c in present for c in candidate_ids], dtype=bool)
    if row.sum() < 2:  # pragma: no cover
        raise ValueError("reference ballot has fewer than two candidates")
    return row


def _reference_shares(
    reference: np.ndarray, ballot, data, strength_draws, lambda_draws
) -> np.ndarray:
    """A first-round share for EVERY polled candidate, not just the ones on the
    reference ballot.

    The runoff stage needs a base for each finalist of each tested matchup, and
    institutes test matchups involving candidates the reference ballot excludes
    - Bardella above all, since the RN arbitration resolves to Le Pen.

    Reading his share straight off the reference ballot gives ZERO, which is
    what it did: every Bardella runoff was fitted with him holding no
    first-round votes. It cost 14.5 points on Bardella-versus-Melenchon and
    inflated the whole runoff MAE from 1.97 to 3.54, while looking like tension
    between the 2022 and 2027 evidence.

    So a candidate missing from the reference ballot is priced on the ballot he
    would actually be on: his own arbitration resolved in his favour, or, for an
    independent candidacy, simply added.
    """
    from .model.simulate import nested_logit_shares

    strength = strength_draws.mean(axis=0)[None, :]
    lam = lambda_draws.mean(axis=0)[None, :]

    shares = nested_logit_shares(
        strength, lam, reference[None, :], data.candidate_bloc, data.n_blocs
    )[0]

    index = {c: i for i, c in enumerate(data.candidate_ids)}
    for j, cid in enumerate(data.candidate_ids):
        if reference[j]:
            continue
        field = reference.copy()
        # Drop whoever currently holds this candidate's arbitration slot, so
        # the bloc still fields exactly one.
        for arb in ballot.arbitrations:
            if cid in arb.options:
                for other in arb.options:
                    k = index.get(other)
                    if k is not None:
                        field[k] = False
                break
        field[j] = True
        alt = nested_logit_shares(
            strength, lam, field[None, :], data.candidate_bloc, data.n_blocs
        )[0]
        shares[j] = alt[j]
    return shares


def _build_trend(post, reference: np.ndarray, data, cfg) -> dict:
    """Median share over time under the reference ballot."""
    from .model.simulate import nested_logit_shares

    strength = post["strength"].mean(("chain", "draw")).values  # (T, C)
    lam = post["lambda_bloc"].mean(("chain", "draw")).values  # (K,)
    T = strength.shape[0]
    shares = nested_logit_shares(
        strength,
        np.repeat(lam[None, :], T, axis=0),
        np.repeat(reference[None, :], T, axis=0),
        data.candidate_bloc,
        data.n_blocs,
    )
    return {
        "dates": [d.isoformat() for d in data.grid_dates],
        "reference_field": [
            c for c, on in zip(data.candidate_ids, reference, strict=True) if on
        ],
        "series": {
            cid: [round(float(x), 5) for x in shares[:, i]]
            for i, cid in enumerate(data.candidate_ids)
            if reference[i]
        },
    }


def _recent_polls(hyps, roster, limit: int) -> list[dict]:
    from .data.polls import NOTICE_BASE

    first = sorted([h for h in hyps if h.tour == 1], key=lambda h: h.fin, reverse=True)
    seen: set = set()
    out = []
    for h in first:
        if h.survey_key in seen:
            continue
        seen.add(h.survey_key)
        top = sorted(h.shares.items(), key=lambda kv: -kv[1])[:4]
        out.append(
            {
                "institut": h.institut,
                "commanditaire": h.commanditaire,
                "debut": h.debut.isoformat(),
                "fin": h.fin.isoformat(),
                "echantillon": h.echantillon,
                "notice": h.notice,
                "notice_url": NOTICE_BASE if h.notice else "",
                "tete": [
                    {"id": c, "nom": roster.candidats[c].nom, "part": round(v, 4)}
                    for c, v in top
                ],
            }
        )
        if len(out) >= limit:
            break
    return out


def main(argv: list[str] | None = None) -> int:
    # The summary prints names with accents and a typographic minus sign. A
    # Windows console defaults to cp1252, which cannot encode U+2212, so a run
    # that had already fitted and written its JSON exited 1 on the final print.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(prog="presidentielle")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("fetch", help="refresh the cached poll file").set_defaults(fn=cmd_fetch)
    sub.add_parser(
        "partis", help="rebuild site/data/partis.json (party records and principles)"
    ).set_defaults(fn=cmd_partis)
    sub.add_parser("audit", help="describe the data and the ballot model").set_defaults(
        fn=cmd_audit
    )
    sub.add_parser(
        "calibrate", help="fit the election-day error against the 2022 cycle"
    ).set_defaults(fn=cmd_calibrate)

    bt = sub.add_parser(
        "backtest", help="run the pipeline on the 2022 cycle and score it"
    )
    bt.add_argument("--as-of", required=True, help="cutoff date, e.g. 2021-09-01")
    bt.add_argument("--history-start", default="2021-01-01")
    bt.add_argument("--draws", type=int, help="override draws/tune for a smoke test")
    bt.add_argument("--quiet", action="store_true")
    bt.add_argument("--json", help="write the score to this path")
    bt.add_argument(
        "--weight-exponent",
        type=float,
        help="override observation.survey_weight_exponent (for fitting it)",
    )
    bt.set_defaults(fn=cmd_backtest)

    run = sub.add_parser("run", help="fit, simulate and write the site JSON")
    run.add_argument("--refresh", action="store_true", help="re-download polls first")
    run.add_argument(
        "--allow-skipped",
        action="store_true",
        help="publish even though some records could not be read (field incomplete)",
    )
    run.add_argument(
        "--allow-unconverged",
        action="store_true",
        help="publish even though the runoff fit did not converge (P(win) unreliable)",
    )
    run.add_argument("--quiet", action="store_true", help="no sampling progress bar")
    run.add_argument("--draws", type=int, help="override draws/tune for a smoke test")
    run.add_argument(
        "--seed", type=int,
        help="override the sampling seed, to measure how much the published "
             "figures move between runs on identical data",
    )
    run.add_argument(
        "--scenario",
        help="comma-separated candidate ids to fix the ballot, e.g. MLP,EP,JLM,BR,RG",
    )
    run.set_defaults(fn=cmd_run)

    args = p.parse_args(argv)
    _setup_logging(args.verbose)
    return args.fn(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
