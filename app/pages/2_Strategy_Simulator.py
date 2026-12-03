"""Strategy Simulator: rank every legal pit plan for a race, with uncertainty."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402, TC002
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from _shared import (  # noqa: E402
    N_SIMS_DEFAULT,
    N_SIMS_MAX,
    N_SIMS_STEP,
    PIT_LOSS_INPUT_MAX_S,
    PIT_LOSS_INPUT_MIN_S,
    PIT_LOSS_INPUT_STEP_S,
    SC_MULTIPLIER_MAX,
    SC_MULTIPLIER_STEP,
    footer,
    pick_race,
    race_model,
    settings,
)
from tyresim.app_data import (  # noqa: E402
    cumulative_gaps,
    distribution,
    sc_probability,
    with_overrides,
)
from tyresim.eval.policy_report import confirmed_text, rule_text, summary_line  # noqa: E402
from tyresim.logging import get_logger  # noqa: E402
from tyresim.sim.engine import SimulationError  # noqa: E402
from tyresim.sim.optimise import OptimiseError, OptimiseResult, optimise  # noqa: E402
from tyresim.sim.policy import (  # noqa: E402
    PolicyError,
    PolicyResult,
    base_plans,
    evaluate_policies,
)
from tyresim.sim.race import RaceModel, RaceModelError  # noqa: E402
from tyresim.sim.strategy import Strategy, StrategyError  # noqa: E402
from tyresim.viz.plots import (  # noqa: E402
    cumulative_gap_figure,
    distribution_figure,
    pit_window_figure,
    policy_gain_figure,
    sc_sensitivity_figure,
)

st.set_page_config(page_title="Strategy Simulator", page_icon="🏁", layout="wide")
st.title("Strategy simulator")
st.markdown(
    "Every legal plan (two dry compounds at least, stints within the tyre lives teams ran "
    "here) is scored with expected values; the best are then raced thousands of times "
    "against the **same** random Safety Cars, slow stops and lap noise (common random "
    "numbers), so differences between plans are not luck of the draw."
)

cfg = settings()
LOG = get_logger("app.strategy")
SC_MODE_HELP = {
    "model": "random Safety Cars and VSCs (season risk adjusted for this venue's history)",
    "off": "no neutralisations",
    "forced": "exactly one Safety Car per race, at a random lap",
    "replay": "the race's real Safety Car / VSC periods, in every simulated race",
}


def _overridden(season: int, round_num: int, sc_mult: float, pit_loss: float | None) -> RaceModel:
    return with_overrides(race_model(season, round_num), sc_multiplier=sc_mult, pit_loss_s=pit_loss)


@st.cache_data(max_entries=16, show_spinner="Simulating...")
def _optimise(
    season: int,
    round_num: int,
    n_sims: int,
    seed: int,
    max_stops: int,
    sc_mult: float,
    pit_loss: float | None,
) -> OptimiseResult:
    return optimise(
        _overridden(season, round_num, sc_mult, pit_loss),
        n_sims=n_sims,
        seed=seed,
        max_stops=max_stops,
        min_stint=cfg.sim_min_stint_laps,
        n_top=cfg.n_top_strategies,
        per_family=cfg.stage1_max_per_family,
        window_tolerance_s=cfg.pit_window_tolerance_s,
        table_rows=cfg.optimise_table_rows,
    )


@st.cache_data(max_entries=16)
def _distribution(
    season: int,
    round_num: int,
    labels: tuple[str, ...],
    n_sims: int,
    seed: int,
    sc_mode: str,
    sc_mult: float,
    pit_loss: float | None,
) -> np.ndarray:
    race = _overridden(season, round_num, sc_mult, pit_loss)
    return distribution(race, [Strategy.parse(x) for x in labels], n_sims, seed, sc_mode)


@st.cache_data(max_entries=16, show_spinner="Trying Safety Car reactions...")
def _policies(
    season: int,
    round_num: int,
    n_sims: int,
    seed: int,
    max_stops: int,
    sc_mult: float,
    pit_loss: float | None,
) -> PolicyResult:
    """Reaction rules for the optimiser's best plans, under the page's settings."""
    opt = _optimise(season, round_num, n_sims, seed, max_stops, sc_mult, pit_loss)
    bases, baseline = base_plans(opt, cfg.sim_policy_base_plans)
    return evaluate_policies(
        _overridden(season, round_num, sc_mult, pit_loss),
        bases,
        n_sims=n_sims,
        seed=seed,
        min_stint=cfg.sim_min_stint_laps,
        kinds_options=cfg.sim_policy_kinds,
        min_gain_s=cfg.sim_policy_min_gain_s,
        confirm_z=cfg.sim_policy_confirm_z,
        baseline=baseline,
        context={"baseline_note": opt.baseline_note},
    )


def _clock(seconds: float) -> str:
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{int(h)}:{int(m):02d}:{s:04.1f}"


entry = pick_race("sim", need_sim=True)
if entry is None:
    footer()
    st.stop()

try:
    base_race = race_model(entry.season, entry.round)
except RaceModelError as exc:
    st.error(f"This race can't be simulated: {exc}")
    footer()
    st.stop()

with st.sidebar.form("sim-controls"):
    n_sims = st.slider(
        "Simulated races", N_SIMS_STEP, N_SIMS_MAX, N_SIMS_DEFAULT, N_SIMS_STEP, key="sim-n-sims"
    )
    sc_mult = st.slider(
        "Safety Car risk multiplier",
        0.0,
        SC_MULTIPLIER_MAX,
        1.0,
        SC_MULTIPLIER_STEP,
        help="Scales this circuit's fitted per-lap Safety Car / VSC risk (the 'model' mode "
        "the ranking uses). 0 = a clean race. 'forced' and 'replay' ignore it.",
        key="sim-sc-mult",
    )
    use_pit = st.checkbox("Override pit loss", key="sim-use-pit")
    fitted_pit = float(base_race.pit.median_s)
    pit_value = st.number_input(
        "Median pit loss (s)",
        min_value=PIT_LOSS_INPUT_MIN_S,
        max_value=PIT_LOSS_INPUT_MAX_S,
        # Clamped so an implausible fitted value can't break the widget; the
        # page warns about it below.
        value=round(min(max(fitted_pit, PIT_LOSS_INPUT_MIN_S), PIT_LOSS_INPUT_MAX_S), 1),
        step=PIT_LOSS_INPUT_STEP_S,
        help="Time lost by a green-flag stop vs staying out (pit lane + stationary).",
        key="sim-pit",
    )
    max_stops = st.select_slider(
        "Most stops", options=[1, 2, 3], value=cfg.max_stops, key="sim-max-stops"
    )
    seed = int(st.number_input("Seed", min_value=0, value=cfg.random_seed, step=1, key="sim-seed"))
    sc_mode = st.selectbox(
        "Safety Cars in the distribution chart",
        list(SC_MODE_HELP),
        format_func=lambda m: f"{m}: {SC_MODE_HELP[m]}",
        key="sim-sc-mode",
    )
    st.form_submit_button("Simulate", type="primary")

pit_loss = float(pit_value) if use_pit else None
race = with_overrides(base_race, sc_multiplier=sc_mult, pit_loss_s=pit_loss)

cols = st.columns(4)
cols[0].metric("Laps", race.n_laps)
cols[1].metric("Compounds", " / ".join(c[0] for c in race.compounds))
cols[2].metric("Median pit loss", f"{race.pit.median_s:.1f} s")
cols[3].metric("P(Safety Car or VSC)", f"{sc_probability(race):.0%}")
if not cfg.pit_loss_min_s <= base_race.pit.median_s <= cfg.pit_loss_max_s:
    st.warning(
        f"The fitted median pit loss ({base_race.pit.median_s:.1f} s) is outside the plausible "
        f"{cfg.pit_loss_min_s:g}-{cfg.pit_loss_max_s:g} s band; "
        "treat this race's results with care."
    )
if race.excluded_compounds:
    st.info(
        "Not in the search: "
        + "; ".join(f"{c.title()} ({why})" for c, why in race.excluded_compounds.items())
    )

try:
    result = _optimise(entry.season, entry.round, n_sims, seed, max_stops, sc_mult, pit_loss)
except (OptimiseError, SimulationError) as exc:
    st.error(str(exc))
    footer()
    st.stop()

best = result.rows[0]
base = result.baseline
st.success(
    f"**Recommended: {best.strategy.label}** ({best.strategy.n_stops} stop"
    f"{'s' if best.strategy.n_stops > 1 else ''}), expected model race time {_clock(best.mean)} "
    f"(P10-P90 {_clock(best.p10)} to {_clock(best.p90)}; no standing start, so compare plans, "
    "not the clock with the real race)."
    + (
        ""
        if base is None
        else " It is the most common real plan here."
        if base.strategy == best.strategy
        else f" It beats the most common real plan, {base.strategy.label}, in "
        f"{best.p_beats_baseline:.0%} of simulated races."
        if best.p_beats_baseline is not None
        else f" The most common real plan was {base.strategy.label}."
    )
)
if base is None:
    st.caption(f"No baseline: {result.baseline_note}")
elif result.baseline_note:
    st.caption(f"Baseline note: {result.baseline_note}")

table = pd.DataFrame(
    [
        {
            "Plan": (
                f"{s.strategy.label} (baseline)"
                if base is not None and s.strategy == base.strategy
                else s.strategy.label
            ),
            "Stops": s.strategy.n_stops,
            "Mean": _clock(s.mean),
            "Gap to best (s)": round(s.mean - best.mean, 1),
            "Gap P10 / P90 (s)": f"{s.gap_p10:+.1f} / {s.gap_p90:+.1f}",
            "Spread P10-P90 (s)": round(s.p90 - s.p10, 1),
            "Bad-case CVaR-90 (s)": round(s.cvar90 - best.mean, 1),
            # The baseline's own row would read 0 % (it never beats itself): left blank.
            "P(beats baseline)": (
                None if base is not None and s.strategy == base.strategy else s.p_beats_baseline
            ),
            "Rank, no SC / one SC": (
                "-" if s.rank_no_sc is None else f"{s.rank_no_sc} / {s.rank_forced_sc}"
            ),
            "Pit windows (in-laps)": ", ".join(
                f"stop {w.stop}: {w.first}-{w.last}" for w in result.windows_for(s.strategy.family)
            ),
        }
        # The baseline gets its own row when it isn't the best of its sequence, so its
        # gap, spread and CVaR are shown next to the plans it is compared with.
        for s in [*result.rows, *([base] if base is not None and base not in result.rows else [])]
    ]
)
st.subheader("Ranked plans (best of each compound sequence, plus the baseline)")
st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    column_config={"P(beats baseline)": st.column_config.NumberColumn(format="percent")},
)
st.caption(
    f"{result.n_candidates:,} legal plans scored, {result.n_simulated} simulated "
    f"{result.n_sims:,} times (seed {result.seed}). Gap P10/P90: the gap to the best plan "
    "race by race, so the Safety Car swing every plan shares cancels out. CVaR-90: the mean "
    "of the worst 10 % of races, relative to the best plan's mean."
)

shown = list(result.rows[:5])
if base is not None and base not in shown:
    shown.append(base)
labels = tuple(s.strategy.label for s in shown)
try:
    times = _distribution(
        entry.season, entry.round, labels, n_sims, seed, sc_mode, sc_mult, pit_loss
    )
    reference = base.strategy if base is not None else best.strategy
    gaps = cumulative_gaps(race, [s.strategy for s in result.rows[:3]], reference)
except (SimulationError, StrategyError) as exc:
    st.error(f"Couldn't draw the distribution: {exc}")
    footer()
    st.stop()
if sc_mode == "replay":
    events = race.sc_events
    if events:
        st.caption(
            f"Replaying the race's {len(events)} real neutralisation period(s): "
            + ", ".join(f"{e.kind} laps {e.start_lap}-{e.end_lap}" for e in events)
            + ". The ranking above uses the modelled Safety Car risk."
        )
    else:
        st.info(
            "This race has no recorded Safety Car / VSC periods, so replay is the same as "
            "'off'. The ranking above uses the modelled risk."
        )
elif sc_mode != "model":
    st.caption(
        f"This chart uses Safety Cars '{sc_mode}'; the ranking above uses the modelled risk."
    )
view = st.radio(
    "Distribution view",
    ["Gap to the best plan, race by race", "Race time"],
    horizontal=True,
    help="Safety Cars slow every plan together; the race-by-race gap removes that shared "
    "swing and shows the difference the plan itself makes.",
)
st.plotly_chart(
    distribution_figure(
        times,
        list(labels),
        base.strategy.label if base else None,
        paired=view.startswith("Gap"),
    ),
    width="stretch",
)
st.plotly_chart(cumulative_gap_figure(gaps, reference.label), width="stretch")

plans = [
    (
        s.strategy.label,
        list(zip(s.strategy.compounds, s.strategy.stint_lengths(race.n_laps), strict=True)),
        [(w.stop, w.first, w.last) for w in result.windows_for(s.strategy.family)],
    )
    for s in result.rows
]
st.plotly_chart(pit_window_figure(plans, race.n_laps), width="stretch")
st.plotly_chart(
    sc_sensitivity_figure(
        [(s.strategy.label, s.mean_no_sc, s.mean, s.mean_forced_sc) for s in result.rows]
    ),
    width="stretch",
)

st.subheader("React to a Safety Car?")
st.markdown(
    "A stop while the field is neutralised costs less than a normal one. For each of the "
    'best plans, this tries rules like *"box on the first Safety Car between laps 20 and '
    "27\"*: the plan's next stop moves to the Safety Car lap if the plan still obeys the "
    "stint rules. The window is chosen on one set of simulated races and judged on a fresh "
    f"set, so a lucky window can't flatter itself. A rule must save at least "
    f"{cfg.sim_policy_min_gain_s:g} s on average, and it is 'confirmed' only if it still "
    "clearly helps on the fresh races."
)
try:
    pol = _policies(entry.season, entry.round, n_sims, seed, max_stops, sc_mult, pit_loss)
except (PolicyError, SimulationError, StrategyError) as exc:
    LOG.error(
        "policy_failed",
        season=entry.season,
        round=entry.round,
        n_sims=n_sims,
        seed=seed,
        sc_mult=sc_mult,
        pit_loss=pit_loss,
        error=str(exc),
    )
    st.error(
        f"Couldn't evaluate Safety Car reactions: {exc}. Try fewer stops or reset the overrides."
    )
else:
    st.info(summary_line(pol))
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Plan": s.policy.base.label + (" (baseline)" if s.is_baseline else ""),
                    "Reaction rule": rule_text(s),
                    "Average saving (s)": f"{s.saving_mean:+.2f} ± {s.saving_se:.2f}",
                    "Confirmed": confirmed_text(s),
                    "Reacts in": s.trigger_rate,
                    "Saving when it reacts (s)": (
                        None
                        if s.saving_when_triggered is None
                        else round(s.saving_when_triggered, 1)
                    ),
                    "Faster / slower than fixed": f"{s.p_faster:.0%} / {s.p_slower:.0%}",
                    "Mean with the rule": _clock(s.policy_mean),
                }
                for s in pol.rows
            ]
        ),
        hide_index=True,
        width="stretch",
        column_config={"Reacts in": st.column_config.NumberColumn(format="percent")},
    )
    if any(s.policy.reacts for s in pol.rows):
        st.plotly_chart(
            policy_gain_figure(
                [
                    (s.policy.base.label, s.saving_mean, s.saving_when_triggered, s.trigger_rate)
                    for s in pol.rows
                ]
            ),
            width="stretch",
        )
    else:
        st.info(
            "No plan gets a reaction rule here; the table says why for each one"
            + (" (the Safety Car risk is set to 0)." if sc_mult == 0 else ".")
        )
    st.caption(
        f"Windows chosen on seed {pol.seed}, judged on seed {pol.scoring_seed} "
        f"({pol.n_sims:,} races each, modelled Safety Car risk). The SC stop cost is an "
        "assumed value and the savings scale with it. Time only: in a real race most of the "
        "field pits under the Safety Car too (queues, lost places), which this single-car "
        "model doesn't see, so treat the savings as likely optimistic."
    )

with st.expander("Model inputs for this race"):
    st.markdown(
        f"- Degradation slopes: {race.beta_source}\n"
        f"- Fresh-tyre offsets: {race.offset_source}\n"
        f"- Pit loss: median {race.pit.median_s:.1f} s, P(slow stop) {race.pit.p_slow:.0%}; "
        + "; ".join(f"{k}: {v}" for k, v in race.pit.sources.items())
        + "\n- Safety Car risk: "
        + "; ".join(f"{k}: {v}" for k, v in race.hazard.sources.items())
        + f"\n- Stint caps (laps): {dict(race.caps)}"
    )
    for flag in race.flags:
        st.warning(flag)
st.caption(
    "Single-car race time with no traffic: teams also weigh track position, rivals and "
    "undercuts, which this model does not simulate."
)
footer()
