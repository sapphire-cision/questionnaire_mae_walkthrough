# Design notes: the time axis and the masking strategies

These notes cover two design choices in this walkthrough. Everything here describes the synthetic
teaching implementation in `src/qmae/`.

## The time axis

Three rules, all implemented in `src/qmae/timeline.py` and checked in `tests/test_timeline.py`:

1. **Time is rebuilt as days from baseline.** Each study's session labels are parsed into days from
   that study's baseline (`baseline` and `day_0` are day 0, `week_2` is day 14, `month_3` is day 90).
   Studies with different, irregular schedules then share one continuous axis.
2. **Where session labels give order but no duration, the time value is null.** Labels such as
   `visit_2` or `wave_3` say which visit came first and nothing about how far apart visits were.
   Their time is stored as null, never guessed from a typical spacing, and the model receives a
   learned "time unknown" vector for those tokens. Order is still kept, from true numeric sorting of
   the labels (`wave_2` before `wave_10`). A study whose labels mix the two kinds is refused.
3. **A test fails if time collapses.** If a study's timed labels all map to the same value, or if
   label order and day order disagree, `check_not_collapsed` raises `TimeAxisError`. The synthetic
   generator includes two invented studies with order-only labels, so the null path runs in every
   demo and test, and `test_harmonized_synthetic_time_axis` confirms that the timed studies keep a
   real spread of values.

## Masking strategies

Training hides a different set of tokens in every batch. `src/qmae/mask_policy.py` combines three
policies, and a token is hidden if any of them selects it.

| policy | what it hides | what it teaches | failure it guards against |
|---|---|---|---|
| random | each response independently, with `masking.random_rate` | fill in a response from whichever others happen to be shown | a model that only works for one fixed missingness pattern |
| whole instrument | every item of one instrument at one visit, with `masking.instrument_prob` | predict a questionnaire from other questionnaires | a model that leans on sibling items and fails when a study never gave that form |
| future visits | every visit from a random cut point onward, with `masking.future_prob` | predict a later visit from earlier ones at the later visit's time | a model with no reason to use the time axis at all |

Guarantees, each covered by a test in `tests/test_mask_policy.py`:

* padding is never hidden;
* each participant always retains a visible token, so the encoder always has input;
* any participant with more than one token gets a hidden token, so every row contributes loss;
* changing the values of hidden tokens changes neither the encoder output nor the predictions. The
  encoder excludes hidden tokens as attention keys and also zeroes their values, so this holds even
  if one of the two protections were removed by mistake.

Evaluation masks are separate from training masks. They are fixed per participant and visit (seeded
by the evaluation seed and a hash of the participant key), so every method is scored against one
shared set of held-back cells, and the selection does not change if the table is reordered.

## Why the loss ignores visible tokens

The reconstruction loss in `src/qmae/objectives.py` is computed on hidden positions only. A visible
response is part of the input, so scoring its reconstruction rewards copying, and on data where most
responses are visible that copying term can dominate the gradient. `tests/test_objectives.py` changes
every visible and padded target and checks that the loss does not move.
