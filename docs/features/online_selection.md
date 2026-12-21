# Online Algorithm Selection

`asf.online` extends ASF with selectors that keep learning while instances
arrive and whose distribution may drift.

## Interaction contract

```python
schedule = selector.propose(features_of_one_instance)  # [(algo, budget), ...]
# ... run the scheduled algorithms ...
selector.observe(Observation(instance_id, features, runtimes, censored, cutoff))
```

The first entry of a schedule is the selected (primary) algorithm; further
entries are extra runs for information gathering, with the same budget as the
primary run. Only executed algorithms are reported back, so the selector's
data is partially observed.

Inside `propose` and `observe`, `AbstractOnlineSelector` runs the same steps
for every selector:

```text
propose:  record = _select(features)                 # subclass -> PredictionRecord
          extras = gate.extras(GateContext(...))      # extra-run gate
          last_prediction_ = record + extras          # logged per step

observe:  buffer.append(obs); _observe(obs)           # subclass learns
          gate.observe(last_prediction_, obs)         # gate sees the outcome
          signal = detector.update(...)               # feature or scalar detector
          if signal.drift: on_drift(signal)           # drift responses
          every retrain_every instances: retrain()
          re-reference the detector if the model was rebuilt
```

## Writing a selector

Subclass `AbstractOnlineSelector` and implement:

| Hook | Purpose |
|---|---|
| `_fit_initial(features, performance)` | Initial model from the fully observed warm start (may be empty: cold start) |
| `_select(features) -> PredictionRecord` | Decision for one instance |
| `_observe(observation)` | Learn from the feedback (the buffer is already updated) |

Optional capability hooks, used by drift responses and retrain policies:
`_retrain()`, `_reset_model()`, `_discount_history(factor)`,
`_boost_exploration(factor, steps)`. A selector that does not implement a
hook cannot be combined with a response that needs it; this fails at `fit`.

Class attributes: `RESULT_MODE` (default scoring mode),
`SUPPORTS_COLD_START` (`False` for `StaticOnlineSelector`) and
`MANAGES_DETECTOR_FIT` (the selector calls `fit_detector()` itself, as the
Rook selector does at the end of its reference period).

All hyperparameters (discounts, windows, thresholds) are constructor
parameters. Constructor arguments are captured automatically as
`init_params_` and written to every result file.

### Prediction record

`PredictionRecord` (`asf.online.prediction`) is what a selector decided for
one instance. The base class adds the gate's `extras` and the `instance_id`
and keeps it as `selector.last_prediction_`.

| Field | Meaning |
|---|---|
| `chosen`, `budget` | Primary algorithm and its run budget (`<= 0` = cutoff) |
| `predicted_runtime` | Predicted performance of `chosen` on the raw stream scale, or `None` |
| `score`, `scores` | Selector-internal score of `chosen` / of every algorithm (higher = preferred) |
| `uncertainty` | Selector-defined uncertainty (higher = less sure), or `None` |
| `candidates` | The selector's nominees for extra runs, most useful first |
| `extras` | Extra algorithms actually scheduled (set by the base class) |

Built-in selectors: the Rook selector fills `score`/`scores` with pairwise
votes and nominates its `n_additional` sampled algorithms, and `uncertainty`
is `None`. Bandits fill `score`/`scores` with the policy scores (UCB index,
Thompson sample), nominate all other arms by descending score, and fill
`uncertainty` and `predicted_runtime` (see [Bandit selectors](bandits.md#extra-runs)).
`predicted_runtime` is `None` for the Rook selector.

### Extra-run gate

A gate (`asf.online.gate`) decides which extra algorithms run:

```python
class AbstractExtraRunGate(ABC):
    needs_instance_score: bool = False
    def extras(self, context: GateContext) -> Sequence[str]: ...
    def observe(self, prediction: PredictionRecord, observation: Observation) -> None: ...
    def reset(self) -> None: ...
```

Only `extras` must be implemented. `observe` is called once per instance
after the scheduled algorithms ran, with the final record (including the
extras) and the observation, for gates that track what their extras cost or
yielded (e.g. a compute budget). `reset` is called when the selector is
fitted. Both do nothing by default.

`GateContext` carries the prediction record, the nominees (`candidates`),
all algorithms, the instance features, the step, and optionally the
detector's per-instance score (`instance_score`, computed only if
`needs_instance_score`), the previous detector signal and the steps since the
last drift. `context.ranked_alternatives()` lists all other algorithms, the
nominees first and then by descending score.

`AllNomineesGate(n=None)` runs the first `n` nominees (all by default) and is the
default gate, so every selector keeps its built-in behaviour: the Rook
selector runs `n_additional` extras, the bandits none. `NoExtrasGate()` runs
none. `AfterDriftGate(gate)` runs every algorithm on the first instance
after a drift signal and leaves all other instances to `gate`; if every run of
that round times out, `max_rounds` (default 1, `None` = no limit) allows
repeating it on the next instances until an algorithm finishes.
`PeriodicGate(every, gate)` does the same on every `every`-th instance, with
no detector (the control for `AfterDriftGate`). The selector
rejects unknown algorithms and drops duplicates and the primary choice from a
gate's answer.

#### Criteria: when is an extra run worth it?

A criterion gate (`ScoreGate`) rates every instance with one number, "how
much reason is there for an extra run here?", and runs extras on the
instances with the highest ratings:

| Gate | Rates an instance by | Needs |
|---|---|---|
| `UncertaintyGate` | the selector's uncertainty | `PredictionRecord.uncertainty` (frugal pairwise, EPM, bandits) |
| `CloseCallGate` | how close the two best entries of `scores` are (vote gap, predicted-runtime gap) | `PredictionRecord.scores` (pairwise selectors, EPM, bandits) |
| `UnfamiliarityGate` | the detector's per-instance score | a feature detector with `score` (PCA, KS ensemble) |
| `TimeoutRiskGate` | the predicted runtime of the chosen algorithm | `PredictionRecord.predicted_runtime` (EPM, bandits) |
| `RandomGate` | nothing: a random share `rate` of instances (baseline at equal budget) | — (`rate` only) |

All of them are in `asf.online.gate`. Each takes exactly one of two rules:

```python
from asf.online.gate import (
    CloseCallGate, RandomGate, TimeoutRiskGate, UncertaintyGate, UnfamiliarityGate
)

UncertaintyGate(threshold=0.25)              # fixed: uncertainty >= 0.25
UncertaintyGate(rate=0.2, random_state=0)    # the 20% most uncertain recent instances
CloseCallGate(max_gap=1)                     # fixed: the two best differ by at most 1 vote
CloseCallGate(rate=0.2, relative=True)       # gap relative to the larger score
UnfamiliarityGate(rate=0.2)                  # needs detector=... on the selector
TimeoutRiskGate(threshold=0.8 * cutoff)      # fixed: predicted runtime in seconds
RandomGate(rate=0.2, random_state=0)         # any 20% of instances, at random
```

* **Fixed threshold.** Fire if the rating reaches the threshold. Its scale
  is the criterion's and the selector's, so thresholds are not comparable
  across methods. Instances without a rating never fire.
* **Rate `q`.** Fire on the share `q` of instances with the highest ratings
  among the last `window_size=200` rated instances, i.e. above the `1 - q`
  quantile of the recent ratings. `q = 0` never runs extras and `q = 1`
  always does (Rook et al.'s "always two" with `n=1`). Sweeping `q` gives
  every selector and criterion a cost-versus-quality curve on the same axis.
  Equal ratings are separated at random (seeded by the gate's
  `random_state`), so discrete ratings such as vote gaps also give a rate of
  `q`. Instances without a rating fire with probability `q`; a criterion the
  selector cannot provide therefore gives random extras at the same cost,
  which is the baseline a criterion has to beat.

  Exactly: with `g` earlier ratings in the window above the current one, `e`
  equal to it and `k` ratings in the window, the gate fires if
  `(g + u * (e + 1)) / (k + 1) < q`, `u` uniform in `[0, 1)`.
* The rate is `q` while the ratings are stable. When they rise, e.g. after a
  drift, the gate fires more often until the window has turned over.
* When a gate fires it runs the first `n=1` nominees. If the selector
  nominates none (bandits), it runs the first `n` of
  `context.ranked_alternatives()`. This also applies if the frugal selector's
  `timeout_filter` removed all nominees.
* `TimeoutRiskGate` needs no cutoff under a rate (ranking by predicted
  runtime is ranking by runtime/cutoff). `OnlineEPMSelector` and the bandits
  predict PAR10, so their predictions can exceed the cutoff.
* The criterion's rating is not written to the result files, except where it
  is a logged column anyway (`pred_uncertainty`, `instance_score`,
  `pred_runtime`).

A new criterion is a subclass of `ScoreGate` with one method,
`_score(context) -> float | None` (higher = more reason for an extra run).

## Scoring and protocols

`run_prequential(selector, stream, n_warmstart, ...)` evaluates
test-then-train. Per instance it logs both result modes:

* `cost_primary`: PAR-k of the primary run,
* `cost_best_of_scheduled`: best PAR-k among all scheduled runs (parallel
  runs, as in Rook et al.),

and `user_cost`, the one selected by `result_mode` (default: the selector's
`RESULT_MODE`). `compute_cost` is the summed capped runtime of everything
that ran. `summary()` reports `mean_user_cost` and `closed_gap` for the
selected mode and both modes separately (`mean_cost_primary`,
`closed_gap_best_of_scheduled`, ...).

SBS is the single best algorithm on the *evaluated* stream (in hindsight), in
both protocols, so closed gaps are comparable across warm and cold starts.
With a warm start, the single best on the prefix is reported as
`sbs_cost_warmstart` / `closed_gap_warmstart`. VBS ties are broken by the
stream's algorithm order.

Two protocols are supported, chosen by `n_warmstart` (logged as
`meta["protocol"]`):

* `"warm"` (`n_warmstart >= 1`): the selector is fitted on a fully observed
  prefix. Offline AS methods (`StaticOnlineSelector`) need this protocol.
* `"cold"` (`n_warmstart == 0`): OAS methods start without data.

By default, lower runtime is better. For `maximize=True`, higher quality
scores are better: SBS, VBS, `best_of_scheduled`, and closed gap all use that
direction. Use `cutoff=inf` and unlimited run budgets, since quality scores
do not reveal whether a time-limited run would finish. In this mode the cost
columns contain quality scores; `compute_cost` is NaN.

## Drift detection and responses

Two kinds of detectors (`asf.online.drift`) can be passed as `detector=`:

* `AbstractDriftDetector`, feature-based: `fit(features, performance)`,
  `update(features, performance) -> DriftSignal`, optional `score(features)`
  per instance, `reset(...)`. It is fitted on the buffer right after a warm
  start, or after `detector_reference_size` instances on a cold start.
* `AbstractScalarDriftDetector`, for ADWIN/EDDM-style methods on one number
  per instance: `update(value, censored=False) -> DriftSignal`, `reset()`.
  It needs a `drift_statistic`: any callable that turns
  `(observation, prediction)` into a `(value, censored)` pair (or `None`).
  `LogRuntimeResidual` gives `log(observed) - log(predicted)` runtime of the
  primary run; censored runs are passed on as lower bounds
  (`censored="emit"`) or dropped (`"skip"`).

When the detector signals drift, `on_drift(signal)` runs the configured
`drift_response` (one or a list, `asf.online.retraining`):

| Response | Selector hook | Implemented by |
|---|---|---|
| `RereferenceResponse()` | none | every selector (only re-references the detector) |
| `RetrainResponse()` | `_retrain` | `OnlinePairwiseSelector` (the default with a detector), `OnlineEPMSelector` |
| `ResetResponse()` | `_reset_model` | bandits (`reset_arms`), `OnlineEPMSelector` |
| `ReweightResponse(factor)` | `_discount_history` | planned |
| `RaiseExplorationResponse(factor, steps)` | `_boost_exploration` | planned |

After a retrain or reset the detector is re-referenced (refitted on the
buffer, or reset if scalar). `retrain_every=N` retrains after
every N stream instances, independently of drift signals; if a drift
response already retrained on that instance, it does not retrain again.

`PCAReconstructionDetector` re-implements the NannyML-style detector used by
Rook et al.: standardise, fit a PCA (65% variance), and flag chunks whose mean
reconstruction error leaves a band of 3 reference standard deviations. Shifts
that stay inside the retained principal subspace do not change the error and
are not detected. `reference_errors="cross_validated"` gives more honest
thresholds than NannyML's in-sample errors when the reference set is small.

`KSSubspaceEnsembleDetector` detects covariate drift with univariate
Kolmogorov-Smirnov tests on feature subspaces, after EDFS (Korycki and
Krawczyk, 2019). It only looks at features, never at performance:

```python
from asf.online.drift import KSSubspaceEnsembleDetector

detector = KSSubspaceEnsembleDetector(
    n_subspaces=10, subspace_size=0.1, window_size=50, alpha=0.01, random_state=0
)
selector = OnlinePairwiseSelector(detector=detector, reference_period=100)
```

* Every `stride` instances (default: `window_size`) each monitored feature is
  compared between the reference data and the last `window_size` instances.
  A subspace has drifted if a strict majority of its tests reject at level
  `alpha`; the detector signals drift if any subspace has. The signal's
  `score` is the largest share of rejecting tests in a subspace (drift above
  0.5); `last_votes_` shows which features rejected.
* `subspaces="guided"` builds the subspaces with the paper's greedy
  round-robin algorithm. The paper rates features by mutual information with
  the class label; here a candidate is rated by its mean absolute Spearman
  correlation with the features already in the subspace, so no labels or
  runtimes are needed. `"random"` draws them at random, and a list of
  feature-name groups (e.g. ASlib feature groups) fixes them.
* `score(features)` is the per-instance share of a subspace's features that
  lie outside the min-max range of the reference data (maximum over
  subspaces), for gates that want an out-of-distribution score.
* Features that end up in no subspace are not monitored; check `subspaces_`.
  With few features a subspace is small (one feature if `0.1 * d <= 1`), the
  vote then protects less against false alarms.
* The reference is the selector's buffer at the time of fitting. Right after
  a drift it still mixes old and new instances, so the detector keeps
  signalling until the buffer has turned over. `reference_size=window_size`
  uses only the newest instances as reference (the paper's behaviour) and
  avoids this, but a return to an earlier regime then counts as drift again.

`OneClassDriftDetector` is OCDD (Gözüaçık and Can, 2021): a one-class SVM
learns what the current instances look like, and drift is signalled when too
many recent instances fall outside of it. It only looks at features:

```python
from asf.online.drift import OneClassDriftDetector

detector = OneClassDriftDetector(
    window_size=250, threshold=0.3, baseline="cross_validated"
)
selector = OnlinePairwiseSelector(detector=detector, reference_period=100)
```

* The SVM is trained on the reference data (the selector's buffer) and labels
  every new instance as typical or outlier. Once `window_size` instances have
  arrived, the outlier share of the last `window_size` instances is checked
  after every instance. The signal's `score` is that share minus
  `baseline_share_` (drift at `threshold` or more).
* On drift the detector keeps the newest `threshold * window_size` instances
  and retrains the SVM on them, with or without a drift response. The next
  check follows once the window is full again. Because it re-references
  itself, `reset(...)` does nothing: the selector's request to refit on its
  buffer after a retrain is ignored.
* The defaults are the paper's (`window_size=250`, `threshold=0.3`,
  `nu=0.5`, `baseline="none"`). With them the detector signals every
  `window_size - threshold * window_size` instances even without drift: a
  one-class SVM with `nu=0.5` calls about half of all typical instances
  outliers, which is above the threshold. Lowering `nu` only helps for few
  features, since an SVM retrained on the few kept instances rejects much of
  the typical data as well.
* `baseline="cross_validated"` (not in the paper) corrects this. At every
  training it estimates by cross-validation which share of typical instances
  the SVM calls outliers (`baseline_share_`), and drift is signalled if the
  window exceeds that share by `threshold`. Use it unless the paper's exact
  behaviour is wanted.
* `score(features)` is the negated SVM decision value (positive = outside
  the learned region, larger = further out), for gates that want an
  out-of-distribution score. Its scale changes with every retraining.
* Features are median-imputed and standardised before the SVM; both are
  refitted with every training. The detector is deterministic.
* Detection takes up to about one window: enough outliers have to
  accumulate. Like every feature detector it reacts to any change of the
  feature distribution, whether or not the best algorithm changes, and
  misses changes in performance that leave the features untouched.

### ADWIN and EDDM on runtime residuals

`ADWINDetector` and `EDDMDetector` (`asf.online.drift.scalar`) are
performance-based: they do not look at features but at how far the observed
runtime of the primary run is from the selector's prediction. They need a
selector that predicts runtimes (`OnlineEPMSelector`) and a `drift_statistic`:

```python
import math
from asf.online.drift import ADWINDetector, EDDMDetector, LogRuntimeResidual
from asf.online.imputation import ExpectedImputer
from asf.online.retraining import RetrainResponse

selector = OnlineEPMSelector(
    target_transform="log10", imputation=ExpectedImputer(),  # predict runtimes, not PAR10
    detector=ADWINDetector(value_range=(-math.log(10), math.log(10)), direction="up"),
    # or: detector=EDDMDetector(error_threshold=math.log(2)),
    drift_statistic=LogRuntimeResidual(),
    drift_response=RetrainResponse(),
)
```

* **ADWIN** (Bifet and Gavaldà, 2007) keeps a window of recent residuals and
  drops its oldest part whenever two parts of the window have clearly
  different means; a shrinking window is the drift signal. `delta` (default
  0.002) bounds the false alarm rate. This is the exact algorithm (Figure 1
  of the paper), not the approximate ADWIN2; an update costs one pass over
  the window. `bound="variance"` is the test the paper uses in practice,
  `"hoeffding"` the rigorous, more conservative one. The signal's `score` is
  the window mean.
* ADWIN assumes values in `[0, 1]`. `value_range=(low, high)` rescales other
  ranges and clips values outside. The default is the paper's `(0, 1)`; for
  log residuals set it, e.g. to a factor of 10 either way as above.
* `direction="up"` (not in the paper) signals only when the residuals rose,
  i.e. the algorithm became slower than predicted. The default `"both"` also
  signals when the predictions improve, e.g. while a model is still learning.
* **EDDM** (Baena-García et al., 2006) watches the distance between errors
  and signals when errors get closer together: warning if `p + 2s` of the
  distances falls below `alpha=0.95` of its maximum, drift below
  `beta=0.90`, tested once `min_errors=30` errors were seen. EDDM is defined
  for classification errors; here a value above `error_threshold` is an
  error (default `log(2)`: more than twice as slow as predicted). The
  signal's `score` is the ratio; `drift_warning` is logged per step.
* **Timeouts.** A censored run only gives a lower bound of the residual
  (`LogRuntimeResidual(censored="emit")`). Both detectors pass it through a
  rule from `asf.online.imputation` first (`imputation=`):

  | Rule | A censored residual becomes |
  |---|---|
  | `None` / `CutoffImputer()` (default) | the bound itself |
  | `DropCensored()` | nothing; the instance is skipped |
  | `ExpectedImputer()` | the expected value above the bound |
  | `SampledImputer()` | a random draw above the bound (`random_state`) |

  The last two use a normal belief with the mean and spread of the uncensored
  residuals seen since the last reset; without two such values they return
  the bound. An imputed value is never below the bound. With `DropCensored`
  a drift that turns solved runs into timeouts is invisible. For EDDM the
  threshold is applied after the rule, so with the default rule a timeout is
  an error only if its bound is above the threshold.
* After a retrain or reset the detector starts from scratch. Without a drift
  response ADWIN keeps its shrunken window and EDDM restarts itself.

## Result files (schema v1)

```python
result = run_prequential(selector, stream, n_warmstart=100, stream_seed=0,
                         metadata={"config": "pilot-01"})
result.save("results/run-0")           # needs pip install 'asf[online]'
result = OnlineResult.load("results/run-0")
```

A run is a directory with `steps.parquet` (one row per evaluated instance)
and `meta.json` (everything else). Parquet columns use only `string`,
`int64`, `float64` and `bool`. JSON never contains NaN or Infinity
(non-finite values are `null`).

| Column | Type | Meaning |
|---|---|---|
| `step` | int64 | 0-based position in the evaluated stream (warm-start prefix excluded) |
| `instance_id` | string | `str()` of the instance id |
| `primary` | string | Algorithm the selector chose |
| `extras` | string | JSON list of extra scheduled algorithms, in order |
| `runs` | string | JSON `{algorithm: {"runtime": float, "censored": bool}}` for every executed algorithm, in schedule order; runtime capped at the budget |
| `n_runs` | int64 | Distinct algorithms executed |
| `pred_runtime`, `pred_score`, `pred_uncertainty` | float64 | Prediction record of the primary choice (NaN if not available) |
| `scores` | string | JSON `{algorithm: score}` of the selector for every algorithm it scored (votes, UCB index, ...; higher = preferred), 6 significant digits; `null` if it has none |
| `rival_probs` | string | JSON `{algorithm: p}`, probability that it beats the primary choice, for pairs with a trained model (frugal selector); `null` for other selectors |
| `instance_score` | float64 | Detector's per-instance score passed to the gate (NaN if not requested) |
| `primary_runtime`, `primary_censored` | float64, bool | Observed (capped) runtime of the primary run and whether it was censored |
| `cost_primary`, `cost_best_of_scheduled` | float64 | PAR-k under both result modes |
| `user_cost` | float64 | The one matching `result_mode` |
| `compute_cost` | float64 | Summed capped runtimes of all executed runs |
| `vbs_cost`, `vbs_algorithm` | float64, string | Oracle cost and algorithm (ties by algorithm order) |
| `sbs_cost` | float64 | PAR-k of the single best algorithm on the evaluated stream |
| `sbs_cost_warmstart` | float64 | PAR-k of the single best on the warm-start prefix (NaN for cold) |
| `retrained` | bool | Selector retrained at this step |
| `drift_signal`, `drift_warning`, `detector_score` | bool, bool, float64 | Detector output |
| `drift_statistic` | float64 | Value fed to a scalar detector |
| `response` | string | Drift responses executed, comma-joined |
| `selector_seconds`, `detector_seconds` | float64 | Wall-clock of `propose` + `observe` without detector time, and inside detector calls |

`meta.json` keys: `schema_version`; `asf` (`version`, `commit`, `dirty`,
`commit_source` = `"git"`, `"direct_url"` or `"unknown"`); `selector`
(`class`, `params` with nested components as `{class, params}`); `stream`
(`name`, `seed`, `n_instances`, `n_evaluated`, `cutoff` (null = infinite),
`algorithms`, `n_features`, `drift_points`, `transition_intervals`, all in
`step` indexing); `protocol`; `n_warmstart`; `seed` (the selector's
`random_state`); `result_mode`; `par_factor`; `maximize`;
`sbs_algorithm_stream`; `sbs_algorithm_warmstart` (null for cold);
`retrain_steps`; `drift_steps`; `retrain_seconds`; `created_utc`; `extra`
(from `metadata=`).

Adding columns or keys keeps `schema_version`; renaming, removing or changing
the meaning of one bumps it. `load` rejects newer versions.

## Building blocks

| Module | Purpose |
|---|---|
| `asf.online.base` | `AbstractOnlineSelector`, `Observation`, `StepTrace` |
| `asf.online.prediction` | `PredictionRecord` |
| `asf.online.gate` | extra-run gates, `ScoreGate` (threshold or rate) and its criteria |
| `asf.online.buffer` | sliding window with partially observed performance |
| `asf.online.imputation` | rules for learning from censored runs (Tornede et al.) |
| `asf.online.drift` | drift detectors (when to reconfigure) and drift statistics |
| `asf.online.retraining` | retrain policies and drift responses |
| `asf.online.selectors` | online selectors (how to reconfigure) |
| `asf.online.streams` | streams with injected drift |
| `asf.online.evaluation` | prequential evaluation, metrics, result files |

## Selectors

* `StaticOnlineSelector`: any offline ASF selector, never updated (lower
  bound; warm start only).
* `OnlinePairwiseSelector`: partial one-vs-one selector with selectable
  `variant="paper"` and `variant="code"` implementations.
* `FrugalPairwiseSelector`: one-vs-one selector that runs a second algorithm
  only when it is unsure (Kuş et al.); see [Frugal pairwise selector](frugal_pairwise.md).
* `OnlineEPMSelector`: one runtime model per algorithm (Degroote et al.,
  2018), see below.
* Bandits (`UCBSelector`, `ThompsonSamplingSelector`, `LinUCBSelector`,
  `LinTSSelector`) and their non-stationary variants: see
  [Bandit selectors](bandits.md).

The paper variant supports `additional_strategy="uniform"` or
`"error_guided"` (sampling inversely to estimated pairwise accuracy). The
Jeroen-code variant supports `"least_observed"` or `"cost_based"` (weights
`1 +` in-sample F1 error). The latter follows the code's maximizing-quality
assumption, so configure it with `maximize=True`. ASF estimates the paper
variant's pairwise accuracy with cross-validation; the paper's accuracy
weighting does not specify this estimation procedure.

### OnlineEPMSelector (runtime models)

The regression-based method of Degroote et al. (2018). Every algorithm has
its own regression model (default: a random forest with R `randomForest`
defaults, 500 trees) that predicts its PAR10 performance from the features.
A model learns only from instances its algorithm was run on, so the partially
observed online data needs no imputation.

```python
from sklearn.ensemble import RandomForestRegressor
from asf.online.selectors import OnlineEPMSelector

selector = OnlineEPMSelector(
    strategy="ucb",            # "greedy" (default), "epsilon_greedy", "ucb"
    gamma=1.0,                 # UCB weight; epsilon=0.05 for epsilon-greedy
    budget=stream.cutoff,      # cutoff for scoring the warm start
    random_state=0,
    # estimator=RandomForestRegressor(n_estimators=100, n_jobs=-1, ...),
)
```

* **Strategies**: greedy picks the best prediction; epsilon-greedy picks a
  uniformly random algorithm with probability `epsilon`; UCB picks the lowest
  `prediction - gamma * sd` (runtime) or highest `prediction + gamma * sd`
  (`maximize=True`).
* **Uncertainty**: `uncertainty="jackknife"` (default, as in the paper via
  mlr: jackknife-after-bootstrap with bias correction), `"tree_std"` (spread
  across trees) or `None` (faster; not with UCB). It fills the prediction
  record's `uncertainty`, which gates can use.
* **Targets**: unsolved runs (censored, or at or above the cutoff) count as
  `par_factor * cutoff`. `target_transform="log10"` trains on log runtimes
  instead of the raw scale. `predicted_runtime` is the predicted PAR10 value
  of the chosen algorithm.
* **Censored imputation** (Tornede et al., 2022; not in the paper):
  `imputation=CutoffImputer()` trains on the budget instead of the penalty,
  `DropCensored()` leaves unsolved runs out, and `ExpectedImputer()` runs
  Schmee-Hahn (ASF's `schmee_hahn_impute`): fit, replace each unsolved
  target by the mean of `N(prediction, sigma^2)` beyond the cutoff, refit,
  until nothing changes by more than `imputation_tol` (at most
  `imputation_max_iter` fits). Use it with `target_transform="log10"`; it
  costs up to `imputation_max_iter + 1` fits per update for every algorithm
  with unsolved runs. `SampledImputer` has no batch version here.
* **Updates**: models are refitted every `update_every=10` new data points
  (extra runs count), only those whose data changed. Algorithms without data
  are tried first; a model is fitted on an algorithm's first observation. By
  default all data is kept (`window_size=None`).
* **Runs**: one per instance (default gate `NoExtrasGate`). The paper's
  `allData` upper bound is `gate=AllNomineesGate()` with `result_mode="primary"`.
* **Drift responses**: `RetrainResponse` (refit now) and `ResetResponse`
  (forget all data and models).

A forest with 500 trees on about 1,500 instances takes tens of seconds to
fit on one core. Set `n_jobs` on the estimator, or use fewer trees for
pilots.

See `examples/online/` for runnable examples.
See [Streams from benchmark data](stream_construction.md) to build drifting
streams from ASlib scenarios (switching, sorting, clustering).
