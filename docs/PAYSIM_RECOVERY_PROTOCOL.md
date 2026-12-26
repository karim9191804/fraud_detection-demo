# PaySim remaining-fold recovery protocol

## Scope and current state

The owner-approved private run `paysim_owner_20261225T183911Z_456c4cb5`
completed XGBoost and LightGBM on folds 1 and 2, then exceeded the approved
14,400-second whole-pipeline deadline while preparing fold 3. The original
`INCOMPLETE_CONTROLLER`, `INCOMPLETE_RUN`, resource traces and source lock remain
untouched. No final benchmark report exists; no model is promoted. The holdout
window, source steps 638–743, has not been evaluated. The original training code
revision is `5099e7cb4a18b735b93e01b365341265af43baa9`.

The local read-only recovery assessment rehashed all 12 completed model, result
and validation-export artifacts. SQLite `quick_check` passed for 6,362,620
accepted rows with zero exclusions. All four private exports matched source-row
identities, labels and stored probabilities over their complete validation
windows. Each native model reproduced every stored outer probability with a
maximum absolute reload error of 0.0. The new production recovery verifier
independently recomputed the metrics and confirmed the four pairs without a fit.
The checkpoint proposal also binds two preprocessing artifacts, the feature
database, original incomplete markers, stale lock, old approval digest, source
fingerprint and frozen temporal-plan identity. Its local SHA-256 is
`4de340a1e2f0c50b36bace9b44d9b7eaa90a01acb155621a3b66bdcf016bfaa9`.
This proposal is ignored private evidence, not an execution authorization.

## Recovery execution design

The existing PaySim baseline entry point and original artifacts stay intact.
Recovery has a separate external `RecoveryExecutionApproval` that must be
`APPROVED`, bound to the new reviewed code SHA and independently supplied record
digest. It also binds the original code revision, owner-approved original record,
original execution and lock identity, checkpoint-manifest SHA-256, dataset and
model configuration identities, exactly four completed pairs and exactly six
permitted new pairs. The permitted fits are XGBoost and LightGBM on folds 3, 4
and 5 only. A proposed or altered approval fails before creating a run.

The recovery approval is single use once native fitting starts. Before a new
run begins, the controller rejects an existing persistent consumption receipt.
The source supervisor lock prevents overlapping preflights. Immediately before
the first of the six permitted native fits, the recovery worker atomically
creates an exclusive receipt under ignored private storage. Its content binds
the exact approval digest, original execution, checkpoint, six permitted pairs,
new execution identity and output directory. The receipt is synced before the
native adapter can start. It remains after success, failure or interruption;
later runs with the same approval are rejected even if the source lock has been
released. A preflight failure before any fitting leaves no receipt and is
distinguishable from a consumed authorization. A damaged or partially written
receipt blocks reuse pending explicit review. The receipt must never be deleted
as part of automatic cleanup.

The controller refuses to clear the original stale source lock. It verifies the
recorded worker PID is absent, scans for related processes, hashes every original
artifact and marker, and checks the original database read-only. It uses a new
unique private run directory and a separate exclusive recovery lock for the same
source. A failed recovery retains its own incomplete marker and evidence.

The recovery pipeline reingests the unchanged full PaySim source into a new
indexed store. Its record and exclusion fingerprints and five-fold temporal-plan
identity must equal the verified original checkpoint. For folds 1 and 2, it
recomputes fit-only preprocessing and outer matrices, requires byte-identical
preprocessing, reloads each original native model, compares every probability,
recomputes validation metrics and regenerates an export whose SHA-256 must equal
the old export. It performs no new fit for those four pairs. For folds 3–5, it
uses the same feature engine, chronological windows, fit-only preprocessing,
fit-only class weighting, native training adapters and cohort metrics as the
baseline. Partial fold-3 matrices from the failed run are never reused.

Only after exactly five ordered folds and ten validated model/fold pairs can the
new run publish a consolidated research report. Every pair records whether it
comes from the original execution or the six-fit recovery. The original fit's
per-worker resource result was not persisted by the incomplete run and is
reported as unavailable; it must not be invented. The final holdout remains
sealed. Models and row-level predictions stay in ignored private storage.

## Resource, supervision and power boundaries

The new controller retains the approved limits: two CPU workers, 4,096 MiB
native-worker RSS, 5,120 MiB aggregate RSS, 6,144 MiB available RAM at launch,
1,024 MiB available-RAM floor, 16,384 MiB scratch, 900 seconds per fit and
14,400 seconds total. A supervision sample gap over 30 seconds fails closed;
elapsed time is never discounted. A Windows execution-scoped system-awake
request requires verified AC power and is explicitly restored on success or
failure. It changes no permanent power plan, service or security setting.

The prior traces have a 9,411-second sampling gap and another interval of
approximately 7,294 seconds before timeout. Windows event diagnostics did not
confirm a cause. The current balanced power plan reports AC sleep and AC
hibernation idle timers disabled, and the AC line was verified during local
inspection. An execution-scoped request reduces automatic-sleep risk but cannot
guarantee protection from manual suspend, shutdown, host interruption or power
loss. These conditions must be reviewed before actual recovery execution.

## Evaluation limitations and decision gate

Fold 2's inner early-stopping window has only eight positive samples. The
original baseline configuration and windows are preserved for reproducibility;
this weakness belongs in later evaluation and optimization, not this recovery.
Four partial-fit metrics are informative but cannot establish five-fold model
stability, calibration, model selection, operational alert performance or bank
readiness. Public PaySim source steps are not bank-certified point-in-time data.

The recovery implementation must pass local regression, native synthetic smoke,
Ruff, compilation, both dependency checks and all required CI jobs on one exact
commit. Then independent technical GO and an exact new owner-approved external
authorization with independently verified SHA-256 are required. No real recovery
fit, PR merge, IBM training or subsequent increment may occur before those gates.

## Local validation of this correction

The initial recovery correction passed 367 V2 tests, including 12 focused
recovery tests. The single-use authorization correction adds further tests;
its final count and CI revision are recorded in the separate review handoff.
Ruff and Python compilation passed; `pip check` found no broken requirements in
either the foundation or isolated ML environment. Native XGBoost and LightGBM
synthetic smoke tests passed, as did the five-fold synthetic pipeline and PaySim
baseline smoke. The API returned `/health` 200 and `/ready` 503. The original
four private native models were reloaded against their complete outer-validation
matrices without fitting; all stored probabilities matched exactly. The original
run remains incomplete, and these checks do not constitute a completed PaySim
benchmark. GitHub Actions and independent review must validate the final commit
before an owner-approved external recovery authorization can be prepared.
