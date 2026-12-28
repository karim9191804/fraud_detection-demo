# PaySim quality Feature Store reuse protocol

The completed supervised preflight is
`data/experiments/paysim_quality_preflight_20261228T102545Z` at Git revision
`154aa187c8ae97a2bd94e0a31b46fff3bcc5f0b3`. Its source SHA-256 is
`16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`.
The preflight accepted 6,362,620 rows, excluded none, prepared five
chronological folds, and retained a sealed holdout. The reports and trace have
SHA-256 values:

| Artifact | SHA-256 |
| --- | --- |
| `preflight-result.json` | `174b989a76b37bfbc2342817445faca3cac9bc865a98b46fa13986fc6f977f59` |
| `resource-result.json` | `9625627299f27bafad23dd46aa9f39dfec2bb7ff8304e644cd8d7c6c7b4713f0` |
| `resource-trace.jsonl` | `94746431185b5b13f1a122d403a984ddd25c08ea5de42d98ee9d808ac08f0bec` |
| `features.sqlite3` | `be6ddb61db3bbec29e821abb37c086df246d7d0cd1fcd05568a0143aa81ed74a` |

The store is 3,740,356,608 bytes. Its journal, WAL and SHM sidecars are absent.
These hashes identify the completed private artifacts; they do not grant
training authorization.
The private `reuse-evidence.json` sidecar was certified from the finalized
store with SHA-256
`4abda029c2b0dc0e50f48767683cbf0bd3ea163a4cc9fc32ab5c331bf6a5c48c`.
An independent approval must bind this exact sidecar hash; it is not tracked
in Git. The lightweight review archive includes a copy for independent review.

## Verified loading

`certify_completed_preflight` creates a **new** ignored
`reuse-evidence.json` sidecar only after checking the final preflight reports,
supervision trace, original feature-generation code revision, SQLite integrity,
schema, provenance, row counts and the complete ordered record fingerprint. It
hashes the database before and after validation and rejects a changing file.
It does not modify the SQLite database. The evidence sidecar is private and its
SHA-256 must be independently reviewed.

`open_verified_paysim_store` checks the independently supplied evidence digest,
source SHA, experiment and feature-set identity, temporal config, feature-code
fingerprints, final reports, trace and full database hash. It then verifies the
database and opens an immutable, SQLite `mode=ro`/`query_only` handle. It rejects
an incomplete marker, any SQLite journal/WAL/SHM sidecar, mismatched or
corrupted artifacts, and stale feature-generation code. The caller cannot add
rows or commit changes through this handle.

The quality research controller passes the evidence path and SHA-256 to the
worker. A new external `ExecutionApproval` must bind the exact evidence digest,
reviewed training code revision, source and split identities, model configs,
resource limits and owner decision. Its normal single-use authorization,
aggregate supervision, checkpoint and holdout controls continue to apply.
The outer controller counts the retained store's bytes as external scratch in
its continuous scratch supervision, so reuse cannot silently expand the
approved storage envelope.
The public research pipeline still creates a fresh store unless that exact
approved reuse binding is supplied. Neither this protocol nor the sidecar
authorizes a fit.

## Measured readiness and planning

The no-fit preflight measured 11,112.047 seconds for ingestion including setup
and source verification, 677.657 seconds for the largest combined-family
preprocessing/matrix preparation, and 11,791.563 seconds overall. Peak process
RSS was 537,509,888 bytes and peak scratch was 6,510,915,469 bytes under the
14,400-second preflight deadline. These are not 30-fit measurements.

The preflight's preliminary 30-fit formula is 11,112.047 seconds of ingestion
+ 15 x 677.657 seconds of family/fold preparation + 1,219.065 seconds of
baseline-derived native fits = 22,495.967 seconds. Reusing the store removes
only the measured ingestion component from this arithmetic, yielding an
**11,383.920-second projection before reuse verification, exports, metrics,
checkpointing and native quality-fit uncertainty**. The quality campaign has
a coded 28,800-second maximum, but only a separate owner-approved external
approval may choose its actual deadline. The 900-second per-fit cap remains.
One real read-only reopen and full verification took 126.214 seconds locally;
adding that measured cost to the arithmetic gives 11,510.134 seconds before
the other unmeasured work. Verification is repeated for each fresh campaign
or recovery run, not for each model fit.

The projected 30-fit prediction output is 2,366,713,965 bytes; projected model
bytes are 23,057,360 from six prior baseline fits. Together with the retained
3,740,356,608-byte store, these known/projection components total
6,130,127,933 bytes before matrix scratch, logs, journals and checkpoints. The
largest measured combined training matrix is 6,117,915 x 19 (464,961,668 X
bytes), and the largest projected outer-validation X matrix is 130,361,180
bytes. The observed preflight scratch peak is evidence for preflight only;
campaign peak, verification time and native quality-fit durations remain
unmeasured.

## Feature and temporal findings

The report covers eight numeric and three categorical source features across
6,276,598 development rows plus each of five outer-validation windows. The
`prior_pair_count` feature is constant zero in development; 100,000 bounded
source rows from steps 1 through 10 had 100,000 distinct origin/destination
pairs and no cross-step pair repeat. The reference synthetic tests demonstrate
nonzero pair counts when a pair actually repeats. This supports a PaySim source
characteristic rather than a demonstrated computation defect, without proving
the entire source independently. Origin history is sparse: 99.856% of
development rows have zero `prior_origin_count`; destination zero rate is
43.521%. These observed-file rates do not certify complete bank history.

The unchanged source fingerprint and window configuration link the prior
validated temporal plan to the quality preflight. Class support by fold is:

| Fold | Fit + / - | Inner stop + / - | Outer validation + / - |
| --- | ---: | ---: | ---: |
| 1 | 1,152 / 1,057,651 | 130 / 675 | 1,127 / 1,714,150 |
| 2 | 2,401 / 2,757,709 | 8 / 14,767 | 1,186 / 1,612,703 |
| 3 | 3,531 / 4,384,673 | 64 / 506 | 1,218 / 1,606,425 |
| 4 | 4,765 / 5,990,844 | 48 / 760 | 1,092 / 120,656 |
| 5 | 5,891 / 6,112,024 | 14 / 236 | 1,122 / 157,311 |

Fold 5's 250-row inner stop has only 14 positives; fold 2 has only eight
positives despite a larger inner partition. Average Precision stopping can
therefore be unstable. The five temporal windows and holdout remain frozen;
any change needs a separate reviewed version and approval.

## Execution location

The existing PaySim owner scope is private local research with no external
transfer. Sending the CSV or 3.74-GB Feature Store to Kaggle is outside that
scope. Kaggle also previously reported a Python 3.13 runtime and differing ML
dependencies; offline code delivery, reload parity, checkpoint recovery,
remote supervision, storage and current session limits have not been validated
for this campaign. Local verified reuse is the scoped path. No Kaggle upload or
public-data fit is authorized by this review.

## Local verification of the reuse implementation

The real store passed the full read-only reopen check in 126.214 seconds. The
recovered receipt reported 6,362,620 rows and `paysim-quality-v2`; early
non-holdout rows returned the 11 expected fields. `PRAGMA query_only` returned
1 and a direct attempted write was rejected. The original store hash remained
unchanged. The final local V2 suite passed 398 tests; Ruff, Python 3.11
compilation and `pip check` in both environments passed. The native XGBoost
and LightGBM synthetic smoke and the three-family PaySim quality smoke passed.
The API returned `/health` 200 and `/ready` 503. These checks do not authorize
the public-data 30-fit campaign or predict its model quality.
