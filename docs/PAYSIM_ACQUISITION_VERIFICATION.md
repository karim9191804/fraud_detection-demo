# PaySim local acquisition verification

Reference: `PAYSIM-KAGGLE-ARCHIVE-VERIFY-2026-12-25`.

Earlier project records document a direct Kaggle acquisition of the PaySim dataset and label the dataset version as 2. The historical acquisition timestamp and an immutable publisher version receipt are not present in the current local verification evidence; this document does not invent them.

On 2026-12-25, the existing ignored `data/raw/paysim/paysim_parallel.zip` was opened read-only. It contains one member, `PS_20174392719_1491204439457_log.csv`, with an uncompressed size of 493,534,783 bytes. ZIP integrity validation returned no corrupt member. The member and the existing extracted CSV both have SHA-256 `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`. The prior streaming profile measured 6,362,620 rows, 11 exact header fields, 8,213 positive `isFraud` labels, 6,354,407 negatives, and relative step bins 1–743. No raw rows were committed.

An authenticated Kaggle CLI metadata-only query on 2026-12-25 again returned dataset ID 1069, owner `ealaxi`, and `CC-BY-SA-4.0`. That response does not independently attest an immutable version number or bind the local archive to a specific remote version cryptographically. The execution gate therefore binds the measured CSV hash, row count, schema, declared Kaggle reference and versioned project manifest. Any source-byte change requires a new review and approval record.

PaySim is synthetic mobile-money data. `step` is relative time; no absolute UTC timestamp, ISO currency, certified feed coverage or label-availability instant is asserted. The real-time predictor excludes post-transaction balance fields, `isFraud` and `isFlaggedFraud`.
