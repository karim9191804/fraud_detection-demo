# ULB first research benchmark — authorization decision

**Decision status: PENDING. No ULB model fitting is authorized.** This is the minimum decision record for a private, local research benchmark, not a commercial or banking deployment approval.

| Item | Proposed scope and evidence |
| --- | --- |
| Source | ULB Machine Learning Group / Worldline [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud); Kaggle version **3 is declared in the existing manifest but not independently attested by this request**. |
| Local file | Ignored `data/raw/ulb/creditcard.csv`; 284,807 rows and 150,828,752 bytes per existing source preflight. SHA-256 reverified: `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. |
| Terms for legal review | The existing manifest identifies [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) for the database and [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/) for contents. These texts allow broad use subject to their conditions. Legal review must confirm the terms attached to the exact Kaggle release and the treatment of internal features, predictions, model weights and any later public outputs. |
| Attribution | Retain source/publisher and license references; preserve the dataset's requested research citation. Legal reviewer to specify exact notices required for private artifacts and any future publication or redistribution. |
| Intended use | Internal, private **research benchmark only**: five chronological source-hour folds, XGBoost and LightGBM fixed baselines, training-only preprocessing and class weighting, separate inner early stopping and outer validation. No final-holdout evaluation, commercial integration or bank decision use. |
| Execution | Existing isolated local Python 3.11.9 environment and CPU runner. Source and outputs stay under ignored local `data/`; raw rows, models and predictions are not committed or sent to Kaggle. Proposed 2 workers, at most 4,096 MiB process RSS, 8,192 MiB scratch and 900 seconds per native fit, subject to a fresh free-RAM/disk check. Current observed free RAM was only 2,843,103,232 bytes, so execution must wait for adequate headroom or a separately reviewed lower bound. |
| Redistribution | No redistribution of raw source, derived feature tables, predictions or model weights under this request. Any commercial, external or production use requires separate legal and owner decisions. |
| Identifiers before approval | Current reviewed code `b66e3f5e120c1aaccc969ea0e985860856221ee6`; source hash above; pending manifest ID `bdba8f9e5b58e96043bac8c3a2b6272a0834dbd488819e75bded0584817a1c30`; candidate temporal ID `a700e1ca76c406e1a0b9b959f95ce5b45283e05a428fc54777cbb90c5472711a`; XGBoost config ID `f41523d33a06500f0271bcf34e30cf1d6fd98f8de412def1d0bdb82b36903233`; LightGBM config ID `8a8bc2a9af29cc4d7173bfecf1dd170bc2e570fbf7baa5ed18339bc304340642`. Changing the manifest/window approval state creates new reviewed identities and a new code SHA. |

## Required external decision

1. A named legal reviewer supplies a **legal-clearance reference** for internal research fitting of this exact ULB source/version under the ODbL/DbCL terms, including attribution and private derived artifacts. If the Kaggle version or acquisition chain cannot be attested, keep the gate closed.
2. The project owner explicitly authorizes **ULB only**, private local research execution, the five candidate folds, XGBoost and LightGBM fixed baselines, the resource budget, private artifact retention and the sealed final holdout. Supply an owner-approval reference. PaySim, IBM, commercial and banking use remain outside this decision.
3. After these real decisions, update the tracked ULB manifest and temporal approval state on PR #15, run tests/CI, obtain independent review of the **new exact SHA**, and create the external `ExecutionApproval` with `kaggle_private_execution=false`, `private_local_execution=true`, all final identities, nonempty genuine references and independently supplied record SHA-256. The runner must reject any mismatch.

Until all three steps and the fresh resource check pass, **NO-GO for ULB fitting**. ULB has no customer/account identity; account-level Cold Start is NOT APPLICABLE. The final holdout remains sealed for Increment 7C.
