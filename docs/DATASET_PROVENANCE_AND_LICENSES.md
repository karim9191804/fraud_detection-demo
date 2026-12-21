# Dataset provenance, access and license gates

Kaggle metadata was queried 2026-12-20. Version and license are the labels displayed by Kaggle's public dataset metadata API; these are not legal approval. PaySim v2 and ULB v3 were downloaded from Kaggle; the PaySim archive passed its ZIP integrity check and the ULB CSV was byte-identical to a pre-existing V1 local copy, without modifying V1. IBM HI-Small was copied from a pre-existing Downloads file; its measured 475,664,283-byte length matches Kaggle's v8 file listing. Its download lineage remains less certain than the two direct Kaggle acquisitions. File fingerprints in selected manifests are populated only for measured bytes. The manifest validator rejects a `FILES_VERIFIED` claim without measured SHA-256 values.

Measured SHA-256: PaySim `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`; ULB `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`; IBM HI-Small `b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040`. PaySim and ULB were fetched from their public Kaggle dataset versions; IBM's original local acquisition lineage remains unproven.

| Dataset | Original authority | Metadata license / restriction | Action before data use |
| --- | --- | --- | --- |
| PaySim | [PaySim project](https://github.com/EdgarLopezPhD/PaySim) and [Kaggle copy](https://www.kaggle.com/datasets/ealaxi/paysim1) | CC BY-SA 4.0 on Kaggle | Review attribution/share-alike obligations and pin exact file bytes. |
| IBM AML | [IBM-Labs AML-Data](https://github.com/IBM-Labs/AML-Data) | IBM explicitly distinguishes Apache-2.0 repository code from **CDLA-Sharing-1.0 data** | Review data license and download only an approved HI-Small file; 41.6 GB is the entire Kaggle bundle. |
| IBM AMLSim | [IBM AMLSim](https://github.com/IBM-Labs/AMLSim) and [third-party Kaggle mirror](https://www.kaggle.com/datasets/anshankul/ibm-amlsim-example-dataset) | “Other”; exact mirror terms unresolved | No training or redistribution until publisher/mirror lineage and rights resolved. |
| IEEE-CIS | [Kaggle competition rules](https://www.kaggle.com/c/ieee-fraud-detection/rules) | Competition data noncommercial, access agreement and no redistribution | Exclude from automatic download and commercial development. |
| BAF | [Feedzai source](https://github.com/feedzai/bank-account-fraud) and [Kaggle](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022) | CC BY-NC-SA 4.0 metadata | Account-opening task only; review noncommercial limitation. |
| ULB | [Kaggle data card](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | ODbL plus Database Contents License metadata | Review database/content obligations and measure exact file hash. |
| Elliptic | [Original paper](https://arxiv.org/abs/1908.02591) and [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) | CC BY-NC-ND 4.0 metadata | Legal review required before transformations, distribution or model publication. |

Access and rights can change. Recheck the exact version and terms when acquiring data. Public availability does not imply production, commercial or Swiss bank authorization. Do not commit raw files, confidential records, Kaggle credentials, trained weights or fitted preprocessing objects.
