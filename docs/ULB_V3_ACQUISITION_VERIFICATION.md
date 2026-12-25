# ULB Kaggle v3 acquisition verification

Reference: `ULB-V3-ACQUISITION-2026-12-23`. This records a **new** authenticated acquisition, not a reconstructed receipt for the original local file.

On 2026-12-23, the authenticated Kaggle CLI 2.2.6 requested `mlg-ulb/creditcardfraud/3` and reported `https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/versions/3` and license label `DbCL-1.0`. The downloaded archive was written only under ignored `data/acquisition/ulb_v3_20261223/`; the pre-existing local source was neither overwritten nor uploaded. Verification completed at `2026-12-23T17:04:05.201230+00:00`. The detailed machine receipt remains private at `data/acquisition/ulb_v3_20261223/verification_receipt.json`.

| Check | Verified result |
| --- | --- |
| Dataset identity | `mlg-ulb/creditcardfraud`, Kaggle dataset ID 310, requested version 3 |
| Archive | `creditcardfraud.zip`, 69,155,672 bytes, SHA-256 `a0360ce715992212e9ac72d8ccdca97f4be87dc1fdf2bed011358f7ab409a28a` |
| Archive member | Exactly one file, `creditcard.csv`, 150,828,752 bytes |
| CSV | 284,807 data rows; 31 columns: `Time`, `V1` through `V28`, `Amount`, `Class` |
| Official v3 CSV SHA-256 | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| Existing ignored local CSV SHA-256 | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| Comparison | Byte-identical by SHA-256, with matching file size, header and row count |

This establishes the existing file's content equivalence to an authenticated Kaggle v3 download. It does not invent the original file's historical download time. Raw files and the full private receipt remain outside Git and the review ZIP.
