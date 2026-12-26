"""Regenerate metadata-only Increment 6 matrices and selected manifests.

No raw dataset access, invented file fingerprints, or model fitting occurs here.
"""

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CONFIGS = ROOT / "configs" / "datasets"

DATASETS = {
    "ibm-aml-hi-small-v8": {
        "title": "IBM Transactions for Anti Money Laundering (AML), HI-Small",
        "kaggle_ref": "ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
        "version": 8, "license": "CDLA-Sharing-1.0", "bytes": 41608549656,
        "publisher": "IBM Research / IBM-Labs", "origin": "SYNTHETIC",
        "source": "https://github.com/IBM-Labs/AML-Data",
        "fields": (
            "Timestamp|From Bank|Account (sender)|To Bank|Account (receiver)|"
            "Amount Paid|Payment Currency|Amount Received|Receiving Currency|"
            "Payment Format|Is Laundering"
        ),
        "time": "Minute timestamp; timezone and decision availability unverified",
        "currency": (
            "Paid and received currencies separate; no verified FX or posting reconciliation"
        ),
        "target": "Synthetic laundering pattern flag; not real confirmed AML",
        "rows": "HI-Small count not independently measured", "field_count": "11 documented",
        "range": "Not independently measured", "fraud": 1, "aml": 4, "graph": 4,
        "scores": (3, 2, 2, 3, 4, 3, 3), "gate": "LICENSE_AND_FILES_REVIEW",
        "mapping": "ibm_aml_hi_small.v1.json", "contract": "RESTRICTED",
        "evaluation": "RETROSPECTIVE_ONLY", "feature_set": None,
    },
    "paysim-v2": {
        "title": "Synthetic Financial Datasets For Fraud Detection (PaySim)",
        "kaggle_ref": "ealaxi/paysim1", "version": 2, "license": "CC BY-SA 4.0",
        "bytes": 493534783, "publisher": "PaySim authors; Kaggle ealaxi upload",
        "origin": "SYNTHETIC", "source": "https://github.com/EdgarLopezPhD/PaySim",
        "fields": (
            "step|type|amount|nameOrig|oldbalanceOrg|newbalanceOrig|nameDest|"
            "oldbalanceDest|newbalanceDest|isFraud|isFlaggedFraud"
        ),
        "time": "743 measured relative step bins (1-743); no absolute date or trusted availability",
        "currency": "Local currency only; per-row ISO currency absent",
        "target": "Synthetic isFraud; isFlaggedFraud is a separate rule signal",
        "rows": "6,362,620 publisher/literature-declared; not measured",
        "field_count": "11 documented", "range": "Relative steps; no calendar dates",
        "fraud": 4, "aml": 1, "graph": 2,
        "scores": (2, 2, 2, 2, 2, 3, 4), "gate": "RESTRICTED_TIME_AND_CURRENCY",
        "mapping": "paysim.v1.json", "contract": "RESTRICTED",
        "evaluation": "RELATIVE_STEP_ONLY", "feature_set": None,
    },
    "ieee-cis-2019": {
        "title": "IEEE-CIS Fraud Detection", "kaggle_ref": "competition:ieee-fraud-detection",
        "version": "UNVERIFIED", "license": "Subject to competition rules; non-commercial use",
        "bytes": "approximately 1.35 GB on Kaggle page", "publisher": "IEEE-CIS / Vesta",
        "origin": "REAL_ANONYMIZED", "source": "https://www.kaggle.com/competitions/ieee-fraud-detection/data",
        "fields": (
            "TransactionID|TransactionDT|TransactionAmt|isFraud|card1-card6|"
            "identity fields (partly missing)"
        ),
        "time": "TransactionDT relative offset; reference instant undisclosed",
        "currency": "Per-row banking currency unverified",
        "target": "E-commerce fraud label; exact outcome timing unknown",
        "rows": "590,540 train rows reported by host discussion; not measured",
        "field_count": "871 across competition files per Kaggle page",
        "range": "Absolute dates undisclosed", "fraud": 3, "aml": 0, "graph": 0,
        "scores": (1, 2, 2, 1, 0, 1, 1), "gate": "NONCOMMERCIAL_RULES_AND_ACCESS",
        "mapping": None, "contract": "RESTRICTED", "evaluation": "RETROSPECTIVE_ONLY",
        "feature_set": None,
    },
    "baf-suite-v2": {
        "title": "Bank Account Fraud Dataset Suite (NeurIPS 2022)",
        "kaggle_ref": "sgpjesus/bank-account-fraud-dataset-neurips-2022",
        "version": 2, "license": "CC BY-NC-SA 4.0", "bytes": 1358322706,
        "publisher": "Feedzai / BAF authors", "origin": "SYNTHETIC_FROM_ANONYMIZED_REAL",
        "source": "https://github.com/feedzai/bank-account-fraud",
        "fields": (
            "Account-opening application attributes|fraud_bool|month "
            "(variant-dependent; unverified locally)"
        ),
        "time": "Application month buckets, not transaction timestamps",
        "currency": "No payment currency or posting amount",
        "target": "Account-opening application fraud, not transaction fraud",
        "rows": "Variant-specific; not verified", "field_count": "Variant-specific; not verified",
        "range": "Variant-specific month buckets; not verified",
        "fraud": 2, "aml": 0, "graph": 0,
        "scores": (0, 1, 2, 0, 0, 1, 2), "gate": "NONCOMMERCIAL_AND_WRONG_TARGET",
        "mapping": None, "contract": "NONE", "evaluation": "NOT_APPLICABLE",
        "feature_set": None,
    },
    "ulb-creditcard-v3": {
        "title": "Credit Card Fraud Detection (MLG-ULB)",
        "kaggle_ref": "mlg-ulb/creditcardfraud", "version": 3,
        "license": "ODbL plus Database Contents License", "bytes": 150828752,
        "publisher": "ULB Machine Learning Group / Worldline", "origin": "REAL_ANONYMIZED",
        "source": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        "fields": "Time|V1-V28|Amount|Class",
        "time": "Seconds since first sample; no absolute date or availability",
        "currency": "Per-row currency absent", "target": "Anonymized card fraud Class",
        "rows": "284,807 publisher-declared; not measured", "field_count": "31 documented",
        "range": "Two days in 2013; absolute event instants withheld",
        "fraud": 3, "aml": 0, "graph": 0,
        "scores": (1, 1, 2, 0, 0, 0, 3), "gate": "RESTRICTED_TIME_IDENTITY_CURRENCY",
        "mapping": "ulb_creditcard.v1.json", "contract": "RESTRICTED",
        "evaluation": "RELATIVE_SECONDS_ONLY", "feature_set": None,
    },
    "elliptic-bitcoin-v1": {
        "title": "Elliptic Data Set", "kaggle_ref": "ellipticco/elliptic-data-set",
        "version": 1, "license": "CC BY-NC-ND 4.0", "bytes": 697459499,
        "publisher": "Elliptic / Weber et al.", "origin": "REAL_BLOCKCHAIN_ANONYMIZED",
        "source": "https://arxiv.org/abs/1908.02591",
        "fields": (
            "transaction node ID|49 time steps|166 node features|"
            "directed transaction-flow edges|licit-illicit-unknown class"
        ),
        "time": "49 ordered steps; exact event and edge availability unverified",
        "currency": "Bitcoin network, not bank posting ISO currency",
        "target": "Illicit Bitcoin transaction class; unknown class must stay unlabeled",
        "rows": "203,769 nodes and 234,355 edges publisher-declared; not measured",
        "field_count": "166 node features", "range": "49 relative time steps",
        "fraud": 0, "aml": 2, "graph": 4,
        "scores": (1, 2, 2, 0, 5, 2, 2), "gate": "NONCOMMERCIAL_NODERIVATIVES_REVIEW",
        "mapping": "elliptic.v1.json", "contract": "RESTRICTED",
        "evaluation": "RELATIVE_STEPS_ONLY", "feature_set": None,
    },
    "ibm-amlsim-example-v1": {
        "title": "IBM AMLSim Example Dataset", "kaggle_ref": "anshankul/ibm-amlsim-example-dataset",
        "version": 1, "license": "Other; terms unresolved", "bytes": 61461364,
        "publisher": "IBM AMLSim; third-party Kaggle mirror", "origin": "SYNTHETIC",
        "source": "https://github.com/IBM-Labs/AMLSim",
        "fields": "Simulator account/transaction/alert files; mirror schema unverified",
        "time": "Simulator time semantics and mirror files unverified",
        "currency": "Unverified", "target": "Synthetic alert/pattern semantics unverified",
        "rows": "Unknown", "field_count": "Unknown", "range": "Unknown",
        "fraud": 0, "aml": 2, "graph": 2,
        "scores": (1, 1, 1, 2, 2, 1, 0), "gate": "LICENSE_AND_SCHEMA_UNRESOLVED",
        "mapping": None, "contract": "NONE", "evaluation": "NOT_APPLICABLE",
        "feature_set": None,
    },
}

WEIGHTS = (25, 20, 15, 15, 10, 5, 10)


def read_profile(identifier: str) -> dict | None:
    path = DOCS / "DATASET_PROFILES" / f"{identifier}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def license_review_status(identifier: str, data: dict, profile: dict | None) -> str:
    """Bind each scoped internal research review to measured source bytes."""
    reviews = {
        "ulb-creditcard-v3": (
            "mlg-ulb/creditcardfraud", 3, "ODbL plus Database Contents License",
            "creditcard.csv",
            "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89",
            150828752, 284807,
        ),
        "paysim-v2": (
            "ealaxi/paysim1", 2, "CC BY-SA 4.0",
            "PS_20174392719_1491204439457_log.csv",
            "16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b",
            493534783, 6362620,
        ),
    }
    if identifier not in reviews or profile is None:
        return "PENDING"
    reference, version, license_name, filename, fingerprint, size, rows = reviews[identifier]
    expected = {
        "dataset_id": identifier,
        "file_name": filename,
        "file_sha256": fingerprint,
        "file_bytes": size,
        "rows": rows,
    }
    if (data.get("kaggle_ref") != reference
        or type(data.get("version")) is not int or data["version"] != version
        or data.get("license") != license_name
        or any(profile.get(key) != value for key, value in expected.items())
        or any(type(profile.get(key)) is not int for key in ("file_bytes", "rows"))):
        return "PENDING"
    return "APPROVED"


def write_csv(path: Path, headers: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def comparison() -> None:
    rows = []
    for identifier, data in DATASETS.items():
        profile = read_profile(identifier)
        score = sum(weight * value for weight, value in zip(
            WEIGHTS, data["scores"], strict=True
        )) / 100
        rows.append({
            "dataset_id": identifier, "exact_name": data["title"],
            "kaggle_url": ("https://www.kaggle.com/competitions/ieee-fraud-detection/data"
                           if identifier == "ieee-cis-2019" else
                           "https://www.kaggle.com/datasets/" + data["kaggle_ref"]),
            "kaggle_version": data["version"], "original_publisher": data["publisher"],
            "original_source": data["source"], "license_metadata": data["license"],
            "origin": data["origin"], "kaggle_total_bytes": data["bytes"],
            "observations": (f"{profile['rows']} measured" if profile else data["rows"]),
            "fields": (f"{len(profile['header'])} measured" if profile else data["field_count"]),
            "time_range": (f"{profile['time_min']} to {profile['time_max']} measured"
                           if profile else data["range"]),
            "target_definition": data["target"],
            "fraud_suitability_0_4": data["fraud"],
            "aml_suitability_0_4": data["aml"],
            "graph_suitability_0_4": data["graph"],
            "feature_0_5": data["scores"][0], "temporal_0_5": data["scores"][1],
            "label_0_5": data["scores"][2], "banking_0_5": data["scores"][3],
            "aml_graph_0_5": data["scores"][4], "cold_start_0_5": data["scores"][5],
            "provenance_access_0_5": data["scores"][6],
            "weighted_0_5": f"{score:.2f}", "blocking_gate": data["gate"],
            "evidence_level": (
                "MEASURED_LOCAL_FILE_AND_PUBLISHER_METADATA" if profile else
                "PUBLISHER_AND_KAGGLE_METADATA_ONLY_NO_LOCAL_PROFILE"
            ),
        })
    write_csv(DOCS / "DATASET_COMPARISON_MATRIX.csv", tuple(rows[0]), rows)


def feature_status(dataset: str, feature: dict, registry: str) -> tuple[str, str]:
    name = feature["feature_id"]
    category = feature["category"]
    if dataset == "ibm-amlsim-example-v1":
        return "UNVERIFIED", "Mirror schema and license unresolved"
    if dataset == "baf-suite-v2":
        return "UNAVAILABLE", "Account-opening applications are not payment postings"
    if dataset == "elliptic-bitcoin-v1":
        if category == "GRAPH":
            return "PARTIAL", "Transaction graph is not a certified bank-account graph"
        return "UNAVAILABLE", "Bank posting identities and monetary semantics unavailable"
    if dataset == "ulb-creditcard-v3":
        if name in {"amount_abs", "posting_amount_signed"}:
            return "PARTIAL", "Amount exists but original currency/account impact unavailable"
        return "UNAVAILABLE", "Anonymization removes required account and transfer fields"
    if dataset == "ieee-cis-2019":
        if name in {"amount_abs", "posting_amount_signed"}:
            return "PARTIAL", "Amount exists but posting direction/currency unverified"
        return "UNAVAILABLE", "Stable bank account and availability fields absent"
    if any(token in name for token in ("kyc", "account_age", "cross_border")):
        return "UNAVAILABLE", "Versioned customer/geographic source unavailable"
    if dataset == "paysim-v2" and "currency" in name:
        return "UNAVAILABLE", "No explicit per-row currency"
    if registry == "v2" and name == "coverage_state_30d":
        return "UNAVAILABLE", "No certified source-feed coverage assertions"
    return "PARTIAL", "Source fields overlap; trusted availability and coverage absent"


def features() -> None:
    with (DOCS / "FEATURE_DATA_DICTIONARY.csv").open(encoding="utf-8", newline="") as stream:
        v1 = [
            row for row in csv.DictReader(stream)
            if row["implementation_status"] == "IMPLEMENTED"
        ]
    with (DOCS / "FEATURESET_V2_REGISTRY.csv").open(encoding="utf-8", newline="") as stream:
        v2 = list(csv.DictReader(stream))
    assert len(v1) == 24 and len(v2) == 27
    rows = []
    for identifier, data in DATASETS.items():
        profile = read_profile(identifier)
        for registry, featureset in (("v1", v1), ("v2", v2)):
            for feature in featureset:
                status, reason = feature_status(identifier, feature, registry)
                rows.append({
                    "dataset_id": identifier, "registry": registry,
                    "feature_id": feature["feature_id"],
                    "implementation_status": feature["implementation_status"],
                    "compatibility_status": status,
                    "required_source_fields": (feature["source_fields"] if registry == "v1"
                                               else feature["required_canonical_fields"]),
                    "actual_available_fields_and_evidence": (
                        "Measured exact header: " + "|".join(profile["header"])
                        if profile else (
                            "Publisher-declared, not locally measured: " + data["fields"]
                        )
                    ),
                    "mapping_or_derivation": reason,
                    "temporal_availability": data["time"],
                    "currency_semantics": data["currency"],
                    "data_quality_limitations": (
                        f"Measured identical duplicates={profile['duplicate_identical_rows']}; "
                        f"null cells={sum(profile['null_counts_by_position'].values())}; "
                        "source completeness unverified"
                        if profile else
                        "No raw-file profiling; missingness, duplicates and completeness unknown"
                    ),
                    "implementation_dependencies": (
                        "Measured file/header; source availability; label observation history; "
                        "certified coverage; approved tenant/feed binding; leakage review"
                    ),
                })
    write_csv(DOCS / "DATASET_FEATURE_COMPATIBILITY_MATRIX.csv", tuple(rows[0]), rows)


def manifests() -> None:
    out = CONFIGS / "manifests"
    out.mkdir(exist_ok=True)
    for identifier, data in DATASETS.items():
        if data["mapping"] is None:
            continue
        mapping_hash = hashlib.sha256((CONFIGS / data["mapping"]).read_bytes()).hexdigest()
        profile = read_profile(identifier)
        payload = {
            "manifest_version": "1", "dataset_id": identifier,
            "kaggle_ref": data["kaggle_ref"], "kaggle_version": data["version"],
            "original_source_url": data["source"], "license_name": data["license"],
            # The scoped ULB research decision is source-specific. This flag
            # alone never permits fitting without an external approval record.
            "license_review": license_review_status(identifier, data, profile),
            "access_status": "FILES_VERIFIED" if profile else "METADATA_ONLY",
            "file_sha256": ({profile["file_name"]: profile["file_sha256"]} if profile else {}),
            "contract": data["contract"], "mapping_version": "1",
            "mapping_config_id": mapping_hash, "compatible_feature_set": data["feature_set"],
            "evaluation_protocol": data["evaluation"],
            "target_definition": data["target"],
            "limitations": [data["time"], data["currency"], data["gate"]],
        }
        (out / f"{identifier}.json").write_text(
            json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    comparison()
    features()
    manifests()
