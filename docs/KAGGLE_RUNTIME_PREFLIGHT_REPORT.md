# Increment 7B.2 Phase B Kaggle runtime preflight

Status on 2026-12-22: **private, no-data CPU runtime preflight COMPLETED; public training BLOCKED**. The authenticated Kaggle CLI 2.2.6 at `C:\Users\MSI\.venv-kaggle\Scripts\kaggle.exe` independently listed the owner's notebooks. A new private preflight notebook completed as version 2: [FraudGuard V2 Private Runtime Preflight](https://www.kaggle.com/code/jamelbettaieb/fraudguard-v2-private-runtime-preflight). No dataset was attached or read and no model was fitted.

| Check | Observed evidence | Decision |
| --- | --- | --- |
| CLI and execution | CLI `kernels list --mine` returned the owner's existing notebook; `kernels push`, `status` and `output` confirmed private preflight version 2 **COMPLETE**. | Account access and no-data notebook execution verified. |
| Privacy and attachments | CLI-pulled version-2 metadata: `is_private=true`, `enable_gpu=false`, `enable_internet=true`, zero dataset and kernel sources. | Private CPU source/output; no public data exposure in this run. |
| Kaggle image and Python | Pulled image pin `gcr.io/kaggle-images/python@sha256:7de5e1496c568335455c8bb1f86f5c36f0591e87e92e9aa9f0eefcd07f227c66`; cell reported Linux and Python **3.13.18**; `python3.11` executable absent. | The current notebook interpreter conflicts with `pyproject.toml` (`>=3.11,<3.12`). No project-code execution was attempted there. |
| Native packages | NumPy 2.1.3, SciPy 1.16.3, scikit-learn 1.6.1, XGBoost 3.4.1, LightGBM 4.6.0, psutil 5.9.5. | scikit-learn and XGBoost differ from the optional pinned experiment requirements (1.8.0 and 3.1.3). Compatibility is unvalidated. |
| CPU, memory, scratch | 4 logical CPUs, 33,658,028,032 bytes reported RAM; `/kaggle/working` 20,940,562,432 free of 20,957,446,144 bytes. `/kaggle/temp` absent. `/tmp` reported 2,683,802,984,448 bytes free on a much larger mount. | Proposed 2-worker and 8,192 MiB private-scratch ceilings need a verified storage location and bounded resource test. `/tmp` mount size is not a certified user quota. |
| Network and limits | TCP connection to `github.com:443` failed in the running notebook despite metadata `enable_internet=true`. Account-specific session-time limit and output retention policy were not measured. | Pinned code retrieval and execution budget remain blocked. |
| Local reference only | Isolated Windows Python 3.11.9 with NumPy 2.2.6, scikit-learn 1.7.2, XGBoost 3.1.3 and LightGBM 4.7.0 passed synthetic checks. | Local success does not validate the Kaggle Python 3.13 image. |

The preflight source is `notebooks/private_runtime_preflight/` and its retrieved log and metadata are in ignored `data/private_runtime_preflight_*` directories. The cell prints only runtime measurements; no credentials, environment variable values, dataset rows or model outputs. Kaggle's [general notebook documentation](https://www.kaggle.com/docs/notebooks) does not certify this account's session quota. CPU is the only validated device; GPU remains disabled.

## Remaining runtime and execution gates

1. Establish an independently tested Python 3.11 runtime compatible with the project's declared range and the reviewed optional ML dependency set. Do not assume the installed Python 3.13 packages can run project code unchanged.
2. Establish a private, reviewable way to stage the exact pinned repository revision in Kaggle. The measured GitHub TCP attempt failed, so a live clone cannot yet be relied upon. Verify code SHA inside the eventual approved session.
3. Confirm the account's actual session-time limit, private output retention/location, and scratch quota. Use `/kaggle/working` only after a bounded no-data write/cleanup test; do not treat the large reported `/tmp` mount as an assured budget.
4. After the above, run a no-public-data synthetic compatibility smoke using the existing shared modules and real XGBoost/LightGBM adapters under CPU/resource deadlines. Retain the exact runtime package versions and code revision.
5. Keep the ULB notebook in `PREFLIGHT_ONLY` until the separate dataset-specific owner/legal clearance, approved manifest and temporal profile, exact reviewed Git SHA, private storage, and external `ExecutionApproval` digest are supplied.

This completed preflight is **not** authorization to read ULB, PaySim or IBM on Kaggle, fit models, change the sealed holdout, or approve commercial use.
