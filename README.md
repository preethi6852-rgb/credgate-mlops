# CredGate: End-to-End Credit Risk MLOps with PSI Drift Detection and Champion-Challenger Gating

Loan default model with drift detection, retraining, champion-challenger gating and human approval.

![CI](https://github.com/preethi6852-rgb/credgate-mlops/actions/workflows/ci.yml/badge.svg)

![Loan predictor with reason codes](docs/images/predictor.png)

## The problem

A credit model works on day one, but borrowers change (incomes, debts, loan sizes) and accuracy quietly decays. Nobody sees an error, so decisions keep being made with a stale model.

CredGate is a small production-style system around a loan default model. It notices when incoming applications stop looking like the training data, gets a challenger and tests it against the live model on loans neither has seen. A clearly better challenger is only **recommended**: in the dashboard, **a person approves or declines the promotion**. Decisions are logged, and a promotion can be rolled back in one click.

## How it works

```mermaid
flowchart TD
    A["Lending Club loans 2012-2015"] --> B["prepare_data.py: clean, remove leaky columns"]
    B --> C["train.py: XGBoost, logged to MLflow"]
    C --> D[("MLflow registry: champion, challenger, previous_champion")]
    D --> E["FastAPI service: /predict, /reload, /health"]
    F["Streamlit website"] --> E
    E --> G[("predictions.db: every scored loan")]
    G --> H["drift.py: PSI against 2012-13 reference"]
    H -->|"drift detected"| I["Train challenger on fresher data"]
    I --> J{"Gate: PR-AUC improved by the required margin on unseen 2015 loans?"}
    J -->|"yes"| M{"Human approval: name and reason"}
    M -->|"approve"| K["Promote, reload API, log event"]
    M -->|"decline"| N["Champion stays, log event"]
    J -->|"no"| L["Reject, champion stays, log event"]
    K --> D
```

## Features

- **Shared feature pipeline** (`features.py`): one function used by training, serving, drift checks and tests, so training and serving cannot disagree.
- **Prediction API** (`app.py`): serves whichever model holds the `champion` alias, logs every request, and reloads without a restart.
- **Reason codes**: per-applicant explanations from XGBoost TreeSHAP, grouped back to the original fields.
- **Drift detection** (`drift.py`): PSI per feature against the 2012-13 reference. A feature is flagged at PSI of 0.2 or more, and drift is declared when at least 20% of features are flagged.
- **Monitoring dashboard**: PSI chart with the alert line, per-feature detail, and predicted-versus-actual risk once outcomes arrive.
- **Champion-challenger gate** (`registry.py`): both models are scored on 162,236 unseen loans (Jul-Dec 2015). The challenger must beat the champion's PR-AUC by a configurable margin (default 2%).
- **Promotion, rollback and audit trail**: aliases in the MLflow registry, with promoted, rejected, declined and rollback events stored. Gate decisions keep their metrics and required margin.
- **Calibration check** (`calibration_check.py`): confirms predicted risk matches actual default rates.
- **Tests and CI**: 16 tests locally (10 run in GitHub Actions, the 6 data checks need the dataset).
- **Automated cycle** (`cycle.py`): one click checks the latest traffic for drift, gets a challenger and compares it on unseen loans. If it passes the gate, it waits for approval.
- **Human approval** (`approval.py`): the approver's name and reason are required, and are shown in the History. This applies on both the Model registry and Automated cycle pages.
- **Dashboard design** (`ui.py`): one shared theme with system status in the sidebar, icons, readable tables and a demo path.

## Screenshots

| Monitoring after a simulated downturn | Model registry and gate |
|---|---|
| ![Monitoring](docs/images/monitoring_shock.png) | ![Registry](docs/images/model_registry.png) |

| Audit trail: who approved what, and why |
|---|
| ![Audit trail](docs/images/history.png) |

| Automated cycle with human approval |
|---|
| ![Automated cycle](docs/images/automated_cycle.png) |

## Results

**Data.** Lending Club accepted loans: finished 36-month loans issued 2012-2015, 589,488 loans, about 14% default rate. Post-origination columns and the lender's own grade and interest rate are removed to avoid leakage.

**Champion vs challenger** on 162,236 unseen loans (Jul-Dec 2015, default rate 14.7%):

| Model | Trained on | AUC | PR-AUC | Brier |
|---|---|---|---|---|
| Champion v1 | 2012-2013 | 0.655 | 0.229 | 0.1211 |
| Challenger v3 | 2012 to mid-2015 | 0.668 | 0.244 | 0.1200 |

PR-AUC improved by 6.4%, which cleared the 2% gate. With the gate raised to 10%, the same challenger is rejected and the champion stays live.

**Calibration** (v3 on the same holdout): average predicted risk 13.8% against 14.7% actual, expected calibration error 0.0098. The safest 5% of applicants were predicted at 3.0% (actual 2.5%) and the riskiest 5% at 30.2% (actual 31.6%).

![Calibration](docs/images/calibration_champion.png)

**Drift monitor on replayed traffic** (500 loans each):

| Traffic | Features flagged | Decision |
|---|---|---|
| Healthy (late 2013) | 0 of 15 | No drift |
| Real 2015 loans | 1 of 15 (`verification_status`) | No retrain needed |
| Simulated downturn | 4 of 15 (`dti`, `annual_inc`, `revol_util`, `loan_amnt`) | Retrain recommended |

The model is deliberately modest (AUC about 0.66): without the lender's own grade, scoring from application data alone is hard. The project is about the system around the model.

## Run it yourself

Requires Python 3.11 (3.14 was not tested). Commands are for PowerShell; on macOS or Linux use `source .venv/bin/activate`.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

1. Download `accepted_2007_to_2018Q4.csv.gz` from the [Lending Club dataset on Kaggle](https://www.kaggle.com/wordsforthewise/lending-club) into `data/`.
2. Clean the data and train the first champion:
   ```bash
   python prepare_data.py
   python train.py
   ```
3. Start the API in one terminal and the website in another:
   ```bash
   uvicorn app:app --port 8000
   streamlit run Loan_predictor.py
   ```
4. Open http://localhost:8501.

**Demo flow:** score an applicant, open *Simulate drift* and send `healthy` then `shock` traffic, check *Monitoring*, then run the *Automated cycle*. Enter your name and a reason to approve the promotion. Score the same applicant again and note the new model version, and check the History on *Model registry*.

Command-line tools (`registry.py evaluate` promotes without the approval step): `python replay_traffic.py --batch shock --n 500`, `python drift.py --batch shock`, `python registry.py evaluate`, `python registry.py rollback`, `python calibration_check.py`, `python -m pytest -v`.

## Project layout

```
app.py                  FastAPI prediction service
Loan_predictor.py       Streamlit page 1: predictor with reason codes
pages/                  Monitoring, Simulate drift, Model registry, Automated cycle pages
ui.py                   shared theme and sidebar
approval.py             human approval form
cycle.py                automated cycle logic
features.py             shared feature pipeline
prepare_data.py         data cleaning
train.py                training and MLflow registration
drift.py                PSI drift detection
registry.py             compare, promote, rollback, history
replay_traffic.py       replay loans through the API
calibration_check.py    calibration measurement
tests/                  pytest suite
.github/workflows/      CI
```

## Design decisions

- **PSI for drift.** A standard stability measure in credit risk, easy to explain and test. The thresholds (0.2 per feature, 20% of features overall) are sensible defaults, not tuned.
- **A person makes the final call.** The gate produces evidence and a recommendation, because changing a credit model should be a signed-off decision.
- **PR-AUC for the gate.** Only about 14% of loans default, so accuracy misleads.
- **A holdout the challenger never trains on.** Training is capped at 30 June 2015, so the Jul-Dec 2015 comparison is fair.
- **No feature store or orchestrator.** One shared `features.py` gives the same training and serving consistency for 15 features. A feature store and an orchestrator such as Prefect or Airflow are the next step at scale.
- **Custom drift code.** Written directly so it is simple, tested and independent of tool versions.

## Limitations

- Retraining uses final loan outcomes, which a real lender would not have yet. Production would use matured loans or early-default labels.
- The simulated downturn changes the inputs but not the real outcomes, so it demonstrates detection and a shift in model outputs, not model failure.
- The champion improved mainly because the challenger saw about four times more data, including newer borrowers.
- Single machine, SQLite, no authentication, no scheduled monitoring, and a person clicks to start retraining.
- Approval is a simple sign-off: the typed name is not verified, there is no separate validator role, and the command line can bypass it.
- Explanations describe model behaviour, not causes. There is no fairness audit because the data has no protected attributes.
- Docker packaging is a next step.

## Tests

```bash
python -m pytest -v
```

Covers feature layout and unseen categories, the drift monitor (quiet when healthy, loud when shifted), a model learning smoke test, and data-quality checks on the real dataset.

## Data

[Lending Club](https://www.kaggle.com/wordsforthewise/lending-club) loan data from Kaggle. Not included in this repository.

## Author

**PREETHI S**
