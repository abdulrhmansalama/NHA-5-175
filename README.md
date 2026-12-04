# NHA-5-175

# Dynamic Fraud Ring Detection

An end-to-end machine learning and graph analytics project for detecting suspicious financial activity and identifying potentially coordinated money-laundering networks.

The project combines account behaviour, transaction-network structure, machine learning, and ring-level risk assessment. Instead of looking at transactions in isolation, it analyses how accounts behave and how they are connected through transfers over time.

> **Important:** The system produces risk indicators to support investigation and prioritisation. A model score, graph community, or risk ranking is not proof of criminal activity.

## Project objective

Money laundering can involve multiple accounts that transfer funds between one another in coordinated patterns. Traditional transaction-level checks may overlook relationships that become visible only when the wider transaction network is considered.

This project aims to:

- Analyse financial transactions and build account-level behavioural profiles.
- Represent money transfers as a time-aware transaction network.
- Detect connected account communities using graph analysis.
- Combine behavioural and graph features in machine learning models.
- Estimate account-level risk and aggregate it to prioritise potentially suspicious rings.
- Evaluate the results at account, graph-community, and ring levels.

## Dataset

The project uses the **IBM Transactions for Anti-Money Laundering (AML) — HI-Small** dataset.

HI-Small is a **synthetic financial transaction dataset** designed for anti-money-laundering research. It contains simulated financial transfers and laundering patterns; it is not a collection of real customer banking records.

The project preprocessing stage prepares the raw transactions for analysis, creates account identifiers that distinguish accounts across banks, assigns temporal data splits, and derives labels and features for downstream modelling.

### Data preparation and feature engineering

The transaction data is transformed into account-window records. This means that an account can have a separate feature row for each time window, reflecting its activity during that period.

Behavioural features describe how an account sends and receives money, including:

- Number of outgoing and incoming transactions.
- Average and maximum sent and received amounts.
- Number of unique sending and receiving counterparties.
- Currency and payment-channel activity.
- Activity patterns and transaction intensity.
- Other account-level behavioural indicators derived from transaction history.

The preprocessing stage also prepares the account mapping, transaction edges, known laundering-pattern membership, and time-based training, validation, and test partitions.

## Project workflow

The solution is organised into the following stages.

### 1. Data preprocessing and behavioural feature engineering

- Load and inspect the IBM AML HI-Small transaction data.
- Clean and prepare transaction records.
- Create bank-aware account identifiers to avoid collisions between accounts at different banks.
- Assign chronological training, validation, and test windows.
- Generate behavioural features for each account and time window.
- Prepare the labelled account-level data and graph input tables.

### 2. Transaction Graph Engine

A separate transaction graph is built for each time window.

- **Nodes** represent bank-aware financial accounts.
- **Directed edges** represent transfers from a sender account to a receiver account.
- **Edge weights** represent the aggregated number of transactions between an account pair.
- Self-loops are excluded from graph construction.
- Graphs are constructed independently for the five windows: `train_0`, `train_1`, `train_2`, `val_0`, and `test_core_0`.

The graph is analysed using **NetworkX**. The **Louvain community detection algorithm** is applied to identify groups of accounts with stronger transaction connectivity.

The Graph Engine generates structural features such as:

- In-degree, out-degree, and total degree.
- Community size.
- Number of internal community edges.
- Number of transactions within a community.
- Community density.

These features provide network context that cannot be captured by account behaviour alone.

### 3. Machine Learning

The ML stage predicts whether an account-window record is associated with laundering activity. It uses a binary target:

- `1` — positive laundering-related account-window.
- `0` — negative account-window.

Several models are implemented and compared:

| Model | Role |
|---|---|
| Random Forest | Main behavioural-only baseline model |
| Logistic Regression | Linear supervised baseline |
| Gradient Boosting | Tree-boosting comparison model |
| Isolation Forest | Unsupervised anomaly-detection experiment |
| Graph-Enhanced Random Forest | Combines behavioural features with graph and community features |

The main graph-enhanced approach extends the behavioural feature set with seven numeric graph predictors: `in_degree`, `out_degree`, `total_degree`, `community_size`, `community_internal_edges`, `community_internal_transactions`, and `community_density`.

Preprocessing is fitted using training data and then applied to validation and test data. Temporal splits are kept separate to reduce leakage between model development and final evaluation.

### 4. Ring-Level Risk Assessment

The Risk Assessment stage combines two sources:

1. Known ring membership identified from the laundering-pattern data and graph preparation.
2. Account-level risk scores generated by the selected ML model.

The two sources are matched at account and time-window level. The system then aggregates member risk information to produce ring-level indicators, including:

- Maximum and average member risk scores.
- Number and proportion of high-risk members.
- Ring-level review-priority ranking.
- Member-level details to support further investigation.

This stage turns individual account scores into a more useful view of potentially coordinated activity. It is a risk aggregation and prioritisation process, not a separate ring-level classifier.

### 5. Evaluation

The final evaluation stage brings together the saved outputs from the Graph Engine, Machine Learning, and Risk Assessment components.

Evaluation is performed at four levels:

- **Account level:** classification and risk-score ranking of account-window records.
- **Graph level:** comparison of known ring membership with detected Louvain communities.
- **Ring level:** assessment of the prioritisation of known rings using the documented proxy target.
- **System level:** consolidated view of the outputs from the complete workflow.

Because the dataset is highly imbalanced, ranking-oriented measures such as Precision-Recall AUC and Precision@K / Recall@K are relevant alongside precision, recall, F1-score, and confusion-matrix analysis.

## Technology stack

| Area | Tools / methods |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Graph analysis | NetworkX |
| Community detection | Louvain algorithm |
| Data storage | CSV, Parquet |
| Development environment | Kaggle Notebooks / Jupyter |
| Visualisation and evaluation | Matplotlib, Seaborn, Scikit-learn metrics |

## Deployment and end-to-end integration

The project workflow brings the prepared data, graph analysis, trained ML models, account risk scoring, and ring-level assessment together into one integrated detection pipeline.

Trained model artifacts and generated risk outputs are saved for reuse by the downstream assessment and evaluation stages. The final workflow supports scoring account-window records, producing prioritised account and ring outputs, and reviewing the results through the exported reports.

The system is designed as a modular pipeline so that its data preparation, graph processing, model scoring, and risk assessment components can be integrated into an operational AML review environment.

## Repository notebook

The project implementation and notebook workflow are available here:

**[Fraud Ring Detection — Kaggle Notebook](https://www.kaggle.com/code/abdulrhmansalama/fraud-ring-detection)**

## Dataset files and repository note

The original dataset and generated intermediate files can be large. They are not included in this GitHub repository.

The repository should contain the source code, notebooks, documentation, and lightweight project files. Keep the local dataset file (for example, `link.csv`, if that is the local filename) out of Git using the `.gitignore` entry provided with this project. Add the appropriate dataset source or access instructions here if the dataset is distributed separately.

## Responsible use and limitations

- HI-Small is synthetic, so results should not be assumed to transfer directly to production banking data without further validation.
- Money-laundering activity is rare compared with legitimate activity, creating a substantial class-imbalance challenge.
- A graph community is a group of structurally connected accounts; it is not automatically a confirmed fraud ring.
- Account-level risk scores and ring-level rankings are intended to support human review, not replace it.
- Ring-level evaluation uses a documented proxy based on member labels because independent ground-truth labels for every complete ring are not supplied.

## Summary

Dynamic Fraud Ring Detection combines **behavioural machine learning** and **financial transaction graph analytics** to identify suspicious account activity and surface potentially coordinated networks. By connecting account-level risk scoring with community detection and ring-level risk assessment, the project provides a broader view of suspicious financial behaviour than transaction-only analysis.
