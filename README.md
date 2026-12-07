# Dynamic Fraud Ring Detection

An end-to-end machine learning and graph analytics project for identifying suspicious financial activity and uncovering potentially coordinated money-laundering networks.

The project combines account-level behavioural analysis, transaction-network modelling, machine learning, graph community detection, and ring-level risk assessment. Rather than examining each transaction in isolation, it analyses how accounts behave and how they are connected through transfers over time.

> **Important:** The application generates risk indicators to support investigation and prioritisation. Risk scores are ranking scores, not calibrated probabilities, and candidate communities are not confirmed fraud rings.

## Project Objective

Money laundering may involve multiple accounts that transfer funds between one another in coordinated patterns. Looking at individual transactions alone can make these relationships difficult to recognise.

This project aims to:

- Analyse financial transactions and build account-level behavioural profiles.
- Represent money transfers as time-windowed transaction networks.
- Identify connected account communities using graph analysis.
- Combine behavioural and graph-based information in machine learning models.
- Score account risk and aggregate member-level signals to prioritise candidate groups.
- Provide an interactive dashboard for exploring accounts, communities, and transaction networks.

## Dataset

The project uses the **IBM Transactions for Anti-Money Laundering (AML) — HI-Small** dataset.

- **Dataset source:** [IBM Transactions for Anti-Money Laundering on Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
- **Variant used:** `HI-Small`
- **Format:** CSV transaction records
- **Nature of the data:** Synthetic financial transactions generated for AML research. The dataset does not contain real customer banking records.

The raw dataset is not stored in this GitHub repository because of its size. Download it from Kaggle and use the HI-Small transaction data as the application input. The local working CSV is kept outside the repository (named `link.csv` in the local project setup) and is excluded from Git.

## Project Workflow

### 1. Data Preprocessing and Behavioural Feature Engineering

The raw transaction data is cleaned and prepared for modelling. Bank-aware account identifiers are created so that accounts belonging to different banks remain distinguishable. The data is divided chronologically into training, validation, and test windows.

Behavioural features are generated for each account and time window, including:

- Number of incoming and outgoing transactions.
- Average and maximum incoming and outgoing transaction amounts.
- Number of unique sending and receiving counterparties.
- Currency and payment-channel activity.
- Transaction activity patterns and intensity.

The stage also prepares account mappings, transaction edges, known pattern memberships, and the labelled account-window dataset used by later stages.

### 2. Transaction Graph Engine

A separate transaction graph is created for each analysis window:

- **Nodes** represent bank-aware financial accounts.
- **Directed edges** represent transfers from a sender to a receiver.
- **Edge weights** represent the aggregated number of transfers between account pairs.
- Self-loops are removed from graph construction.

The graphs are processed using **NetworkX**, and the **Louvain community detection algorithm** identifies groups of accounts with stronger transaction connectivity.

The Graph Engine derives structural features such as:

- In-degree, out-degree, and total degree.
- Community size.
- Internal community edges and transactions.
- Community density.

These features add network context to the behavioural information extracted from individual accounts.

### 3. Machine Learning

The ML stage evaluates account-window records and estimates their risk of being associated with laundering activity. Multiple models are implemented and compared:

| Model | Purpose |
|---|---|
| Random Forest | Behavioural-feature baseline model |
| Logistic Regression | Linear supervised baseline |
| Gradient Boosting | Boosted-tree comparison model |
| Isolation Forest | Unsupervised anomaly-detection approach |
| **Graph-Enhanced Random Forest** | Combines behavioural features with graph and community features |

The main graph-enhanced model uses behavioural information together with seven numeric graph predictors: `in_degree`, `out_degree`, `total_degree`, `community_size`, `community_internal_edges`, `community_internal_transactions`, and `community_density`.

Training, validation, and test windows are kept separate. Preprocessing is fitted on training data and then reused for validation and test data to reduce data leakage.

### 4. Ring-Level Risk Assessment

The Risk Assessment stage combines known pattern-ring membership with account-level risk scores produced by the selected ML model.

Member scores are matched to the corresponding account and time window, then aggregated to create group-level review indicators, including:

- Mean and maximum member risk scores.
- Number and proportion of members above the review threshold.
- Group-level review priority.
- Member-level details for further investigation.

This provides an investigation-oriented view of potentially coordinated activity by connecting account-level scores with graph-based communities.

### 5. Evaluation

The Evaluation stage brings together outputs from the Graph Engine, Machine Learning, and Risk Assessment stages. It examines the system at different levels:

- **Account level:** account-window classification and risk-score ranking.
- **Graph level:** overlap between known pattern-ring members and detected Louvain communities.
- **Ring level:** ranking of known rings using the documented member-label proxy.
- **System level:** consolidated review of the main outputs.

The evaluation uses measures suitable for imbalanced classification and ranking, including Precision-Recall AUC, precision, recall, F1-score, Precision@K, and Recall@K.

## Deployment Application

The project includes an interactive **Streamlit** application that accepts a transactions CSV following the IBM AML HI-Small layout. It validates the uploaded file, runs the saved Graph-Enhanced Random Forest inference pipeline, computes account and graph features for each time window, detects Louvain communities, and generates account- and community-level review outputs.

The dashboard is organised into the following sections:

1. **Upload & Run:** Upload a CSV file, validate the required columns, preview the data, and run the analysis.
2. **Dashboard Overview:** View a summary of the analysis, risk-score distribution, and time windows.
3. **Account Risk Analysis:** Search and filter account-window records by window, score, account, bank, or candidate group.
4. **Candidate Communities:** Explore ranked communities using their member count, mean and maximum risk, flagged-member count, flagged ratio, and density.
5. **Network Visualization:** Explore a selected community as an interactive directed transaction network. Arrows show transfer direction, while node styling distinguishes accounts above the review threshold.
6. **Download Results:** Export account risk scores, member-to-community details, candidate-community summaries, and a run summary.
7. **Model & Method Notes:** Review the model approach, threshold interpretation, methodology, and limitations.

The application uses the saved model for inference; it does not retrain the model on each uploaded file. Candidate communities are generated from the transaction network and are presented as groups for review, not as confirmed criminal rings.

### Deployment Screenshots

The screenshots below show the main application workflow and investigation views. The original images are stored in the repository's `images/` directory.

**Dashboard Overview**

![Dashboard Overview](images/WhatsApp%20Image%202026-12-05%20at%2012.08.39%20PM%20%281%29.jpeg)

**Upload & Run**

![Upload and Run](images/WhatsApp%20Image%202026-12-05%20at%2012.08.39%20PM.jpeg)

**Account Risk Analysis**

![Account Risk Analysis](images/WhatsApp%20Image%202026-12-05%20at%2012.08.40%20PM%20%281%29.jpeg)

**Candidate Community Ranking**

![Candidate Community Ranking](images/WhatsApp%20Image%202026-12-05%20at%2012.08.41%20PM.jpeg)

**Community Member Details**

![Community Member Details](images/WhatsApp%20Image%202026-12-05%20at%2012.08.41%20PM%20%281%29.jpeg)

**Interactive Transaction Network**

![Interactive Transaction Network](images/WhatsApp%20Image%202026-12-05%20at%2012.08.41%20PM%20%282%29.jpeg)

**Downloadable Analysis Results**

![Downloadable Analysis Results](images/WhatsApp%20Image%202026-12-05%20at%2012.08.42%20PM.jpeg)

## Technology Stack

| Area | Tools / Methods |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Graph analysis | NetworkX |
| Community detection | Louvain algorithm |
| Interactive application | Streamlit |
| Visualisation | Plotly, Matplotlib, Seaborn |
| Data storage and exchange | CSV, Parquet |
| Development environment | Kaggle Notebooks / Jupyter |

## Project Resources

- **[Kaggle Notebook — Fraud Ring Detection](https://www.kaggle.com/code/abdulrhmansalama/fraud-ring-detection)**
- **[Kaggle Dataset — IBM Transactions for Anti-Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)**
- **[Deployment source code](deployment/app.py)**
- **[Deployment screenshots](images/)**
- **[Project documentation](documentations/)**

## Responsible Use and Limitations

- HI-Small is synthetic, so model behaviour should not be assumed to transfer directly to live banking data without further validation.
- Money-laundering examples are rare compared with legitimate transactions, creating a substantial class-imbalance challenge.
- A Louvain community is a structurally connected group of accounts; it is not automatically a confirmed fraud ring.
- Risk scores are ranking signals for human review, not calibrated probabilities or legal conclusions.
- The analysis is retrospective and window-based; it should not be interpreted as real-time transaction monitoring.
- Ring-level evaluation uses a documented proxy based on member labels because independent ground-truth labels for every complete ring are not available.

## Summary

Dynamic Fraud Ring Detection combines **behavioural machine learning** with **financial transaction graph analytics** to identify suspicious account activity and surface potentially coordinated account networks. The integrated workflow connects transaction preprocessing, account behaviour, graph community detection, model-based risk scoring, ring-level risk assessment, and an interactive Streamlit application for exploring and exporting the results.
