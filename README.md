# Soccer Match Outcome Prediction using Heterogeneous Graph Neural Networks

## Overview

This project explores football match outcome prediction using Graph Neural Networks (GNNs). Rather than relying solely on aggregated team statistics, the approach models player-level information and relationships to capture interactions within a team and their potential influence on match outcomes.

The primary focus of this project is predicting football match outcomes using Bundesliga data from StatsBomb.

### Soccer Architecture

![Soccer Architecture](assets/Soccer_Pipeline.png)

## Dataset

- **Source:** [StatsBomb Open Data](https://github.com/statsbomb/open-data)
- **Competition:** Bundesliga
- **Processed dataset:** 306 matches
- **Features:** 25 engineered features per player per match

The features capture player performance across passing, attacking, defensive, positional, and playing-time statistics. Player statistics are normalized, including per-90-minute metrics, to account for differences in playing time.

## Methodology

The football prediction pipeline consists of the following stages:

1. **Data preprocessing:** Clean and prepare match and player-level data.
2. **Feature engineering:** Extract player-level performance statistics.
3. **Interaction modeling:** Represent player relationships through synergy and suppression interactions.
4. **Graph construction:** Build heterogeneous graphs representing player-level information and relationships.
5. **Graph learning:** Apply heterogeneous graph convolution and relation-specific attention to learn player representations.
6. **Team representation:** Aggregate player representations into team-level embeddings.
7. **Outcome prediction:** Use a classification model to predict the match outcome.

## Results & Discussion

Two GNN experiments were conducted.

### Three-Class Classification

The primary experiment predicts one of three outcomes:

- Home Win
- Draw
- Away Win

| Metric | Result |
|---|---:|
| Accuracy | **60%** |
| Precision | 54% |
| Recall | 57% |
| F1-score | 55% |
| Training Loss | 0.75 |
| Test Loss | 0.98 |

The best-performing model was selected at epoch 25 using early stopping.

**Training and Validation Loss**

![Multi-class Training Loss Curve](assets/multi_class_loss_curve.jpeg)

### Binary Classification

Since the dataset contained relatively few draw outcomes, an additional experiment was conducted by removing the Draw class.

This experiment predicts only:
- Home Win
- Away Win

| Metric | Result |
|---|---:|
| Accuracy | **80%** |
| Precision | 79.7% |
| Recall | 79.3% |
| F1-score | 79.4% |
| Training Loss | 0.44 |
| Test Loss | 0.57 |

The best-performing model was selected at epoch 23 using early stopping.

**Training and Validation Loss**

![Binary Training Loss Curve](assets/binary_class_loss_curve.jpeg)

### Traditional ML Baselines

The GNN was also evaluated against traditional machine learning models trained using aggregated player statistics.

| Model | Three-Class Accuracy | Binary Accuracy |
|---|---:|---:|
| Logistic Regression | 37.8% | 69.5% |
| Random Forest | 43.1% | 69.5% |
| Gradient Boosting | 45.2% | 72% |
| **GNN** | **60%** | **80%** |

The results indicate that the GNN outperformed the traditional ML baselines in both experimental settings.

The 80% accuracy corresponds to the binary experiment, which excludes draws; it is not the result of the original three-class prediction task.

## Project Report and Scope

The complete project report covers three different sports-related prediction experiments:

- **Football:** The primary focus of the project, involving player-level features, interaction modeling, heterogeneous graph construction, and GNN-based match outcome prediction.
- **NBA:** An additional experiment exploring player representations, interactions, and match outcome prediction.
- **League of Legends:** An additional experiment exploring champion synergy, suppression relationships, and match outcome prediction.

The NBA and League of Legends experiments served as further trials of related ideas on different datasets.

The complete report, including the methodology, experiments, results, and discussion across all three domains, is available here:

[**View the Full Project Report (PDF)**](docs/Report.pdf)

---

*Academic project exploring graph-based representation learning and relational modeling for football analytics.*