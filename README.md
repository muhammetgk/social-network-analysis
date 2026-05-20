# Social Network Analysis — Facebook Ego Networks

Comprehensive social network analysis of the Stanford SNAP Facebook ego network dataset. Implements link prediction, influence analysis, centrality measures, and community detection using graph theory algorithms and machine learning.

## What This Project Does

### 1. Network Analysis (`analiz.py`)
- Network density, degree distribution visualization
- Connected component analysis
- Centrality metrics from academic literature

### 2. Link Prediction (`baglanti_tahmin.py`)
Implements and compares **7 link prediction algorithms**:

| Algorithm | Reference |
|-----------|-----------|
| Common Neighbors | Liben-Nowell & Kleinberg (2003) |
| Jaccard Coefficient | Jaccard (1901) |
| Adamic-Adar Index | Adamic & Adar (2003) |
| Preferential Attachment | Barabasi & Albert (1999) |
| Resource Allocation | Zhou et al. (2009) |
| Katz Index | Katz (1953) |
| Local Path Index | Lu et al. (2009) |

Also trains a **Random Forest classifier** using structural features with 80/20 train-test split and ROC curve evaluation.

### 3. Influence Analysis (`etki_analizi.py`)
- **Degree Centrality** — Freeman (1979)
- **Closeness Centrality** — Sabidussi (1966)
- **Betweenness Centrality** — Freeman (1977)
- **Eigenvector Centrality** — Bonacich (1987)
- **Louvain Community Detection** — Blondel et al. (2008)
- **KMeans clustering** on centrality profiles
- Composite influence scoring and community leader identification

## Dataset

[Stanford SNAP Facebook Ego Networks](https://snap.stanford.edu/data/ego-Facebook.html) — public research dataset containing ego networks from Facebook. Each ego network includes edges, node features, and circle (friend list) annotations.

Ego networks used: `0`, `107`, `348`, `1684`, `1912`, `3437`, `3980`

## Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NetworkX](https://img.shields.io/badge/NetworkX-gray?style=for-the-badge)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![matplotlib](https://img.shields.io/badge/matplotlib-11557c?style=for-the-badge)
![seaborn](https://img.shields.io/badge/seaborn-4c72b0?style=for-the-badge)

## Installation

```bash
pip install networkx matplotlib numpy scikit-learn pandas seaborn python-louvain
```

## Usage

```bash
# Run network analysis
python analiz.py

# Run link prediction (all 7 algorithms + Random Forest)
python baglanti_tahmin.py

# Run influence analysis
python etki_analizi.py
```

Output files (PNG visualizations, CSV results, TXT reports) are saved in the working directory.

## Sample Outputs

- `ego_348_derece_dagilimi.png` — Degree distribution histogram
- `ego_348_baglanti_tahmin_*.png` — Link prediction ROC curves per algorithm
- `ego_348_random_forest_roc.png` — Random Forest ROC curve
- `ego_348_gelismis_etki_analizi_raporu.txt` — Full influence analysis report
- `ego_348_gelismis_etki_analizi_sonuclari.csv` — Node-level metrics
