# Knowledge Engineering: Predicting Liked Spotify Songs

A Python machine learning pipeline that predicts whether a listener likes a song, trained on a dataset built from their own Spotify streaming history. It ends with a Bayesian network you can query with a Spotify track URL.

## Overview

- **Course:** Knowledge Engineering, BSc in Computer Science (Laurea in Informatica), Università degli Studi di Bari Aldo Moro, A.Y. 2022/23.
- **Status:** Completed (A.Y. 2022/23), not maintained.

**Goal.** Learn from a personal listening history which songs the listener likes, then use that knowledge base to estimate whether a new track would be liked.

**Approach.** The dataset (`dataSet.csv`, 3,785 tracks) pairs each track from the streaming history with its Spotify audio features. Every feature is cosine-normalised to an integer between 0 and 100 with `int((cos(x) + 1) / 2 * 100)`, which keeps the Bayesian network's memory use manageable. The `songIsLiked` label comes from the total time the track was played divided by its duration, passed through the same normalisation and thresholded at 50. `main.py` then runs these steps in order:

1. Prints summary statistics of the dataset.
2. Removes outliers with a Gaussian mixture model (3 components, fitted with expectation-maximisation): points whose log-likelihood is more than 3 standard deviations below the mean are dropped.
3. Balances the classes by oversampling the "not liked" class to the size of the "liked" class, with a pie chart before and after.
4. Trains six scikit-learn classifiers (k-nearest neighbours, decision tree, random forest, SVC, Bernoulli naive Bayes, Gaussian naive Bayes) with repeated k-fold cross-validation (5 splits, 5 repeats) and plots accuracy, precision, recall, F1 and standard deviation.
5. Ranks the features by random forest importance.
6. Builds a pgmpy Bayesian network. The structure, learned earlier with hill-climb search and the K2 score, is loaded from `k2_model.pkl`. The conditional probability tables are fitted on the dataset with maximum likelihood. The script draws the network, prints the Markov blanket of `songIsLiked`, runs two example queries and then opens a prompt where you paste a Spotify track URL to get the probability that the song is liked.

## Report

[documentazione.docx](docs/documentazione.docx) (Italian, Word document) is the project write-up. It covers:

- **Dataset creation:** the listener's Spotify streaming history export, enriched through the Spotify Web API with spotipy (track search and audio features), and the meaning of each audio feature.
- **Preprocessing:** the cosine normalisation, and the removal of the songs used as alarms and of tracks (including podcasts) for which Spotify returned no audio features.
- **Unsupervised learning:** outlier removal by soft clustering with expectation-maximisation.
- **Class balancing:** why imbalanced classes distort the metrics, and the oversampling used to fix it.
- **Supervised learning:** a description of the six classifiers and their comparison with repeated k-fold cross-validation, followed by the random forest feature importance.
- **Bayesian network:** structure learning with the K2 score, parameter learning with maximum likelihood, and queries on two recently released songs that are not in the dataset, one by an artist the listener likes and one by an artist they don't.
- **User interface:** the prompt that takes a track URL and returns a prediction.

The classifier scores in the report are not repeated here. The evaluation code keeps only the last fold's values instead of averaging over all folds, and it computes the decision tree's F1 score from the k-nearest neighbours predictions, so those figures are not cross-validated means.

## Tech Stack

Python 3.9, pandas, NumPy, scikit-learn, pgmpy, NetworkX, Matplotlib, spotipy.

## Getting Started

### Requirements

- Python 3.9 (the version used in the report). The package versions in `requirements.txt` are pinned, and `k2_model.pkl` only loads with the pinned pgmpy version (0.1.19).
- For the final query prompt only: a Spotify Web API app (client ID and client secret).

### Installation

```bash
pip install -r requirements.txt
```

### Running

The scripts resolve `data/` relative to their own location, so this works from any directory:

```bash
python src/main.py
```

- Each chart opens in its own window. Close it to move on to the next step.
- `main.py` overwrites `data/cleanedDataSetSoftClusteringEM.csv`.
- At the prompt, paste a Spotify track URL (`https://open.spotify.com/track/...`), or type `n` to quit. Before that step works, replace the `'client_id'` and `'client_secret'` placeholders in `src/userInterface.py` with your app's credentials.
- In November 2024 Spotify restricted the audio features endpoint for new Web API apps. With a recently created app, the query prompt and the dataset scripts may fail to fetch audio features.

## Project Structure

| Path | Contents |
|---|---|
| `src/main.py` | Entry point. Runs the whole pipeline in order. |
| `src/outliersRemoval.py` | Gaussian mixture outlier removal. |
| `src/balancingOfClasses.py` | Class-balance pie chart and oversampling. |
| `src/training.py` | Repeated k-fold training of the six classifiers and the metric plots. |
| `src/verificationFeaturesImportance.py` | Random forest feature importance. |
| `src/bayesianNetwork.py` | Bayesian network construction, graph, example queries. |
| `src/userInterface.py` | Spotify URL query prompt. |
| `src/stampe.py` | Coloured console output helpers. |
| `src/spotifyDataExtraction/` | The scripts used to build the dataset through the Spotify Web API. |
| `data/dataSet.csv` | The dataset used by `main.py`. |
| `data/cleanedDataSetSoftClusteringEM.csv` | Written by `main.py`. It currently holds the unfiltered data, not the data after outlier removal. |
| `data/k2_model.pkl` | The cached Bayesian network structure. |
| `data/spotifyDataExtraction/` | Intermediate JSON and CSV files of the dataset build. |
| `docs/documentazione.docx` | Project report (Italian). |

The scripts in `src/spotifyDataExtraction/` are standalone functions with no entry point; run them from the repository root, since they read and write `data/spotifyDataExtraction/`. They read a Spotify streaming history export (`StreamingHistory.json`, from Spotify's "Download your data" page), which you have to supply yourself; it is not included in the repository. `main.py` only needs the committed `dataSet.csv`.

## License

Licensed under the Apache License 2.0. See [LICENSE](LICENSE).
