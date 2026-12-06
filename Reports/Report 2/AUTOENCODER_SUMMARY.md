# Autoencoder: section summary

All numbers below come from two runs of `src/autoencoder*.ipynb`, with the fixed seeds used there:

- **Sections 1–3 of this summary** (preprocessing, hyperparameter grid, comparison at the chosen configuration): `src/autoencoder_rulare2.ipynb`, the full run with `RUN_STUDIES = True`.
- **Sections 4–7** (ensemble size, final variant, results, comparison with Isolation Forest): `src/autoencoder_v5.ipynb`, the final run with `RUN_STUDIES = False`. That run reuses the choices of the first run and loads the 30 networks from `cache/ae_ensemble.pt`.

A third run of the old notebook with the same seeds reproduced `autoencoder_rulare2.ipynb` exactly: the same epochs, validation losses and stability values. The seeds are therefore effective on the GPU used (RTX 5070 Ti Laptop, torch 2.15 + CUDA 13.2).

**Final model:** dense undercomplete autoencoder 10 → 128 → 64 → 4 → 64 → 128 → 10 on log10 + z-score inputs. The anomaly score is the mean reconstruction error of an **ensemble of 30 networks** that differ only in their seed. The anomalies are the top 1% of all 4,489,128 jets: 44,892 jets, s ≥ 0.1555.

> The `#### Draft` paragraphs were written by Claude. If you keep any of them, even edited, they must be highlighted in the paper and declared in the Acknowledgement section (course rules, `notes/report-requirements.md`).

---

## 1. Data

- **The same jet table and split as the Isolation Forest analysis:** `features.load_jets`, the ten BDT input variables of the LHCb tagger (JINST 10 (2015) P06013), and a split by event stratified by polarity (60 / 10 / 30%, seed 0).
  - Sizes: training 2,693,476, validation 448,912, test 1,346,740 jets.
- **No missing or infinite values** in any of the ten variables.
- **Hyperparameter studies:** a fixed subsample of 1,000,000 training jets. Separately, validation is divided into 100,000 jets for early stopping, 200,000 for evaluation and 148,912 as the pool for building injected jets.

## 2. Preprocessing

### 2.1 Why preprocessing matters for an autoencoder

- An autoencoder minimises the **mean squared error summed over variables**. Unlike Isolation Forest, it is therefore sensitive to the scale of each variable: a variable of order 10⁶ (`fdChi2`) would dominate the loss.
- MSE is the maximum-likelihood loss under Gaussian noise (Goodfellow et al., 2016, Sec. 5.5.1). With heavy tails, a few jets produce most of the loss.
- **Candidate variables for log10:** the same five as in the IF analysis (`m`, `mCor`, `ptSvrJet`, `fdChi2`, `ipChi2Sum`). They are also the five with the largest skewness, which the log10 transform reduces as follows:

| Variable | Skewness (raw) | Skewness (log10) |
|---|---|---|
| ptSvrJet | 127.7 | −0.49 |
| fdChi2 | 79.6 | 0.30 |
| ipChi2Sum | 21.1 | 0.14 |
| mCor | 17.7 | 0.79 |
| m | 4.9 | 0.36 |

- **Scaling parameters** (mean, standard deviation, median, IQR) are estimated on the training set only (Hastie et al., 2009, Sec. 7.10.2).

### 2.2 How much of the loss comes from a few jets

For a trivial model that reconstructs every jet as the mean, the squared error of a jet is Σ zⱼ². The table gives the fraction of this sum produced by the **0.1% of jets** with the largest values (≈ 2,700 jets). For a Gaussian variable this fraction would be of order 1%.

| | A: raw z-score | B: log10 + z-score | C: log10 + robust (median/IQR) |
|---|---|---|---|
| fdChi2 | **0.969** | 0.016 | 0.016 |
| ptSvrJet | **0.730** | 0.027 | 0.026 |
| ipChi2Sum | **0.422** | 0.010 | 0.010 |
| mCor | 0.261 | 0.022 | 0.022 |
| m | 0.102 | 0.013 | 0.013 |
| all variables (Σ) | **0.216** | 0.008 | 0.009 |
| max \|z\| | 558 | 12.2 | 8.9 |

- With raw z-scores, 0.1% of the jets produce 97% of the `fdChi2` term and 22% of the total loss.
- After log10, no variable exceeds 3.5%.

### 2.3 Comparison by training

- **Setup:** the same network for the three variants (k = 4, hidden (32, 16)), 3 seeds each.
- **Selection rule, fixed beforehand:** the largest mean fraction of injected jets recovered in the top 1% (Sec. 3.2), averaged over the four types and both injection sets.

| | A: raw z-score | B: log10 + z-score | C: log10 + robust |
|---|---|---|---|
| Mean fraction in top 1% (± sd over seeds) | 0.580 ± 0.033 | **0.663 ± 0.008** | 0.617 ± 0.035 |
| Type 3, impossible combination (sets A / B) | 0.267 / 0.262 | **0.758 / 0.787** | 0.578 / 0.588 |
| Type 2, extreme value (sets A / B) | 0.845 / 0.830 | 0.882 / 0.873 | 0.885 / 0.887 |
| Type 4, dense cluster (sets A / B) | 0.000 / **0.435** | 0.000 / 0.000 | 0.000 / 0.000 |
| Jaccard (top 1%) between seeds | 0.496 | 0.329 | 0.220 |

- **Variant B was selected.** It is also the most consistent across seeds (sd 0.008).
- **The gain comes mostly from impossible combinations**, which raw z-scores detect three times less often. With raw values, the network spends its capacity reconstructing a few extreme jets rather than the correlations between variables.
- **Raw z-scores are the only variant that detects one dense cluster** (set B, 0.435). With log10, the dense cluster is reconstructed as if it were normal.
- **The choice changes which jets are flagged:** the Jaccard index between the top-1% sets of the variants is 0.17–0.24.
- **Re-check at the final configuration** (128, 64), k = 4: A 0.679 ± 0.002, B **0.702 ± 0.004**, C 0.692 ± 0.002. B is still selected.

#### Draft

Unlike Isolation Forest, whose random splits make it invariant to linear rescaling, an autoencoder is trained by minimising the squared reconstruction error summed over the input variables, so the scale and the shape of each variable directly determine what the network learns. Five of the ten variables have very heavy right tails, with skewness between 4.9 and 128. Under a plain z-score, the 0.1% of jets with the largest values of the flight-distance significance account for 97% of that variable's contribution to the loss of a trivial model, and for 22% of the total. After a log10 transformation of the five skewed variables, no variable exceeds 3.5%. Three preprocessing variants were compared by training the same network on each: a z-score of the raw values, a log10 transformation followed by a z-score, and a log10 transformation followed by robust scaling with the median and the interquartile range. The log10 transformation with a z-score recovered the largest fraction of injected anomalies (0.663, against 0.580 for raw values), mainly because it detects combinations of individually realistic values roughly three times more often. With raw values, the network spends its capacity on reconstructing a few extreme jets rather than the correlations between variables. The same variant was also selected when the comparison was repeated at the final network configuration.

## 3. Method and hyperparameter selection

### 3.1 Autoencoder

- **Architecture:** dense, symmetric, undercomplete. ReLU in the hidden layers, a **linear** bottleneck of size k and a linear output, because standardised data are unbounded.
- **Score:** s(x) = (1/10) Σⱼ (xⱼ − x̂ⱼ)², computed in the preprocessed space. Its per-variable terms show which variable makes a jet anomalous.
- **Training:**
  - Adam (Kingma & Ba, 2015), initial learning rate 10⁻³, batches of 4,096 jets;
  - learning rate halved after 3 epochs without improvement of the validation loss (minimum 10⁻⁵);
  - early stopping after 10 epochs without improvement, at most 300 epochs; the best epoch is kept.
- **Why these limits:** a first run (`autoencoder_rulare1.ipynb`) used a fixed learning rate, patience 5 and at most 60 epochs. Almost all networks reached 60 epochs without stopping.
- **The validation loss only decides when training stops, not which configuration is chosen.** A network that reconstructs everything well, anomalies included, has a low loss but detects poorly (Gong et al., 2019; Ding et al., 2022).
- **Implementation:** PyTorch, on GPU.

### 3.2 Selection criterion without labels: injection test

- Criteria computed without labels are not reliable for choosing an anomaly detector (Ma et al., 2023). The selection therefore uses synthetic anomalies with known properties.
- **Same four types as the IF analysis,** 200 jets per type and set, scored among 200,000 real validation jets.

| Type | Construction | Tests |
|---|---|---|
| 1. Uniform in box | uniform values between the minimum and maximum of each variable | points without structure |
| 2. Extreme value | a real jet with one variable moved 5–25% of its range beyond the training maximum | a single-variable tail |
| 3. Impossible combination | each variable taken from a different real jet | realistic values, broken correlations |
| 4. Dense cluster | a compact cluster, also added to the training data (1/256 of the training jets) | whether the network learns to reconstruct a frequent anomalous group |

- **Two injection sets,** so that neither preprocessing is favoured by the space in which the anomalies are defined:
  - **set A**, constructed in log10 space;
  - **set B**, constructed in raw space.
  - Both are converted to physical units and passed through the same preprocessing as the real jets.
- **Metric:** **D**, the fraction of injected jets above the top-1% threshold of the real jets, averaged over types and sets (also AUC).

### 3.3 Grid and selection rule

- **Grid:** bottleneck size k ∈ {2, 3, 4, 5, 6, 8} × hidden layers {(16, 8), (32, 16), (64, 32), (128, 64)}, 3 seeds each, 72 trainings in total.
  - There is no rule in the literature for the width. The grid uses a first hidden layer wider than the input, halved towards the bottleneck, at four capacity levels.
  - The first run, with only (32, 16) and (64, 32), selected the wider network, i.e. the edge of the grid, so the grid was extended.
- **PCA with k components** was evaluated on the same data as the linear counterpart of each autoencoder.
- **Rule, fixed beforehand:** the configuration with the largest D. Among the configurations within one standard error (over seeds) of the maximum, the simplest is chosen: smallest k, then smallest network (one-standard-error rule, Hastie et al., 2009, Sec. 7.10).

| D (± se) | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 | k = 8 |
|---|---|---|---|---|---|---|
| AE (16, 8) | 0.520 | 0.569 | 0.598 | 0.639 | 0.654 | 0.695 |
| AE (32, 16) | 0.542 | 0.649 | 0.663 | 0.685 | 0.670 | 0.657 |
| AE (64, 32) | 0.554 | 0.655 | 0.683 | 0.697 | 0.686 | 0.659 |
| AE (128, 64) | 0.581 | 0.669 | **0.703 ± 0.002** | 0.696 | 0.691 | 0.667 |
| PCA | 0.736 | 0.753 | 0.747 | 0.623 | 0.780 | 0.781 |

| Validation MSE | k = 2 | k = 4 | k = 6 | k = 8 |
|---|---|---|---|---|
| AE (128, 64) | 0.128 | 0.025 | 0.005 | 0.0007 |
| PCA | 0.409 | 0.195 | 0.047 | 0.012 |

- **Selected configuration:** (128, 64), k = 4. No other configuration was within one standard error. The next best were (64, 32) with k = 5 (0.697) and (128, 64) with k = 5 (0.696).
- **k behaves as the literature describes** (Goodfellow et al., 2016, ch. 14; Ding et al., 2022). D rises from k = 2 to k = 4 and falls slightly towards k = 8: a small bottleneck reconstructs normal jets poorly, a large one starts reconstructing anomalies.
- **The selected width is again the edge of the grid,** so the optimum may lie at wider networks. The differences among the best configurations are below 0.01.
- **PCA detects the injected anomalies better than every autoencoder,** although the autoencoder reconstructs real jets far better: validation MSE 0.025 against 0.195 at k = 4. A better reconstruction does not imply a better detection (Gong et al., 2019; Ding et al., 2022).
- **The dense cluster (type 4) is not detected** with log10 + z-score at any configuration of this run (0.000 in Sec. 2.3): the network reconstructs a frequent anomalous group as normal.
- **Instability across seeds:** the Jaccard index between the top-1% sets of the 3 seeds was 0.18–0.62 across the grid. This motivated the ensemble (Sec. 4).

#### Draft

Without labels, the validation loss cannot be used to select the network: the larger the network, the better it reconstructs every jet, anomalies included. The configuration was therefore selected with the same injection test used for Isolation Forest, in which synthetic jets of four types are scored among real validation jets and the fraction placed in the top 1% is measured. The grid covered six bottleneck sizes and four layer widths, with three seeds per configuration. The rule, fixed beforehand, was to take the configuration with the highest recovered fraction and, among those within one standard error of it, the simplest. The best configuration, with hidden layers of 128 and 64 neurons and a four-dimensional bottleneck, recovered 70.3% of the injected jets, and no other configuration was within one standard error. The recovered fraction first increases with the bottleneck size and then decreases slightly, as expected: a very small bottleneck reconstructs normal jets poorly, a large one also reconstructs the anomalies. A linear counterpart, principal component analysis with the same number of components, reconstructs real jets far worse (validation error 0.195 against 0.025 at four components) but recovers more injected anomalies (0.75 against 0.70), showing that better reconstruction does not imply better detection.

## 4. Number of networks: ensemble and stability

- **Why an ensemble:** two networks that differ only in their seed share little of their top 1% (Jaccard 0.44). Averaging the scores of several networks reduces this dependence, the idea of RandNet (Chen et al., 2017) and ROBOD (Ding et al., 2022).
- **Criterion:** the same as for the number of IF trees. The Jaccard index between the top-1% sets of **two disjoint ensembles** of m networks should be at least 0.9 (set-based stability: Nogueira et al., 2018; Kalousis et al., 2007).
- **Why 30 networks:** with 10 networks the criterion was not reached at m = 5 (Jaccard 0.64).
  - A single network had an instability 1 − J = 0.55. If networks differed only by independent noise, instability would fall as 1/√m and would reach 0.1 at m ≈ (0.55/0.1)² ≈ 30.
  - 30 networks allow measuring m up to 15 and checking this decrease, in about one hour on the GPU.
- **Training:** 30 networks (seeds 100–129) on all 2.69 million training jets, without injected clusters. They stopped at 126–300 epochs (mean 198); 4 reached the limit of 300.

| m | 1 | 2 | 3 | 5 | 8 | 10 | 15 |
|---|---|---|---|---|---|---|---|
| Jaccard top 1% | 0.438 | 0.509 | 0.576 | 0.641 | 0.712 | 0.711 | **0.782** |
| Jaccard top 0.1% | 0.298 | 0.313 | 0.414 | 0.530 | 0.592 | 0.592 | 0.672 |
| Spearman | 0.774 | 0.854 | 0.882 | 0.923 | 0.945 | 0.933 | 0.956 |

- **The criterion is not reached for m ≤ 15,** so all 30 networks are used.
- **Instability decreases roughly as m^−0.35,** more slowly than 1/√m.
  - Networks with different seeds converge to genuinely different solutions, not just noisy versions of one solution (Ding et al., 2022).
  - Extrapolation gives a Jaccard index of about 0.83 for two ensembles of 30. This is an estimate, not a measurement.
- **A global measure hides the instability of the tail:** Spearman is already 0.77 for single networks, while their top-1% sets share only 44%.

## 5. Final variant: ensemble, best network or separately trained network

Three variants with the same architecture and preprocessing were compared:

- **V1:** the ensemble of 30.
- **V2:** the best of the 30 by D on validation (types 1–3, both sets).
- **V3:** a single new network (seed 200) trained to full convergence, with up to 1,000 epochs and patience 20. It stopped at 673 epochs.

The comparison is made on **test**, with new injected jets (1,200 jets, types 1–3), because V2 is the maximum of 30 validation values and its validation D is optimistic by construction.

| | Networks | D test (± se) | Extreme value | Impossible combination | Stability (Jaccard) |
|---|---|---|---|---|---|
| V1 ensemble of 30 | 30 | 0.952 ± 0.006 | 0.920 | 0.935 | **0.782** (15 vs 15 networks) |
| V2 best of the 30 (network 6) | 1 | **0.960 ± 0.006** | 0.948 | 0.932 | 0.495 (best of 0–14 vs best of 15–29) |
| V3 trained separately | 1 | 0.938 ± 0.007 | 0.883 | 0.930 | 0.447 (seed 200 vs 201) |

- **On validation, the 30 networks are indistinguishable by D:** 0.928–0.952, sd 0.005, compared with a standard error of about 0.006 per measurement. The "best" network is therefore selected mostly by noise.
  - The validation loss would have selected a different network. The correlation between D and the validation loss across networks is weak (Spearman −0.17).
- **The rule fixed beforehand selected V2,** whose D exceeds V1 by 0.008, less than two standard errors.
- **V1 was selected manually** (`FINAL_VARIANT_OVERRIDE`) because:
  - the difference in D is within the noise;
  - V1 is much more stable (0.78 against 0.50);
  - with V2, the anomalies form only two groups, and one of them is found by a majority of the 30 networks in just 51% of cases.
  - This is a declared deviation from the pre-registered rule.
- **Training longer does not improve detection.** V3 reaches a lower validation loss (0.0183, against 0.019–0.023 for the 30 networks) but the lowest D.
- **Top-1% overlap between the variants on test:** V1–V2 0.567, V1–V3 0.524, V2–V3 0.396.

#### Draft

Since single networks disagree considerably on which jets are most anomalous, the final score is the mean reconstruction error of an ensemble of networks that differ only in their random initialisation. The size of the ensemble was chosen with the same stability criterion as the number of trees in Isolation Forest: the top-1% sets of two independent ensembles should have a Jaccard index of at least 0.9. With 30 networks, this criterion was not reached: the agreement rose from 0.44 for single networks to 0.78 for ensembles of 15, more slowly than averaging independent noise would predict, which indicates that networks with different initialisations converge to different solutions. All 30 networks were therefore used. The ensemble was compared on the test set with the best of its 30 networks and with a single network trained to full convergence. The three variants recovered between 93.8% and 96.0% of the injected anomalies, but the 30 networks could not be distinguished on validation (their recovered fractions differ by less than the measurement uncertainty). The ensemble was nearly as good as the best network while being much more stable, so it was retained, although the rule fixed beforehand had selected the best single network on a difference smaller than two standard errors.

## 6. Results of the final model (ensemble of 30)

### 6.1 Checks

| Check | Result |
|---|---|
| Training vs test score distributions | Kolmogorov–Smirnov D = 0.0019 |
| Magnet Down vs Up | D = 0.0011; top-1% fraction 0.99% vs 1.01% |
| Top-1% fraction: training / validation / test | 0.99% / 1.00% / 1.01% |
| Fresh injections on test vs validation (types 1–3, sets A / B) | type 2: 0.915 / 0.925 vs 0.930 / 0.925; type 3: 0.910 / 0.895 vs 0.915 / 0.905; type 1: 1.000 |

- **The model scores unseen jets like training jets and does not depend on polarity.** The selection is not tuned to the particular injected jets of validation.
- **Top 1% of all 4,489,128 jets:** 44,892 anomalies, s ≥ 0.1555. Scores and per-variable errors are saved in `cache/ae_scores_full.npz`, the list in `cache/anomalies_ae_top1pct.csv`.

### 6.2 Groups of anomalies (from this analysis only)

- **Clustering:** k-means (Lloyd, 1982) on the 44,892 anomalies, in the model's input space (log10 + z-score). In this space distances are not dominated by a few extreme values (Sec. 2.2).
- **Number of groups:** silhouette (Rousseeuw, 1987) is low and nearly flat: 0.165 / 0.166 / 0.154 / **0.167** for k = 2 / 3 / 4 / 5.
  - The rule (maximum silhouette) selects **k = 5**; k = 2 and 3 are within 0.01.
  - The partitions are stable across seeds (ARI ≥ 0.98, Hubert & Arabie, 1985). The anomalies do not form well-separated clusters, so the groups are a description, not natural classes.

| Median | All jets | **A1** (14,764) | **A2** (11,121) | **A3** (9,918) | **A4** (7,240) | **A5** (1,849) |
|---|---|---|---|---|---|---|
| m / mCor [GeV] | 1.60 / 2.59 | 3.83 / 6.11 | **6.83** / 9.95 | 4.53 / 9.49 | 1.82 / 3.09 | **7.96 / 25.1** |
| fdrMin [mm] | 1.80 | 0.89 | 0.83 | 0.52 | **8.53** | 2.11 |
| ptSvrJet | 0.37 | 0.38 | 0.53 | 0.38 | 0.33 | **5.17** |
| drSvrJet | 0.054 | 0.077 | 0.103 | **0.340** | 0.067 | 0.064 |
| nTrk / nTrkJet | 3 / 3 | 4 / 3 | **7 / 6** | 5 / 4 | 3 / 3 | 4 / 4 |
| fdChi2 | 1,887 | 11,866 | 21,704 | 2,848 | **40,040** | 6,632 |
| *not model inputs:* | | | | | | |
| bdt0 / bdt1 | 0.58 / 0.40 | 0.45 / 0.36 | **0.65** / 0.48 | 0.33 / 0.43 | **0.30** / 0.41 | 0.53 / 0.31 |
| tau [mm/GeV] | 0.20 | 0.24 | 0.14 | 0.09 | **0.75** | 0.03 |
| z [mm] | 31 | 47 | 49 | 26 | 98 | 94 |
| jet pT [GeV] / η | 27.7 / 2.88 | 28.9 / 3.04 | 30.6 / 3.18 | 29.8 / 3.00 | **38.9** / 2.96 | 29.7 / **3.60** |
| ≥ 2 primary vertices (%) | 40.1 | 43.0 ± 0.4 | 40.4 ± 0.5 | 44.5 ± 0.5 | **47.3 ± 0.6** | 40.5 ± 1.1 |

- **A1, close to ordinary jets.** Moderately heavy and displaced; its error comes mostly from `fdChi2`, `ipChi2Sum` and `nTrkJet`. The individual values are not extreme, but their combination is not reconstructed.
- **A2, heavy, many tracks.** Median mass 6.8 GeV with 7 tracks. The highest heavy-flavour score of the tagger (bdt0 0.65), although bdt0 is not an input.
- **A3, cone edge.** The SV flight direction is far from the jet axis (median ΔR 0.34, against 0.05), with a low bdt0 (0.33).
- **A4, displaced.** Median transverse flight distance 8.5 mm, tau 0.75 mm/GeV (close to the tagger requirement of 1.5), SV far downstream (z 98 mm), low bdt0 (0.30) and higher jet pT.
- **A5, SV momentum far above the jet momentum.** Median pT(SV)/pT(jet) = 5.2 and corrected mass 25 GeV, at high pseudorapidity (η 3.6). These dominate the 20 most anomalous jets (18 of 20).
- **Pile-up (not a model input):**
  - 47.3 ± 0.6% of A4 and 44.5 ± 0.5% of A3 jets come from events with at least two primary vertices, against 40.1% for all jets. The A4 excess is about 12 standard errors.
  - A2 and A5 show no excess.

### 6.3 What produces the error

| | m | mCor | fdrMin | ptSvrJet | drSvrJet | nTrk | nTrkJet | absQSum | fdChi2 | ipChi2Sum |
|---|---|---|---|---|---|---|---|---|---|---|
| Mean share of error, top 1% | 0.073 | 0.086 | 0.080 | 0.121 | 0.083 | 0.016 | 0.125 | 0.021 | **0.223** | **0.172** |
| Mean share of error, all jets | **0.198** | 0.170 | 0.144 | 0.036 | 0.142 | 0.003 | 0.036 | 0.004 | 0.133 | 0.132 |

- **For ordinary jets, the error is spread over the masses and the flight distance.** For the anomalies it concentrates on the significances (`fdChi2`, `ipChi2Sum`), `nTrkJet` and `ptSvrJet`.
- **Dominant variable by group** (the variable with the largest error):
  - A1: `fdChi2`, `ipChi2Sum`, `nTrkJet`;
  - A2: `ptSvrJet`, `nTrkJet`, `drSvrJet`;
  - A3: `nTrkJet`, `ptSvrJet`;
  - A4: `fdChi2`;
  - A5: `ptSvrJet`.
- **The dominant variable is not always the one that separates the group.** In A2 (heavy vertices), the error is mostly on `ptSvrJet` and `nTrkJet`, not on the mass: the network cannot reconcile the mass with the momentum fraction and the number of tracks.

### 6.4 Are the groups robust, although the list is not?

- **Votes per jet:** for each anomaly, the number of the 30 networks, taken separately, that place it in their own top 1%.

| | A1 | A2 | A3 | A4 | A5 |
|---|---|---|---|---|---|
| Median votes (of 30) | 25 | 20 | 18 | 23 | 22 |
| Found by ≥ 15 networks | 81% | 73% | **67%** | 81% | 79% |
| Share of the ensemble's top 1% | 32.9% | 24.8% | 22.1% | 16.1% | 4.1% |
| Share per network: mean ± sd | 35.6 ± 2.5% | 23.2 ± 1.9% | 20.6 ± 3.6% | 17.4 ± 1.9% | 3.2 ± 0.4% |

- **Every network, taken separately, finds all five groups,** in proportions that vary by a few percentage points. The instability of Sec. 4 concerns mainly the jets near the threshold. The core of each group is found by most networks.
- **A3 (cone edge) is the least robust group:** the fewest votes and the largest variation of its share. Its conclusions, including the pile-up excess, should be stated with the most caution.

#### Draft

The scores of the final model are distributed in the same way for training and test jets and for both magnet polarities (Kolmogorov–Smirnov D below 0.002), and newly generated injected jets on the test set are recovered at the same rate as on validation. The 44,892 jets with the highest reconstruction error, 1% of the sample, were grouped with k-means in the input space of the network. The silhouette criterion was low and nearly flat, so the five groups describe the anomalies rather than reveal well-separated classes. The largest group contains vertices whose individual properties are only moderately unusual but whose combination the network cannot reconstruct. The other groups contain heavy vertices with many tracks, vertices whose flight direction lies close to the edge of the jet cone, strongly displaced vertices close to the tagger requirement on the flight distance per unit momentum, and a small group of vertices carrying several times the transverse momentum of their jet. Two quantities that are not model inputs support this description: the tagger's heavy-flavour score is highest for the heavy group and lowest for the displaced and cone-edge groups, and the displaced and cone-edge groups contain more events with several primary vertices than the sample as a whole (47.3% and 44.5%, against 40.1%). Although individual networks disagree on many single jets, each of them finds all five groups in similar proportions, so the conclusions hold at the level of groups.

## 7. Comparison with Isolation Forest

The IF scores are taken from `cache/full_model_scores.npz` (raw model) and `cache/full_model_log_scores.npz` (log10 model), on the same jets and in the same row order.

### 7.1 Overlap

| | Common | Only AE | Only IF | Jaccard top 1% | Spearman (scores) |
|---|---|---|---|---|---|
| AE vs IF raw | 16,294 | 28,598 | 28,598 | 0.222 | 0.450 |
| AE vs IF log10 | 16,049 | 28,843 | 28,843 | 0.218 | 0.438 |

- **Jaccard 0.222 means about 36% of each list is common** (2J/(1+J), since both lists have the same size).
- **The Jaccard index measures agreement, not quality.** It must be read against each method's own reproducibility: IF 0.92 between seeds, AE 0.78 for ensembles of 15, IF raw vs IF log10 0.60.
- **The two methods agree much less with each other than either does with itself,** even allowing for the instability of the AE: they define "anomalous" differently on the same data.

### 7.2 Which groups IF also finds

| | A1 | A2 | A3 | A4 | A5 |
|---|---|---|---|---|---|
| % also in IF raw top 1% | **8.5** | 53.8 | 46.9 | 38.2 | **88.9** |
| % also in IF log10 top 1% | 7.4 | 49.6 | 52.6 | 36.2 | 87.1 |

- **A5 (extreme momentum fraction) is found by both methods.**
- **A1 is what the autoencoder adds:** jets close to ordinary on each variable but with an unusual combination. Isolation Forest isolates single-variable extremes and almost never flags them.

| Median | All jets | AE and IF raw | Only AE | Only IF raw |
|---|---|---|---|---|
| m [GeV] | 1.60 | 6.28 | 3.51 | 4.84 |
| fdChi2 | 1,887 | 24,943 | 8,129 | 35,918 |
| ipChi2Sum | 883 | 6,519 | 2,636 | 8,587 |
| nTrk | 3 | 6 | 5 | 5 |
| bdt0 | 0.58 | 0.49 | 0.45 | 0.55 |
| ≥ 2 primary vertices (%) | 40.1 | 40.8 | **44.7** | **35.7** |

- **IF alone adds larger extreme values** (fdChi2 median 35,918).
- **AE alone adds less extreme jets** with more pile-up (44.7% against 35.7%).

### 7.3 Populations noticed during the data exploration

Same definitions as in the IF summary (Sec. 5.2). Fraction of each population in the top 1% and enrichment over a random selection:

| Population | Jets | AE | IF raw | IF log10 |
|---|---|---|---|---|
| pT(SV) > pT(jet) | 14,649 | 25.4% (×25) | 28.9% (×29) | 28.1% (×28) |
| ≥ 2 SV tracks outside the cone | 104,277 | 14.1% (×14) | 14.7% (×15) | 13.0% (×13) |
| m(SV) > 6 GeV | 179,959 | 8.5% (×8.5) | 11.5% (×12) | 9.5% (×9.5) |
| SV at z < −100 mm | 12,597 | 0.75% (×0.75) | 0.71% | 0.76% |

- **All three models enrich the same three populations,** and none finds the vertices at z < −100 mm (z is not an input).
- **IF enriches large masses more,** consistent with its preference for single-variable extremes.

#### Draft

The autoencoder and Isolation Forest share only about a third of their anomalies (Jaccard index 0.22), much less than either method agrees with itself across random seeds. The two methods therefore define what is anomalous differently on the same data. Vertices carrying several times the transverse momentum of their jet are flagged by both. The largest autoencoder group, made of jets whose individual values are only moderately unusual but whose combination the network cannot reconstruct, is almost absent from the Isolation Forest list (8.5% overlap), which instead adds jets with larger extreme values. Anomalies found only by the autoencoder come more often from events with several primary vertices than those found only by Isolation Forest (44.7% against 35.7%). Both methods enrich the populations noticed during the exploration of the data by similar factors, and neither finds the vertices reconstructed far upstream of the interaction region, whose position is not among the inputs.

## 8. Limitations

- **The injected anomalies are statistical and defined by us.** D measures recovery of these types only, not of physical phenomena.
- **No internal criterion reliably selects an anomaly detector** (Ma et al., 2023). The injection test is a proxy.
- **The list of individual anomalies is not stable** (Jaccard 0.78 for ensembles of 15). Conclusions are drawn at the level of groups, which are stable (Sec. 6.4).
- **PCA recovers more injected anomalies than the autoencoder** (Sec. 3.3). The autoencoder's added value is its different view of the data (Sec. 7), not a higher recovery.
- **The selected width is at the edge of the grid.**
- **An autoencoder flags only anomalies that are harder to reconstruct than the background** (Finke et al., 2021). Dense anomalous groups (type 4) are reconstructed as normal and missed.
- **The final variant deviates from the pre-registered rule** (Sec. 5); the deviation is declared and justified.

## References used in this summary

- Chen, Sathe, Aggarwal, Turaga. *Outlier Detection with Autoencoder Ensembles.* SIAM SDM 2017.
- Ding, Zhao, Akoglu. *Hyperparameter Sensitivity in Deep Outlier Detection: Analysis and a Scalable Hyper-Ensemble Solution.* NeurIPS 2022.
- Finke, Krämer, Morandini, Mück, Oleksiyuk. *Autoencoders for Unsupervised Anomaly Detection in High Energy Physics.* JHEP 06 (2021) 161.
- Gong et al. *Memorizing Normality to Detect Anomaly: Memory-augmented Deep Autoencoder.* ICCV 2019.
- Goodfellow, Bengio, Courville. *Deep Learning.* MIT Press, 2016.
- Hastie, Tibshirani, Friedman. *The Elements of Statistical Learning*, 2nd ed. Springer, 2009.
- Hubert, Arabie. *Comparing Partitions.* Journal of Classification 2 (1985) 193–218.
- Kalousis, Prados, Hilario. *Stability of Feature Selection Algorithms.* Knowledge and Information Systems 12 (2007) 95–116.
- Kingma, Ba. *Adam: A Method for Stochastic Optimization.* ICLR 2015.
- LHCb collaboration. *Identification of beauty and charm quark jets at LHCb.* JINST 10 (2015) P06013.
- Lloyd. *Least Squares Quantization in PCM.* IEEE Trans. Inf. Theory 28 (1982) 129–137.
- Ma, Zhao, Zhang, Akoglu. *The Need for Unsupervised Outlier Model Selection.* ACM SIGKDD Explorations 25(1), 2023.
- Nogueira, Sechidis, Brown. *On the Stability of Feature Selection Algorithms.* JMLR 18 (2018).
- Rousseeuw. *Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis.* J. Comput. Appl. Math. 20 (1987) 53–65.

Full references with links: bibliography of the notebook and `notes/autoencodere-detectie-anomalii.md`.
