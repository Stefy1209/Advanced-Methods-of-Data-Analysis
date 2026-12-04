# Isolation Forest — section summary

All numbers below come from the cells of `src/main.ipynb` (section "Detecția de anomalii: Isolation Forest" and following) and can be reproduced by running them in order with the fixed seeds used there.

**Final model:** raw (untransformed) input variables, ψ = 65536, t = 1000. A model with log10-transformed variables (ψ = 65536, t = 2000) was developed first; it is kept as an intermediate step of the selection and as a robustness check. The settings were selected and evaluated with a training / validation / test split; the final list of anomalies comes from the same model refitted on the full 2015 sample (Sec. 5.4).

---

## 1. Data

- **Source:** LHCb Open Data, *SV Tagged DiJet Ntuples 5970*, 2015, both magnet polarities (DOI 10.7483/OPENDATA.LHCB.C11J.UO8N).
- **Unit of analysis: the jet.** Each event contains two jets, and each jet has exactly one tagged secondary vertex (SV). One row therefore corresponds to one jet and one SV.
- **Size:** 4,489,128 jets from 2,244,564 events (Magnet Down: 2,536,724 jets; Magnet Up: 1,952,404).
- **Polarities combined.** Both come from the same experiment, reconstruction and selection; the field is reversed so that polarity-dependent effects cancel when the data are combined. In 2015 the two polarities also cover different data-taking periods.

#### Draft

This analysis uses the 2015 part of the LHCb Open Data dataset *SV Tagged DiJet Ntuples 5970* [ref], which contains proton–proton collisions at √s = 13 TeV in which two jets with a tagged secondary vertex (SV) were reconstructed. Since every jet in the dataset contains exactly one tagged SV, the jet is taken as the unit of analysis: each observation corresponds to one jet and its SV. The 2015 data comprise 2,244,564 events, i.e. 4,489,128 jets, of which 2,536,724 were recorded with the magnet down and 1,952,404 with the magnet up.

The two polarities were combined into a single sample. They come from the same detector, reconstruction and selection, and the magnet polarity is reversed precisely so that polarity-dependent effects cancel when both are combined. Moreover, in 2015 the two polarities correspond to different data-taking periods, so a model trained on only one of them would learn the conditions of a single period.

## 2. Preprocessing

### 2.1 Input variables

The ten SV variables used as inputs by the LHCb tagger's BDTs (JINST 10 (2015) P06013, Sec. 3.1): `m`, `mCor`, `fdrMin`, `ptSvrJet`, `drSvrJet`, `nTrk`, `nTrkJet`, `absQSum`, `fdChi2`, `ipChi2Sum`. The tagger outputs `bdt0` and `bdt1` are functions of these variables and are **not** used as inputs; they are kept only as an external reference for interpretation.

### 2.2 Transformation: tested and rejected

- **Motivation for testing it.** Isolation Forest draws each split value uniformly between the minimum and maximum of the chosen variable (Liu et al., 2008, Sec. 2). Linear rescaling therefore has no effect, but for heavy-tailed variables most splits fall in the nearly empty tail.
- **Candidate variables.** Five variables (`m`, `mCor`, `ptSvrJet`, `fdChi2`, `ipChi2Sum`) have heavy right tails.
  - *Occupancy*: the fraction of [min, max] covered by the central 99% of the values. This measure was defined in this work; it is the inverse of a ratio of interquantile ranges of the kind introduced by Ruppert (1987), with the full range in the denominator. The five variables have occupancy ≤ 0.040, all others ≥ 0.385.
  - *Skewness* (a standard measure) selects the same five variables.
  - Ruppert's tail-weight ratio R₀.₀₀₅/R₀.₂₅, which excludes the most extreme 0.5% on each side, ranks `ptSvrJet` 8th, because its extreme values lie beyond the 99.5% quantile.
- **Literature.** No established Isolation Forest work recommends transforming heavy-tailed variables: neither the original paper (Liu et al., 2008) nor Cortes (2021) discusses transformations.
- **Decision: by experiment.** The injection test (Sec. 3.3) was run for both representations over the whole ψ grid. **Raw variables were selected** (Sec. 3.4).

### 2.3 Data split

- Split **by event** (the two jets of an event are not independent), stratified by polarity: 60% training (2,693,476 jets), 10% validation (448,912), 30% test (1,346,740). The Magnet Up fraction is 0.435 in every part.
- Hyperparameters and the representation are chosen on the validation set only; the test set is used to evaluate the selected model on unseen data.
- **Why split at all.** Unsupervised anomaly detection is often applied to the same data it is fitted on, as in most experiments of Liu et al. (2008). Here the representation and the hyperparameters were selected with synthetic anomalies, which requires data not used for the evaluation; Liu et al. (2008, Sec. 5.4) also evaluate on data not used for training.
- **Final anomaly list.** Once the settings were fixed, the model was refitted on the full sample to identify the anomalies in all 4.49 million jets (Sec. 5.4). Refitting the selected model on the data used for selection is standard practice (e.g. `refit=True` in scikit-learn's `GridSearchCV`); extending it to the test set is justified here by the transductive aim of the analysis.

#### Draft

Each SV is described by the ten variables that the LHCb tagger uses as inputs to its boosted decision trees [JINST]: the SV mass and corrected mass, the transverse flight distance of the two-track vertex closest to the primary vertex, the ratio of the SV to the jet transverse momentum, the angular distance ΔR between the SV flight direction and the jet axis, the number of SV tracks and of SV tracks inside the jet cone, the absolute value of the total charge, the flight-distance χ² and the sum of the impact-parameter χ² of the SV tracks. The tagger outputs themselves were not used as inputs, since they are functions of these variables; they are kept only as an external reference for interpretation.

Isolation Forest chooses each split value uniformly between the minimum and maximum of the selected variable [Liu]. Linear rescaling therefore has no effect, but for variables with heavy tails most of the randomly drawn splits fall in sparsely populated regions. Five of the ten variables have this property: they are the five most skewed variables, and the central 99% of their values covers at most 4% of their range. A log10 transformation of these variables was therefore considered. Since the Isolation Forest literature does not recommend such transformations [Liu, Cortes], the choice between transformed and raw variables was made experimentally, with the same injection test used to choose the subsample size (Section 3). The raw variables performed better and were retained.

The data were split by event, so that the two jets of a collision always end up in the same part, and stratified by polarity: 60% of the events for training, 10% for validation and 30% for testing (2,693,476, 448,912 and 1,346,740 jets). Although unsupervised anomaly detection is often applied to the same data it is fitted on [Liu], the representation of the variables and the hyperparameters were selected here with synthetic anomalies, which requires data not used for the evaluation. The validation set was therefore used only for these choices and the test set only to evaluate the selected model on unseen data. Since the aim of the analysis is to identify the anomalies in the whole 2015 sample, the selected model was finally refitted on all jets.

## 3. Method and hyperparameter selection

### 3.1 Isolation Forest

- Anomalies are isolated directly rather than by modelling normal data (Liu et al., 2008).
- The anomaly score is s(x) = 2^(−E[h(x)]/c(ψ)), where h(x) is the path length needed to isolate x in a tree and c(ψ) a normalisation (Eq. 2).
- Two hyperparameters: the subsample size ψ used to build each tree, and the number of trees t.
- Implementation: scikit-learn `IsolationForest`, with the score taken as −`score_samples`.

### 3.2 Number of trees t: stability criterion

- The score is an average over t independent trees, so increasing t only reduces its variance; it does not change what is considered anomalous.
- The analysis uses the **top 1%** of the ranking, so stability is measured on that set: the Jaccard index between the top-1% sets of runs with different seeds (set-based stability, Nogueira et al., 2018; Jaccard proposed by Kalousis et al., 2007).
- **Criterion, fixed beforehand:** the smallest t on the grid {100, 200, 500, 1000, 2000, 5000} with Jaccard(top 1%) ≥ 0.9.
- **Why a global measure is not enough:** at the default t = 100 and ψ = 256, Spearman correlation between two runs is 0.96, while Jaccard(top 1%) is only 0.57. The paper's statement that path lengths *"converge well before t = 100"* does not hold for the tail of the ranking in these data.
- The instability 1 − J decreases approximately as 1/√t, as expected for an average of independent trees.

### 3.3 Subsample size ψ: injection test

- ψ changes the scale at which the model judges rarity (masking effect, Liu et al., 2008, Sec. 3), so it is a modelling choice, not a precision parameter.
- Without labels, ψ is chosen with an **injection test** on the validation set: 200 synthetic jets per type, with known properties, are scored among 200,000 real validation jets.

| Type | Construction | Tests |
|---|---|---|
| 1. Uniform in box | uniform values between min and max of each variable (as in Liu et al., 2008, Sec. 5) | points without structure |
| 2. Extreme value | real jet with one variable moved 5–25% of its range beyond the training maximum | a single-variable tail |
| 3. Impossible combination | each variable taken from a different real jet | realistic values, broken correlations |
| 4. Dense cluster | compact cluster in a random location, also added to the training data (≈ 1 member per subsample at ψ = 256) | masking |

- **Metric:** the fraction of injected jets above the top-1% threshold of the real jets (also AUC).
- **Grid:** all powers of two from 64 to 65536.
- With log10 variables, detection of types 2 and 3 increases monotonically with ψ (type 2: 6% at ψ = 256, 81% at ψ = 65536), while the dense cluster starts to be masked at ψ = 65536 (94% recovered).

### 3.4 Joint choice of representation and ψ

- The comparison covers **all pairs** (representation, ψ): 2 representations × 11 values of ψ, with t = 5000.
- To avoid favouring a representation, two injection sets are used: **set A**, constructed in log10 space, and **set B**, the same construction in raw space. Each set is evaluated by both models after conversion.
- **Selection rule, fixed before the comparison:** the largest mean top-1% fraction over the four types and both sets.
- **Reproducibility check:** the pair (log10, set A) reproduces the earlier injection test exactly.

| ψ | log10 | raw |
|---|---|---|
| 256 | 0.513 | 0.508 |
| 4096 | 0.552 | 0.614 |
| 16384 | 0.609 | 0.688 |
| 65536 | 0.704 | **0.728** |

*(Mean fraction recovered in the top 1%, averaged over types and injection sets.)*

- **Raw variables are better for ψ ≥ 2048 with both injection sets**; log10 is marginally better for ψ ≤ 1024. The selected pair is **(raw, ψ = 65536)**, again at the edge of the grid.
- **Per type, ψ = 65536, set A:**

| Type | log10 | raw |
|---|---|---|
| 1. Uniform | 1.000 | 1.000 |
| 2. Extreme value | 0.805 | 0.910 |
| 3. Impossible combination | 0.075 | 0.015 |
| 4. Dense cluster | 0.940 | 1.000 |

  Raw variables detect single-variable extremes better and avoid masking the dense cluster, while log10 detects broken correlations more often (both fractions are small). With equal weights, raw variables win.
- **t re-checked for (raw, ψ = 65536):** the criterion is met at **t = 1000** (Jaccard 0.916 for the top 1%, 0.905 for the top 0.1%).

### 3.5 Why the representation matters: extreme values

- **Hypothesis**, with predictions written before the test: the logarithm compresses the upper tail of a variable and stretches its lower tail. Compared with the raw model, the log10 model should therefore detect **fewer** jets in the upper tail and **more** jets in the lower tail of the five transformed variables.
- **Test 1, real test jets:** for each continuous variable, the jets above the 99.9% quantile and below the 0.1% quantile (1,347 jets each). For each tail, the fraction that reaches the top 1% of each final model.

| Transformed variable | Upper tail: log10 / raw | Lower tail: log10 / raw |
|---|---|---|
| m | 0.62 / 0.87 | 0.027 / 0.001 |
| mCor | 0.71 / 0.88 | 0.041 / 0.002 |
| fdChi2 | 0.67 / 0.83 | 0.136 / 0.012 |
| ipChi2Sum | 0.72 / 0.95 | 0.028 / 0.001 |
| ptSvrJet | 0.57 / 0.56 | 0.247 / 0.020 |

  - Upper tail: log10 detects fewer jets for 4 of the 5 variables, with differences of 0.16–0.25, i.e. 12–20 standard errors. `ptSvrJet` shows no difference.
  - Lower tail: log10 detects more jets for all 5 variables.
- **Test 2, injected jets with one variable beyond the training maximum** (both injection sets, about 40 jets per variable): 0.905 recovered by the raw model against 0.778 by the log10 model. The loss is concentrated in the transformed variables, mainly `m` (1.00 vs 0.30) and `ipChi2Sum` (1.00 vs 0.49).
- **Indirect effect on untransformed variables.** The upper tail of `drSvrJet`, which is not transformed, is detected **more** often by the log10 model (0.52 vs 0.28). The top 1% has a fixed number of places: in the raw model, jets with very large values of the heavy-tailed variables obtain very high scores and occupy part of them, pushing out other kinds of anomalies.
- **Conclusion:** the transformation does not simply lose anomalies; it **redistributes** them. The raw model prioritises large extreme values; the log10 model prioritises small extreme values, broken correlations and large `drSvrJet`. By choosing the raw model, the analysis explicitly favours large extreme values.

#### Draft

Isolation Forest [Liu] builds an ensemble of random binary trees, each grown on a random subsample of ψ observations by recursively splitting on a randomly chosen variable at a randomly chosen value. Anomalies, being few and different, are isolated after fewer splits. The anomaly score s(x) = 2^(−E[h(x)]/c(ψ)) is derived from the average path length E[h(x)] needed to isolate an observation x, normalised by c(ψ). The method has two hyperparameters, the number of trees t and the subsample size ψ, for which the original paper recommends t = 100 and ψ = 256.

Because the analysis focuses on the most anomalous 1% of the jets, the number of trees was chosen by the stability of this set. Since the score is an average over independent trees, increasing t only reduces its variance. We therefore chose the smallest t for which the top-1% sets obtained with different random seeds have a Jaccard index of at least 0.9, a set-based stability measure of the kind used for feature selection [Nogueira, Kalousis]. Global measures are not sufficient for this purpose: at the default t = 100 and ψ = 256, the Spearman correlation between two runs is 0.96, but their top-1% sets share only about 73% of the jets (Jaccard 0.57).

The subsample size, in contrast, changes what the model considers anomalous, since it controls how many members of a dense group of anomalies each tree sees [Liu, Sec. 3]. As no labels are available, it was chosen with an injection test on the validation set. For each of four types, 200 synthetic jets were scored among 200,000 real validation jets, and we measured the fraction of injected jets above the top-1% threshold of the real jets. The four types are points drawn uniformly within the range of the data, real jets with one variable moved beyond its training maximum, combinations of realistic values taken from different jets, and a dense cluster that is also present in the training data.

The representation of the variables and the subsample size were chosen jointly. Both representations were evaluated for all powers of two between 64 and 65536, with two sets of injected jets, one constructed in the log10 space and one in the raw space, so that neither representation would be favoured by the definition of the anomalies. The rule, fixed before the comparison, was to select the pair with the largest fraction of injected jets recovered in the top 1%, averaged over the four types and both sets. Raw variables performed better for all ψ ≥ 2048 with both sets, and the best pair was raw variables with ψ = 65536, the largest value tested (0.728, against 0.704 for log10 variables at the same ψ). The two representations favour different kinds of anomalies: raw variables recover more single-variable extremes (91% against 81%) and do not mask the dense cluster, whereas log10 variables recover more combinations with broken correlations (7.5% against 1.5%). For the selected pair, the stability criterion is met with t = 1000.

The difference between the two representations follows from how the logarithm reshapes a distribution: it compresses the upper tail and stretches the lower one. This was tested directly. Among the real test jets in the upper 0.1% tail of a transformed variable, the log10 model places fewer in its top 1% than the raw model for four of the five variables, with differences of 16 to 25 percentage points. In the lower 0.1% tail, the opposite holds for all five. Injected jets with a single variable beyond its training maximum confirm this: the log10 model recovers 30% of those with an extreme mass, against 100% for the raw model. Because the top 1% has a fixed size, the effect also reaches variables that were not transformed: with log10 variables, jets with a large angle between the vertex flight direction and the jet axis are flagged more often (52% against 28% of the upper tail), as they are no longer crowded out by very large values of the heavy-tailed variables. The choice of representation therefore determines which kind of anomaly is prioritised, and the selected raw representation favours large extreme values.

## 4. Validation of the final model (raw, ψ = 65536, t = 1000)

| Check | Result |
|---|---|
| Fraction of trees that see a given training jet (ψ/N) | 2.4% |
| Training vs test score distributions | Kolmogorov–Smirnov D = 0.0027 |
| Magnet Down vs Up (test) | D = 0.0029; top-1% fraction 1.01% vs 0.99% |
| Fresh injections on the test set (set A / set B) vs validation | type 2: 0.900 / 0.840 vs 0.910 / 0.885; type 3: 0.015 / 0.055 vs 0.015 / 0.015; types 1 and 4: ≥ 0.995 |

- The model scores unseen jets like training jets and does not depend on polarity. The choice is not tuned to the specific injected jets of the validation set: the largest difference, 0.045 for type 2 in set B, corresponds to about 1.8 standard errors for 200 jets.
- The scores form a continuous tail without a separated group (maximum 0.823, top-1% threshold 0.489). The top 1% (13,468 test jets) is therefore a working definition, not a natural cut.

#### Draft

For the final model, each training jet is used, on average, by 2.4% of the trees, so the model could in principle score training jets differently from unseen ones. The score distributions of the training and test jets are, however, practically identical (Kolmogorov–Smirnov D = 0.003), as are those of the jets recorded with the two magnet polarities (D = 0.003; 1.01% of the Down and 0.99% of the Up test jets fall in the top 1%). To check that the choice of the representation and of ψ was not tuned to the particular injected jets of the validation set, the injection test was repeated on the test set with newly generated jets. The recovered fractions agree with the validation results within about two standard errors.

The scores form a continuous tail without a separated group of high values (maximum 0.82). The top 1% of the test set (13,468 jets, s ≥ 0.489) is therefore a working definition of the most anomalous jets rather than a natural cut.

## 5. Results

### 5.1 Dependence on the setup

| Change | Effect on the top 1% |
|---|---|
| log10 instead of raw variables (same ψ) | Jaccard 0.605: 10,158 jets in common, about 25% replaced |
| model without `absQSum` (raw, same ψ and t) | Jaccard 0.740: about 15% replaced |
| neighbouring values of ψ (log10 model, test subsample) | Jaccard 0.84–0.93; 256 vs 65536: 0.465 |

### 5.2 Known populations

Fraction of each population that reaches the top 1%, and enrichment over a random selection (1%):

| Population | Jets in test | Raw model | Log10 model |
|---|---|---|---|
| pT(SV) > pT(jet) | 4,423 | 27.7% (×28) | 27.0% (×27) |
| ≥ 2 SV tracks outside the jet cone | 31,373 | 14.9% (×15) | 13.3% (×13) |
| m(SV) > 6 GeV | 54,277 | 11.4% (×11) | 9.3% (×9) |
| SV at z < −100 mm | 3,836 | 0.8% (×0.83) | 1.0% (×1.04) |

- Populations defined by input variables are strongly enriched in both models.
- Vertices at z < −100 mm are **not** found: z is not an input, and in the ten inputs these vertices look ordinary.

### 5.3 Groups within the top 1%

- **Clustering:** k-means on the 13,468 top-1% test jets. Clustering is used only to describe the flagged jets, in the log10 space with robust standardisation (median and IQR of all test jets), because Euclidean distances on the raw heavy-tailed values would be dominated by a few extremes. Using the same space also makes the groups directly comparable between the two models.
- **Number of groups:** the mean silhouette was nearly equal for k = 2 (0.313) and k = 3 (0.311). The k = 2 partition merges heavy and strongly displaced vertices, which k = 3 separates into populations with clearly different profiles. **k = 3 was therefore adopted after inspection**, as for the log10 model. The partition is stable across seeds (ARI = 1.000).

| Median | All test jets | **Rk3-1** heavy (6,149) | **Rk3-2** displaced (3,936) | **Rk3-3** cone edge (3,383) |
|---|---|---|---|---|
| m [GeV] | 1.60 | **9.47** | 3.09 | 5.37 |
| mCor [GeV] | 2.59 | **15.3** | 4.11 | 11.9 |
| nTrk / nTrkJet | 3 / 3 | **7 / 6** | 4 / 4 | 5 / **3** |
| fdrMin [mm] | 1.8 | 0.7 | **9.6** | 0.6 |
| fdChi2 | 1,892 | 20,527 | **333,652** | 5,122 |
| drSvrJet | 0.054 | 0.060 | 0.052 | **0.415** |
| bdt0 (reference) | 0.58 | **0.68** | 0.41 | 0.31 |

**Correspondence with the log10 model** (jets flagged by both models; rows = raw-model groups, columns = log10-model groups k3-1 heavy, k3-2 cone edge, k3-3 displaced):

| | k3-1 | k3-2 | k3-3 | flagged only by the raw model |
|---|---|---|---|---|
| Rk3-1 | **4,520** | 0 | 0 | 1,629 |
| Rk3-2 | 255 | 0 | **2,335** | 1,346 |
| Rk3-3 | 221 | **2,811** | 16 | 335 |

Both models find the **same three populations**, with an almost one-to-one correspondence between their groups.

#### Draft

The set of flagged jets depends on the setup. Replacing the raw variables by their log10 transforms at the same ψ replaces about a quarter of the top 1% (Jaccard index 0.605), removing the absolute charge from the inputs replaces about 15% (0.740), and models with distant values of ψ select largely different jets. Several populations noticed during the exploration of the data are nevertheless strongly enriched among the flagged jets, in both representations. In the final model, 28% of the vertices with a larger transverse momentum than their jet reach the top 1%, as do 15% of those with at least two tracks outside the jet cone and 11% of those with a mass above 6 GeV, compared with 1% for a random selection. In contrast, vertices reconstructed more than 100 mm upstream of the interaction region are not enriched (0.8%): their position is not among the inputs, and their other properties are ordinary.

The 13,468 flagged test jets were clustered with k-means in a robustly standardised space. The silhouette criterion did not distinguish between two and three groups (0.313 and 0.311), but the three-group partition separates two populations that the two-group partition merges, so three groups were adopted. The first group (6,149 jets) contains heavy vertices with many tracks: median mass 9.5 GeV, against 1.6 GeV for all jets, and 7 tracks, against 3. The second group (3,936 jets) contains strongly displaced vertices (median transverse flight distance 9.6 mm, against 1.8 mm). The third group (3,383 jets) contains vertices close to the primary vertex whose flight direction lies near the edge of the jet cone (median ΔR 0.42, against 0.05). Although about a quarter of the individual jets differ, the model with log10 variables finds the same three populations, with an almost one-to-one correspondence between the groups of the two models. Although the tagger outputs were not used, the heavy group has the highest median heavy-flavour score of the tagger (0.68, against 0.58 for all jets), while the other two groups have low scores (0.41 and 0.31).

### 5.4 Final anomaly list: model refitted on the full sample

- The selected model (raw variables, ψ = 65536, t = 1000) was refitted on **all 4,489,128 jets** and applied to all of them. The anomalies are the top 1%: **44,892 jets** (s ≥ 0.488). The full list is saved in `cache/anomalies_full_top1pct.csv`.
- **Checks:**

| Check | Result |
|---|---|
| Fraction in the top 1%: training / validation / test part | 1.00% / 1.02% / 1.00% |
| Magnet Down / Up | 1.00% / 1.00%; Kolmogorov–Smirnov D = 0.0015 |
| Test jets: top 1% of the full-sample model vs the model fitted on 60% | Jaccard 0.930 (12,983 jets in common) |

  The Jaccard index of 0.930 is of the same order as the agreement between two runs differing only in the random seed (0.92), so refitting on the full sample does not change the anomalies found.
- **Most anomalous jets:** dominated by very large values, with SV masses of 24–279 GeV and pT(SV)/pT(jet) between 14 and 191.
- **Known populations:** pT(SV) > pT(jet) ×29, ≥ 2 SV tracks outside the cone ×15, m > 6 GeV ×12; SV at z < −100 mm ×0.7 (not found).
- **Groups** (k-means, k = 3, same description space): the groups found on the test set are recovered almost exactly (about 99% of the test jets fall in the corresponding group).

| | **G1** heavy | **G2** displaced | **G3** cone edge |
|---|---|---|---|
| Jets | 20,610 (46%) | 12,833 (29%) | 11,449 (26%) |
| Median m / mCor [GeV] | 9.4 / 15.6 | 3.2 / 4.2 | 5.3 / 11.9 |
| Median fdrMin [mm] / drSvrJet | 0.73 / 0.060 | 9.3 / 0.051 | 0.59 / 0.415 |
| Charge position (common core) | 0.58 | 0.90 | 0.63 |
| m > 5.28 GeV | 79% | 14% | 51% |
| pT(SV) > pT(jet) | 17% | 5% | 6% |
| ≥ 2 tracks outside the cone | 37% | 20% | 50% |
| ≥ 2 primary vertices (all jets: 40.1%) | 34.8 ± 0.4% | 36.7 ± 0.5% | **43.4 ± 0.5%** |
| tau > 1.2 mm/GeV / fdrMin > 5 mm | 0.5% / 5% | 16% / 95% | 3.6% / 15% |

  With 3.3 times more jets than the test set, all results of Sec. 6 are reproduced with smaller uncertainties. The pile-up excess of the cone-edge group becomes 6.6 standard errors.

### 5.5 Raw vs log10 models on the full sample

The log10 model (ψ = 65536, t = 2000) was also refitted on the full sample, with the same checks (fraction in the top 1% of 1.00–1.01% in every part and polarity; Jaccard 0.931 with the log10 model fitted on 60%).

- **Overlap:** 33,812 of the 44,892 anomalies are common (Jaccard 0.604, i.e. 75% of each list); each model has 11,080 anomalies of its own.
- **Same three groups:** L1 heavy (18,387), L2 cone edge (16,175), L3 displaced (10,330). The common anomalies fall in corresponding groups (G1–L1: 15,296; G3–L2: 9,465; G2–L3: 7,303).
- **Same main findings:** pile-up excess in the cone-edge group (42.9 ± 0.4% vs 40.1%), heavy group above the B⁰ mass (74%), displaced group close to the tau requirement (23% above 1.2 mm/GeV).
- **The 20 most anomalous jets of the log10 model are all among the anomalies of the raw model.**
- **What each representation adds** (medians):

| | m [GeV] | fdChi2 | ipChi2Sum | nTrk | drSvrJet | bdt0 / bdt1 |
|---|---|---|---|---|---|---|
| All jets | 1.60 | 1,887 | 883 | 3 | 0.054 | 0.58 / 0.40 |
| Only raw model | 4.84 | 52,992 | 13,036 | 5 | 0.056 | 0.59 / 0.46 |
| Only log10 model | 0.92 | 242 | 320 | 2 | 0.32 | 0.02 / 0.01 |

  The raw model adds vertices with very large values (heavy and strongly displaced). The log10 model adds low-mass two-track vertices close to the primary vertex, at a large angle from the jet axis, which the tagger scores as light jets (bdt0 ≈ 0). This agrees with Sec. 3.5: each representation adds the extremes at its own end of the distributions.

#### Draft

Once the representation and the hyperparameters had been fixed, the selected model was refitted on all 4,489,128 jets of the 2015 sample, and the 1% with the highest scores, 44,892 jets, were taken as the anomalies. The fraction of anomalies is 1.00–1.02% in each part of the earlier split and in both magnet polarities. On the test jets, the anomalies of the refitted model coincide with those of the model fitted on 60% of the data to the same extent as two runs differing only in the random seed (Jaccard index 0.93), so refitting does not change the result. The three groups found on the test set are recovered almost exactly, and all group-level results are reproduced with uncertainties reduced by a factor of about two. In particular, the excess of events with several primary vertices in the cone-edge group (43.4%, against 40.1% for all jets) now corresponds to 6.6 standard errors.

The same procedure was applied to the model with log10 variables. The two models share 75% of their anomalies and find the same three groups, with the same main properties, including the pile-up excess of the cone-edge group. The 20 most anomalous jets of the log10 model are all flagged by the raw model as well. The anomalies found by only one model differ systematically: the raw model adds vertices with very large mass and flight-distance significance, whereas the log10 model adds low-mass two-track vertices close to the primary vertex, which the tagger itself scores as light jets. The main conclusions of this section therefore do not depend on the representation, and the differences between the two models are explained by the way each representation treats the extremes of the distributions.

## 6. Interpretation of the groups

**Approach.** For each group, hypotheses were formulated from its profile, with predictions written before running the tests. The same tests were applied to all groups. Tests on input variables describe the groups rather than confirm them; the pile-up variable (`PU_NPVs`) and the charge test against a random-charge prediction are more independent.

### Charge test

- For an SV with n tracks whose charges are independent and equally likely to be positive or negative, the number of positive tracks is Binomial(n, 1/2). This gives the probability that the total charge |Q| takes its minimum possible value (0 for even n, 1 for odd n).
- Tracks from a single decay have correlated charges, so |Q| is minimal more often than for random combinations.
- Each group is compared with this prediction and with ordinary test jets reweighted to the same track-multiplicity distribution. The result is expressed as a position on a scale from 0 (random combinations) to 1 (ordinary vertices).
- **Selection effect.** `absQSum` is a model input, so part of the flagged jets is selected for its charge. With the log10 model, the jets selected only by the model with `absQSum` had the minimal total charge in just 5–9% of cases. Charge results are therefore evaluated on the **common core**: jets flagged both by the model and by a model trained without `absQSum`.

### Results (common core, raw model)

| | Charge position | m > 5.28 GeV | pT(SV) > pT(jet) | ≥ 2 tracks outside cone | ≥ 2 primary vertices | tau > 1.2 mm/GeV | fdrMin > 5 mm |
|---|---|---|---|---|---|---|---|
| All test jets | — | 5.0% | 0.33% | 2.3% | 40.1% | 1.1% | 11% |
| **Rk3-1** heavy | 0.56 | **78%** | **16%** | 38% | 34.7% | 0.5% | 6% |
| **Rk3-2** displaced | 0.88 | 14% | 5% | 19% | 36.6% | **16%** | **96%** |
| **Rk3-3** cone edge | 0.57 | 52% | 6% | **50%** | **44.4%** | 3.6% | 16% |

- Two-track vertices: opposite-charge fraction 0.60 ± 0.02 in Rk3-2 and 0.61 ± 0.03 in Rk3-3, against 0.71 for all two-track vertices and 0.69–0.73 for equally displaced ones.
- **Log10 model, for comparison:** charge positions 0.52 (heavy), 0.71 (displaced) and 0.52 (cone edge); pile-up excess in the cone-edge group 43.6% vs 40.1%.

### Hypotheses for the displaced group (Rk3-2), with the log10 model's group k3-3 for comparison

Predictions, written before the tests:
- **H1, material interactions:** tau concentrated towards the cut, structure in fdrMin.
- **H2, neutral long-lived particles (K⁰_S) leaking past the veto:** two-track vertices accumulating at the edges of the veto window, and an opposite-charge fraction above the control.
- **H0, long-lived b/c decays:** neither of the above.

| | All test jets | **Rk3-2** (raw) | k3-3 (log10) |
|---|---|---|---|
| tau median [mm/GeV] | 0.20 | 0.76 | 0.87 |
| tau > 1.2 mm/GeV | 1.1% | 16.2% | 22.5% |
| fdrMin > 5 mm | 11% | 96% | 97.5% |
| Two-track vertices | 33.6% | **13.5%** | 30.7% |

- **K⁰_S veto window:** the veto is visible in **all** two-track SVs of the test set as an empty mass window of 0.480–0.520 GeV, independently of displacement. Neither displaced group shows an accumulation at the window edges; for Rk3-2 the counts next to the window are only 0–3 per 5 MeV bin, so the absence is weak evidence on its own.
- **Opposite-charge fraction of two-track vertices** (common core; random prediction 0.5):
  - Rk3-2: 0.617 ± 0.025 for m ≥ 0.6 GeV (394 vertices) and 0.48 ± 0.07 for 0.4–0.6 GeV (48), against 0.727 and 0.687 for equally displaced control vertices;
  - k3-3: 0.572 ± 0.023 and 0.549 ± 0.024.
  Neither group is above the control.
- **Conclusion:** H2 is **not supported** in either model. H1 remains **undecided**: tau is concentrated towards the cut as H1 predicts, but fdrMin is a model input, so its distribution within the group is shaped by the selection.
- **Difference between the models:** in the log10 model, 31% of the displaced vertices had two tracks, many with masses just above the 0.4 GeV cut. In the raw model only 13.5% have two tracks, and just 61 of them lie at 0.4–0.6 GeV. This excess of low-mass two-track vertices is therefore a consequence of the log10 transformation, which stretches small values and makes masses just above the cut easy to isolate.

### Conclusions per group

- **Rk3-1 (heavy):** SVs combining tracks from more than one source are supported. 78% have a visible mass above the B⁰ mass, 16% carry more transverse momentum than their jet, 38% have at least two tracks outside the jet cone, and their charges are less correlated than in ordinary SVs. A pure merging of the b and c vertices of a single decay chain would predict charge correlation at least as strong as in ordinary SVs, which is not observed.
- **Rk3-2 (displaced):** these SVs lie close to the tagger requirement flight distance / momentum < 1.5 mm/GeV, introduced *"to suppress material interactions and strange decays"* (JINST 10 (2015) P06013, Sec. 3.1). There is no link with pile-up. Their charges are close to those of ordinary vertices (0.88), except for the two-track vertices, which lie between random combinations and the control. Strange-particle leakage is not supported in either model; material interactions remain undecided, because the flight-distance distribution of the group is shaped by the selection.
- **Rk3-3 (cone edge):** the group accumulates at the tagger requirement ΔR(SV, jet) < 0.5. Half of its vertices have at least two tracks outside the jet cone, and it is the only group with an excess of pile-up events (44.4% vs 40.1%, about 4.7 standard errors), in **both** models. On the full sample the excess is 43.4 ± 0.5% (6.6 standard errors) with raw variables and 42.9 ± 0.4% with log10 variables.

#### Draft

For each group, hypotheses suggested by its profile were formulated together with their predictions before testing, and every test was applied to all groups. Tests based on input variables describe the groups rather than confirm them, so particular weight is given to two more independent checks: the number of primary vertices in the event, which is not a model input, and the total charge of the vertex. For a vertex with n tracks whose charges are independent and equally likely to be positive or negative, the number of positive tracks follows a binomial distribution, which predicts how often the total charge takes its smallest possible value. Tracks from a single decay have correlated charges and reach this minimum more often. Since the absolute charge is itself a model input, part of the flagged jets is selected precisely for its unusual charge, so the charge test was evaluated only on jets that are also flagged by a model trained without this variable.

The heavy vertices of the first group combine tracks from more than one source: 78% have a visible mass above the B⁰ mass, 16% carry more transverse momentum than their jet and 38% include at least two tracks outside the jet cone. Their charges lie halfway between ordinary vertices and random combinations (0.56 on a scale from random to ordinary), contrary to what a merging of the b and c vertices of a single decay chain would predict.

The displaced vertices of the second group lie close to the tagger requirement on the flight distance per unit momentum, which was introduced to suppress material interactions and strange-particle decays [JINST]: 16% are above 1.2 mm/GeV, against 1.1% of all jets. The K⁰_S veto is visible in the data as an empty mass window between 0.480 and 0.520 GeV. The displaced vertices show neither an accumulation at the edges of this window nor an excess of opposite-charge track pairs, so neutral long-lived particles leaking through the selection are not supported; the same holds for the corresponding group of the log10 model. Whether these vertices originate from interactions with the detector material could not be decided, because the distribution of their flight distance is shaped by the selection itself. The comparison between the two models also shows how the representation affects what is found: with log10 variables, 31% of the displaced vertices had only two tracks, many with masses just above the 0.4 GeV requirement, whereas with raw variables this fraction is 13.5%. The logarithm stretches small values, so masses just above the requirement become easy to isolate only in the transformed space.

The vertices of the third group are concentrated at the tagger requirement ΔR < 0.5, with half of them including at least two tracks outside the jet cone. This is the only group with an excess of events with several primary vertices (44.4%, against 40.1% for all jets), a small but significant effect that is also observed with log10 variables and confirmed on the full 2015 sample (43.4 ± 0.5%), suggesting a contribution of tracks from additional proton–proton collisions.

## 7. Limitations

- **The representation and ψ were tuned to synthetic anomalies** defined in this work. The two representations favour different anomaly types, and the optimum lies at the edge of the explored range of ψ.
- **The final model favours large extreme values.** Small extreme values of the heavy-tailed variables, broken correlations and large `drSvrJet` are detected more often with log10 variables; part of these anomalies is crowded out of the top 1% by very large values.
- **The flagged set depends on the setup:** the representation (about 25% of the top 1% changes), the input variables (about 15% without `absQSum`) and ψ.
- **The top 1% is a convention.** The scores show no natural separation; stability is also reported for the top 0.1%.
- **Only anomalies visible in the inputs can be found:** vertices at z < −100 mm are missed because z is not an input.
- **Selection effects:** tests on input variables are descriptive; the charge test required a model without `absQSum` to remove the selection effect.
- **The number of groups was changed after inspection** (k = 2 → 3) in both models, and the groups are only moderately separated (silhouette ≈ 0.31).
- **Small samples in some tests:** the displaced group of the final model contains few two-track vertices (61 at masses 0.4–0.6 GeV), so the K⁰_S edge test and the low-mass charge test have limited statistical power for this group.
- **t = 1000 is ten times the usual default** (t = 100); this is required by the top-1% stability criterion, not by the overall ranking.

#### Draft

The results of this method should be read with several limitations in mind. The representation of the variables and the subsample size were optimised on synthetic anomalies defined in this work; the two representations favour different kinds of anomalies, and the optimum lies at the edge of the explored range. In particular, the final model favours large extreme values, so anomalies of other kinds, such as small extreme values or unusual combinations of ordinary values, are less likely to appear among the flagged jets. The set of flagged jets depends on the setup: about a quarter of it changes between raw and log10 variables, and about 15% changes when one input variable is removed. The top 1% is a convention, since the scores show no natural separation. Only anomalies that affect the input variables can be found, as illustrated by the vertices far upstream of the interaction region. Because the flagged jets are selected through the input variables, tests based on these variables are descriptive, and the charge test required a dedicated model to remove the selection effect. The number of groups was changed after inspection, and the groups are only moderately separated (silhouette ≈ 0.31). Finally, the displaced group of the final model contains few two-track vertices at low mass, which limits the statistical power of the tests for strange-particle decays in this group.

## 8. Figures (in `figures/`)

| File | Content |
|---|---|
| `features_log10/` (20 files) | distributions of the 10 inputs before and after log10 |
| `full_model/` (6 files) | final model refitted on the full sample: scores, scores by polarity, group profiles, each group in the BDT plane |
| `full_model_log/` (6 files) | the same for the log10 model refitted on the full sample |
| `iforest_injection.png` | injection test vs ψ (log10 variables) |
| `iforest_log_vs_raw.png` | log10 vs raw variables over ψ, both injection sets |
| `log_vs_raw_upper_tail.png`, `log_vs_raw_lower_tail.png` | real test jets in the upper and lower tails: fraction in the top 1%, log10 vs raw |
| `log_vs_raw_injected_extremes.png` | injected single-variable extremes, by variable: log10 vs raw |
| `iforest_raw_final_checks.png` | final model: training vs test, magnet polarities |
| `iforest_raw_groups_profile_k3.png` | profiles of the three groups (final model) |
| `iforest_raw_groups_bdt.png` | groups in the BDT plane (final model, k = 2 version) |
| `ks_veto_window.png` | K⁰_S veto window in all two-track vertices |
| `iforest_raw_rk32_tau.png`, `iforest_raw_rk32_fdrmin.png`, `iforest_raw_rk32_mass_2trk.png` | tests for the displaced group (final model) |
| `iforest_k3_tau.png`, `iforest_k3_fdrmin.png`, `iforest_k3_mass_2trk.png` | tests for the displaced group (log10 model, for comparison) |
| `groups_charge_by_ntrk.png`, `groups_drsvrjet.png` | tests common to all groups (log10 model) |
| `iforest_overlap_by_psi.png`, `iforest_profile_by_psi.png` | dependence on ψ (log10 model) |
| `iforest_final_train_vs_test.png`, `iforest_final_polarity.png`, `iforest_top_groups_profile_k3.png` | log10 model, for comparison |

## References used in this section

- F. T. Liu, K. M. Ting, Z.-H. Zhou, *Isolation Forest*, Proc. 8th IEEE ICDM (2008) 413–422.
- LHCb collaboration, *Identification of beauty and charm quark jets at LHCb*, JINST 10 (2015) P06013.
- LHCb collaboration, *SV Tagged DiJet Ntuples 5970*, CERN Open Data Portal, DOI 10.7483/OPENDATA.LHCB.C11J.UO8N.
- S. Nogueira, K. Sechidis, G. Brown, *On the Stability of Feature Selection Algorithms*, JMLR 18 (2018) 1–54.
- A. Kalousis, J. Prados, M. Hilario, *Stability of feature selection algorithms: a study on high-dimensional spaces*, Knowledge and Information Systems 12 (2007) 95–116 (cited through Nogueira et al.).
- D. Cortes, *Revisiting randomized choices in isolation forests*, arXiv:2110.13402 (2021).
- To verify before citing: D. Ruppert, *What is kurtosis? An influence function approach*, The American Statistician 41(1) (1987) 1–5; R. G. Staudte, *Inference for quantile measures of kurtosis, peakedness and tail-weight*, arXiv:1407.6461, DOI 10.1080/03610926.2015.1056366; P. J. Rousseeuw (1987), silhouettes; L. Hubert, P. Arabie (1985), adjusted Rand index.
