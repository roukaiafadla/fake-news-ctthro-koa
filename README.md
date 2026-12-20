# Fake news detection with game-based metaheuristics

**Tuning SVM and XGBoost classifiers with CTTHRO (exploration) and the Kabaddi Optimization Algorithm (exploitation), on the multimodal FineFake dataset.**

![Pipeline overview](docs/images/pipeline.png)

This project started as a lab assignment of a multi-agent systems course (École Supérieure en Informatique, Sidi Bel Abbès) and grew into a full, reproducible experiment. The two metaheuristics were assigned; everything else (features, fitness, protocol, evaluation) was designed and run for this repository.

The question: **can two recent game-inspired metaheuristics, used as an exploration phase followed by an exploitation phase, find better classifier hyperparameters than random search with the same budget, and does that gain survive on unseen data?**

## Contents

1. [Key findings](#1-key-findings)
2. [Data](#2-data)
3. [Method](#3-method)
4. [Results](#4-results)
5. [Discussion](#5-discussion)
6. [Limitations](#6-limitations)
7. [Reproduce](#7-reproduce)
8. [Repository layout](#8-repository-layout)
9. [References](#9-references)

---

## 1. Key findings

1. **On the objective they optimize, the metaheuristics beat random search** (30 paired runs, Wilcoxon with Holm correction, medium to large effect sizes): all three for the SVM, the hybrid and KOA for XGBoost. CTTHRO → KOA has the best mean on both models; it is significantly better than CTTHRO alone and than random search, and statistically indistinguishable from KOA alone.
2. **That gain does not always carry over to the test set.** For the SVM, tuned and default models score the same (macro-F1 0.7746 vs 0.7747). For XGBoost, tuning adds about 1.5 points over the defaults, but random search reaches the same test score as the hybrid (0.7511 vs 0.7513).
3. **The best final model is an untuned SVM on the full 1,280-dimensional text + image embeddings** (macro-F1 0.781, ROC-AUC 0.866). The 128-dimensional PCA space used to make the search affordable costs about 0.6 points.
4. **A platform shortcut is present in the data.** Predicting the majority label of each platform already gives 73.1 % accuracy. The tuned models reach 78.0 % (SVM) and 75.7 % (XGBoost) on average, and most of the gain over the shortcut comes from one platform (Reddit).
5. **Text carries most of the signal.** Text-only SVM: macro-F1 0.767; image-only: 0.703; both: 0.781. Image embeddings alone (71.0 % accuracy) do not beat the platform-only rule.

![Test F1 by method](docs/images/test_f1_by_method.png)

---

## 2. Data

[FineFake](https://github.com/Accuser907/FineFake) (Zhou et al., 2024): 16,909 news items with text, an image, a binary label (fake / real) and a fine-grained fake type, collected from several platforms.

| | |
|---|---|
| Items | 16,909 (16,894 kept after checks) |
| Labels | 55.6 % fake, 44.4 % real |
| Platforms | snopes 44.7 %, reddit 23.9 %, CNN group 13.7 %, Washington Post 6.2 %, Twitter 5.6 %, AP News 4.3 %, CDC 1.6 % |
| Text length | median 20 words, 99th percentile 2,305 words |
| Images | all found; 14,726 distinct files (some platforms reuse a default logo) |
| Split | 70 / 15 / 15 → 11,840 train, 2,527 validation, 2,527 test |

The split is **leakage-safe**: items with an identical text, or an identical non-default image, are kept in the same part (15,098 groups for 16,894 items), and it is stratified by label and platform.

![Label by platform and topic](results/01_exploration/fig_label_by_platform_topic.png)

**The platform shortcut.** The source almost decides the label (CDC and AP News are mostly real, Reddit and Snopes mostly fake), and 456 items share a default image that is itself predictive (the AP News logo: 92 % real; the CDC icon: 98 % real). Always answering the majority label of the platform reaches **73.1 % test accuracy** (always answering "fake" reaches 54.8 %). Every model below is compared with this reference.

---

## 3. Method

### 3.1 Features

| Block | Encoder | Size |
|---|---|---|
| Text | `all-mpnet-base-v2` (frozen), mean-pooled, max 256 tokens | 768 |
| Image | CLIP `ViT-B/32` (frozen) | 512 |

Text and image vectors are concatenated (1,280 dimensions). For the optimization, the concatenation is standardized and reduced by **PCA to 128 dimensions** (fitted on the training rows only), which keeps one model fit fast enough to be repeated thousands of times.

### 3.2 Search problem

A candidate is a vector in [0, 1]^D, decoded into hyperparameters.

| Model | Dim. | Hyperparameters |
|---|---|---|
| SVM (RBF) | 2 | `C` ∈ [0.01, 1000] (log), `gamma` multiplier ∈ [0.01, 100] (log, relative to 1 / (n_features · variance)) |
| XGBoost | 6 | `n_estimators` 50–400, `max_depth` 2–10, `learning_rate` 0.01–0.3 (log), `subsample` 0.5–1, `colsample_bytree` 0.3–1, `min_child_weight` 1–10 |

**Fitness (to minimize) = 1 − macro-F1 on the validation set**, for a model trained on a fixed 3,000-row subset of the training set. One evaluation costs about 1.5 s (SVM) or 3 s (XGBoost) on one CPU core.

### 3.3 Algorithms

- **CTTHRO** (exploration), Adam et al. 2026: an improved Tianji's Horse Racing Optimizer with two teams of horses that race and train, plus convex-lens opposition, Tent chaos and Cauchy mutation to keep the population diverse.
- **KOA** (exploitation), Mathpal et al. 2026: the seven best solutions form three groups; players circle around the best group (semicircular arc) or close in on it as the shrinking factor `mpsf` falls from 2 to 0.
- **CTTHRO → KOA**: CTTHRO explores first, then KOA starts from the CTTHRO horses.
- **Random search**: the reference.

Both algorithms are implemented from the papers in [`src/metaheuristics.py`](src/metaheuristics.py), in plain NumPy, and tested on standard benchmark functions before being used (see [4.2](#42-the-implementations-on-benchmark-functions)). The papers leave a few details open; the choices made are listed at the top of the source file and in [Limitations](#6-limitations).

### 3.4 Protocol

![Budget of one run](docs/images/optimization_budget.png)

- **Same budget for every method**: at most 200 function evaluations (FE) per run, counted exactly.
- **30 independent runs per method**, seeds 0–29, the same seeds for all methods, so runs are paired.
- **Selection and testing are separate.** Each run returns its best configuration according to the validation fitness. That configuration is then **retrained on the whole training set** and scored once on the **test set**, which the search never sees.
- **Evaluation**: accuracy, macro precision, recall, F1, ROC-AUC, cross-entropy, Shannon entropy of the predictions, training and prediction time; 5-fold cross-validation of the best configuration of each method; Shapiro–Wilk, Friedman, Wilcoxon signed-rank with Holm correction, and Cliff's delta.

### 3.5 Notebooks

| Notebook | What it does |
|---|---|
| [`01_download_explore`](notebooks/01_download_explore.ipynb) | download FineFake, explore labels, platforms, texts and duplicated images |
| [`02_preprocessing`](notebooks/02_preprocessing.ipynb) | text cleaning, image checks, duplicate groups, leakage-safe split, platform-only baseline |
| [`03_extract_embeddings`](notebooks/03_extract_embeddings.ipynb) | MPNet and CLIP embeddings (GPU) |
| [`04_baseline_models`](notebooks/04_baseline_models.ipynb) | LogReg, SVM, XGBoost, MLP on text, image and both |
| [`05_search_space_fitness`](notebooks/05_search_space_fitness.ipynb) | PCA study, search spaces, fitness function, cost of one evaluation |
| [`06_metaheuristics`](notebooks/06_metaheuristics.ipynb) | implementation and benchmark tests of CTTHRO, KOA and the hybrid |
| [`07a_optimization_svm`](notebooks/07a_optimization_svm.ipynb), [`07b_optimization_xgb`](notebooks/07b_optimization_xgb.ipynb) | 4 methods × 30 runs on the real problem |
| [`08a_evaluation_svm`](notebooks/08a_evaluation_svm.ipynb), [`08b_evaluation_xgb`](notebooks/08b_evaluation_xgb.ipynb) | retraining, test scores, cross-validation, statistics, curves, platform check |

---

## 4. Results

All numbers come from the files in [`results/`](results/).

### 4.1 Baselines (default hyperparameters, full 1,280 dimensions)

| Input | Model | Accuracy | Macro-F1 | ROC-AUC |
|---|---|---|---|---|
| Text | SVM | 0.7732 | 0.7674 | 0.8522 |
| Image | SVM | 0.7099 | 0.7025 | 0.7794 |
| Text + image | SVM | **0.7863** | **0.7811** | **0.8658** |
| Text + image | XGBoost | 0.7740 | 0.7694 | 0.8578 |
| Text + image | Logistic regression | 0.7709 | 0.7679 | 0.8472 |
| Text + image | MLP | 0.7653 | 0.7618 | 0.8476 |
| *Reference* | *platform-only rule* | *0.7309* | | |
| *Reference* | *majority class* | *0.5477* | | |

![Baseline accuracy](results/04_baselines/fig_baseline_accuracy.png)

### 4.2 The implementations on benchmark functions

10 dimensions, 2,000 evaluations, 30 runs, mean best value (lower is better). Each function is also shifted away from the centre of the search box, because some operators (the lens opposition for instance) pull solutions towards the centre.

| Shifted function | Random search | CTTHRO | KOA | CTTHRO → KOA |
|---|---|---|---|---|
| Sphere | 6.57e3 | 3.62e3 | 1.94e3 | **1.22e3** |
| Rastrigin | 82.8 | 54.6 | **31.4** | 37.9 |
| Ackley | 17.4 | 14.6 | **8.62** | 10.8 |
| Rosenbrock | 5.70e6 | 8.56e5 | 6.57e5 | **3.12e5** |

All three algorithms beat random search by a wide margin. No algorithm wins everywhere. On the unshifted functions (optimum at the centre) the values reach 1e-12 to 1e-23, which mostly shows the centre bias, not a real performance.

![Benchmark convergence](results/06_metaheuristics/fig_benchmark_convergence.png)

### 4.3 What the search found (validation fitness, 30 runs)

| Method | SVM: 1 − F1 (mean ± std) | XGBoost: 1 − F1 (mean ± std) |
|---|---|---|
| CTTHRO → KOA | **0.2330 ± 0.0009** | **0.2505 ± 0.0023** |
| KOA | 0.2337 ± 0.0021 | 0.2512 ± 0.0023 |
| CTTHRO | 0.2338 ± 0.0010 | 0.2524 ± 0.0015 |
| Random search | 0.2359 ± 0.0013 | 0.2531 ± 0.0016 |
| *Default hyperparameters* | *0.2370* | *0.2696* |

| | Convergence, SVM | Convergence, XGBoost |
|---|---|---|
| | ![SVM](results/08_evaluation/svm/fig_convergence_SVM.png) | ![XGBoost](results/08_evaluation/xgb/fig_convergence_XGB.png) |

The right-hand panels of the convergence figures show the average fitness of the whole population: it rises right after the hand-over from CTTHRO to KOA (the players start moving widely) and falls again as KOA's shrinking factor goes to zero.

### 4.4 Final test scores

Best configuration of each run, retrained on the full training set, scored on the test set (mean ± std over 30 runs).

**SVM**

| Method | Accuracy | Macro-F1 | ROC-AUC | Cross-entropy |
|---|---|---|---|---|
| CTTHRO → KOA | 0.7803 ± 0.0018 | 0.7746 ± 0.0021 | 0.8626 ± 0.0006 | 0.4592 ± 0.0008 |
| CTTHRO | 0.7800 ± 0.0021 | 0.7743 ± 0.0024 | 0.8624 ± 0.0008 | 0.4596 ± 0.0011 |
| KOA | 0.7800 ± 0.0013 | 0.7743 ± 0.0016 | 0.8627 ± 0.0007 | 0.4592 ± 0.0009 |
| Random search | 0.7798 ± 0.0028 | 0.7745 ± 0.0030 | 0.8629 ± 0.0016 | 0.4591 ± 0.0022 |
| *Default* | *0.7796* | *0.7747* | *0.8637* | *0.4580* |

**XGBoost**

| Method | Accuracy | Macro-F1 | ROC-AUC | Cross-entropy |
|---|---|---|---|---|
| CTTHRO → KOA | 0.7567 ± 0.0051 | 0.7513 ± 0.0052 | 0.8458 ± 0.0035 | 0.4811 ± 0.0100 |
| CTTHRO | 0.7543 ± 0.0057 | 0.7487 ± 0.0059 | 0.8446 ± 0.0027 | 0.4846 ± 0.0189 |
| KOA | 0.7578 ± 0.0061 | 0.7524 ± 0.0063 | 0.8451 ± 0.0036 | 0.4877 ± 0.0203 |
| Random search | 0.7566 ± 0.0046 | 0.7511 ± 0.0046 | 0.8438 ± 0.0047 | 0.4881 ± 0.0188 |
| *Default* | *0.7416* | *0.7360* | *0.8270* | *0.5212* |

**5-fold cross-validation of each method's best configuration** (train + validation rows, macro-F1, mean ± std over folds)

| | Default | CTTHRO → KOA | CTTHRO | KOA | Random search |
|---|---|---|---|---|---|
| SVM | **0.7817 ± 0.0053** | 0.7773 ± 0.0062 | 0.7778 ± 0.0059 | 0.7776 ± 0.0065 | 0.7756 ± 0.0075 |
| XGBoost | 0.7436 ± 0.0054 | 0.7594 ± 0.0048 | 0.7587 ± 0.0072 | **0.7657 ± 0.0068** | 0.7574 ± 0.0052 |

![Gain of the search objective vs test](docs/images/gain_search_vs_test.png)

### 4.5 Statistical tests

Same 30 seeds for every method (paired). Friedman across the four methods, then Wilcoxon signed-rank for the 6 pairs with Holm correction; Cliff's delta for the effect size.

| Model | Quantity compared | Friedman p | Pairs significant after Holm (p < 0.05) |
|---|---|---|---|
| SVM | validation fitness (what is optimized) | 2.9e-8 | CTTHRO → KOA > CTTHRO (δ = 0.48), CTTHRO → KOA > random (δ = 0.94), CTTHRO > random (δ = 0.80), KOA > random (δ = 0.61) |
| SVM | test macro-F1 | 0.57 | none |
| XGBoost | validation fitness | 0.0036 | CTTHRO → KOA > CTTHRO (δ = 0.51), CTTHRO → KOA > random (δ = 0.62), KOA > random (δ = 0.45) |
| XGBoost | test macro-F1 | 0.018 | none (smallest Holm p: 0.157, KOA vs CTTHRO) |

CTTHRO → KOA versus KOA alone is never significant (Holm p = 0.28 for the SVM, 0.51 for XGBoost on the search objective).

### 4.6 Per-platform check

Accuracy on the test set of the best CTTHRO → KOA configuration of each model (chosen on validation only), against the platform-only rule.

![Accuracy by platform](docs/images/accuracy_by_platform.png)

Overall: SVM 78.2 %, XGBoost 76.5 %, platform rule 73.1 %. The models do clearly better than the shortcut on **Reddit** (+15 points for the SVM, +15 for XGBoost); the gains are small on Snopes, Twitter and Washington Post, and the models are **below** the rule on AP News, CNN and CDC, where the platform is almost entirely real.

---

## 5. Discussion

- **Why the search gain vanishes for the SVM.** The default RBF-SVM is already close to a flat optimum: 24 random configurations in the preparatory study never beat it. The validation gains (0.3–0.4 points) are smaller than the sampling noise of the validation set (2,527 rows → a standard error of about 0.8 points on F1), and the hyperparameters were chosen on 3,000 training rows but applied to 11,840. Selecting the best of 200 candidates on the same validation set also adds a small optimistic bias.
- **Why XGBoost benefits more.** Its defaults are further from the optimum, so almost any search helps (random search included). The remaining question, whether CTTHRO and KOA are better than random search *on unseen data*, is not answered "yes" by these experiments: the four methods are within noise on the test set.
- **Exploration then exploitation does what it is designed for.** On the search objective the hybrid is the best method on average, its population mean fitness behaves as expected around the hand-over, and it is never worse than its components in a statistically significant way. With 200 evaluations the exploration phase is short (CTTHRO spends 7 × n evaluations per iteration, so only 3 iterations fit in its half of the budget).
- **Model choice matters more than tuning.** The untuned SVM on full embeddings (0.781) beats every tuned model in the PCA space (SVM 0.775, XGBoost 0.752).

---

## 6. Limitations

- **The search objective is a proxy.** It uses a 3,000-row training subset, a 128-dimension PCA, and a single validation set shared by all methods. This is the main reason why validation gains do not fully transfer.
- **Small budget.** 200 evaluations per run is little for population-based algorithms, and it was chosen from the compute available (4.7 h for the SVM runs, 10.9 h for XGBoost on Kaggle CPUs).
- **One dataset, one split.** No external test and no cross-platform generalization experiment; the platform shortcut remains in the data and in the models.
- **Implementation choices where the papers are not explicit.** KOA: the shrinking factor is taken as `S = mpsf × U(0, 1)`, which is not given as a formula, and all players move at every iteration. CTTHRO: the text says Tent chaos goes to better-than-average horses and Cauchy mutation to the others, while the flowchart labels look swapped (the text is followed); the lens scaling factor is used as printed (it can come close to zero late in the run, so candidates are clipped and kept only if they improve). The authors' reference code was not available, so small differences with their results are possible.
- **Only two classifier families and two search spaces.**
- **Benchmark functions** have a known centre bias, hence the shifted variants.
- **Multiple testing.** Holm correction is applied within each family of six pairwise tests, not across the whole study.

---

## 7. Reproduce

Everything was run on [Kaggle](https://www.kaggle.com) notebooks. Run the notebooks in order and attach the output of the previous ones with **Add Input → Notebook Output**.

| Notebook | Inputs | Accelerator | Internet | Runtime |
|---|---|---|---|---|
| 01, 02 | none | CPU | on | minutes |
| 03 | 02 | **GPU** | on | about 6 min |
| 04 | 02, 03 | CPU | off | minutes |
| 05 | 02, 03 | CPU | off | minutes |
| 06 | none | CPU | off | minutes |
| 07a (SVM) | 02, 05, 06 | CPU | off | 4.7 h |
| 07b (XGBoost) | 02, 05, 06 | CPU | off | 10.9 h (just under Kaggle's 12 h limit; the runs can be split by seed range) |
| 08a / 08b | 02, 05, 07a / 07b | CPU | off | about 10–40 min |

Notebook 05 writes `fitness_lib.py` and notebook 06 writes `metaheuristics.py` (the same code is in [`src/`](src/)), so the later notebooks run standalone. All random seeds are fixed (data split and PCA: 42; optimization runs: 0–29), and the implementations are tested for reproducibility.

The dataset, the embeddings and the metadata table are **not** stored in this repository (size); the notebooks download or rebuild them.

---

## 8. Repository layout

```
notebooks/   the 10 notebooks above, with their outputs
src/         fitness_lib.py (search spaces, fitness), metaheuristics.py (CTTHRO, KOA, random search, hybrid)
results/     tables, statistics and figures of every notebook (small files only)
docs/images/ figures made for this README
requirements.txt
```

---

## 9. References

1. A. H. A. Adam, M. H. Hassan, S. Kamel. *CTTHRO: An enhanced Tianji's horse racing optimizer with convex lens learning, tent chaos, and Cauchy mutation.* Results in Engineering 32 (2026) 111679.
2. P. Mathpal, A. Srivastava, D. K. Das. *Kabaddi optimization algorithm: a new game-inspired meta-heuristic for solving combined heat and power dispatch problem.* Soft Computing 30 (2026) 515–541. [doi:10.1007/s00500-025-10952-x](https://doi.org/10.1007/s00500-025-10952-x)
3. Z. Zhou et al. *FineFake: A Knowledge-Enriched Dataset for Fine-Grained Multi-Domain Fake News Detection.* arXiv:2404.01336, 2024.
4. N. Reimers, I. Gurevych. *Sentence-BERT: Sentence embeddings using Siamese BERT-networks.* EMNLP 2019 (`all-mpnet-base-v2`).
5. A. Radford et al. *Learning transferable visual models from natural language supervision* (CLIP). ICML 2021.
6. T. Chen, C. Guestrin. *XGBoost: A scalable tree boosting system.* KDD 2016.
7. J. Demšar. *Statistical comparisons of classifiers over multiple data sets.* Journal of Machine Learning Research 7 (2006) 1–30.
8. S. Holm. *A simple sequentially rejective multiple test procedure.* Scandinavian Journal of Statistics 6 (1979) 65–70.
9. N. Cliff. *Dominance statistics: ordinal analyses to answer ordinal questions.* Psychological Bulletin 114 (1993) 494–509. Effect-size thresholds (0.147 / 0.33 / 0.474): J. Romano et al., 2006.

---


Released under the MIT license, see [LICENSE](LICENSE). The FineFake dataset has its own terms of use.

**Author:** Rekia Fadla · [github.com/roukaiafadla](https://github.com/roukaiafadla)
