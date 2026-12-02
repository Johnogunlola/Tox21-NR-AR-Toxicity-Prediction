# Tox21-NR-AR-Toxicity-Prediction
Random Forest + Morgan fingerprint baseline for predicting and interpreting molecular toxicity on the Tox21 NR-AR endpoint (AUC 0.7666).
# Predicting and Interpreting Molecular Toxicity from Chemical Structures

### Random Forest baseline on the Tox21 NR-AR endpoint for early drug screening

![Python](https://img.shields.io/badge/python-3.x-blue)
![Model](https://img.shields.io/badge/model-Random%20Forest-orange)
![Features](https://img.shields.io/badge/features-Morgan%20ECFP4-green)
![Dataset](https://img.shields.io/badge/dataset-Tox21%20NR--AR-lightgrey)
![Cheminformatics](https://img.shields.io/badge/RDKit-cheminformatics-purple)
[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-11648038-00629B)](https://ieeexplore.ieee.org/abstract/document/11648038)
[![Award](https://img.shields.io/badge/ICCSDFAI%202026-3rd%20Place%20Best%20Paper-gold)](https://iccsdfai.org/)
![License](https://img.shields.io/badge/license-MIT-green)

> A transparent, reproducible baseline for in-silico toxicity screening. Molecules from the Tox21 androgen-receptor (NR-AR) assay are encoded as Morgan fingerprints and classified with a Random Forest, which reaches **ROC-AUC 0.7666** and 96% overall accuracy and identifies the toxic minority class with **precision 0.49 / recall 0.55**.

**Published paper:** [Evaluating Artificial Intelligence for Predicting and Interpreting Molecular Toxicity from Chemical Structures to Enhance Early Drug Screening](https://ieeexplore.ieee.org/abstract/document/11648038) (IEEE Xplore)

DOI: [10.1109/ICCSDFAI70505.2026.11648038](https://doi.org/10.1109/ICCSDFAI70505.2026.11648038) · *2026 International Conference on Cybersecurity, Digital Forensics, and AI Applications* ([ICCSDFAI 2026](https://iccsdfai.org/)), Istanbul, 25–27 June 2026

**🏆 Award:** Third Place, Best Paper Awards (Section A2), ICCSDFAI 2026.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [Conclusion](#conclusion)
- [Reproducibility Notes](#reproducibility-notes)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Key References](#key-references)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** Drug development loses a large share of candidates late in the pipeline, and unanticipated toxicity and adverse effects are a major reason. Traditional toxicology assays are slow and costly, so computational models are used to triage candidates earlier. Quantitative structure–activity relationship (QSAR) modelling has long linked chemical structure to biological response, and modern machine learning can learn more complex structure–toxicity relationships from large datasets.

**What this project does**

- Takes molecules as **SMILES** strings from the Tox21 **NR-AR** (androgen receptor) endpoint and validates them with RDKit.
- Encodes each molecule as a **Morgan / ECFP4 fingerprint** (radius 2, 1,024 bits).
- Trains a **Random Forest** classifier (scikit-learn, 100 trees, Gini impurity) on a stratified 80/20 split.
- Evaluates with accuracy, class-wise precision / recall / F1, ROC-AUC and a confusion matrix, with attention to the **class imbalance** typical of toxicology data.
- Uses **mean-decrease-in-impurity feature importance** for interpretability, and discusses SHAP and LIME for per-molecule explanations.
- Proposes using the model as a **negative-enrichment filter**: lowering the priority of likely non-toxic molecules so lab effort goes to ambiguous or higher-risk ones.

**Who it is for.** Cheminformatics and drug-discovery researchers, toxicology teams looking for an interpretable triage baseline, and students learning imbalanced classification on molecular data.

**Tech stack.** Python, RDKit, scikit-learn, pandas, NumPy, Matplotlib, seaborn.

<img width="1149" height="751" alt="fig1_methodology_framework" src="https://github.com/user-attachments/assets/76425e24-23bf-4222-a776-c7f9ec56fbd9" />

*Methodology framework: data acquisition → preprocessing → feature extraction → virtual screening → model training and evaluation → interpretation and output.*

**Scope.** One toxicity endpoint (NR-AR) and one model family. The approach is intended as a baseline that can be extended to multi-endpoint and multitask settings.

---

## Objectives

**Aim:** evaluate AI models for predicting molecular toxicity and identify the molecular features that contribute to it, to improve early-stage drug screening.

**Research questions**

1. Can AI be used to predict how harmful a molecule might be from its structure?
2. Which molecular features are most important in determining how toxic a compound is?
3. Can AI models help reduce the time and cost of early-phase drug screening?

**Objectives**

1. Build a reliable predictive model for NR-AR toxicity.
2. Identify molecular features associated with toxicity.
3. Provide an interpretable baseline and discuss routes to improvement.

---

## Data Sources

| Item | Details |
|---|---|
| **Dataset** | Tox21 Data Challenge, NR-AR (nuclear receptor, androgen receptor) endpoint ([Huang et al., 2016](https://doi.org/10.3389/fenvs.2015.00085)) |
| **Record format** | One compound per row: a SMILES string and a binary label *y* ∈ {0 = non-toxic, 1 = toxic} |
| **Held-out test set** | **1,488 compounds: 1,426 non-toxic (95.8%) and 62 toxic (4.2%)** |
| **Full dataset size** | [confirm. The paper's text gives 1,488 compounds, but that number matches the *test* set. An 80/20 split implies about 7,440 compounds in total] |
| **Class balance** | Strongly skewed toward non-toxic |
| **Access** | Add the exact download source and version you used |
| **Ethics** | Public chemical data only; no personal or sensitive data |

**Data preparation**

- SMILES validation and sanitisation with RDKit. Molecules that fail sanitisation or valence checks are excluded.
- Each valid molecule is encoded as an ECFP/Morgan fingerprint of radius *r* = 2 (ECFP4) and length *m* = 1,024 bits:

$$
f_j(x) = \bigvee_{s \in \mathcal{S}(x)} \mathbb{I}\bigl(j \equiv h(s) \pmod m\bigr),\quad j = 1,\dots,m
$$

where $\mathcal{S}(x)$ is the set of circular substructures up to radius *r* and *h* is a hashing function mapping substructures to bit indices.

- Stratified **80/20** split into training and held-out test sets to preserve class proportions, prevent leakage and give an unbiased generalisation estimate.

---

## Methodology

| Stage | Description |
|---|---|
| **Design** | Quantitative, deductive and reproducible pipeline (positivist stance) |
| **Representation** | RDKit sanitisation → ECFP4, 1,024 bits |
| **Model** | `RandomForestClassifier`, 100 estimators, Gini impurity |
| **Split** | Stratified 80/20, fixed random seed |
| **Evaluation** | Single evaluation on the held-out test set |
| **Interpretation** | Mean decrease in impurity (MDI); SHAP / LIME proposed as complements |

**Random Forest.** An ensemble of decision trees on bootstrap samples, aggregated by majority vote. For a node *t* with class proportions $p_k(t)$:

$$
G(t) = 1 - \sum_k p_k(t)^2 \qquad\qquad \Delta G = G(t_\text{parent}) - \sum_c \frac{n_c}{n}\,G(t_c)
$$

**Feature importance (MDI).** For feature *k*, across *T* trees:

$$
I_k = \frac{1}{T}\sum_{t=1}^{T}\sum_{j \in J_t(k)} \frac{n_j}{n_\text{root}}\,\Delta G_j
$$

**Methods described for robustness and imbalance** (see [Reproducibility Notes](#reproducibility-notes) on whether these were applied to the reported results):

- Stratified *K*-fold cross-validation (e.g. *K* = 5) on the training set.
- Grid or random search over `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf` and `class_weight`; refit on the full training set, then evaluate once on the test set.
- Cost-sensitive class weights, with *N* training samples, *C* = 2 classes and *N<sub>c</sub>* samples in class *c*:

$$
w_c = \frac{N}{C \cdot N_c}
$$

- Probability-threshold tuning on validation folds and balanced accuracy to reduce bias toward the majority class.

---

## Evaluation Metrics

| Metric | Definition | Why it is used |
|---|---|---|
| **Accuracy** | (TP + TN) / (TP + FP + TN + FN) | Overall correctness, but dominated by the majority class here |
| **Precision (toxic)** | TP / (TP + FP) | Share of flagged molecules that are truly toxic |
| **Recall (toxic)** | TP / (TP + FN) | Share of toxic molecules that are caught (a safety-critical measure) |
| **F1 (toxic)** | 2·Prec·Rec / (Prec + Rec) | Balance of precision and recall on the minority class |
| **Balanced accuracy** | ½ (TP/(TP+FN) + TN/(TN+FP)) | Corrects for class imbalance |
| **ROC-AUC** | Area under TPR vs. FPR | Threshold-independent ranking quality |
| **PR-AUC** (optional) | Area under precision–recall curve | Minority-class sensitivity |

---

## Results

Held-out test set (n = 1,488), Random Forest on ECFP4 fingerprints.

### Classification report

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0: non-toxic | **0.98** | **0.98** | 0.98 | 1,426 |
| 1: toxic | 0.49 | 0.55 | 0.52 | 62 |
| **Accuracy** | | | **0.96** | 1,488 |
| Macro average | 0.74 | 0.76 | 0.75 | 1,488 |
| Weighted average | 0.96 | 0.96 | 0.96 | 1,488 |

**ROC-AUC = 0.7666**

<img width="1624" height="708" alt="fig2_classification_report" src="https://github.com/user-attachments/assets/465c10a4-c36e-4d8f-b05c-ddb2187e752c" />


### Confusion matrix

| | Predicted non-toxic | Predicted toxic |
|---|---|---|
| **Actual non-toxic** | 1,391 (TN) | 35 (FP) |
| **Actual toxic** | 28 (FN) | 34 (TP) |

<img width="548" height="455" alt="fig4_confusion_matrix" src="https://github.com/user-attachments/assets/d65c9ced-1f2f-42da-845b-79f9eddd312f" />

<img width="567" height="455" alt="fig3_roc_curve" src="https://github.com/user-attachments/assets/c0797bfb-830e-436d-865b-a85b4c8466b5" />


### Additional figures derived from the confusion matrix

These are computed from the numbers above and are not reported in the paper.

| Quantity | Value |
|---|---|
| Specificity (true-negative rate) | 97.5% (1,391 / 1,426) |
| Balanced accuracy | 0.762 |
| Always-predict-non-toxic baseline accuracy | **95.8%** (1,426 / 1,488 correct) |
| Random Forest accuracy | 95.8% (1,425 / 1,488 correct) |
| Molecules the model would deprioritise (predicted non-toxic) | 1,419 of 1,488 (95.4%) |
| Toxic share among deprioritised molecules | 2.0% (28 / 1,419), against a 4.2% base rate |
| True toxicants among the deprioritised | 28 of 62 (45%) |

### Feature importances (top 10, mean decrease in impurity)

<img width="662" height="455" alt="fig5_feature_importance" src="https://github.com/user-attachments/assets/a25213b1-d4c5-47dc-8437-fea1ad1f0342" />


The published figure labels the top features **NR-AR-LBD, NR-Aromatase, NR-ER, NR-PPAR-gamma, NR-ER-LBD, SR-HSE, SR-ARE, SR-MMP, NR-AhR and SR-ATAD5**, with importances from about 0.03 to 0.27. These are Tox21 assay names rather than fingerprint bit indices. See [Reproducibility Notes](#reproducibility-notes) before interpreting them as chemical substructures.

---

## Key Insights

1. **Accuracy is misleading on this problem.** Only 4.2% of test compounds are toxic. A model that always answered "non-toxic" would be right on 95.8% of them, essentially the same as the Random Forest's 95.8%. Class-aware metrics (toxic-class recall and F1, ROC-AUC, balanced accuracy) are the right yardsticks.
2. **The model is confident and reliable on the non-toxic class.** Precision and recall are both 0.98, with 1,391 true negatives and only 35 false positives. This supports ruling out likely non-toxic compounds.
3. **The toxic class is the weak spot.** Precision of 0.49 means about half of the flagged molecules are false alarms. Recall of 0.55 means 28 of 62 toxicants are missed. Missed toxicants are costlier than extra flags in early screening.
4. **Ranking quality is moderate.** An AUC of 0.7666 means the model scores a randomly chosen toxic compound above a randomly chosen non-toxic one about 77% of the time: a useful baseline, not a high-confidence classifier.
5. **A negative-enrichment filter has a real trade-off.** Deprioritising predicted non-toxic molecules would cut the pool by 95% and lower the toxic share in the discarded set from 4.2% to 2.0%, but it would still discard 45% of the true toxicants. Any such use needs recall-oriented thresholds.
6. **Errors follow class imbalance.** False negatives concentrate in the toxic class, the pattern expected when the decision boundary is biased toward the majority class and toxic patterns are thinly represented in training data.
7. **Interpretability is built in but needs care.** MDI importances come for free with a Random Forest and rank the features driving the model. They should be mapped back to chemistry (substructures) and supplemented with SHAP or LIME for per-molecule explanations.

---

## Conclusion

**Summary.** A classical cheminformatics baseline (ECFP4 + Random Forest) is operationally useful for early triage, especially for confidently ruling out non-toxic compounds, and it provides interpretable feature rankings. Its main limitation is sensitivity to the toxic minority class.

**Answers to the research questions**

| RQ | Answer in the paper |
|---|---|
| **RQ1:** Can AI predict toxicity from structure? | Yes, with meaningful but moderate performance (AUC 0.7666) and strong non-toxic classification, consistent with prior Tox21 work |
| **RQ2:** Which features matter most? | Feature importance ranks the contributing features (Fig. 5). Per-molecule attribution could use SHAP / LIME |
| **RQ3:** Can AI cut time and cost? | A model that reliably excludes non-toxic candidates could reduce laboratory workload, as suggested by the high non-toxic precision and recall. The paper does not quantify time or cost savings |

### Limitations

- **Single endpoint and model.** One assay (NR-AR) and one model family, which narrows biological generalisability. No comparison models are reported.
- **Class imbalance** leaves toxic-class sensitivity low (recall 0.55).
- **Fixed 2D fingerprints** cannot capture stereochemical or conformational effects.
- **One split and no uncertainty estimates.** Results come from a single held-out test set with no confidence intervals, and toxic-class estimates rest on only 62 positives.
- **Threshold, calibration and PR-AUC** are not reported.
- **MDI importance** is a global measure and does not explain individual predictions.

### Future work

- **Multi-endpoint and multitask learning** across additional nuclear-receptor and stress-response Tox21 assays to exploit cross-endpoint signal.
- **Deep ensembles (DeepTox-style) and graph neural networks** that learn directly from molecular graphs.
- **Better minority-class handling:** class-weighted losses, precision–recall-oriented thresholding, calibration, resampling (e.g. oversampling) and label-noise reduction through data curation.
- **Richer representations:** 3D descriptors or graph-based encodings.
- **Local explanations** with SHAP and LIME to support medicinal-chemistry decisions and model governance.

---

## Reproducibility Notes

Items to confirm against the code before relying on the numbers in this README.

1. **Dataset size.** The paper's text says the NR-AR subset has 1,488 compounds, but the classification report shows 1,488 compounds in the *test* set alone (1,426 + 62). With an 80/20 split the full dataset would be about 7,440 compounds. State the true size and the exact training / test counts.
2. **Feature labels in the importance plot.** Fig. 5 is labelled with Tox21 assay names (for example NR-AR-LBD, NR-ER, SR-ARE), not ECFP bit indices. Confirm which columns were fed to the model. If the feature matrix includes other assay outcomes, the model uses information beyond molecular structure, and the importances cannot be read as toxicophores. To interpret fingerprint bits as substructures, map bit indices back to fragments (for example with RDKit's `bitInfo`) and report those.
3. **Which procedures were applied.** The Methods describe stratified 5-fold cross-validation, hyperparameter search and class weights, but the reported results do not state their outcomes or the final hyperparameters. State whether they were used (the model section lists 100 estimators), and report the selected values.
4. **Random seed.** The paper says seeding ensures reproducibility but does not give the seed. Record it.
5. **Metrics to add.** PR-AUC, balanced accuracy, a majority-class baseline, and confidence intervals (for example by bootstrap) would strengthen the evaluation.

---

**Data:** place the Tox21 NR-AR table (SMILES plus binary label) in `data/raw/`.

**Run:**

```bash
jupyter notebook notebooks/tox21_nr_ar_random_forest.ipynb
```

**Minimal sketch of the pipeline** (illustrative; match it to your notebook and set your own seed):

```python
import numpy as np, pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

df = pd.read_csv("data/raw/tox21_nr_ar.csv")            # columns: smiles, label

def ecfp4(smiles, n_bits=1024):
    mol = Chem.MolFromSmiles(smiles)                     # returns None if SMILES is invalid
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=n_bits)
    return np.array(fp, dtype=np.uint8)

feats = df["smiles"].apply(ecfp4)
keep = feats.notna()
X = np.stack(feats[keep]); y = df.loc[keep, "label"].astype(int).values

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

rf = RandomForestClassifier(n_estimators=100, criterion="gini", random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)

pred, prob = rf.predict(X_te), rf.predict_proba(X_te)[:, 1]
print(classification_report(y_te, pred))
print("ROC-AUC:", roc_auc_score(y_te, prob))
print(confusion_matrix(y_te, pred))
```

---

## Repository Structure

> Suggested layout. Adjust to match your repository.

```
<repo-name>/
├── data/
│   ├── raw/              # Tox21 NR-AR table (check the data terms before committing)
│   └── processed/        # Sanitised molecules and ECFP4 feature matrix
├── notebooks/            # Preprocessing, training, evaluation, feature importance
├── src/                  # Fingerprinting, training and evaluation code
├── images/               # Figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Key References

1. K.-K. Mak and M. R. Pichika, "Artificial intelligence in drug development: present status and future prospects," *Drug Discovery Today*, 2019. [doi:10.1016/j.drudis.2018.11.014](https://doi.org/10.1016/j.drudis.2018.11.014)
2. S. Ekins et al., "Exploiting machine learning for end-to-end drug discovery and development," *Nature Materials*, 2019. [doi:10.1038/s41563-019-0338-z](https://doi.org/10.1038/s41563-019-0338-z)
3. K. Wu and G.-W. Wei, "Quantitative toxicity prediction using topology-based multi-task deep neural networks," *J. Chem. Inf. Model.*, 2018. [doi:10.1021/acs.jcim.7b00575](https://doi.org/10.1021/acs.jcim.7b00575)
4. G. Mayr et al., "DeepTox: Toxicity prediction using deep learning," *Front. Environ. Sci.*, 2016. [doi:10.3389/fenvs.2015.00080](https://doi.org/10.3389/fenvs.2015.00080)
5. R. Huang et al., "Tox21 Challenge to build predictive models of nuclear receptor and stress response pathways," *Front. Environ. Sci.*, 2016. [doi:10.3389/fenvs.2015.00085](https://doi.org/10.3389/fenvs.2015.00085)
6. D. Weininger, "SMILES, a chemical language and information system," *J. Chem. Inf. Comput. Sci.*, 1988. [doi:10.1021/ci00057a005](https://doi.org/10.1021/ci00057a005)
7. D. Rogers and M. Hahn, "Extended-connectivity fingerprints," *J. Chem. Inf. Model.*, 2010. [doi:10.1021/ci100050t](https://doi.org/10.1021/ci100050t)
8. L. Breiman, "Random forests," *Machine Learning*, 2001. [doi:10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)
9. Y. Uesawa, "Rigorous selection of Random Forest models for identifying compounds that activate toxicity-related pathways," *Front. Environ. Sci.*, 2016. [doi:10.3389/fenvs.2016.00009](https://doi.org/10.3389/fenvs.2016.00009)
10. M. T. Ribeiro, S. Singh and C. Guestrin, "'Why should I trust you?': Explaining the predictions of any classifier" (LIME), KDD 2016. [doi:10.1145/2939672.2939778](https://doi.org/10.1145/2939672.2939778)
11. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions" (SHAP), NeurIPS 2017. [link](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)
12. G. Landrum, [RDKit: open-source cheminformatics](https://www.rdkit.org).

---

## Citation

If you use this work, please cite the paper:

```
D. N. Samuel, J. O. Ogunlola, C. Iwendi, A. E. Adesola, A. O. Akande, and
B. A. Alao-Olatunji, "Evaluating Artificial Intelligence for Predicting and
Interpreting Molecular Toxicity from Chemical Structures to Enhance Early
Drug Screening,"
in Proc. 2026 International Conference on Cybersecurity, Digital Forensics, and AI Applications (ICCSDFAI), Istanbul, Türkiye, Jun. 2026,
doi: 10.1109/ICCSDFAI70505.2026.11648038.
[Online]. Available: https://ieeexplore.ieee.org/abstract/document/11648038
(Third Place, Best Paper Awards, ICCSDFAI 2026)
```

```bibtex
@inproceedings{samuel_tox21_nr_ar,
  author    = {Samuel, Daniel Ndifreke and Ogunlola, John Olalere and Iwendi, Celestine and Adesola, Adedeji Edward and Akande, Afeez Oluwaseun and Alao-Olatunji, Blessing Alice},
  title     = {{Evaluating Artificial Intelligence for Predicting and Interpreting Molecular Toxicity from Chemical Structures to Enhance Early Drug Screening}},
  booktitle = {2026 International Conference on Cybersecurity, Digital Forensics, and AI Applications (ICCSDFAI)},
  address   = {Istanbul, T{\"u}rkiye},
  year      = {2026},
  month     = jun,
  doi       = {10.1109/ICCSDFAI70505.2026.11648038},
  url       = {https://ieeexplore.ieee.org/abstract/document/11648038},
  note      = {Third Place, Best Paper Awards (Section A2)}
}
```

---

## Authors

Research and Doctoral College, University of Greater Manchester, Bolton, United Kingdom.

| Author | ORCID |
|---|---|
| Daniel Ndifreke Samuel | [0009-0001-2271-6590](https://orcid.org/0009-0001-2271-6590) |
| John Olalere Ogunlola | [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526) |
| Celestine Iwendi | [ORCID to confirm] |
| Adedeji Edward Adesola | [0009-0001-8666-8292](https://orcid.org/0009-0001-8666-8292) |
| Afeez Oluwaseun Akande | [0009-0004-7412-4222](https://orcid.org/0009-0004-7412-4222) |
| Blessing Alice Alao-Olatunji | [0009-0005-5665-8164](https://orcid.org/0009-0005-5665-8164) |

**Contact:** open an issue on this repository.

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details. The underlying Tox21 data are subject to their own terms of use.

---

## Acknowledgements

- The Tox21 consortium for the public toxicity data and challenge.
- The RDKit, scikit-learn, pandas and Matplotlib communities.
- Research and Doctoral College, University of Greater Manchester.
