# Clinical Membership Privacy Auditing

This research investigates membership inference vulnerabilities in clinical machine learning using the eICU Collaborative Research Database (eICU-CRD). It explores how patient-level characteristics and ICU stay patterns relate to membership privacy and predictive utility.

## Research Directions

The study focuses on three complementary dimensions of membership privacy:

### R1 — Repeated ICU Stays (Frequency)

Investigates whether patients with a higher number of ICU stays are more vulnerable to membership inference attacks.

### R2 — ICU-Type Heterogeneity (Diversity)

Examines whether patients admitted to different ICU types exhibit greater membership inference vulnerability than patients repeatedly admitted to the same ICU type, accounting for stay frequency.

### R3 — ICU Stay Duration (Temporal)

Investigates the relationship between individual ICU length of stay, regression performance, and membership inference vulnerability through continuous duration-conditioned privacy auditing.

## Methodology

- Patient-wise separation of training and testing datasets.
- Evaluation using original clinical records without synthetic oversampling.
- Loss-based membership inference attacks.
- Record-level and patient-level privacy auditing, where applicable.
- Comparison of unrestricted and regularized machine learning models.
- Membership inference ROC-AUC.
- True positive rate at low false positive rates (TPR@low FPR).
- Bootstrap confidence intervals.
- Kernel-weighted membership privacy auditing for continuous analysis.

## Dataset

This research uses the [eICU Collaborative Research Database (eICU-CRD)](https://physionet.org/content/eicu-crd/).

Due to data access and privacy restrictions, neither the original nor the preprocessed clinical datasets are included in this repository. Researchers must obtain authorized access independently.
