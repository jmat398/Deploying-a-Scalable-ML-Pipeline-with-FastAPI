# Model Card

## Model Details

The model was developed by Jason Mathews for WGU D501 Machine
Learning DevOps using the provided Udacity starter project.

It uses a scikit-learn Random Forest Classifier with 100 decision
trees, a maximum depth of 15, and a random seed of 42.

## Intended Use

The model predicts whether annual income exceeds $50,000 based
on census demographic and employment information.

It is intended for educational purposes and demonstration of
machine learning development, testing, and API deployment.
It should not be used to make consequential decisions about
individuals.

## Training Data

The provided census dataset contains 32,561 records, 14 input
features, and one binary income target.

A stratified 80/20 split was performed using a random seed of 42.
The training dataset contains 26,048 records. Categorical
features were transformed using one-hot encoding.

## Evaluation Data

The held-out evaluation dataset contains 6,513 records.
The same encoder and label binarizer fitted on the training
data were used for evaluation to prevent data leakage.

## Metrics

The model achieved the following results on the test dataset:

| Metric | Score |
|---|---:|
| Precision | 0.7932 |
| Recall | 0.5918 |
| F1 score | 0.6779 |

Precision measures the proportion of positive predictions that
are correct. Recall measures the proportion of actual positive
cases identified. F1 balances precision and recall.

## Ethical Considerations

The dataset includes sensitive demographic attributes such as
race and sex. Historical biases in income and employment may
influence predictions.

Categorical slice analysis identified performance differences
between demographic groups. For example, recall was 0.5388
for females and 0.6017 for males.

The model should not be used for employment, lending, or other
high-impact decisions without appropriate fairness assessment.

## Caveats and Recommendations

The model's recall indicates that some individuals earning
more than $50,000 are incorrectly classified.

The dataset contains unknown categorical values represented
by question marks. Small demographic subgroups may also
produce unreliable performance estimates.

The starter metric implementation uses zero_division=1,
which can produce misleading scores for groups without
positive examples or predictions.

Future improvements should include hyperparameter tuning,
additional fairness evaluation, validation with newer data,
and monitoring for changes in data distributions.

Detailed subgroup evaluation results are available in
slice_output.txt.

## References

- Udacity FastAPI machine learning starter project.
- Mitchell et al., Model Cards for Model Reporting:
  https://arxiv.org/pdf/1810.03993.pdf
