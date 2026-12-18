# Model card for Census salary bands

## Model Details

The learning build uses scikit-learn 1.7.2 and a random forest of 80 trees with depth limited to 16 and at least three training examples per leaf. Each tree votes through its leaf probability. A mean above 0.5 gives >50K. The bundle contains the forest, a one-hot encoder and a label binarizer. The fixed comparison is a depth-three decision tree.

## Intended Use

This is an offline exercise in deployment and slice evaluation on the [Adult dataset](https://archive.ics.uci.edu/dataset/2/adult) distributed in the Udacity starter. The target is a historical salary band. Keep this demonstration out of employment, lending and other decisions about people.

## Training Data

The starter provides 32,561 nonblank records. Cleaning removes spaces after delimiters and keeps the original names and question-mark categories. The six numeric inputs include fnlgt as an ordinary feature. Results weight records equally. Eight categorical fields are encoded using training levels only. An unseen level maps to zeros for that field. The 26,046 training records produce 108 input columns.

## Evaluation Data

Equal 14-field vectors share a group, even if their labels disagree. GroupShuffleSplit with seed 23 holds out 20% of 32,536 distinct inputs. The evaluation set contains 6,515 records including 1,595 positive examples. The data lack an individual key. Distinct vectors do not guarantee distinct people. There was no threshold tuning or model search on this split.

## Metrics

Precision is the fraction of positive predictions that are correct. Recall is the fraction of positives found. F1 is their harmonic mean. Scores below use >50K as the positive class.

| Model | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tree | 852 | 258 | 743 | 4662 | 0.7676 | 0.5342 | 0.6299 |
| Forest | 949 | 230 | 646 | 4690 | 0.8049 | 0.5950 | 0.6842 |

The forest corrected 206 errors and introduced 81. It missed 646 positives. Among 330 positives in HS-grad it found 83. The eight Preschool records had no positive labels or predictions. Their undefined ratios appear as NA in slice_output.txt. All 16 education groups are included.

## Ethical Considerations

The data include race, sex, relationship and occupation. Historical pay reflects unequal access to jobs and education. Reproducing these patterns can perpetuate unequal treatment. A single education breakdown cannot establish fairness. Keep inputs and outputs private and avoid collecting them in service logs.

## Caveats and Recommendations

The held-out sample comes from the same file. It cannot establish performance in a different era or population. The service accepts unseen category strings and does not check consistency between education and education-num. Before any broader research, quantify unknown rates, examine intersectional errors with uncertainty intervals and evaluate a new, appropriately sourced sample. The score is uncalibrated.
