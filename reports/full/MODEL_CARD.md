# AG News topic classification

## Scope

These models assign English news text to one of four topics (World, Sports, Business, Sci/Tech).
Use them to assist topic routing and search. Topic scores do not establish factual accuracy.
The source is [AG News](https://huggingface.co/datasets/fancyzhx/ag_news).
Check usage rights for the dataset and any pretrained weights before redistribution.
Data version c401a325afa3be60d7b9882450531bd680b357aafeabd1314338b1096348e11d from dataset revision eb185aade064a813bc0b7f42de02595523103ca4.

## Model families

- **baseline** TF-IDF word unigrams and bigrams with logistic regression.
- **cnn** Text CNN trained from scratch with width 3, 5 and 7 filters.
- **bert** BERT fine-tuned for sequence classification. Weights from google/bert_uncased_L-2_H-128_A-2 at 30b0a37ccaaa32f332884b96992754e246e48c5f.
- **lora** Low-rank adaptation of BERT query and value projections. Weights from google/bert_uncased_L-4_H-512_A-8 at 606e4d55252882ac25ba1f1d1a182075830f5a90.
- **student** Distilled classifier with mean pooling over WordPiece embeddings.

## Test results

The fixed split used seed 42 and these row counts — train 107,828, val 11,981, test 7,600.
The target is test macro F1 above 0.900. Models above target include baseline, cnn, bert, lora, student.

| model    |   macro_f1 |   accuracy |    ece |   params |   trainable_params |   train_seconds |   latency_ms |
|:---------|-----------:|-----------:|-------:|---------:|-------------------:|----------------:|-------------:|
| baseline |     0.9221 |     0.9222 | 0.0132 |   480004 |             480004 |         22.0340 |       1.4461 |
| cnn      |     0.9093 |     0.9095 | 0.0149 |  3023236 |            3023236 |         19.1811 |       0.7293 |
| bert     |     0.9142 |     0.9143 | 0.0105 |  4386436 |            4386436 |         42.9212 |       2.5839 |
| lora     |     0.9218 |     0.9218 | 0.0077 | 28898824 |             133124 |        297.8980 |      27.0529 |
| student  |     0.9000 |     0.9003 | 0.0090 |  1468452 |            1468452 |         16.6035 |       0.3921 |

Training time is in seconds. Inference latency is in milliseconds on the run hardware.
Compare timings only when hardware, batching and preprocessing match.
See [all measures](results.csv) for weighted F1, macro precision and recall, MCC,
one-vs-rest ROC AUC, negative log likelihood and the multiclass Brier score.

- [baseline diagnostics](models/baseline/diagnostics.png) · [per-class report](models/baseline/classes.csv) · [error counts](models/baseline/error_pairs.csv)
- [cnn diagnostics](models/cnn/diagnostics.png) · [per-class report](models/cnn/classes.csv) · [error counts](models/cnn/error_pairs.csv)
- [bert diagnostics](models/bert/diagnostics.png) · [per-class report](models/bert/classes.csv) · [error counts](models/bert/error_pairs.csv)
- [lora diagnostics](models/lora/diagnostics.png) · [per-class report](models/lora/classes.csv) · [error counts](models/lora/error_pairs.csv)
- [student diagnostics](models/student/diagnostics.png) · [per-class report](models/student/classes.csv) · [error counts](models/student/error_pairs.csv)

## Pareto comparison

CPU time includes preprocessing and inference on the first test article. The chart requires 3 warm-ups followed by 100 repetitions. Repeated runs show the mean of their median times and mean test macro-F1 ± one sample standard deviation across seeds.

| Model | Profile | Test macro-F1 | CPU (ms) | Parameters | Runs | Pareto |
|---|---|---:|---:|---:|---|---|
| baseline | full | 0.92210 | 1.4461 | 480,004 | single-run | Yes |
| cnn | full | 0.90932 | 0.7293 | 3,023,236 | 1 seed · SD unavailable | Yes |
| bert | full | 0.91418 | 2.5839 | 4,386,436 | 1 seed · SD unavailable | No |
| lora | full | 0.92178 | 27.0529 | 28,898,824 | 1 seed · SD unavailable | No |
| student | full | 0.90001 | 0.3921 | 1,468,452 | 1 seed · SD unavailable | Yes |
| distilbert | full | — | — | — | not run | — |
| deberta | full | — | — | — | not run | — |
| embed_lr | full | — | — | — | not run | — |
| llm_zero | full | — | — | — | not run | — |
| llm_few | full | — | — | — | not run | — |

### Interpretation

A model is on the Pareto frontier when no other plotted model improves at least one of test macro-F1, CPU latency or total parameter count without worsening another. The comparison uses point estimates. Timings depend on hardware, software and article length. Parameter counts exclude vocabulary storage and runtime memory. AG News is a single historical dataset, so these results cannot establish performance on new sources. Use validation scores for model selection.

## Validation and uncertainty

Temperature scaling minimizes validation negative log likelihood while preserving class
rankings. ECE measures the weighted absolute accuracy gap across ten equal-width
confidence bins on test predictions. Small bins can give unstable estimates.

The [TF-IDF logistic regression benchmark](baseline_cv.csv) used 5 stratified
folds within the training split, fitting the vocabulary in each fold. Its mean validation
macro F1 was 0.9206 (sample standard deviation 0.0017).

[Pairwise estimates](comparisons.csv) use 2,000 paired bootstrap resamples of test
rows for 95% pointwise intervals on macro F1 differences (A minus B). Exact two-sided
McNemar tests compare correctness, with Holm adjustment across all model pairs.
These estimates omit variation across training seeds. Select models on validation
data and reserve fresh examples for further iterations.

## Limitations and monitoring

Historical English news can overrepresent particular topics, sources and regions.
Short, multilingual and mixed-topic articles can be ambiguous. Review high-confidence
errors before deployment, monitor input and prediction drift and re-evaluate calibration
on recent labeled traffic. Recheck exported and quantized models separately.
