# AG News topic classification

## Scope

These models assign English news text to one of four topics (World, Sports, Business, Sci/Tech).
Use them to assist topic routing and search. Topic scores do not establish factual accuracy.
The source is [AG News](https://huggingface.co/datasets/fancyzhx/ag_news).
Check usage rights for the dataset and any pretrained weights before redistribution.
Data version c401a325afa3be60d7b9882450531bd680b357aafeabd1314338b1096348e11d from dataset revision eb185aade064a813bc0b7f42de02595523103ca4.

## 3-seed results

The six neural models report mean ± sample standard deviation across training
seeds **42, 43 and 44**. TF-IDF and `embed_lr` ran once at seed 42. All runs
used the same 7,600 AG News test articles. The two Qwen baselines,
`llm_zero` and `llm_few`, are implemented but have not run on the full profile.

| Model | Test macro-F1 | Δ vs TF-IDF | 95% CI for Δ | Parameters | CPU ms/article |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression | 0.9221 | Reference | — | 480,004 | 1.42 |
| Text CNN | 0.9102 ± 0.0028 | -0.0119 | [-0.0162, -0.0081] | 3,023,236 | 0.74 |
| Fine-tuned BERT | 0.9145 ± 0.0003 | -0.0076 | [-0.0121, -0.0035] | 4,386,436 | 2.11 |
| LoRA BERT | 0.9212 ± 0.0006 | -0.0009 | [-0.0060, +0.0039] | 28,898,824 | 19.46 |
| Distilled student | 0.8993 ± 0.0020 | -0.0228 | [-0.0273, -0.0184] | 1,468,452 | 0.37 |
| DistilBERT with LoRA | 0.9338 ± 0.0016 | +0.0117 | [+0.0070, +0.0166] | 67,845,128 | 53.23 |
| DeBERTa-v3-small with LoRA | 0.9295 ± 0.0005 | +0.0074 | [+0.0025, +0.0125] | 142,786,568 | 94.07 |
| MiniLM + logistic regression (`embed_lr`) | 0.8954 | -0.0267 | [-0.0330, -0.0208] | 22,566,916 | 15.78 |

Δ is test macro-F1 minus the TF-IDF score. Each of 2,000 paired bootstrap
draws (seed 1729) used the same test articles for each model and the baseline.
The 95% confidence intervals reflect test-set sampling. The ± values measure
variation across training seeds. DistilBERT and DeBERTa both had positive
intervals against TF-IDF. LoRA BERT’s interval includes zero.

The CPU benchmark on this laptop measured preprocessing and inference on the
first test article over 100 repetitions after three warm-ups. Each latency is
the median for one run or the mean of the three run medians. DistilBERT took
about **53 ms per article** and TF-IDF took **1.4 ms**. Timings depend on the
hardware and article length.

The full run used `runs/expanded-20261219-204419/results.csv` and the
`robustness.csv` and `robustness.json` files in its `robustness-20261220-010327/` subfolder.

## Robustness

The eight fitted models scored the AG News test articles and 18,677 mapped
HuffPost articles without retraining. **All 20 model and seed combinations
reproduced their stored clean macro-F1 exactly.** The six neural models and
`embed_lr` ran on CUDA. TF-IDF ran on CPU.

Values are macro-F1. The three-seed means use seeds 42, 43 and 44. The two
single runs use seed 42. The LLM baselines `llm_zero` and `llm_few` were not run.

| Model | Clean | First sentence | 16 tokens | 5% typos | HuffPost |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression · single run | 0.9221 | 0.9078 | 0.8867 | 0.9058 | 0.7132 |
| Text CNN · 3-seed mean | 0.9102 | 0.8940 | 0.8269 | 0.8723 | 0.6779 |
| Fine-tuned BERT · 3-seed mean | 0.9145 | 0.8973 | 0.8392 | 0.8954 | 0.7443 |
| LoRA BERT · 3-seed mean | 0.9212 | 0.8982 | 0.8181 | 0.9005 | 0.7506 |
| Distilled student · 3-seed mean | 0.8993 | 0.8848 | 0.8305 | 0.8687 | 0.6701 |
| DistilBERT with LoRA · 3-seed mean | 0.9338 | 0.9165 | 0.8587 | 0.9190 | 0.7967 |
| DeBERTa-v3-small with LoRA · 3-seed mean | 0.9295 | 0.9080 | 0.8490 | 0.9124 | 0.7546 |
| MiniLM + logistic regression (`embed_lr`) · single run | 0.8954 | 0.8830 | 0.8336 | 0.8807 | 0.7874 |

**Reading the scores**

- DistilBERT scored 0.9338 on clean AG News, 0.9165 on first sentences,
  0.9190 with 5% typos and 0.7967 on HuffPost. Its HuffPost score was
  0.0093 above `embed_lr`, more than the spread across its three seeds
  (0.7949–0.7990).
- Starting from a lower clean score of 0.8954, `embed_lr` scored 0.7874 on
  HuffPost in a single run. It had the smallest clean-to-HuffPost drop,
  0.1080 (95% CI 0.0988–0.1168). DistilBERT’s drop was 0.1371
  (0.1298–0.1448). The drop intervals for BERT, LoRA BERT and DeBERTa overlap.
- At 16 tokens, TF-IDF scored 0.8867. Its drop of 0.0353 (95% CI
  0.0292–0.0414) was smaller than the drops for the other seven models.

### Interpretation and limits

- The slice intervals measure **drops** (clean minus slice) under article
  resampling. They do not measure training-seed variation or establish a
  pairwise ranking of the models’ raw scores.
- The first sentence approximates a headline because AG News merges title
  and description. A 16-token budget retains different amounts of text.
  TF-IDF counts words, the BERT family counts WordPieces including special
  tokens, and DeBERTa uses SentencePiece. Comparisons across tokenizer
  families are therefore limited.
- HuffPost is the only external source. The mapping keeps five editorial
  categories (World News, Sports, Business, Science and Tech), combining
  Science and Tech as Sci/Tech. Absolute scores partly reflect this mapping.
  The leakage audit found no exact or near duplicates against AG News
  training or validation, so the mapped and de-duplicated sets were identical.
- The time comparison covers HuffPost only. The later balanced sample has
  just 564 articles versus 6,448 earlier, so the comparison is inconclusive.

<!-- NewsBench reliability begin -->

## Conformal prediction

Full profile · The coverage target is 90%. Each cell shows measured coverage / review rate. Review includes empty sets and sets larger than 1. Neural results are means across training seeds. TF-IDF and MiniLM + LR each ran once. LAC coverage falls to about 60–79% on HuffPost. Deterministic APS coverage is about 88–96% on HuffPost. The split check repeatedly fits the cutoff on half the validation rows and measures coverage on the other half and the unchanged test set.

### LAC · coverage / review

| Model | AG News | HuffPost | First sentence | 16 tokens | 5% typos |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 89.6% / 4.8% | 59.9% / 24.8% | 87.1% / 6.9% | 83.6% / 9.2% | 87.4% / 6.1% |
| Text CNN | 89.6% / 3.2% | 61.0% / 17.1% | 87.4% / 4.3% | 79.4% / 7.8% | 83.4% / 8.0% |
| BERT | 90.0% / 3.0% | 69.9% / 9.5% | 88.0% / 3.7% | 81.1% / 6.1% | 87.1% / 4.6% |
| LoRA BERT | 89.9% / 4.1% | 69.2% / 12.7% | 87.3% / 5.2% | 77.5% / 9.7% | 87.6% / 5.0% |
| Student | 89.5% / 2.1% | 64.0% / 8.7% | 88.0% / 2.4% | 82.4% / 3.3% | 85.3% / 4.6% |
| DistilBERT | 90.0% / 6.0% | 69.1% / 19.6% | 87.8% / 7.1% | 80.1% / 11.2% | 87.9% / 7.0% |
| DeBERTa | 90.2% / 5.2% | 66.6% / 18.1% | 87.4% / 6.9% | 78.8% / 11.3% | 88.3% / 6.0% |
| MiniLM + LR | 89.6% / 2.5% | 78.8% / 4.7% | 88.4% / 2.5% | 83.4% / 3.3% | 88.1% / 2.7% |

### Deterministic APS · coverage / review

| Model | AG News | HuffPost | First sentence | 16 tokens | 5% typos |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 89.7% / 85.2% | 95.9% / 98.3% | 90.6% / 86.9% | 95.0% / 93.3% | 92.8% / 89.2% |
| Text CNN | 89.8% / 84.1% | 93.0% / 97.3% | 89.6% / 84.7% | 92.2% / 90.1% | 97.6% / 95.3% |
| BERT | 89.5% / 34.0% | 88.3% / 59.8% | 89.3% / 36.2% | 90.4% / 49.5% | 91.7% / 38.1% |
| LoRA BERT | 89.4% / 70.1% | 94.1% / 90.3% | 90.2% / 72.4% | 95.0% / 88.9% | 91.0% / 73.0% |
| Student | 89.7% / 80.3% | 92.5% / 95.0% | 89.1% / 80.3% | 87.3% / 79.7% | 98.0% / 95.0% |
| DistilBERT | 89.8% / 70.9% | 96.4% / 91.7% | 90.4% / 71.7% | 94.1% / 81.4% | 88.7% / 75.0% |
| DeBERTa | 89.7% / 64.0% | 96.4% / 90.3% | 90.4% / 66.5% | 95.0% / 84.4% | 88.1% / 68.3% |
| MiniLM + LR | 90.4% / 74.8% | 91.3% / 85.3% | 91.4% / 76.2% | 91.4% / 80.3% | 88.5% / 76.9% |

### 20-split validation check · mean coverage ± SD across splits

| Model | LAC held out | LAC test | APS held out | APS test |
|---|---:|---:|---:|---:|
| TF-IDF | 90.24% ± 0.60% | 89.72% ± 0.33% | 90.03% ± 0.45% | 89.64% ± 0.23% |
| Text CNN | 90.03% ± 0.42% | 89.59% ± 0.21% | 89.98% ± 0.44% | 89.72% ± 0.20% |
| BERT | 90.07% ± 0.61% | 90.04% ± 0.28% | 90.06% ± 0.58% | 89.51% ± 0.31% |
| LoRA BERT | 90.11% ± 0.57% | 89.96% ± 0.29% | 89.89% ± 0.48% | 89.35% ± 0.26% |
| Student | 90.01% ± 0.51% | 89.49% ± 0.25% | 90.10% ± 0.48% | 89.80% ± 0.22% |
| DistilBERT | 90.10% ± 0.62% | 89.97% ± 0.26% | 89.81% ± 0.49% | 89.69% ± 0.22% |
| DeBERTa | 90.08% ± 0.60% | 90.25% ± 0.31% | 90.02% ± 0.59% | 89.78% ± 0.32% |
| MiniLM + LR | 90.09% ± 0.61% | 89.67% ± 0.28% | 90.10% ± 0.65% | 90.46% ± 0.35% |

**Interpretation and limits** Validation also informed model selection and temperature scaling. Measured coverage on these samples does not establish coverage on future sources. The split check holds out articles only from fitting the conformal cutoff.

## OOD scoring

Full profile · The flag targets 5% false positives on AG News validation. AUROC compares clean test articles with each shifted view. Neural results are means across training seeds. The two linear models ran once. HuffPost AUROC spans 0.61–0.79 across the measured scores.

### Maximum probability · 1 − max(p)

| Model | HuffPost AUROC | Shuffle AUROC | Clean error recall | HuffPost error recall | Shuffle error recall |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 0.7884 | 0.5017 | 29.9% | 50.3% | 27.9% |
| Text CNN | 0.7582 | 0.5547 | 29.2% | 42.7% | 29.9% |
| BERT | 0.6797 | 0.4991 | 27.6% | 30.5% | 25.2% |
| LoRA BERT | 0.7090 | 0.5124 | 31.6% | 34.1% | 27.9% |
| Student | 0.7373 | 0.5002 | 24.6% | 35.0% | 24.7% |
| DistilBERT | 0.7264 | 0.5027 | 35.7% | 42.1% | 32.7% |
| DeBERTa | 0.7297 | 0.4762 | 34.0% | 37.5% | 31.0% |
| MiniLM + LR | 0.6145 | 0.4784 | 22.3% | 27.1% | 21.5% |

### Energy · neural models

| Model | HuffPost AUROC | Shuffle AUROC | Clean error recall | HuffPost error recall | Shuffle error recall |
|---|---:|---:|---:|---:|---:|
| Text CNN | 0.7921 | 0.5673 | 21.0% | 51.2% | 24.3% |
| BERT | 0.7056 | 0.4985 | 25.0% | 42.2% | 23.0% |
| LoRA BERT | 0.7529 | 0.5250 | 22.0% | 46.2% | 23.9% |
| Student | 0.7674 | 0.5000 | 18.3% | 41.9% | 18.2% |
| DistilBERT | 0.7753 | 0.5155 | 23.4% | 50.5% | 27.0% |
| DeBERTa | 0.7887 | 0.4764 | 23.6% | 58.3% | 26.2% |

**Interpretation and limits** Confidence-based scores do not separate HuffPost well in these runs. Detecting 95% of HuffPost articles would also flag about 69–91% of clean AG News articles. HuffPost still contains news. Shuffling words changes their order while preserving the vocabulary. These comparisons cannot establish detection performance on an unrelated domain. Error recall measures the share of classification errors flagged.

## Semantic drift detection

Full profile · Alerts per draw on 2,000 articles per side. Evidently requires three of five descriptor tests to alert. The embedding checks use RBF MMD and cross-validated logistic regression with 500 permutations and a 5.0% significance level. Clean false-positive rates were 0.0% for Evidently, 2.0% for MMD, 0.0% for the classifier.

### Detection counts

| Current sample | Evidently | MMD | Classifier |
|---|---:|---:|---:|
| Clean AG News | 0/50 | 1/50 | 0/50 |
| Mapped HuffPost | 10/10 | 10/10 | 10/10 |
| 70% Sports | 0/10 | 10/10 | 10/10 |
| First sentence | 10/10 | 8/10 | 5/10 |
| 5% typos | 0/10 | 10/10 | 10/10 |
| Word shuffle | 0/10 | 10/10 | 10/10 |
| 5% HuffPost | 0/10 | 2/10 | 0/10 |
| 10% HuffPost | 3/10 | 7/10 | 1/10 |
| 25% HuffPost | 10/10 | 10/10 | 10/10 |
| 50% HuffPost | 10/10 | 10/10 | 10/10 |

**Interpretation and limits** Repeated draws share a fixed training reference and may overlap. An alert can reflect topic, style or vocabulary changes. A missed alert does not establish that the distributions are identical. With 10 draws per shift, one alert changes the observed rate by 10 percentage points.

## Label-quality audit

Full profile · TF-IDF and MiniLM + logistic regression flagged 2,094 of 107,828 training articles using out-of-fold predictions from 5 stratified folds. Business and Sci/Tech accounted for 800 flags across both directions. The overall model-based noise estimate was 2.53%.

### Recorded labels by suggested class

| Recorded label | World | Sports | Business | Sci/Tech | Flags | Est. noise |
|---|---:|---:|---:|---:|---:|---:|
| World | — | 393 | 344 | 198 | 935 | 3.85% |
| Sports | 23 | — | 6 | 7 | 36 | 0.12% |
| Business | 142 | 33 | — | 588 | 763 | 3.97% |
| Sci/Tech | 129 | 19 | 212 | — | 360 | 2.16% |

### TF-IDF removal diagnostic

| CPU fit | Training rows | Validation macro-F1 | Test macro-F1 | Business ↔ Sci/Tech test errors |
|---|---:|---:|---:|---:|
| All training rows | 107,828 | 0.921806 | 0.922096 | 257 |
| Excluding flags in memory | 105,734 | 0.921878 | 0.924018 | 243 |

**Interpretation and limits** The confident joint gives a model-based noise estimate. Both classifiers can share mistakes or disagree with a reasonable label for a mixed-topic article. The removal diagnostic does not establish label errors. It selected no model and changed no stored labels.

<!-- NewsBench reliability end -->

## Original five-model benchmark (seed 42)

The model descriptions, diagnostics, Pareto table and linked files below
cover the original run. The expanded comparison above supersedes that run
for cross-model comparisons.

### Model families

- **baseline** TF-IDF word unigrams and bigrams with logistic regression.
- **cnn** Text CNN trained from scratch with width 3, 5 and 7 filters.
- **bert** BERT fine-tuned for sequence classification. Weights from google/bert_uncased_L-2_H-128_A-2 at 30b0a37ccaaa32f332884b96992754e246e48c5f.
- **lora** Low-rank adaptation of BERT query and value projections. Weights from google/bert_uncased_L-4_H-512_A-8 at 606e4d55252882ac25ba1f1d1a182075830f5a90.
- **student** Distilled classifier with mean pooling over WordPiece embeddings.

### Test results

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
See [all measures from the original run](../full-original-5models/results.csv)
for weighted F1, macro precision and recall, MCC, one-vs-rest ROC AUC,
negative log likelihood and the multiclass Brier score.

- [baseline diagnostics](models/baseline/diagnostics.png) · [per-class report](models/baseline/classes.csv) · [error counts](models/baseline/error_pairs.csv)
- [cnn diagnostics](models/cnn/diagnostics.png) · [per-class report](models/cnn/classes.csv) · [error counts](models/cnn/error_pairs.csv)
- [bert diagnostics](models/bert/diagnostics.png) · [per-class report](models/bert/classes.csv) · [error counts](models/bert/error_pairs.csv)
- [lora diagnostics](models/lora/diagnostics.png) · [per-class report](models/lora/classes.csv) · [error counts](models/lora/error_pairs.csv)
- [student diagnostics](models/student/diagnostics.png) · [per-class report](models/student/classes.csv) · [error counts](models/student/error_pairs.csv)

### Pareto comparison

CPU time includes preprocessing and inference on the first test article. The chart requires 3 warm-ups followed by 100 repetitions. Repeated runs show the mean of their median times and mean test macro-F1 ± one sample standard deviation across seeds.

| Model | Profile | Test macro-F1 | CPU (ms) | Parameters | Runs | Pareto |
|---|---|---:|---:|---:|---|---|
| baseline | full | 0.92210 | 1.4461 | 480,004 | single-run | Yes |
| cnn | full | 0.90932 | 0.7293 | 3,023,236 | 1 seed · SD unavailable | Yes |
| bert | full | 0.91418 | 2.5839 | 4,386,436 | 1 seed · SD unavailable | No |
| lora | full | 0.92178 | 27.0529 | 28,898,824 | 1 seed · SD unavailable | No |
| student | full | 0.90001 | 0.3921 | 1,468,452 | 1 seed · SD unavailable | Yes |

#### Interpretation

A model is on the Pareto frontier when no other plotted model improves at least one of test macro-F1, CPU latency or total parameter count without worsening another. The comparison uses point estimates. Timings depend on hardware, software and article length. Parameter counts exclude vocabulary storage and runtime memory. AG News is a single historical dataset, so these results cannot establish performance on new sources. Use validation scores for model selection.

### Validation and uncertainty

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
