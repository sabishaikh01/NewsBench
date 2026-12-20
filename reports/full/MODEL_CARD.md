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
