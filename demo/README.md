---
title: NewsBench
emoji: 📰
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.13"
app_file: app.py
pinned: false
short_description: Classify news topics and inspect confidence and review flags
---

# NewsBench

Paste one English news article or up to 32 articles, one per line. Each article
can contain up to 4,096 characters. The batch table and CSV use article numbers
in input order and omit article text.

This CPU demo uses the TF-IDF + logistic regression topic classifier trained on
AG News (2004–2005 era news). Its four topics are World, Sports, Business and
Sci/Tech. Topic labels do not verify facts.

## Reading the signals

The bars show temperature-calibrated probabilities. The prediction set contains
the topics selected by LAC at α = 0.1. An empty set or multiple topics trigger
`needs_review`. The `ood_score` is the highest calibrated probability. A value
below the cutoff calibrated on validation data triggers `ood_flag`.

These are measured triage hints, not guarantees. Prediction sets covered about
90% of true labels on AG News-like text, but coverage fell to about 60% on
HuffPost. The out-of-distribution flag does not reliably detect a shifted
source (AUROC about 0.79).

## Run locally

With Python 3.13 in a separate environment, run these commands from this folder.

```sh
python -m pip install -r requirements.txt
python app.py
```

The Space root should contain the contents of this directory, including
`.gitattributes`, `bundle/` and `src/`. The inference code is a copy of the
[NewsBench](https://github.com/sabishaikh01/NewsBench) predictor, sparse
encoder, reliability module and text normalizer. The app imports these modules
and loads the exported ONNX model from disk. No API key, PyTorch installation,
model download or remote inference service is required.

The app disables analytics and uses system fonts. On Spaces it runs Gradio's
standalone frontend without passing the Space ID to the browser, avoiding
automatic Hub metadata and font requests. The GitHub link opens only on click.

The predictor verifies the graph and tokenizer against the manifest at startup.
It also checks the optional reliability sidecar against its SHA-256 and its
association with this bundle. If that check fails, topic prediction continues
and the app marks reliability as unavailable. Preserve the original bundle
bytes when moving between operating systems.
