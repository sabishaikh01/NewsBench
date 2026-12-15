"""Check the CPU export against sklearn on unseen articles and unusual characters."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.inference.linear import linear_graph
from src.inference.sparse import SparseEncoder
from src.models.classical import make_baseline
from src.utils.config import save_json


def test_linear_parity(tmp_path: Path) -> None:
    pipeline = make_baseline(42)
    texts = ["Café talks", "two sports teams", "shares rise", "new laptop"] * 2
    pipeline.fit(texts, [0, 1, 2, 3] * 2)
    graph = tmp_path / "test.onnx"
    linear_graph(pipeline["clf"].coef_, pipeline["clf"].intercept_, graph)
    vocabulary = tmp_path / "tokenizer.json"
    vector = pipeline["tfidf"]
    save_json(
        vocabulary, {"terms": vector.get_feature_names_out().tolist(), "idf": vector.idf_.tolist()}
    )
    session = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    encoder = SparseEncoder(vocabulary)
    for examples in (
        ["totally unseen"],
        ["new laptop!", "SPORTS teams teams", "CAFÉ talks", "rise"],
    ):
        logits = session.run(None, encoder.encode(examples))[0]
        np.testing.assert_allclose(logits, pipeline.decision_function(examples), atol=1e-10)
