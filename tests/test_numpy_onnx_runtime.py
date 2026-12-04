from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest

from src.detection.inference_math import numpy_softmax, inference_probabilities
from src.detection.atomic_nli import score_text, aggregate
from src.detection.batch_nli import BatchedNLI


def test_numpy_softmax_is_stable():
    logits = np.array([[1000, 1001, 1002], [-1000, -999, -998]], dtype=np.float32)
    result = numpy_softmax(logits)
    expected = np.exp(np.array([-2, -1, 0], dtype=np.float32))
    expected /= expected.sum()
    np.testing.assert_allclose(result[0], expected, atol=1e-7)
    np.testing.assert_allclose(result[0], result[1], atol=1e-7)
    np.testing.assert_allclose(result.sum(axis=1), np.ones(2), atol=1e-7)


def test_numpy_softmax_rejects_nonfinite():
    with pytest.raises(RuntimeError):
        numpy_softmax(np.array([[0, np.nan, 1]]))


class FakeNumpyRuntime:
    tensor_format = "np"
    labels = {"contradiction": 0, "entailment": 1, "neutral": 2}
    lock = Lock()

    def tokenizer(self, texts, hypotheses, **kwargs):
        assert kwargs["return_tensors"] == "np"
        ids = np.array([[len(text), len(hyp)] for text, hyp in zip(texts, hypotheses)], dtype=np.int64)
        return {"input_ids": ids}

    def model(self, input_ids):
        logits = np.stack([input_ids[:, 0] * 0.01, input_ids[:, 1] * 0.01, np.zeros(len(input_ids))], axis=1).astype(np.float32)
        return SimpleNamespace(logits=logits)


def test_numpy_single_and_batch_match_without_torch():
    runtime = FakeNumpyRuntime()
    texts = ["A password request", "A safe message"]
    singles = [aggregate(score_text(runtime, text)) for text in texts]
    batch = BatchedNLI(runtime, batch_size=8).score_many(texts)
    for single, batched in zip(singles, batch):
        for policy in single:
            for field in ("unsafe", "safe", "contradiction"):
                assert single[policy][field] == pytest.approx(batched[policy][field], abs=1e-7)


def test_numpy_legacy_softmax_parity_when_torch_available():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    logits = rng.normal(0, 5, (128, 3)).astype(np.float32)
    np.testing.assert_allclose(numpy_softmax(logits), torch.softmax(torch.from_numpy(logits), dim=-1).numpy(), atol=1e-7, rtol=1e-6)
