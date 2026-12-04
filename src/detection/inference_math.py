"""Shared probability computation; ONNX uses NumPy, the legacy backend uses Torch."""
import numpy as np


def numpy_softmax(logits):
    values = np.asarray(logits)
    if values.ndim != 2 or values.shape[1] != 3 or not np.isfinite(values).all():
        raise RuntimeError("Invalid NLI logits")
    shifted = values - values.max(axis=-1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=-1, keepdims=True)


def inference_probabilities(runtime, inputs):
    if getattr(runtime, "tensor_format", "pt") == "np":
        probabilities = numpy_softmax(runtime.model(**inputs).logits)
    else:
        with runtime.torch.inference_mode():
            logits = runtime.model(**inputs).logits
            probabilities = runtime.torch.softmax(logits, dim=-1).cpu().numpy()
    if not np.isfinite(probabilities).all():
        raise RuntimeError("Non-finite inference scores")
    return probabilities
