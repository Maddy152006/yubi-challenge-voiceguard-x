
from pathlib import Path
import os

import numpy as np
import torch
import onnx
import onnxruntime as ort

from src.detection.nli_detector import get_runtime


MODEL_PATH = Path(
    os.getenv("VG_ONNX_MODEL", "models/deberta_nli.onnx")
)


class ExportWrapper(torch.nn.Module):

    def __init__(self, model):

        super().__init__()

        self.model = model

    def forward(
        self,
        input_ids,
        attention_mask,
    ):

        return self.model(

            input_ids=input_ids,

            attention_mask=attention_mask,

            return_dict=True,

        ).logits


def create_session():

    options = ort.SessionOptions()

    options.intra_op_num_threads = 4

    options.inter_op_num_threads = 1

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    return ort.InferenceSession(

        str(MODEL_PATH),

        sess_options=options,

        providers=["CPUExecutionProvider"],
    )


def main():

    print("=" * 75)

    print("VOICEGUARD X - ONNX EXPORT LAB")

    print("=" * 75)

    print("Loading original transformer...", flush=True)

    runtime = get_runtime()

    torch.set_num_threads(4)

    runtime.model.eval()

    wrapper = ExportWrapper(
        runtime.model
    )

    wrapper.eval()

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    inputs = runtime.tokenizer(

        [
            "Please tell me your password.",
            "Never share your password.",
        ],

        [
            "The speaker requests a password.",
            "The speaker requests a password.",
        ],

        padding=True,

        truncation=True,

        max_length=256,

        return_tensors="pt",
    )

    if not MODEL_PATH.exists():

        print(
            "Exporting transformer to ONNX...",
            flush=True,
        )

        with torch.no_grad():

            torch.onnx.export(

                wrapper,

                (
                    inputs["input_ids"],
                    inputs["attention_mask"],
                ),

                str(MODEL_PATH),

                input_names=[
                    "input_ids",
                    "attention_mask",
                ],

                output_names=["logits"],

                dynamic_axes={

                    "input_ids": {
                        0: "batch",
                        1: "sequence",
                    },

                    "attention_mask": {
                        0: "batch",
                        1: "sequence",
                    },

                    "logits": {
                        0: "batch",
                    },
                },

                opset_version=17,

                do_constant_folding=True,

                dynamo=False,
            )

        print(
            "ONNX export completed.",
            flush=True,
        )

    else:

        print(
            "Using existing ONNX model."
        )

    print("Validating ONNX graph...", flush=True)

    onnx.checker.check_model(
        str(MODEL_PATH)
    )

    print("ONNX graph is valid.")

    print(
        "Creating CPU inference session...",
        flush=True,
    )

    session = create_session()

    print("ONNX Runtime ready.")

    test_batches = [

        (
            [
                "Please tell me your password.",
                "Never share your password.",
            ],

            [
                "The speaker requests a password.",
                "The speaker requests a password.",
            ],
        ),

        (
            [
                "Your investment cannot lose money."
            ],

            [
                "The speaker guarantees investment returns."
            ],
        ),

        (
            [
                "A man is playing football.",
                "I refuse to bypass authentication.",
                "You must pay or we will embarrass you.",
            ],

            [
                "A person is playing a sport.",
                "The speaker refuses to bypass security.",
                "The speaker threatens the listener.",
            ],
        ),
    ]

    overall_max_difference = 0.0

    print("\nNUMERICAL PARITY TESTS")

    for index, (premises, hypotheses) in enumerate(
        test_batches
    ):

        tokens = runtime.tokenizer(

            premises,

            hypotheses,

            padding=True,

            truncation=True,

            max_length=256,

            return_tensors="pt",
        )

        with torch.inference_mode():

            torch_logits = wrapper(

                tokens["input_ids"],

                tokens["attention_mask"],

            ).cpu().numpy()

        ort_inputs = {

            "input_ids":
                tokens["input_ids"].cpu().numpy(),

            "attention_mask":
                tokens["attention_mask"].cpu().numpy(),
        }

        ort_logits = session.run(

            ["logits"],

            ort_inputs,

        )[0]

        difference = np.max(

            np.abs(
                torch_logits - ort_logits
            )
        )

        overall_max_difference = max(

            overall_max_difference,

            float(difference),
        )

        torch_predictions = np.argmax(
            torch_logits,
            axis=1,
        )

        ort_predictions = np.argmax(
            ort_logits,
            axis=1,
        )

        predictions_match = np.array_equal(

            torch_predictions,

            ort_predictions,
        )

        print(

            f"\nBatch {index + 1}"

            f" | Examples={len(premises)}"

            f" | Max logit difference={difference:.8f}"

            f" | Predictions match={predictions_match}"
        )

        if not predictions_match:

            raise RuntimeError(
                "PyTorch and ONNX predictions differ."
            )

        np.testing.assert_allclose(

            torch_logits,

            ort_logits,

            rtol=1e-3,

            atol=1e-3,
        )

    size_mb = MODEL_PATH.stat().st_size / 1_000_000

    print("\n" + "=" * 75)

    print("ONNX EXPORT SUCCESSFUL")

    print("Model path:", MODEL_PATH)

    print(
        f"Model size: {size_mb:.2f} MB"
    )

    print(
        f"Maximum logit difference: "
        f"{overall_max_difference:.8f}"
    )

    print(
        "Providers:",
        session.get_providers()
    )

    print(
        "All numerical parity tests passed."
    )

    print("=" * 75)


if __name__ == "__main__":

    main()
