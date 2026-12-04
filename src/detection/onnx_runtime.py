
import os
import hashlib
import threading

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnxruntime as ort

from transformers import AutoTokenizer

from src.detection.nli_detector import MODEL_NAME


class ONNXModel:

    def __init__(
        self,
        model_path,
        threads=4,
    ):

        options = ort.SessionOptions()

        options.intra_op_num_threads = threads

        options.inter_op_num_threads = 1

        options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        options.graph_optimization_level = (
            ort.GraphOptimizationLevel
            .ORT_ENABLE_ALL
        )

        self.session = ort.InferenceSession(

            str(model_path),

            sess_options=options,

            providers=["CPUExecutionProvider"],
        )

    def __call__(self, **inputs):

        feeds = {}

        for model_input in self.session.get_inputs():

            name = model_input.name

            feeds[name] = np.ascontiguousarray(

                inputs[name],

                dtype=np.int64,
            )

        logits = self.session.run(

            ["logits"],

            feeds,

        )[0]

        return SimpleNamespace(

            logits=logits
        )


class ONNXRuntime:

    def __init__(
        self,
        model_path=None,
        threads=4,
        batch_size=33,
    ):

        if threads < 1:
            raise ValueError(
                "Thread count must be positive"
            )

        if batch_size < 1:
            raise ValueError(
                "Batch size must be positive"
            )

        self.model_path = Path(

            model_path

            or os.getenv(

                "VG_ONNX_MODEL",

                str(Path("models/deberta_nli.onnx"))
            )
        )

        if not self.model_path.is_file():

            raise FileNotFoundError(

                f"ONNX model not found: "
                f"{self.model_path}"
            )

        self.tensor_format = "np"

        self.threads = threads

        self.batch_size = batch_size

        self.tokenizer = (

            AutoTokenizer.from_pretrained(

                os.getenv("VG_TOKENIZER", MODEL_NAME),
                revision=os.getenv("VG_MODEL_REVISION"),
                local_files_only=True,
            )
        )

        self.labels = {

            "contradiction": 0,

            "entailment": 1,

            "neutral": 2,
        }

        self.lock = threading.Lock()

        self.model = ONNXModel(

            self.model_path,

            threads=threads,
        )

        with self.model_path.open("rb") as file:
            model_sha = hashlib.file_digest(file, "sha256").hexdigest()
        self.identity = {"model_sha256": model_sha,
                         "tokenizer_sha256": hashlib.sha256(self.tokenizer.backend_tokenizer.to_str().encode()).hexdigest()}
