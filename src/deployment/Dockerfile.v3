FROM blitzkreig2006/voiceguard-runtime@sha256:098a4463abb922c7fdf816fb18240eae87743ff52dfeb6a4b3a79a827103482d

WORKDIR /app

COPY src/__init__.py src/run.py src/
COPY src/api src/api
COPY src/core src/core
COPY src/detection src/detection
COPY src/processing src/processing
COPY src/simulation src/simulation
COPY src/storage src/storage
COPY src/config src/config
COPY src/dashboard src/dashboard
COPY src/data/sample_calls.jsonl src/data/sample_calls.jsonl
COPY tests/results tests/results

EXPOSE 8000

CMD ["python","-m","src.run","--input","src/data/sample_calls.jsonl","--mode","onnx","--batch-size","8"]
