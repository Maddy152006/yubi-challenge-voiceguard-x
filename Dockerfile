FROM blitzkreig2006/voiceguard-runtime@sha256:098a4463abb922c7fdf816fb18240eae87743ff52dfeb6a4b3a79a827103482d

WORKDIR /app

COPY src src
COPY config config
COPY dashboard dashboard
COPY results results
COPY run.py .
COPY data/sample_calls.jsonl data/sample_calls.jsonl

EXPOSE 8000

CMD ["python","run.py","--input","data/sample_calls.jsonl","--mode","onnx","--batch-size","8"]
