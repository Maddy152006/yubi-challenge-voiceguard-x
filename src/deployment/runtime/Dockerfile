FROM python@sha256:ad48727987b259854d52241fac3bc633574364867b8e20aec305e6e7f4028b26

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV HF_HUB_OFFLINE=1
ENV TRANSFORMERS_OFFLINE=1
ENV VG_ONNX_MODEL=/opt/voiceguard/model/deberta_nli.onnx
ENV VG_TOKENIZER=/opt/voiceguard/tokenizer
ENV VG_DATABASE=/app/data/voiceguard.db

WORKDIR /app

COPY requirements.lock.txt /opt/voiceguard/requirements.lock.txt

RUN python -m pip install --timeout 120 --retries 10 --no-cache-dir --only-binary=:all: --no-deps -r /opt/voiceguard/requirements.lock.txt && python -m pip check

COPY model/ /opt/voiceguard/model/
COPY tokenizer/ /opt/voiceguard/tokenizer/
COPY licenses/ /opt/voiceguard/licenses/

RUN mkdir -p /app/data && useradd --create-home --uid 10001 voiceguard && chown -R voiceguard:voiceguard /app/data

USER voiceguard

EXPOSE 8000
