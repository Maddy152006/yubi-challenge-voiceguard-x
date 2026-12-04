$ErrorActionPreference = "Stop"
$env:HF_HOME = "D:\huggingface_cache"
$env:VG_ONNX_MODEL = "D:\voiceguard_models\deberta_nli.onnx"
if (-not (Test-Path $env:VG_ONNX_MODEL)) { throw "Existing ONNX model not found at $env:VG_ONNX_MODEL" }
$env:VG_MODEL_REVISION = (python -c "from huggingface_hub import snapshot_download; from pathlib import Path; print(Path(snapshot_download('cross-encoder/nli-deberta-v3-xsmall',local_files_only=True)).name)")
if ($LASTEXITCODE -ne 0 -or $env:VG_MODEL_REVISION -notmatch '^[0-9a-f]{40}$') { throw "Could not resolve cached model revision" }
python -c "from transformers import AutoTokenizer; import os; t=AutoTokenizer.from_pretrained('cross-encoder/nli-deberta-v3-xsmall',revision=os.environ['VG_MODEL_REVISION'],local_files_only=True); assert t.is_fast; print('Tokenizer verified')"
if ($LASTEXITCODE -ne 0) { throw "Cached tokenizer verification failed" }
$sha = (Get-FileHash $env:VG_ONNX_MODEL -Algorithm SHA256).Hash.ToLower()
$manifest = [ordered]@{ model = "cross-encoder/nli-deberta-v3-xsmall"; cached_revision = $env:VG_MODEL_REVISION; onnx_sha256 = $sha; provenance = "Existing local export; cached revision resolved after export." }
$manifest | ConvertTo-Json | Set-Content -Encoding ascii "tests/results/model_manifest.json"
Write-Host "ONNX ready in this PowerShell session. Revision: $env:VG_MODEL_REVISION"
