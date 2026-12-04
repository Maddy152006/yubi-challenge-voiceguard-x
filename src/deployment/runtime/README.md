# Runtime provenance and rebuild

The public image `blitzkreig2006/voiceguard-runtime@sha256:098a4463abb922c7fdf816fb18240eae87743ff52dfeb6a4b3a79a827103482d` is the tested Linux AMD64 runtime. It includes the Python base pinned by digest, exact Linux package versions, ONNX graph, tokenizer and notices. Application code is copied separately by the root Dockerfile. No credentials or developer caches are required for the evaluator.

To rebuild the runtime from its retained definition, obtain the exact model and tokenizer from the published artifact:

```sh
docker create --name vg-runtime-assets blitzkreig2006/voiceguard-runtime@sha256:098a4463abb922c7fdf816fb18240eae87743ff52dfeb6a4b3a79a827103482d
docker cp vg-runtime-assets:/opt/voiceguard/model src/deployment/runtime/model
docker cp vg-runtime-assets:/opt/voiceguard/tokenizer src/deployment/runtime/tokenizer
docker rm vg-runtime-assets
docker build --platform linux/amd64 -t voiceguard-runtime:rebuild src/deployment/runtime
```

Use initially absent model/tokenizer directories. Verify the ONNX SHA256 against `tests/results/model_manifest.json`. These directories are excluded from Git. Rebuilding may not reproduce the same image digest due to metadata and timestamps. The original model is `cross-encoder/nli-deberta-v3-xsmall`; the cached revision was resolved after historical export. The retained export script can generate a new graph, but exact original revision and byte-identical independent export are not proven. See `licenses/` for attribution and license material. Verify applicable upstream notices before redistribution.
