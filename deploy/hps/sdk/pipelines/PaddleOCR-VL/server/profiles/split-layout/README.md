# PaddleOCR-VL HPS split layout profile

The `split-layout` profile uses Triton Python backend BLS to batch page layout
detection on a GPU. CPU instances send recognition work to a remote VLM and
return each single-page request as it finishes. It is available in the
PaddleOCR-VL SDK and the mapped 1.5, 1.6, and 1.8 SDKs.

Use a GPU HPS image with Python backend BLS support and an SDK built from the
same PaddleX revision. Configure a supported remote VLM backend and its URL
under `SubModules.VLRecognition` in `server/pipeline_config.yaml`. For example,
the following settings connect to an existing vLLM server.

```yaml
SubModules:
  VLRecognition:
    genai_config:
      backend: vllm-server
      server_url: http://127.0.0.1:8080/v1
```

Keep the other recognition model settings in the existing mapping. You can
also set `engine: genai_client` and put the backend and URL in `engine_config`.
From the SDK's `server` directory in the GPU HPS container, run:

```bash
PADDLEX_HPS_PROFILE=split-layout bash server.sh
```

The starting configuration uses four CPU orchestration instances with one
request per instance and one GPU layout detector. Triton schedules up to
eight pages at a time with a five millisecond batching delay. The layout
predictor uses the engine and batch size from the pipeline configuration.
Tune the instance counts, GPU placement, preferred batches, and batching delay
in `profiles/split-layout/model_repo/*/config.pbtxt`. Set
`PADDLE_PDX_CPU_NUM_THREADS` to adjust the CPU threads per instance.
The launcher defaults `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and
`MKL_NUM_THREADS` to one when these variables are unset.

The PaddleOCR-VL 1.8 SDK also includes the `a800` preset. It uses the same
models and applies its tuned instance and batching configuration over this
profile.
