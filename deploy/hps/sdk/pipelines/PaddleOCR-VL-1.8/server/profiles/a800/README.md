# PaddleOCR-VL 1.8 A800 HPS profile

Use this profile for a GPU deployment on a single A800 with the VLM on the same
GPU. The SDK and HPS image should be built from the same PaddleX revision. The
preset applies its model configuration over the SDK's `split-layout` profile.
It runs one GPU layout detector with dynamic batching and 36 CPU layout parsing
instances that each accept one request at a time. The detector prefers batches
of four pages and caps the extra wait for batching at 20 ms.

1. Start the VLM using vLLM 0.33.0 and a compatible CUDA runtime. The included
   YAML uses 8 GiB of KV cache and enables HPS image processing parameters.
   Bind the VLM to loopback when using host networking.

   ```bash
   paddlex_genai_server --model_name PaddleOCR-VL-1.8-0.9B \
       --host 127.0.0.1 --port 8080 --backend vllm \
       --backend_config profiles/a800/vllm_config.yaml
   ```

2. In the SDK's `server/pipeline_config.yaml`, set the VLM endpoint.

   ```yaml
   SubModules:
     VLRecognition:
       genai_config:
         backend: vllm-server
         server_url: http://127.0.0.1:8080/v1
   ```

   Edit the existing `VLRecognition.genai_config` mapping so its other model
   settings are retained.

3. Start the GPU HPS container with `--shm-size=16g` for sustained single-page workloads.
   The 38 Triton Python instances initially reserve 100 MiB each, about
   3.7 GiB in total, and can grow in 10 MiB increments for larger payloads.
   Increase the shared memory allowance for larger inputs or outputs, and
   size host memory for the model processes in addition to their shared memory.

   From the SDK's `server` directory inside the container, run:

   ```bash
   PADDLEX_HPS_PROFILE=a800 bash server.sh
   ```

   The launcher defaults to four Paddle CPU threads per instance and sets
   `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` to one
   unless they are already set. Use `PADDLE_PDX_CPU_NUM_THREADS` to tune
   Paddle's CPU thread count.

For backlogged single-page requests, start at `--concurrency 54` with the SDK
batch client. The client returns the Markdown text and images.

```bash
python batch_client.py --images-dir /path/to/pages --output-dir /path/to/results \
    --url http://localhost:28880/layout-parsing --concurrency 54
```

Use a gateway that forwards `/layout-parsing` to this Triton server and replace
the example gateway address with your own.
