# PaddleOCR-VL Multi-Page Document Post-Processing

Document-level post-processing for multi-page `PaddleOCR-VL-1.8` results: recovers global heading hierarchies, joins cross-page tables and paragraphs, repairs sparse table columns and formula delimiters, and renders a unified Markdown document.

## Usage in `PaddleOCR-VL-1.8`

Configured in `paddlex/configs/pipelines/PaddleOCR-VL-1.8.yaml`:

- `use_doc_postprocess: null` enables document post-processing on multi-page restructuring with table merging and title releveling enabled. VL-1.8 downloads the official bundle from BOS if the default cache has no usable bundle. It logs a warning and falls back to basic restructuring if the bundle is unavailable. Set `true` to require the bundle or `false` to disable the feature.
- `doc_postprocess_models_dir: null` — explicit bundle directory (overrides `$PADDLEX_DOC_POSTPROCESS_MODELS` / `$PADDLEOCR_DOC_POSTPROCESS_MODELS` / `~/.paddlex/doc_postprocess/models`, respecting `$PADDLE_PDX_CACHE_HOME`).
- `doc_postprocess_device: "cpu"` — `"cpu"` (default), `"auto"`, `"gpu"`, or `"gpu:<index>"`. Portable `.safetensors` tree bundles run purely on CPU (NumPy); CuPy GPU execution applies only to legacy `.joblib` bundles.

For an offline installation, download the [official bundle](https://paddle-model-ecology.bj.bcebos.com/paddlex/PaddleX3.0/doc_postprocess/PaddleOCR-VL-1.8-doc-postprocess-models.tar.gz) and extract it ahead of time. Set `PADDLEX_DOC_POSTPROCESS_MODELS` to the extracted directory that contains `bundle.json` and the seven model subdirectories. `DocPostprocessor.available()` and `models.check()` check the local directory.

```python
from paddlex import create_pipeline

pipeline = create_pipeline("PaddleOCR-VL-1.8")
pages = list(pipeline.predict("report.pdf"))
# Standard PaddleOCRVLResult (compatible with serving and DOCX export):
res = next(pipeline.restructure_pages(pages, concatenate_pages=True))
res.save_to_markdown("output")

# Direct DocPostprocessResult (includes timings and intermediate events):
doc = pipeline.postprocess_document(pages)
doc.save_to_markdown("output")
```

Standalone usage:

```python
from paddlex.inference.pipelines.paddleocr_vl.doc_postprocess import (
    DocPostprocessConfig,
    DocPostprocessor,
)

processor = DocPostprocessor(models_dir="/path/to/models", device="cpu")
doc = processor.process(pages)
```

## Portable Model Bundle (`.safetensors`) and Runtime Formats

Portable bundles use `.safetensors` + `.json` (pure-NumPy CPU tree evaluation) so no `pickle`/`joblib` deserialization or `lightgbm` runtime is required for inference.

For legacy `.joblib` bundles, `ModelStore` falls back to `joblib.load` (requiring the `doc-postprocess` optional extra).

## Architecture and Concurrency

A single `DocPostprocessor` instance serializes `process()` / `process_pages()` calls under an internal lock while `num_threads` parallelizes intra-document feature extraction. Create separate instances (or worker processes) for concurrent multi-document throughput.

- `config.py` — frozen `DocPostprocessConfig` dataclass for all pipeline thresholds and rule switches.
- `features.py` — multi-threaded grayscale conversion (libpng-exact) and Otsu-binarized typography/line measurements.
- `portable_trees.py` / `models.py` — safe `.safetensors` tree loading, pure-NumPy evaluator, and instance-scoped `ModelStore`.
- `pipeline.py` — `DocPostprocessor` orchestrator with request-local `ContextVar` scoping.
- `result.py` — `DocPostprocessResult` compatible with PaddleX Markdown/JSON output conventions.
- `engine/` — 5-stage document engine (`headings` -> `tables` -> `text` -> `graphic/layout cleanup` -> `render`).
