---
comments: true
---

# Text Image Unwarping Module Tutorial

## I. Overview

The text image unwarping module corrects page curvature, skew, and perspective distortion before text recognition. It offers two independent models, `UVDoc` and `CzurDoc-Dewarp`. Use `model_name` to select the model and `engine` to select the inference engine.

## II. Supported Model List

> Inference times exclude preprocessing and postprocessing. A dash (`-`) indicates that no benchmark result is available.

<table>
<thead>
<tr>
<th>Model</th><th>Model Download Link</th>
<th>CER</th>
<th>GPU Inference Time (ms)<br/>[Normal Mode / High-Performance Mode]</th>
<th>CPU Inference Time (ms)<br/>[Normal Mode / High-Performance Mode]</th>
<th>Model Storage Size (MB)</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td>UVDoc</td>
<td><a href="https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0/UVDoc_infer.tar">Inference Model</a>/<a href="https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/UVDoc_pretrained.pdparams">Training Model</a></td>
<td>0.179</td>
<td>19.05 / 19.05</td>
<td>- / 869.82</td>
<td>30.3</td>
<td>High-accuracy text image rectification model</td>
</tr>
<tr>
<td>CzurDoc-Dewarp</td>
<td><a href="https://huggingface.co/CZUR-Research/czur_doc_dewarp/tree/main">Static graph model</a> / <a href="https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/model.safetensors">Dynamic graph weights</a></td>
<td>-</td>
<td>- / -</td>
<td>- / -</td>
<td>99.4 (static graph) / 99.0 (dynamic graph)</td>
<td>Flattens curved book pages and other cropped documents. Preserves the input dimensions and fills out-of-bounds areas with white.</td>
</tr>
</tbody>
</table>

<strong>UVDoc Test Environment</strong>

  <ul>
      <li><b>Performance Test Environment</b>
          <ul>
          <li><strong>Test Dataset：</strong>
          <a href="https://www3.cs.stonybrook.edu/~cvl/docunet.html">DocUNet benchmark</a> dataset.</li>
              <li><strong>Hardware Configuration:</strong>
                  <ul>
                      <li>GPU: NVIDIA Tesla T4</li>
                      <li>CPU: Intel Xeon Gold 6271C @ 2.60GHz</li>
                  </ul>
              </li>
              <li><strong>Software Environment:</strong>
                  <ul>
                      <li>Ubuntu 20.04 / CUDA 11.8 / cuDNN 8.9 / TensorRT 8.6.1.6</li>
                      <li>paddlepaddle 3.0.0 / paddlex 3.0.3</li>
                  </ul>
              </li>
          </ul>
      </li>
      <li><b>Inference Mode Description</b></li>
  </ul>

<table border="1">
    <thead>
        <tr>
            <th>Mode</th>
            <th>GPU Configuration </th>
            <th>CPU Configuration </th>
            <th>Acceleration Technology Combination</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td>Normal Mode</td>
            <td>FP32 Precision / No TRT Acceleration</td>
            <td>FP32 Precision / 8 Threads</td>
            <td>PaddleInference</td>
        </tr>
        <tr>
            <td>High-Performance Mode</td>
            <td>Optimal combination of pre-selected precision types and acceleration strategies</td>
            <td>FP32 Precision / 8 Threads</td>
            <td>Pre-selected optimal backend (Paddle/OpenVINO/TRT, etc.)</td>
        </tr>
    </tbody>
</table>

## III. Quick Integration

Follow the [PaddleX Local Installation Guide](../../../installation/installation.en.md) and save the [sample image](https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/doc_test.jpg) as `doc_test.jpg`. You can run either example independently.

### UVDoc

PaddleX downloads the `UVDoc` model files automatically. It checks Hugging Face first by default. Set the `PADDLE_PDX_MODEL_SOURCE` environment variable to `huggingface`, `aistudio`, `bos`, or `modelscope` to choose a preferred source.

```python
from paddlex import create_model

model = create_model(model_name="UVDoc")
for res in model.predict("doc_test.jpg", batch_size=1):
    res.print()
    res.save_to_img(save_path="./output/UVDoc.png")
```

### CzurDoc-Dewarp

`CzurDoc-Dewarp` flattens pages without automatic cropping or appearance enhancement. If the photo includes background around the page, crop it to the page boundaries first.

On first use, PaddleX downloads the files for the selected engine from [CZUR-Research/czur_doc_dewarp](https://huggingface.co/CZUR-Research/czur_doc_dewarp) on Hugging Face. Later runs reuse the cache. PaddleX uses the static graph by default.

```python
from paddlex import create_model

model = create_model(model_name="CzurDoc-Dewarp")
for res in model.predict("doc_test.jpg", batch_size=1):
    res.print()
    res.save_to_img(save_path="./output/CzurDoc-Dewarp.png")
```

For dynamic graph inference, install `safetensors` and set `engine="paddle_dynamic"` in `create_model()`. PaddleX caches the static graph in `~/.paddlex/official_models/CzurDoc-Dewarp` and the dynamic weights in `~/.paddlex/official_models/CzurDoc-Dewarp_safetensors`. Set `PADDLE_PDX_CACHE_HOME` to change the cache root.

For offline deployment, click the filenames in the table and save the files for your engine in the same directory.

| Inference engine | Required files |
| --- | --- |
| Paddle static graph (`paddle_static`) | [`inference.yml`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/inference.yml), [`inference.json`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/inference.json), [`inference.pdiparams`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/inference.pdiparams) |
| Paddle dynamic graph (`paddle_dynamic`) | [`inference.yml`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/inference.yml), [`model.safetensors`](https://huggingface.co/CZUR-Research/czur_doc_dewarp/resolve/main/model.safetensors) |

You can also run the Hugging Face CLI command for your chosen engine.

```bash
# Paddle static graph
hf download CZUR-Research/czur_doc_dewarp inference.yml inference.json inference.pdiparams \
    --local-dir output/CzurDoc-Dewarp

# Paddle dynamic graph
hf download CZUR-Research/czur_doc_dewarp inference.yml model.safetensors \
    --local-dir output/CzurDoc-Dewarp
```

Set `model_dir="output/CzurDoc-Dewarp"` in `create_model()` to load the local files. When both formats are present, PaddleX selects the static graph by default.

### Inference Results

Both models return the same fields. For the sample image, `res.print()` displays the following output.

```text
{'res': {'input_path': 'doc_test.jpg', 'page_index': None, 'doctr_img': '...'}}
```

- `input_path` is the path to the input image.
- `page_index` is the page index. It is `None` for a single image.
- `res["doctr_img"]` contains the rectified RGB image. The printed result uses `...` to omit the pixel data. Call `res.save_to_img()` to save the image or `res.save_to_json()` to save the prediction as JSON.

The following image shows the `UVDoc` result for the sample input.

<img src="https://raw.githubusercontent.com/cuicheng01/PaddleX_doc_images/refs/heads/main/images/modules/image_unwarp/doc_test_res.jpg">

### API Reference

Use the following parameters to configure the model in `create_model()`.

<table>
<thead>
<tr>
<th>Parameter</th>
<th>Parameter Description</th>
<th>Parameter Type</th>
<th>Options</th>
<th>Default Value</th>
</tr>
</thead>
<tr>
<td><code>model_name</code></td>
<td>Model name (required)</td>
<td><code>str</code></td>
<td><code>UVDoc</code>, <code>CzurDoc-Dewarp</code></td>
<td>None</td>
</tr>
<tr>
<td><code>model_dir</code></td>
<td>Model directory</td>
<td><code>str | None</code></td>
<td>Omit to download and cache the selected model automatically. For local models, specify the directory containing <code>inference.yml</code> and the files for the selected engine.</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>device</code></td>
<td>The device used for model inference</td>
<td><code>str | None</code></td>
<td>For example, <code>gpu:0</code> or <code>cpu</code>. If omitted, the inference engine selects the device.</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>use_hpip</code></td>
<td>Enable the high-performance inference plugin (<code>UVDoc</code> only)</td>
<td><code>bool</code></td>
<td>None</td>
<td><code>False</code></td>
</tr>
<tr>
<td><code>hpi_config</code></td>
<td>High-performance inference configuration</td>
<td><code>dict</code> | <code>None</code></td>
<td>None</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>engine</code></td>
<td>Inference engine</td>
<td><code>str | None</code></td>
<td>Both models support <code>paddle</code> (automatic selection), <code>paddle_static</code>, and <code>paddle_dynamic</code>. <code>UVDoc</code> also supports <code>hpi</code>, <code>onnxruntime</code>, and <code>transformers</code>.</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>engine_config</code></td>
<td>Inference engine configuration</td>
<td><code>dict | None</code></td>
<td>Different engines support different fields, please refer to <a href="../../instructions/model_python_API.en.md#4-inference-engine-and-configuration">Inference Engine and Configuration</a>.</td>
<td><code>None</code></td>
</tr>
<tr>
<td><code>pp_option</code></td>
<td>Used for changing runtime mode and other configuration items</td>
<td><code>PaddlePredictorOption</code></td>
<td>For detailed inference configuration, please refer to <a href="../../instructions/model_python_API.en.md#5-compatibility-configuration-paddlepredictoroption">Compatible Configuration (PaddlePredictorOption)</a>.</td>
<td><code>None</code></td>
</tr>
</table>

To select the unwarping model in the document preprocessing pipeline, set `model_name` and `model_dir` under `SubModules.DocUnwarping`.

* The `predict()` method of the image correction model is called for inference prediction. The parameters of the `predict()` method are `input` and `batch_size`, with specific explanations as follows:

<table>
<thead>
<tr>
<th>Parameter</th>
<th>Parameter Description</th>
<th>Parameter Type</th>
<th>Options</th>
<th>Default Value</th>
</tr>
</thead>
<tr>
<td><code>input</code></td>
<td>Data to be predicted, supporting multiple input types</td>
<td><code>Python Var</code>/<code>str</code>/<code>dict</code>/<code>list</code></td>
<td>
<ul>
  <li><b>Python variable</b>, such as a <code>numpy.ndarray</code> image. For <code>CzurDoc-Dewarp</code>, supply a BGR <code>uint8</code> array.</li>
  <li><b>File path</b>, such as the local path of an image file: <code>/root/data/img.jpg</code></li>
  <li><b>URL link</b>, such as the network URL of an image file: <a href="https://paddle-model-ecology.bj.bcebos.com/paddlex/imgs/demo_image/general_ocr_rec_001.png">Example</a></li>
  <li><b>List</b>, the elements of the list should be of the above-mentioned data types, such as <code>[numpy.ndarray, numpy.ndarray]</code>, <code>[\"/root/data/img1.jpg\", \"/root/data/img2.jpg\"]</code>, <code>[\"/root/data1\", \"/root/data2\"]</code></li>
</ul>
</td>
<td>None</td>
</tr>
<tr>
<td><code>batch_size</code></td>
<td>Batch size</td>
<td><code>int</code></td>
<td>Any integer</td>
<td>1</td>
</tr>
</table>

* The prediction results are processed, with each sample's prediction result being of type `dict`, and supporting operations such as printing, saving as an image, and saving as a `json` file:

<table>
<thead>
<tr>
<th>Method</th>
<th>Method Description</th>
<th>Parameter</th>
<th>Parameter Type</th>
<th>Parameter Description</th>
<th>Default Value</th>
</tr>
</thead>
<tr>
<td rowspan="3"><code>print()</code></td>
<td rowspan="3">Print the result to the terminal</td>
<td><code>format_json</code></td>
<td><code>bool</code></td>
<td>Whether to format the output content using <code>JSON</code> indentation</td>
<td><code>True</code></td>
</tr>
<tr>
<td><code>indent</code></td>
<td><code>int</code></td>
<td>Specify the indentation level to beautify the output <code>JSON</code> data, making it more readable. This is only effective when <code>format_json</code> is <code>True</code></td>
<td>4</td>
</tr>
<tr>
<td><code>ensure_ascii</code></td>
<td><code>bool</code></td>
<td>Control whether non-<code>ASCII</code> characters are escaped to <code>Unicode</code>. When set to <code>True</code>, all non-<code>ASCII</code> characters will be escaped; <code>False</code> retains the original characters. This is only effective when <code>format_json</code> is <code>True</code></td>
<td><code>False</code></td>
</tr>
<tr>
<td rowspan="3"><code>save_to_json()</code></td>
<td rowspan="3">Save the result as a JSON file</td>
<td><code>save_path</code></td>
<td><code>str</code></td>
<td>The file path for saving. When it is a directory, the saved file name will match the input file name</td>
<td>None</td>
</tr>
<tr>
<td><code>indent</code></td>
<td><code>int</code></td>
<td>Specify the indentation level to beautify the output <code>JSON</code> data, making it more readable. This is only effective when <code>format_json</code> is <code>True</code></td>
<td>4</td>
</tr>
<tr>
<td><code>ensure_ascii</code></td>
<td><code>bool</code></td>
<td>Control whether non-<code>ASCII</code> characters are escaped to <code>Unicode</code>. When set to <code>True</code>, all non-<code>ASCII</code> characters will be escaped; <code>False</code> retains the original characters. This is only effective when <code>format_json</code> is <code>True</code></td>
<td><code>False</code></td>
</tr>
<tr>
<td><code>save_to_img()</code></td>
<td>Save the result as an image file</td>
<td><code>save_path</code></td>
<td><code>str</code></td>
<td>The file path for saving. When it is a directory, the saved file name will match the input file name</td>
<td>None</td>
</tr>
</table>

* Additionally, it also supports obtaining visualized images with results and prediction results through attributes, as follows:

<table>
<thead>
<tr>
<th>Attribute</th>
<th>Attribute Description</th>
</tr>
</thead>
<tr>
<td rowspan="1"><code>json</code></td>
<td rowspan="1">Get the prediction result in <code>json</code> format</td>
</tr>
<tr>
<td rowspan="1"><code>img</code></td>
<td rowspan="1">Get the visualized image in <code>dict</code> format</td>
</tr>
</table>

For more information on using PaddleX's single-model inference API, refer to the [PaddleX Single Model Python Script Usage Instructions](../../instructions/model_python_API.en.md).

## IV. Custom Development

The current module temporarily does not support fine-tuning training and only supports inference integration. Fine-tuning training for this module is planned to be supported in the future.

For `UVDoc`, see the [PaddleX High-Performance Inference Guide](../../../pipeline_deploy/high_performance_inference.en.md) to enable the high-performance inference plugin.
