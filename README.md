# ComfyUI-GLM-Image

Native ComfyUI DynamicVRAM custom nodes for **[zai-org/GLM-Image](https://huggingface.co/zai-org/GLM-Image)** and **[SUSSYEATING/GLM-Image-ConvRot](https://huggingface.co/SUSSYEATING/GLM-Image-ConvRot)** — supporting **ConvRot (`INT8`, `INT6`, `INT4`)** and **BF16** with zero manual VRAM offload toggles.

---

## Supported Hugging Face Models

| Model | Precision | Hugging Face Repo |
| :--- | :--- | :--- |
| **GLM-Image ConvRot** | `INT8` (18.10 GB) / `INT6` (15.10 GB) / `INT4` (11.10 GB) | [SUSSYEATING/GLM-Image-ConvRot](https://huggingface.co/SUSSYEATING/GLM-Image-ConvRot) |
| **GLM-Image (Base)** | `BF16` (~34 GB) | [zai-org/GLM-Image](https://huggingface.co/zai-org/GLM-Image) |

Browse all ConvRot models on [huggingface.co/SUSSYEATING](https://huggingface.co/SUSSYEATING).

---

## Nodes (`GLM-Image` Category)

| Node | Display Name | Capabilities |
| :--- | :--- | :--- |
| `GLMImageModelLoader` | **GLM-Image Model Loader (ConvRot)** | Loads ConvRot `INT8`/`INT6`/`INT4` or `BF16` DiT + VLM via native ComfyUI DynamicVRAM (`CoreModelPatcher` / `ModelPatcherDynamic`) |
| `GLMImageTextToImage` | **GLM-Image Text to Image** | Photorealistic T2I, bilingual EN/ZH posters, and dense typography/infographics (`512–2048px`, mult of 32) |
| `GLMImageEdit` | **GLM-Image Image Edit (I2I)** | Single-image and multi-image instruction editing with `use_original_size` toggle (ON by default) |
| `GLMImageMultiReference` | **GLM-Image Multi-Subject / Style Transfer** | Multi-reference synthesis (`image_1..6` + `extra_images`) for identity preservation and style transfer |
| `GLMImageGenerate` | **GLM-Image Generate (All-in-One)** | Universal T2I / I2I / Multi-Reference node |
| `GLMImagePriorGenerate` | **GLM-Image AR Prior Only (VLM)** | Runs only the 9B AR VLM stage and outputs reusable `GLM_PRIOR_TOKENS` for fast DiT sweeps |
| `GLMImageReferenceStack` | **GLM-Image Reference Stack** | Chainable up to 6 reference images per node |

---

## Installation

### Option 1: ComfyUI Manager / ComfyUI Registry
Search for **ComfyUI GLM-Image** in ComfyUI Manager, or run:
```bash
comfy node install comfyui-glm-image
```

### Option 2: Manual Git Clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/SUSSYEATING/ComfyUI-GLM-Image.git
pip install -r ComfyUI-GLM-Image/requirements.txt
```

### Model Placement
1. Place your chosen ConvRot `.safetensors` pair (`glm-image-transformer-<tier>-convrot.safetensors` and `glm-image-vlm-<tier>-convrot.safetensors`) inside `ComfyUI/models/glm_image/`.
2. On first run, only the lightweight support files (~1.68 GB: ByT5 encoder, VAE, tokenizer, configs) are downloaded from `zai-org/GLM-Image` (skipping the 34 GB BF16 weights) and reused offline afterward.
3. Restart ComfyUI.

---

## Example Workflows

Drag any image below into ComfyUI to load the workflow, or download the JSON directly. Also available in ComfyUI's **Templates** browser after installing the node pack.

<table>
<tr>
<td align="center"><img src="example_workflows/glm_image_t2i.png" width="200" alt="Text to Image"><br><b>Text to Image</b><br><a href="example_workflows/glm_image_t2i.json">JSON</a> · <a href="example_workflows/glm_image_t2i.png">PNG</a></td>
<td align="center"><img src="example_workflows/glm_image_edit.png" width="200" alt="Image Edit"><br><b>Image Edit</b><br><a href="example_workflows/glm_image_edit.json">JSON</a> · <a href="example_workflows/glm_image_edit.png">PNG</a></td>
</tr>
</table>

---

## License

MIT License (see [`LICENSE`](./LICENSE) and [`NOTICE`](./NOTICE)).
