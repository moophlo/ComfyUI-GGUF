# Qwen-Image 2.1 on ROCm

This optional example pairs a Q4_K_M diffusion GGUF with the native Qwen3-VL INT8 text and vision encoder. It was tested with ComfyUI 0.46.4, PyTorch 2.9.1 on ROCm 7.2 and a Radeon RX 7900 XT with 20 GiB VRAM. The container had 10 GiB of host RAM available.

## Install

1. Install this fork as ComfyUI-GGUF. Use a single copy of that extension.
2. Copy `qwen21_lowmem.py` from this folder into ComfyUI's `custom_nodes` directory as a standalone file. It registers a dedicated loader only. Existing CLIP workflows keep their normal behavior.
3. Place the following weights in the corresponding model folders and restart ComfyUI.

| File | ComfyUI model directory |
| --- | --- |
| `qwen-image-2.1-step90000-Q4_K_M.gguf` | `models/unet` |
| `qwen3vl_8b_int8_convrot.safetensors` | `models/text_encoders` |
| `qwen_image_2.1_vae_bf16.safetensors` | `models/vae` |

## Try an edit

Open `workflow.json` in ComfyUI and select your own input image. The example changes a red teapot to cobalt blue. The API version is `workflow.api.json`. Set node 1 to an uploaded filename and edit the instruction in node 5. The reference resolution is a target pixel budget. The output follows the input aspect ratio, rounded to the model's grid.

The optional loader stages the large encoder tensors on HIP through 32 MiB chunks of host memory. Small tensors and quantization metadata stay on CPU during staging. The loader checks for 13 GiB of available GPU memory before starting as a conservative margin for this example. Higher resolutions and other workflows can require more memory. It only accepts the named encoder.

The encoder path uses ComfyUI internals and may require adjustment with other core versions. The diffusion file used separate gate and up projections. Fused variants and other encoder formats were not tested end to end.
