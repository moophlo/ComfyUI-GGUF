"""Optional ComfyUI loader for the Qwen-Image 2.1 INT8 vision encoder on ROCm."""
import torch
import comfy.model_management as mm
import comfy.sd
import comfy.utils
import folder_paths

ENCODER = "qwen3vl_8b_int8_convrot.safetensors"


def stage_weights(state_dict, device):
    # Copy through a bounded host buffer. Keep quantization metadata on CPU.
    for key in tuple(state_dict):
        source = state_dict[key]
        if source.nbytes < 256 * 1024 or key.endswith(".comfy_quant"):
            continue
        if not source.is_contiguous():
            raise ValueError(f"Expected contiguous encoder tensor {key}")
        target = torch.empty_like(source, device=device)
        flat = source.view(-1)
        span = 32 * 1024**2 // source.element_size()
        for start in range(0, flat.numel(), span):
            mm.throw_exception_if_processing_interrupted()
            chunk = flat[start:start + span].clone()
            target.view(-1)[start:start + span].copy_(chunk, non_blocking=False)
            del chunk
        state_dict[key] = target


class Qwen21CLIPLoaderROCm:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clip_name": ([ENCODER],)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load_clip"
    CATEGORY = "loaders/Qwen"

    def load_clip(self, clip_name):
        if clip_name != ENCODER:
            raise ValueError(f"Expected {ENCODER}")
        path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
        device = mm.get_torch_device()
        if device.type != "cuda" or not torch.version.hip:
            raise RuntimeError("This loader requires an AMD GPU with ROCm.")
        if mm.get_free_memory(device) < 13 * 1024**3:
            raise RuntimeError("Free at least 13 GiB of VRAM before loading Qwen3-VL.")
        sd, metadata = comfy.utils.load_torch_file(path, safe_load=True, return_metadata=True)
        sd, metadata = comfy.utils.convert_old_quants(sd, model_prefix="", metadata=metadata)
        stage_weights(sd, device)
        token_data = {k: v for k, v in (metadata or {}).items() if k.endswith("_tokenizer_json")}
        clip = comfy.sd.load_text_encoder_state_dicts(
            [sd], embedding_directory=folder_paths.get_folder_paths("embeddings"),
            clip_type=comfy.sd.CLIPType.QWEN_IMAGE,
            model_options={"initial_device": device, "load_device": device},
            tokenizer_data=token_data,
        )
        return (clip,)


NODE_CLASS_MAPPINGS = {"Qwen21CLIPLoaderROCm": Qwen21CLIPLoaderROCm}
NODE_DISPLAY_NAME_MAPPINGS = {"Qwen21CLIPLoaderROCm": "Qwen Image 2.1 - Qwen3-VL INT8 (ROCm, low RAM)"}
