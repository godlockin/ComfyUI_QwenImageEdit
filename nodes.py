import os
from typing import Any, Dict, Tuple, Optional, List

import torch
from PIL import Image
import gc

try:
    from diffusers import QwenImageEditPipeline
except Exception:
    QwenImageEditPipeline = None

from .utils import (
    tensor_to_pil, pil_to_tensor, 
    prepare_generation_params, 
    format_error_message,
    validate_gpu_memory,
    split_prompts,
)


class QwenImageEditModelLoader:
    """
    Load Qwen-Image-Edit Diffusers Pipeline
    """

    # Global cache for loaded pipelines 
    _model_cache = {}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pretrained_model_name_or_path": ("STRING", {"default": "Qwen/Qwen-Image-Edit"}),
                "device": ("STRING", {"default": "auto", "choices": ["auto", "cuda", "cpu"]}),
                "dtype": ("STRING", {"default": "bfloat16", "choices": ["float16", "bfloat16", "float32"]}),
                "enable_sequential_cpu_offload": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "local_files_only": ("BOOLEAN", {"default": False}),
                "variant": ("STRING", {"default": ""}),
                "revision": ("STRING", {"default": "main"}),
                "enable_attention_slicing": ("BOOLEAN", {"default": False}),
                "enable_vae_slicing": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("QWEN_IMAGE_EDIT_PIPELINE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load"
    CATEGORY = "Qwen/Image Edit"

    def load(self, pretrained_model_name_or_path: str, device: str, dtype: str, 
             enable_sequential_cpu_offload: bool, local_files_only: bool = False,
             variant: str = "", revision: str = "main",
             enable_attention_slicing: bool = False,
             enable_vae_slicing: bool = False):
        
        if QwenImageEditPipeline is None:
            raise RuntimeError("diffusers.QwenImageEditPipeline not available. Please install diffusers >= 0.27.0")

        # Auto device selection based on CUDA availability and memory
        if device == "auto":
            if torch.cuda.is_available():
                gpu_ok, gpu_msg = validate_gpu_memory()
                device = "cuda" if gpu_ok else "cpu"
                print(f"Auto-selected device: {device} ({gpu_msg})")
            else:
                device = "cpu"
                print("CUDA not available, using CPU")

        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32
        }[dtype]

        # Check cache key
        cache_key = f"{pretrained_model_name_or_path}_{device}_{dtype}_{variant}_{revision}_attn{int(enable_attention_slicing)}_vae{int(enable_vae_slicing)}_off{int(enable_sequential_cpu_offload)}"
        if cache_key in self._model_cache:
            print(f"Using cached model: {cache_key}")
            return (self._model_cache[cache_key],)

        try:
            # Prepare loading kwargs
            load_kwargs = {
                "pretrained_model_name_or_path": pretrained_model_name_or_path,
                "torch_dtype": torch_dtype,
                "local_files_only": local_files_only,
                "revision": revision,
            }
            
            if variant:
                load_kwargs["variant"] = variant

            print(f"Loading Qwen-Image-Edit model: {pretrained_model_name_or_path}")
            print(f"Device: {device}, Dtype: {dtype}, Offload: {enable_sequential_cpu_offload}, AttnSlicing: {enable_attention_slicing}, VAESlicing: {enable_vae_slicing}")

            pipe = QwenImageEditPipeline.from_pretrained(**load_kwargs)
            
            # Move to device
            if device:
                pipe = pipe.to(device)
            
            # Enable CPU offload for VRAM optimization
            if enable_sequential_cpu_offload and device.startswith("cuda"):
                try:
                    pipe.enable_sequential_cpu_offload()
                    print("Sequential CPU offload enabled")
                except Exception as e:
                    print(f"Warning: Could not enable CPU offload: {e}")

            # Enable attention/vae slicing if requested
            if enable_attention_slicing:
                try:
                    pipe.enable_attention_slicing()
                    print("Attention slicing enabled")
                except Exception as e:
                    print(f"Warning: Could not enable attention slicing: {e}")
            if enable_vae_slicing:
                try:
                    # Prefer vae slicing as requested by user
                    pipe.enable_vae_slicing()
                    print("VAE slicing enabled")
                except Exception as e:
                    print(f"Warning: Could not enable VAE slicing: {e}")

            # Cache the loaded model
            self._model_cache[cache_key] = pipe
            
            return (pipe,)

        except Exception as e:
            error_msg = format_error_message(e, context="Model Loading")
            if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
                error_msg += "\nTry using CPU device or enable CPU offload for large models."
            raise RuntimeError(error_msg)


class QwenImageEditParams:
    """Parameter aggregator for Qwen Image Edit."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "true_cfg_scale": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "negative_prompt": ("STRING", {"default": " ", "multiline": True}),
                "num_inference_steps": ("INT", {"default": 50, "min": 1, "max": 200, "step": 1}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**31-1, "step": 1}),
            },
            "optional": {
                "guidance_scale": ("FLOAT", {"default": 7.5, "min": 0.0, "max": 30.0, "step": 0.1}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            }
        }

    RETURN_TYPES = ("QWEN_IMAGE_EDIT_PARAMS",)
    RETURN_NAMES = ("params",)
    FUNCTION = "build"
    CATEGORY = "Qwen/Image Edit"

    def build(self, true_cfg_scale: float, negative_prompt: str, num_inference_steps: int, seed: int,
              guidance_scale: float = 7.5, strength: float = 1.0):
        try:
            # Validate and clamp required parameters
            true_cfg_scale = max(0.0, min(20.0, float(true_cfg_scale)))
            num_inference_steps = max(1, min(200, int(num_inference_steps)))
            seed = max(0, min(2**31-1, int(seed)))
            
            # Validate and clamp optional parameters
            guidance_scale = max(0.0, min(30.0, float(guidance_scale)))
            strength = max(0.0, min(1.0, float(strength)))
            
            # Sanitize negative prompt (ensure it's a string)
            if not isinstance(negative_prompt, str):
                negative_prompt = str(negative_prompt) if negative_prompt is not None else " "
            
            # Build parameter dictionary
            params = {
                "true_cfg_scale": true_cfg_scale,
                "negative_prompt": negative_prompt,
                "num_inference_steps": num_inference_steps,
                "seed": seed,
                "guidance_scale": guidance_scale,
                "strength": strength,
            }
            
            print(f"QwenImageEditParams built: cfg={true_cfg_scale}, steps={num_inference_steps}, seed={seed}")
            return (params,)
            
        except Exception as e:
            error_msg = format_error_message(e, context="Parameter Validation")
            raise ValueError(f"Invalid parameters: {error_msg}")


class QwenImageEditNode:
    """
    Execute Qwen Image Edit pipeline on an input image.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {"default": "Change the rabbit's color to purple, with a flash light background.", "multiline": True}),
                "pipeline": ("QWEN_IMAGE_EDIT_PIPELINE",),
            },
            "optional": {
                "params": ("QWEN_IMAGE_EDIT_PARAMS",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "edit"
    CATEGORY = "Qwen/Image Edit"

    def edit(self, image, prompt: str, pipeline, params: Optional[Dict[str, Any]] = None):
        if pipeline is None:
            raise RuntimeError("Pipeline is not loaded. Please connect QwenImageEditModelLoader.")

        # Merge/validate params
        params = prepare_generation_params(params)

        try:
            pil_image = tensor_to_pil(image)
        except Exception as e:
            raise RuntimeError(format_error_message(e, context="Convert tensor to PIL"))

        gen = torch.manual_seed(int(params.get("seed", 0)))

        inputs = {
            "image": pil_image,
            "prompt": prompt,
            "generator": gen,
            "true_cfg_scale": float(params.get("true_cfg_scale", 4.0)),
            "negative_prompt": params.get("negative_prompt", " "),
            "num_inference_steps": int(params.get("num_inference_steps", 50)),
        }

        # Add optional parameters if they exist
        if "guidance_scale" in params:
            inputs["guidance_scale"] = float(params["guidance_scale"])
        if "strength" in params:
            inputs["strength"] = float(params["strength"])

        try:
            with torch.inference_mode():
                output = pipeline(**inputs)
                output_image = output.images[0]
        except Exception as e:
            raise RuntimeError(format_error_message(e, context="Pipeline inference"))

        try:
            out_tensor = pil_to_tensor(output_image)
        except Exception as e:
            raise RuntimeError(format_error_message(e, context="Convert PIL to tensor"))
        return (out_tensor,)


class QwenImageEditPromptEnhancer:
    """Simple prompt enhancer and templates for editing types."""

    TEMPLATES = {
        "appearance_add": "Add {object} to the scene while keeping other regions unchanged.",
        "appearance_remove": "Remove {object} from the scene without affecting other regions.",
        "text_edit": "Modify the text '{text}' to '{new_text}' while preserving the original font, size, and style.",
        "style_transfer": "Transform the image into {style} artistic style while maintaining subject identity.",
        "semantic_rotate": "Rotate the main object by {angle} degrees while keeping semantic consistency.",
        "color_change": "Change the {object} color to {color} while maintaining the original shape and texture.",
        "background_replace": "Replace the background with {background} while keeping the main subject intact.",
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "base_prompt": ("STRING", {"default": "", "multiline": True}),
                "template": ("STRING", {"default": "appearance_add", "choices": list(cls.TEMPLATES.keys())}),
            },
            "optional": {
                "object": ("STRING", {"default": "a small signboard"}),
                "text": ("STRING", {"default": "hello"}),
                "new_text": ("STRING", {"default": "world"}),
                "style": ("STRING", {"default": "Studio Ghibli"}),
                "angle": ("INT", {"default": 90, "min": -180, "max": 180, "step": 1}),
                "color": ("STRING", {"default": "purple"}),
                "background": ("STRING", {"default": "a modern office"}),
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("enhanced_prompt",)
    FUNCTION = "enhance"
    CATEGORY = "Qwen/Image Edit"

    def enhance(self, base_prompt: str, template: str, **kwargs):
        tpl = self.TEMPLATES.get(template, "{base}")
        try:
            addon = tpl.format(**kwargs)
        except Exception:
            addon = tpl
        prompt = (base_prompt + ("\n" if base_prompt else "") + addon).strip()
        return (prompt,)


class QwenImageEditBatch:
    """Batch processing node for multiple images."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),  # expects a batch BCHW
                "prompts": ("STRING", {"multiline": True}),  # one prompt per line or single prompt for all
                "pipeline": ("QWEN_IMAGE_EDIT_PIPELINE",),
            },
            "optional": {
                "params": ("QWEN_IMAGE_EDIT_PARAMS",),
                "progress_callback": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "Qwen/Image Edit"

    def run(self, images, prompts: str, pipeline, params: Optional[Dict[str, Any]] = None, progress_callback: bool = True):
        if params is None:
            params = {"true_cfg_scale": 4.0, "negative_prompt": " ", "num_inference_steps": 50, "seed": 0}
        if images.dim() != 4:
            raise ValueError("images should be a batch tensor BCHW")

        lines = split_prompts(prompts)
        if len(lines) == 1:
            lines = lines * images.shape[0]
        if len(lines) != images.shape[0]:
            raise ValueError("number of prompts must equal batch size or be a single prompt")

        params = prepare_generation_params(params)

        out_list = []
        node = QwenImageEditNode()
        
        for i in range(images.shape[0]):
            if progress_callback:
                print(f"Processing image {i+1}/{images.shape[0]}")
            
            try:
                (out_img,) = node.edit(images[i:i+1], lines[i], pipeline, params)
                out_list.append(out_img)
            except Exception as e:
                print(f"Error processing image {i+1}: {e}")
                # Use original image as fallback
                out_list.append(images[i:i+1])
                
        return (torch.cat(out_list, dim=0),)


class QwenImageEditModelUnload:
    """Node to unload/release Qwen Image Edit pipeline and free VRAM."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("QWEN_IMAGE_EDIT_PIPELINE",),
            },
            "optional": {
                "empty_cuda_cache": ("BOOLEAN", {"default": True}),
                "gc_collect": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("BOOLEAN",)
    RETURN_NAMES = ("success",)
    FUNCTION = "unload"
    CATEGORY = "Qwen/Image Edit"

    def unload(self, pipeline, empty_cuda_cache: bool = True, gc_collect: bool = True):
        try:
            # Move to CPU first to release VRAM
            try:
                pipeline.to("cpu")
            except Exception:
                pass

            # Remove from internal cache if present
            try:
                for k, v in list(QwenImageEditModelLoader._model_cache.items()):
                    if v is pipeline:
                        del QwenImageEditModelLoader._model_cache[k]
                        print(f"Removed pipeline from cache: {k}")
            except Exception as e:
                print(f"Warning: could not update model cache: {e}")

            # Best-effort cleanup
            if torch.cuda.is_available() and empty_cuda_cache:
                try:
                    torch.cuda.empty_cache()
                    print("CUDA cache emptied")
                except Exception as e:
                    print(f"Warning: torch.cuda.empty_cache failed: {e}")

            if gc_collect:
                try:
                    gc.collect()
                    print("gc.collect executed")
                except Exception as e:
                    print(f"Warning: gc.collect failed: {e}")

            success = True
        except Exception as e:
            print(f"Unload failed: {e}")
            success = False
        return (success,)