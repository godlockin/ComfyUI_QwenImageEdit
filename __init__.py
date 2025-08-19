"""
ComfyUI Qwen-Image-Edit Plugin

A ComfyUI custom node implementation for Qwen-Image-Edit model,
supporting both semantic and appearance image editing capabilities.

Author: ComfyUI Community
Version: 1.0.0
"""

from .nodes import (
    QwenImageEditModelLoader,
    QwenImageEditNode,
    QwenImageEditParams,
    QwenImageEditPromptEnhancer,
    QwenImageEditBatch,
    QwenImageEditModelUnload,
)

# Node class mappings for ComfyUI
NODE_CLASS_MAPPINGS = {
    "QwenImageEditModelLoader": QwenImageEditModelLoader,
    "QwenImageEditNode": QwenImageEditNode,
    "QwenImageEditParams": QwenImageEditParams, 
    "QwenImageEditPromptEnhancer": QwenImageEditPromptEnhancer,
    "QwenImageEditBatch": QwenImageEditBatch,
    "QwenImageEditModelUnload": QwenImageEditModelUnload,
}

# Display names for nodes in ComfyUI interface
NODE_DISPLAY_NAME_MAPPINGS = {
    "QwenImageEditModelLoader": "🎨 Qwen Image Edit Model Loader",
    "QwenImageEditNode": "🖼️ Qwen Image Edit",
    "QwenImageEditParams": "⚙️ Qwen Image Edit Params",
    "QwenImageEditPromptEnhancer": "✨ Qwen Image Edit Prompt Enhancer", 
    "QwenImageEditBatch": "📦 Qwen Image Edit Batch",
    "QwenImageEditModelUnload": "🧹 Qwen Image Edit Model Unload",
}

# Plugin metadata
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]