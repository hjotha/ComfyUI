"""vram_stream: load GGUF diffusion models straight from HTTP into ComfyUI.

No local copy of the .gguf is written: header via Range, payload streamed in
parallel chunks into host buffers (matching beellama's --hf-stream-vram idea).
"""
from .stream_nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
