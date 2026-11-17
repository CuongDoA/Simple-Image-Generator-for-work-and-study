"""Engine exceptions. `jobs.worker` catches these and maps them to job states."""

from __future__ import annotations


class EngineError(RuntimeError):
    """Base class for all engine failures."""


class ModelLoadError(EngineError):
    """Checkpoint/VAE/config could not be loaded (missing local config, corrupt file, ...)."""


class IncompatibleLoraError(EngineError):
    """LoRA family differs from the loaded checkpoint, or its keys do not match the UNet."""


class GenerationCancelled(EngineError):
    """The progress callback asked to stop. Not an error for the user."""


class OutOfVramError(EngineError):
    """Wraps torch.cuda.OutOfMemoryError after the engine has already freed memory."""
