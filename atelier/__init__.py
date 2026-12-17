"""Atelier — an all-in-one studio that runs on top of ComfyUI.

Atelier supervises the ComfyUI process, manages models (Civitai and
Hugging Face downloads with hash-verified de-duplication), generates images
with live progress, keeps a searchable gallery and wires Krita's AI Diffusion
plugin to the same ComfyUI server.

The package deliberately uses only the Python standard library so that it
keeps working even when ComfyUI's own virtual environment is broken — the
tool that repairs ComfyUI must not depend on it.
"""

__version__ = "1.10.0"
__author__ = "dcain"
APP_NAME = "Atelier"
