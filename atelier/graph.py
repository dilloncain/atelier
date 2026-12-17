"""A tiny builder for ComfyUI API-format graphs.

    g = Graph()
    unet = g.add("UNETLoader", unet_name="x.safetensors", weight_dtype="default")
    g.add("ModelSamplingSD3", model=unet, shift=5)          # a node means its first output
    g.add("VAEDecode", samples=ks.o(1), vae=vae)            # node.o(n) for another output

Inputs whose names contain dots (ComfyUI's dynamic inputs, e.g. ``resize_type.width``) go in through
``g.add("Node", **{"resize_type.width": 512})``. Node ids are plain numbers in insertion order, like ComfyUI's own.
"""

from __future__ import annotations

from typing import Any

from .comfy.jobs import Stage


class Ref:
    """A link to one output of a node."""

    __slots__ = ("id", "index")

    def __init__(self, node: str, index: int = 0) -> None:
        self.id, self.index = node, index

    def o(self, index: int) -> "Ref":
        return Ref(self.id, index)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Ref({self.id}, {self.index})"


class Graph:
    def __init__(self) -> None:
        self.nodes: dict[str, dict[str, Any]] = {}
        self.stages: list[Stage] = []

    def add(self, class_type: str, **inputs: Any) -> Ref:
        nid = str(len(self.nodes) + 1)
        self.nodes[nid] = {"class_type": class_type,
                           "inputs": {k: ([v.id, v.index] if isinstance(v, Ref) else v)
                                      for k, v in inputs.items() if v is not None}}
        return Ref(nid)

    def stage(self, node: Ref, label: str, weight: float = 1.0) -> None:
        self.stages.append(Stage(node.id, label, weight))

    def result(self) -> tuple[dict[str, Any], list[Stage]]:
        return self.nodes, list(self.stages)
