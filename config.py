from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class Config:
    raw: Dict[str, Any]

    @property
    def glm(self) -> Dict[str, Any]:
        return self.raw.get("glm", {})

    @property
    def sam(self) -> Dict[str, Any]:
        return self.raw.get("sam", {})

    @property
    def inpaint(self) -> Dict[str, Any]:
        return self.raw.get("inpaint", {})

    @property
    def matting(self) -> Dict[str, Any]:
        return self.raw.get("matting", {})

    @property
    def output(self) -> Dict[str, Any]:
        return self.raw.get("output", {})

    @property
    def dedup(self) -> Dict[str, Any]:
        return self.raw.get("dedup", {})

    @property
    def preprocess(self) -> Dict[str, Any]:
        return self.raw.get("preprocess", {})

    @property
    def logging(self) -> Dict[str, Any]:
        return self.raw.get("logging", {})

    @property
    def debug(self) -> Dict[str, Any]:
        return self.raw.get("debug", {})

    @property
    def detection(self) -> Dict[str, Any]:
        return self.raw.get("detection", {})

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(raw=data)
