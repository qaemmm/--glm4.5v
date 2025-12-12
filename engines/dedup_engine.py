from dataclasses import dataclass, field
from typing import Set

from PIL import Image
from threading import Lock


@dataclass
class DedupEngine:
    threshold: int = 5
    _hashes: Set[str] = field(default_factory=set)
    _lock: Lock = field(default_factory=Lock, repr=False)

    def _phash(self, image: Image.Image) -> str:
        import imagehash
        return str(imagehash.phash(image))

    def is_duplicate(self, image: Image.Image) -> bool:
        """
        Check if image is a duplicate via perceptual hash.
        """
        import imagehash

        h = self._phash(image)
        with self._lock:
            for old in self._hashes:
                # imagehash strings are hex; use hamming distance on hex length*4 bits
                if imagehash.hex_to_hash(old) - imagehash.hex_to_hash(h) <= self.threshold:
                    return True
        return False

    def add_hash(self, image: Image.Image) -> None:
        """
        Add image hash to known set.
        """
        h = self._phash(image)
        with self._lock:
            self._hashes.add(h)

    def clear(self) -> None:
        with self._lock:
            self._hashes.clear()
