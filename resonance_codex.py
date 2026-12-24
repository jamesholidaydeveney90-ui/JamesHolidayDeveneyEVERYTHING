"""
omnifold_sdk.resonance_codex
============================
Patent 3 v2 Versioned Resonance Codex (`HarmonicCodex`) State Memory Taxonomy.

Stores immutable named entries indexed by 64-bit `HarmonicHash` keys with:
  - Schema versioning
  - Named lookup & key lookup (O(1) expected hash-table time)
  - Stability metadata (`lyapunov_max`) with bounded attractor ring fallback
    template (7-point heptagram attractor descriptor) when `lyapunov_max > 0`
  - SHA-256 integrity hash per entry and codex-wide manifest hash
  - JSON export / import round-trip serialization.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

DEFAULT_ATTRACTOR_TEMPLATE = "heptagram_7pt_ring_v1"


@dataclass(frozen=True)
class CodexEntry:
    """Immutable Resonance Codex entry."""

    name: str
    harmonic_hash: int
    schema_version: str
    category: str
    payload: Dict[str, object]
    lyapunov_max: float = 0.0
    attractor_ref: Optional[str] = None
    integrity_sha256: str = field(default="")

    @staticmethod
    def compute_sha256(
        name: str,
        harmonic_hash: int,
        schema_version: str,
        category: str,
        payload: Dict[str, object],
        lyapunov_max: float,
        attractor_ref: Optional[str],
    ) -> str:
        canonical = json.dumps(
            {
                "name": name,
                "harmonic_hash": int(harmonic_hash),
                "schema_version": schema_version,
                "category": category,
                "payload": payload,
                "lyapunov_max": float(lyapunov_max),
                "attractor_ref": attractor_ref,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def verify_integrity(self) -> bool:
        expected = self.compute_sha256(
            name=self.name,
            harmonic_hash=self.harmonic_hash,
            schema_version=self.schema_version,
            category=self.category,
            payload=self.payload,
            lyapunov_max=self.lyapunov_max,
            attractor_ref=self.attractor_ref,
        )
        return self.integrity_sha256 == expected


class HarmonicCodex:
    """
    Versioned hash-indexed state memory taxonomy supporting O(1) lookup by
    64-bit HarmonicHash or name, integrity verification, attractor fallback,
    and JSON export/import.
    """

    def __init__(self, version: str = "1.0.0"):
        self.version = version
        self._by_hash: Dict[int, CodexEntry] = {}
        self._by_name: Dict[str, int] = {}

    def register(
        self,
        name: str,
        harmonic_hash: int,
        category: str = "motif",
        payload: Optional[Dict[str, object]] = None,
        schema_version: str | None = None,
        lyapunov_max: float = 0.0,
        attractor_ref: Optional[str] = None,
    ) -> CodexEntry:
        """Add an immutable entry, automatically attaching bounded attractor fallback if unstable."""
        key = int(harmonic_hash) & 0xFFFFFFFFFFFFFFFF
        if key in self._by_hash:
            raise ValueError(f"HarmonicHash key {key:#018x} already exists in codex.")
        if name in self._by_name:
            raise ValueError(f"Entry name {name!r} already exists in codex.")

        ver = schema_version or self.version
        data = dict(payload) if payload is not None else {}
        resolved_attractor = attractor_ref
        if lyapunov_max > 0.0 and resolved_attractor is None:
            resolved_attractor = DEFAULT_ATTRACTOR_TEMPLATE

        digest = CodexEntry.compute_sha256(
            name=name,
            harmonic_hash=key,
            schema_version=ver,
            category=category,
            payload=data,
            lyapunov_max=lyapunov_max,
            attractor_ref=resolved_attractor,
        )
        entry = CodexEntry(
            name=name,
            harmonic_hash=key,
            schema_version=ver,
            category=category,
            payload=data,
            lyapunov_max=float(lyapunov_max),
            attractor_ref=resolved_attractor,
            integrity_sha256=digest,
        )
        self._by_hash[key] = entry
        self._by_name[name] = key
        return entry

    def get_by_hash(self, harmonic_hash: int) -> Optional[CodexEntry]:
        return self._by_hash.get(int(harmonic_hash) & 0xFFFFFFFFFFFFFFFF)

    def get_by_name(self, name: str) -> Optional[CodexEntry]:
        key = self._by_name.get(name)
        return self._by_hash.get(key) if key is not None else None

    def query_by_category(self, category: str) -> List[CodexEntry]:
        return [e for e in self._by_hash.values() if e.category == category]

    def manifest_sha256(self) -> str:
        """Compute deterministic SHA-256 digest across the entire sorted codex."""
        hashes = sorted(
            f"{e.name}:{e.harmonic_hash:#018x}:{e.integrity_sha256}"
            for e in self._by_hash.values()
        )
        blob = f"CODEX:{self.version}|" + "|".join(hashes)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def verify_all(self) -> bool:
        return all(e.verify_integrity() for e in self._by_hash.values())

    def __len__(self) -> int:
        return len(self._by_hash)

    def to_json(self, indent: int = 2) -> str:
        doc = {
            "codex_version": self.version,
            "manifest_sha256": self.manifest_sha256(),
            "entries": [asdict(e) for e in sorted(self._by_hash.values(), key=lambda x: x.name)],
        }
        return json.dumps(doc, indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, raw_json: str, verify: bool = True) -> "HarmonicCodex":
        doc = json.loads(raw_json)
        codex = cls(version=str(doc["codex_version"]))
        for item in doc["entries"]:
            entry = CodexEntry(
                name=str(item["name"]),
                harmonic_hash=int(item["harmonic_hash"]),
                schema_version=str(item["schema_version"]),
                category=str(item["category"]),
                payload=dict(item["payload"]),
                lyapunov_max=float(item.get("lyapunov_max", 0.0)),
                attractor_ref=item.get("attractor_ref"),
                integrity_sha256=str(item["integrity_sha256"]),
            )
            if verify and not entry.verify_integrity():
                raise ValueError(f"Integrity check failed for codex entry {entry.name!r}.")
            codex._by_hash[entry.harmonic_hash] = entry
            codex._by_name[entry.name] = entry.harmonic_hash
        if verify and "manifest_sha256" in doc:
            if codex.manifest_sha256() != doc["manifest_sha256"]:
                raise ValueError("Codex manifest SHA-256 verification failed.")
        return codex
