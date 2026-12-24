"""
omnifold_sdk.software_engine
============================
Patent 3 v2 Software-Only Algorithmic Execution Engine:
  "Software-Only Algorithmic Execution Engine, O(1) Parity Blacklisting,
   HarmonicHash Cache Retrieval, Geometric Language Compiler, and Resonance
   Codex Taxonomy"

Components:
  1. HarmonicHash / HarmonicHashTable
       64-bit packed 8-byte record encoder/decoder matching Patent 3 v2 Sec 2.2:
         - Bit  0     : parity / pre-screening flag (1 bit)
         - Bits 1..4  : 13-grid resonance class index (4 bits, 0..15)
         - Bits 5..32 : quantized 4D hyperspherical position (28 bits)
         - Bits 33..63: kinetic / state variance tier metadata (31 bits)
       Backed by a contiguous NumPy uint64 array for L2/L3 cache-resident layout
       (exact footprint: 1,000,000 records = 8,000,000 bytes ~= 7.63 MiB).
  2. parity_blacklist_filter
       O(1)-per-element bitwise parity pre-screening via Bit-0 masking and
       POPCNT Hamming-weight parity over candidate uint64 hash arrays.
  3. SacksSpiralRouter
       Integer modular trajectory generator H_d(n) = (13n + 7) mod 40 mapped
       to Archimedean Sacks spiral (r = sqrt(n), theta = 2*pi*sqrt(n)) and
       8 radial octant sectors (pi/4).
  4. ModularStreamMask
       Deterministic modular PRNG / stream-masking / seed-hopping primitive:
         phi_next = (phi_curr + delta_den + d_k) mod Q
       using deterministic transcendental expansion digit buffers (pi, e, phi).

CRYPTOGRAPHIC DISCLAIMER:
  `ModularStreamMask` is strictly a NON-CRYPTOGRAPHIC / EXPERIMENTAL PRNG and
  stream-masking primitive. Empirical statistical randomness does NOT establish
  cryptographic or post-quantum security. Formal evaluation (e.g., NIST SP 800-22,
  TestU01, and peer-reviewed cryptanalysis) is required before any security use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Bitfield layout constants (Patent 3 v2 Section 2.2)
BIT0_MASK = 0x1
CLASS_SHIFT = 1
CLASS_MASK = 0xF                    # 4 bits (1..4)
POS4D_SHIFT = 5
POS4D_MASK = 0x0FFFFFFF             # 28 bits (5..32)
META_SHIFT = 33
META_MASK = 0x7FFFFFFF              # 31 bits (33..63)
UINT64_MASK = 0xFFFFFFFFFFFFFFFF

# Deterministic first 64 decimal digits of pi, e, and golden ratio phi (after decimal)
_PI_DIGITS: Tuple[int, ...] = tuple(
    int(ch) for ch in "1415926535897932384626433832795028841971693993751058209749445923"
)
_E_DIGITS: Tuple[int, ...] = tuple(
    int(ch) for ch in "7182818284590452353602874713526624977572470936999595749669676277"
)
_PHI_DIGITS: Tuple[int, ...] = tuple(
    int(ch) for ch in "6180339887498948482045868343656381177203091798057628621354486227"
)


@dataclass(frozen=True)
class HarmonicHashFields:
    """Unpacked representation of a 64-bit HarmonicHash record."""

    parity_flag: int      # 1 bit  (0..1)
    resonance_class: int  # 4 bits (0..15)
    pos_4d: int           # 28 bits (0..268,435,455)
    variance_meta: int    # 31 bits (0..2,147,483,647)

    @classmethod
    def from_sector_phase_amp(
        cls,
        record_id: int,
        sector: int,
        phase_u16: int,
        amp_u8: int,
        parity_flag: int | None = None,
    ) -> "HarmonicHashFields":
        """Convenience constructor packing ID/sector/phase/amp into the 64-bit schema."""
        res_class = sector & CLASS_MASK
        pos_4d = ((record_id & 0xFFF) << 16) | (phase_u16 & 0xFFFF)
        meta = ((amp_u8 & 0xFF) << 23) | ((record_id >> 12) & 0x7FFFFF)
        temp_key = encode_harmonic_hash(
            parity_flag=0,
            resonance_class=res_class,
            pos_4d=pos_4d,
            variance_meta=meta,
        )
        p_flag = (temp_key.bit_count() & 1) if parity_flag is None else (parity_flag & 1)
        return cls(
            parity_flag=p_flag,
            resonance_class=res_class,
            pos_4d=pos_4d & POS4D_MASK,
            variance_meta=meta & META_MASK,
        )


def encode_harmonic_hash(
    parity_flag: int,
    resonance_class: int,
    pos_4d: int,
    variance_meta: int,
) -> int:
    """Pack bitfields into a 64-bit unsigned integer (8 bytes)."""
    if not (0 <= parity_flag <= 1):
        raise ValueError("parity_flag must be 0 or 1.")
    if not (0 <= resonance_class <= CLASS_MASK):
        raise ValueError(f"resonance_class must be in [0, {CLASS_MASK}].")
    if not (0 <= pos_4d <= POS4D_MASK):
        raise ValueError(f"pos_4d must be in [0, {POS4D_MASK}].")
    if not (0 <= variance_meta <= META_MASK):
        raise ValueError(f"variance_meta must be in [0, {META_MASK}].")
    return (
        (parity_flag & BIT0_MASK)
        | ((resonance_class & CLASS_MASK) << CLASS_SHIFT)
        | ((pos_4d & POS4D_MASK) << POS4D_SHIFT)
        | ((variance_meta & META_MASK) << META_SHIFT)
    )


def decode_harmonic_hash(key: int) -> HarmonicHashFields:
    """Unpack a 64-bit unsigned integer into its HarmonicHashFields."""
    k = int(key) & UINT64_MASK
    return HarmonicHashFields(
        parity_flag=k & BIT0_MASK,
        resonance_class=(k >> CLASS_SHIFT) & CLASS_MASK,
        pos_4d=(k >> POS4D_SHIFT) & POS4D_MASK,
        variance_meta=(k >> META_SHIFT) & META_MASK,
    )


class HarmonicHash:
    """High-level encoder/decoder namespace for 64-bit HarmonicHash keys."""

    RECORD_BYTES = 8

    @staticmethod
    def encode(fields: HarmonicHashFields) -> int:
        return encode_harmonic_hash(
            parity_flag=fields.parity_flag,
            resonance_class=fields.resonance_class,
            pos_4d=fields.pos_4d,
            variance_meta=fields.variance_meta,
        )

    @staticmethod
    def decode(key: int) -> HarmonicHashFields:
        return decode_harmonic_hash(key)

    @staticmethod
    def memory_footprint_bytes(num_records: int) -> int:
        if num_records < 0:
            raise ValueError("num_records must be non-negative.")
        return num_records * HarmonicHash.RECORD_BYTES

    @staticmethod
    def memory_footprint_mib(num_records: int) -> float:
        return HarmonicHash.memory_footprint_bytes(num_records) / (1024.0 * 1024.0)


class HarmonicHashTable:
    """
    Contiguous NumPy uint64 table demonstrating cache-resident 8-byte record layout.
    """

    def __init__(self, keys: Sequence[int] | np.ndarray):
        self.data: np.ndarray = np.ascontiguousarray(keys, dtype=np.uint64)

    @property
    def num_records(self) -> int:
        return int(self.data.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)

    @property
    def mib(self) -> float:
        return self.nbytes / (1024.0 * 1024.0)

    def get_fields(self, index: int) -> HarmonicHashFields:
        return decode_harmonic_hash(int(self.data[index]))

    def filter_candidates(
        self,
        require_even_bit0: bool = True,
        require_even_popcount: bool = False,
    ) -> np.ndarray:
        """Apply O(1)-per-key bitwise parity blacklisting filter."""
        return parity_blacklist_filter(
            self.data,
            require_even_bit0=require_even_bit0,
            require_even_popcount=require_even_popcount,
        )


def _popcount_uint64_array(arr: np.ndarray) -> np.ndarray:
    """Vectorized population count for uint64 arrays using NumPy bit unpacking."""
    a = np.ascontiguousarray(arr, dtype=np.uint64)
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(a)  # NumPy >= 2.0 native popcount
    # Portable fallback for NumPy 1.x
    byte_view = a.view(np.uint8).reshape(a.shape[0], 8)
    bits = np.unpackbits(byte_view, axis=1)
    return bits.sum(axis=1)


def parity_blacklist_filter(
    candidates: np.ndarray | Sequence[int],
    require_even_bit0: bool = True,
    require_even_popcount: bool = False,
) -> np.ndarray:
    """
    O(1)-per-record bitwise parity blacklisting filter evaluated directly on
    64-bit integer keys before any floating-point scoring.

    Returns the surviving uint64 keys as a contiguous 1D NumPy array.
    """
    arr = np.ascontiguousarray(candidates, dtype=np.uint64)
    if arr.size == 0:
        return arr
    mask = np.ones(arr.shape[0], dtype=bool)
    if require_even_bit0:
        mask &= (arr & np.uint64(1)) == np.uint64(0)
    if require_even_popcount:
        pc = _popcount_uint64_array(arr)
        mask &= (pc & 1) == 0
    return np.ascontiguousarray(arr[mask], dtype=np.uint64)


# ---------------------------------------------------------------------------
# 3. Modular Trajectory Generator & Sacks Spiral Octant Router
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpiralRoutePoint:
    """Single routed point on the Archimedean Sacks spiral octant map."""

    step_n: int
    h_d: int
    radius: float
    theta_rad: float
    octant_sector: int  # 0..7 (3-bit pi/4 sector index)


class SacksSpiralRouter:
    """
    Integer modular trajectory generator H_d(n) = (multiplier * n + offset) mod modulus
    (default H_d(n) = (13n + 7) mod 40) mapped onto an Archimedean Sacks spiral
    (r_k = sqrt(n_k), theta_k = 2*pi*sqrt(n_k)) and quantized into 8 radial
    octant sectors of width pi/4.
    """

    def __init__(self, multiplier: int = 13, offset: int = 7, modulus: int = 40):
        if modulus <= 0:
            raise ValueError("modulus must be positive.")
        self.multiplier = multiplier
        self.offset = offset
        self.modulus = modulus

    def h_d(self, n: int) -> int:
        return (self.multiplier * n + self.offset) % self.modulus

    def route(self, n: int) -> SpiralRoutePoint:
        idx = self.h_d(n)
        root = math.sqrt(float(idx))
        theta = 2.0 * math.pi * root
        sector = int(math.floor(theta / (math.pi / 4.0))) % 8
        return SpiralRoutePoint(
            step_n=n,
            h_d=idx,
            radius=root,
            theta_rad=theta,
            octant_sector=sector,
        )

    def generate_trajectory(self, count: int, start_n: int = 0) -> List[SpiralRoutePoint]:
        if count < 0:
            raise ValueError("count must be non-negative.")
        return [self.route(start_n + i) for i in range(count)]

    def bucket_by_octant(
        self, count: int, start_n: int = 0
    ) -> Dict[int, List[SpiralRoutePoint]]:
        buckets: Dict[int, List[SpiralRoutePoint]] = {s: [] for s in range(8)}
        for pt in self.generate_trajectory(count, start_n=start_n):
            buckets[pt.octant_sector].append(pt)
        return buckets


# ---------------------------------------------------------------------------
# 4. Deterministic Modular PRNG / Stream-Masking / Seed-Hopping Primitive
# ---------------------------------------------------------------------------

class ModularStreamMask:
    """
    Deterministic modular PRNG / stream-masking / seed-hopping primitive:
      phi_next = (phi_curr + delta_den + d_k) mod Q
    where d_k are drawn from deterministic transcendental digit tables (pi, e, phi).

    NON-CRYPTOGRAPHIC DISCLAIMER:
      This primitive is an experimental/non-cryptographic stream-masking and
      seed-hopping generator. It MUST undergo formal cryptographic evaluation
      (e.g., NIST SP 800-22, TestU01, and peer-reviewed cryptanalysis / PQC
      standardization) before any confidentiality or security-critical use.
    """

    DIGIT_TABLES: Dict[str, Tuple[int, ...]] = {
        "pi": _PI_DIGITS,
        "e": _E_DIGITS,
        "phi": _PHI_DIGITS,
    }

    def __init__(
        self,
        seed: int = 1337,
        delta_den: int = 17,
        modulus_q: int = 256,
        table: str = "pi",
    ):
        if modulus_q <= 1:
            raise ValueError("modulus_q must be >= 2.")
        if table not in self.DIGIT_TABLES:
            raise ValueError(f"Unknown digit table {table!r}; choose from {list(self.DIGIT_TABLES)}.")
        self.modulus_q = modulus_q
        self.delta_den = delta_den % modulus_q
        self.digits = self.DIGIT_TABLES[table]
        self.state = seed % modulus_q
        self.cursor = 0

    def next_value(self) -> int:
        d_k = self.digits[self.cursor % len(self.digits)]
        self.cursor += 1
        self.state = (self.state + self.delta_den + d_k) % self.modulus_q
        return self.state

    def next_bytes(self, n: int) -> bytes:
        if n < 0:
            raise ValueError("n must be non-negative.")
        return bytes(self.next_value() & 0xFF for _ in range(n))

    def mask_bytes(self, data: bytes) -> bytes:
        """Symmetric XOR stream masking using generated keystream bytes."""
        ks = self.next_bytes(len(data))
        return bytes(a ^ b for a, b in zip(data, ks))

    def hop_seed(self, new_delta_den: int, mix: int = 0) -> None:
        """Deterministic seed-hopping state transition."""
        self.delta_den = new_delta_den % self.modulus_q
        self.state = (self.state + mix + self.digits[self.cursor % len(self.digits)]) % self.modulus_q
        self.cursor += 1
