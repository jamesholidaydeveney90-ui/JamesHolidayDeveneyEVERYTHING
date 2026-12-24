"""
omnifold_sdk_complete.py
========================
Consolidated, self-contained runnable Python implementation of `omnifold_sdk`
combining:
  1. Verified / Baseline Core (`omega_lattice_suite.py`):
     PrimeExponentRational, GF257PhaseStepper, E8LatticeEngine (float,
     fixed-point shift-only, power-of-2 divider-free option, SHA-256 audit,
     OAME pack/unpack), EWMBranch & EWMClassicalController.
  2. Patent 1 v2 Behavioral Model:
     mass_knot_taps_int/float, MassKnotLattice1D (1D periodic symplectic Euler).
  3. Patent 2 v2 Behavioral Model:
     OmegaNodeALU (64-bit 2:1 recursion, XOR+POPCNT, Q_rs, Symmetry Snap),
     omega_outputs_to_ewm_branches, arbitrate_and_pack_oame.
  4. Patent 3 v2 Software Engine, Resonance Codex, & GLS Compiler:
     HarmonicHash/HarmonicHashTable, parity_blacklist_filter,
     SacksSpiralRouter, ModularStreamMask, HarmonicCodex, compile_gls.

CREDIBILITY & SCOPE NOTICE:
  - Verified classical math/software algorithms vs. prototype/design models
    are clearly documented per module.
  - Full FPGA/ASIC/CMOS synthesis metrics (LUT, DSP, F_max, power) remain
    pending formal EDA runs.
  - `ModularStreamMask` is explicitly a non-cryptographic / experimental PRNG
    primitive requiring standardized cryptographic evaluation (e.g., NIST
    SP 800-22, TestU01, peer review) before any security-critical use.
  - Makes NO claim to prove the Riemann Hypothesis, derive physical constants,
    replace Born-rule quantum mechanics, or claim unproven PQC security.

Usage:
  python3 omnifold_sdk_complete.py
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import time
import unittest
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ===========================================================================
# Section 1: Verified / Baseline Core (core_lattice)
# ===========================================================================

import hashlib
import math
import struct
import time
from dataclasses import dataclass
from fractions import Fraction
from typing import Dict, List, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Prime-Exponent Vector Space Arithmetic
# ---------------------------------------------------------------------------

def _first_k_primes(k: int) -> Tuple[int, ...]:
    """Generate the first k prime numbers."""
    if k < 0:
        raise ValueError("k must be non-negative.")
    primes: List[int] = []
    candidate = 2
    while len(primes) < k:
        is_prime = True
        limit = math.isqrt(candidate)
        for p in primes:
            if p > limit:
                break
            if candidate % p == 0:
                is_prime = False
                break
        if is_prime:
            primes.append(candidate)
        candidate += 1
    return tuple(primes)


class PrimeExponentRational:
    """
    Represents a positive rational number q = prod_i p_i^{e_i} as a vector of
    signed integer exponents over a fixed prime basis.

    Realizes the abelian group isomorphism (Q+, *) ~= (direct sum Z, +):
      - mul(a, b) -> e_a + e_b            (multiplier-free)
      - div(a, b) -> e_a - e_b            (divider-free)
      - gcd(a, b) -> min(e_a, e_b)        (comparator/MUX)
      - lcm(a, b) -> max(e_a, e_b)        (comparator/MUX)
      - pow(a, k) -> k * e_a              (scalar exponent scale)
    """

    def __init__(self, exponents: Sequence[int], basis: Sequence[int] | None = None):
        if basis is None:
            basis = _first_k_primes(len(exponents))
        if len(exponents) != len(basis):
            raise ValueError("exponents and basis must have identical length.")
        self.basis: Tuple[int, ...] = tuple(int(p) for p in basis)
        self.exp: Tuple[int, ...] = tuple(int(e) for e in exponents)

    @classmethod
    def from_fraction(
        cls, value: int | Fraction, num_primes: int = 16
    ) -> "PrimeExponentRational":
        frac = Fraction(value)
        if frac <= 0:
            raise ValueError("PrimeExponentRational only represents positive rationals.")
        basis = _first_k_primes(num_primes)
        num, den = frac.numerator, frac.denominator
        exps: List[int] = []
        for p in basis:
            e = 0
            while num % p == 0:
                num //= p
                e += 1
            while den % p == 0:
                den //= p
                e -= 1
            exps.append(e)
        if num != 1 or den != 1:
            raise ValueError(
                f"Basis overflow: value {frac} has prime factors outside the first "
                f"{num_primes} primes (remaining {num}/{den}). Increase num_primes."
            )
        return cls(exps, basis)

    def _check_basis(self, other: "PrimeExponentRational") -> None:
        if self.basis != other.basis:
            raise ValueError("Prime bases must match.")

    def mul(self, other: "PrimeExponentRational") -> "PrimeExponentRational":
        self._check_basis(other)
        return PrimeExponentRational([a + b for a, b in zip(self.exp, other.exp)], self.basis)

    def div(self, other: "PrimeExponentRational") -> "PrimeExponentRational":
        self._check_basis(other)
        return PrimeExponentRational([a - b for a, b in zip(self.exp, other.exp)], self.basis)

    def pow(self, k: int) -> "PrimeExponentRational":
        return PrimeExponentRational([int(k) * e for e in self.exp], self.basis)

    def gcd(self, other: "PrimeExponentRational") -> "PrimeExponentRational":
        self._check_basis(other)
        return PrimeExponentRational([min(a, b) for a, b in zip(self.exp, other.exp)], self.basis)

    def lcm(self, other: "PrimeExponentRational") -> "PrimeExponentRational":
        self._check_basis(other)
        return PrimeExponentRational([max(a, b) for a, b in zip(self.exp, other.exp)], self.basis)

    def to_fraction(self) -> Fraction:
        num, den = 1, 1
        for p, e in zip(self.basis, self.exp):
            if e > 0:
                num *= p ** e
            elif e < 0:
                den *= p ** (-e)
        return Fraction(num, den)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PrimeExponentRational):
            return NotImplemented
        return self.basis == other.basis and self.exp == other.exp

    def __repr__(self) -> str:
        nz = [(p, e) for p, e in zip(self.basis, self.exp) if e != 0]
        body = ", ".join(f"{p}^{e}" for p, e in nz) if nz else "1"
        return f"PrimeExponentRational({body} = {self.to_fraction()})"


# ---------------------------------------------------------------------------
# 2. Multiplier-Free Modular Phase-Step Generator over F_257
# ---------------------------------------------------------------------------

class GF257PhaseStepper:
    """
    Additive recurrence x_{n+1} = (x_n + s) mod 257.
    Because 257 = 2^8 + 1 is a Fermat prime, any non-zero step s in [1, 256]
    yields a guaranteed full-period permutation of {0, 1, ..., 256} using only
    one integer addition and one conditional subtraction.

    Note: Strictly a modular phase-addressing and index-hopping generator,
    NOT claimed as a CORDIC replacement for trigonometric sin/cos evaluation.
    """

    MODULUS = 257

    def __init__(self, step: int = 13, initial: int = 0):
        s = step % self.MODULUS
        if s == 0:
            raise ValueError("Step must be non-zero mod 257 for full-period coverage.")
        self.step_val = s
        self.state = initial % self.MODULUS

    def next(self) -> int:
        nxt = self.state + self.step_val
        if nxt >= self.MODULUS:
            nxt -= self.MODULUS
        self.state = nxt
        return self.state

    def generate(self, count: int) -> List[int]:
        if count < 0:
            raise ValueError("count must be non-negative.")
        return [self.next() for _ in range(count)]


# ---------------------------------------------------------------------------
# 3. E8 Root Lattice Engine & OAME Macro-Tile Packet Serialization
# ---------------------------------------------------------------------------

OAME_MAGIC = b"OAME"
OAME_HEADER_FMT = "<4sHIIh"
OAME_HEADER_SIZE = struct.calcsize(OAME_HEADER_FMT)  # 16 bytes


def generate_e8_roots() -> np.ndarray:
    """Generate all 240 minimal roots of norm sqrt(2) of the E8 lattice in R^8."""
    roots: List[np.ndarray] = []
    # Type 1: C(8, 2) * 4 = 112 vectors of (+-1, +-1, 0, 0, 0, 0, 0, 0)
    for i in range(8):
        for j in range(i + 1, 8):
            for s1 in (-1.0, 1.0):
                for s2 in (-1.0, 1.0):
                    v = np.zeros(8, dtype=np.float64)
                    v[i], v[j] = s1, s2
                    roots.append(v)
    # Type 2: 2^7 = 128 half-integer vectors with even minus count
    for mask in range(256):
        if bin(mask).count("1") % 2 == 0:
            v = np.array(
                [-0.5 if (mask >> bit) & 1 else 0.5 for bit in range(8)],
                dtype=np.float64,
            )
            roots.append(v)
    arr = np.vstack(roots)
    assert arr.shape == (240, 8)
    return arr


@dataclass(frozen=True)
class OAMEPacket:
    """Decoded representation of a binary OAME macro-tile packet."""

    tile_id: int
    frame_index: int
    payload_len: int
    temp_offset_c: float
    amp_norm: np.ndarray       # float64 in [0, 1], shape (240, C, M)
    phase_comp_rad: np.ndarray # float64 in [0, 2*pi), shape (240, C, M)


class E8LatticeEngine:
    """
    240-node E8 root lattice multiplexed across WDM channels and OAM modes.

    Supports:
      - Floating-point per-channel energy-conserving diffusion.
      - Fixed-point integer diffusion using bit-shifts (>> damping_shift, >> 4,
        << 4) conserving total integer sum bit-for-bit.
      - Power-of-2 channel-mode mode (e.g., 16x16=256 or 32x16=512) enabling
        strictly divider-free floor-mean calculation via arithmetic right shift.
      - SHA-256 anomaly audit logging.
      - Binary OAME macro-tile packet pack / unpack (`<4sHIIh` 16-byte header
        + uint8 quantized amplitude + little-endian uint16 temp-comp phase).
    """

    def __init__(self, wdm_channels: int = 40, oam_modes: int = 10):
        if wdm_channels <= 0 or oam_modes <= 0:
            raise ValueError("wdm_channels and oam_modes must be positive.")
        self.num_nodes = 240
        self.wdm_channels = wdm_channels
        self.oam_modes = oam_modes
        self.states_per_node = wdm_channels * oam_modes

        # Detect whether states_per_node is an exact power of 2 for divider-free mean
        if (self.states_per_node & (self.states_per_node - 1)) == 0:
            self.mean_shift: int | None = self.states_per_node.bit_length() - 1
            self.is_divider_free_mean = True
        else:
            self.mean_shift = None
            self.is_divider_free_mean = False

        self.e8_coords = generate_e8_roots()
        self.neighbors = self._compute_k_neighbors(k=16)

        self.state_tensor = np.zeros(
            (self.num_nodes, wdm_channels, oam_modes), dtype=np.float64
        )
        self.fixed_tensor = np.zeros(
            (self.num_nodes, wdm_channels, oam_modes), dtype=np.int64
        )
        self.variance_tensor = np.zeros(self.num_nodes, dtype=np.float64)
        self.audit_trail: List[Dict[str, object]] = []

    def _compute_k_neighbors(self, k: int = 16) -> np.ndarray:
        diff = self.e8_coords[:, None, :] - self.e8_coords[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        order = np.argsort(dist_sq, axis=1)
        return order[:, 1 : k + 1]

    def inject_phase_shock(
        self, target_node: int = 42, magnitude: float = 5.0, seed: int = 42
    ) -> None:
        if not (0 <= target_node < self.num_nodes):
            raise IndexError("target_node out of range [0, 239].")
        rng = np.random.default_rng(seed)
        shock = magnitude * rng.normal(
            1.0, 0.2, size=(self.wdm_channels, self.oam_modes)
        )
        self.state_tensor[target_node] += shock
        # Synchronize integer Q10 fixed-point representation (scale = 1024 = 2^10)
        self.fixed_tensor[target_node] += np.round(shock * 1024.0).astype(np.int64)

    def evaluate_and_rebalance_float(
        self, threshold: float = 0.10, damping: float = 0.35
    ) -> List[Dict[str, object]]:
        """Per-channel energy-conserving diffusion in float64 with SHA-256 logging."""
        self.variance_tensor = np.var(self.state_tensor, axis=(1, 2))
        anomaly_indices = np.where(self.variance_tensor > threshold)[0]

        logged: List[Dict[str, object]] = []
        for idx in anomaly_indices:
            idx_int = int(idx)
            var_val = float(self.variance_tensor[idx_int])
            ts = time.time_ns()
            payload = f"NODE:{idx_int}|VAR:{var_val:.6f}|TIME:{ts}"
            entry: Dict[str, object] = {
                "timestamp": ts,
                "node": idx_int,
                "variance": var_val,
                "hash": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            }
            self.audit_trail.append(entry)
            logged.append(entry)

            node_slice = self.state_tensor[idx_int]
            node_mean = float(np.mean(node_slice))
            excess = (node_slice - node_mean) * damping
            share = excess / 16.0

            for n_idx in self.neighbors[idx_int]:
                self.state_tensor[n_idx] += share
            self.state_tensor[idx_int] -= excess

        return logged

    def rebalance_fixed_multiplier_free(
        self, target_node: int, damping_shift: int = 2
    ) -> int:
        """
        Fixed-point integer diffusion for one node:
          - If states_per_node is a power of 2 (e.g. 256 or 512), floor mean uses
            exact arithmetic right shift (`>> mean_shift`), making the entire
            datapath multiplier-free AND divider-free.
          - Otherwise (e.g., 40x10=400), floor mean uses `// states_per_node`
            while damping (`>> damping_shift`) and 16-neighbor share (`>> 4`
            and `<< 4`) remain strictly shift-only.

        Returns exact total integer sum delta (guaranteed 0).
        """
        if not (0 <= target_node < self.num_nodes):
            raise IndexError("target_node out of range [0, 239].")
        if damping_shift < 0:
            raise ValueError("damping_shift must be non-negative.")

        before = int(np.sum(self.fixed_tensor))
        node_slice = self.fixed_tensor[target_node]
        node_sum = int(np.sum(node_slice))

        if self.mean_shift is not None:
            mean_val = node_sum >> self.mean_shift
        else:
            mean_val = node_sum // self.states_per_node

        excess = (node_slice - mean_val) >> damping_shift
        share = excess >> 4  # exact divide by 16 via right bit-shift

        for n_idx in self.neighbors[target_node]:
            self.fixed_tensor[n_idx] += share
        self.fixed_tensor[target_node] -= share << 4  # exact 16 * share conservation

        after = int(np.sum(self.fixed_tensor))
        return after - before

    def pack_tile_packet(
        self,
        tile_id: int,
        frame_index: int,
        phase_rad: np.ndarray,
        temp_offset_c: float = 0.0,
        temp_coeff_rad_per_c: float = 0.05,
    ) -> bytes:
        """Pack 240xCxM state amplitude + temperature-compensated phase into OAME."""
        if not (0 <= tile_id < 144):
            raise ValueError("tile_id must be in [0, 143].")
        if not (0 <= frame_index <= 0xFFFFFFFF):
            raise ValueError("frame_index must fit in uint32.")
        expected = (self.num_nodes, self.wdm_channels, self.oam_modes)
        if phase_rad.shape != expected:
            raise ValueError(f"phase_rad must have shape {expected}.")

        amp_norm = np.clip(self.state_tensor, 0.0, 1.0)
        comp_phase = (phase_rad + temp_coeff_rad_per_c * temp_offset_c) % (2.0 * np.pi)
        amp_u8 = np.round(amp_norm * 255.0).astype(np.uint8).tobytes()
        phase_u16 = np.round((comp_phase / (2.0 * np.pi)) * 65535.0).astype("<u2").tobytes()
        payload = amp_u8 + phase_u16
        temp_c100 = int(round(temp_offset_c * 100.0))
        if not (-32768 <= temp_c100 <= 32767):
            raise ValueError("temp_offset_c * 100 must fit in int16.")

        header = struct.pack(
            OAME_HEADER_FMT,
            OAME_MAGIC,
            tile_id,
            frame_index,
            len(payload),
            temp_c100,
        )
        return header + payload

    @staticmethod
    def unpack_tile_packet(
        packet: bytes,
        num_nodes: int = 240,
        wdm_channels: int = 40,
        oam_modes: int = 10,
    ) -> OAMEPacket:
        """Decode and validate a binary OAME macro-tile packet."""
        if len(packet) < OAME_HEADER_SIZE:
            raise ValueError("Packet too short for 16-byte OAME header.")
        magic, tile_id, frame_index, payload_len, temp_c100 = struct.unpack(
            OAME_HEADER_FMT, packet[:OAME_HEADER_SIZE]
        )
        if magic != OAME_MAGIC:
            raise ValueError(f"Invalid OAME magic bytes: {magic!r}")
        if not (0 <= tile_id < 144):
            raise ValueError(f"Decoded tile_id {tile_id} out of valid range [0, 143].")
        expected_elems = num_nodes * wdm_channels * oam_modes
        expected_payload = expected_elems * 3  # uint8 amp + uint16 phase
        if payload_len != expected_payload:
            raise ValueError(
                f"Payload length mismatch: header={payload_len}, expected={expected_payload}."
            )
        if len(packet) != OAME_HEADER_SIZE + payload_len:
            raise ValueError("Truncated or trailing bytes in OAME packet.")

        raw = packet[OAME_HEADER_SIZE:]
        amp_u8 = np.frombuffer(raw[:expected_elems], dtype=np.uint8)
        phase_u16 = np.frombuffer(raw[expected_elems:], dtype="<u2")
        shape = (num_nodes, wdm_channels, oam_modes)
        amp_norm = (amp_u8.astype(np.float64) / 255.0).reshape(shape)
        phase_comp = ((phase_u16.astype(np.float64) / 65535.0) * (2.0 * np.pi)).reshape(shape)
        return OAMEPacket(
            tile_id=tile_id,
            frame_index=frame_index,
            payload_len=payload_len,
            temp_offset_c=temp_c100 / 100.0,
            amp_norm=amp_norm,
            phase_comp_rad=phase_comp,
        )


# ---------------------------------------------------------------------------
# 4. Classical EWM Branch Composition & Observation Controller
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EWMBranch:
    """Internal state tuple b = (A, f, phi, t, lam, V, x) with domain guards."""

    A: float    # physical amplitude >= 0
    f: float    # frequency
    phi: float  # phase in radians
    t: float    # temporal tag
    lam: float  # strictly positive eigenvalue anchor > 0
    V: float    # valuation / fitness >= 0
    x: float    # spatial coordinate

    def __post_init__(self) -> None:
        if self.A < 0 or self.V < 0:
            raise ValueError("Amplitude A and valuation V must be non-negative.")
        if self.lam <= 0:
            raise ValueError("Eigenvalue anchor lam must be strictly positive.")

    @property
    def weight(self) -> float:
        return self.A * self.V

    def compose(self, other: "EWMBranch") -> "EWMBranch":
        """Associative, commutative monoid product b_i o b_j."""
        return EWMBranch(
            A=self.A * other.A,
            f=self.f + other.f,
            phi=(self.phi + other.phi) % (2.0 * math.pi),
            t=self.t + other.t,
            lam=self.lam * other.lam,
            V=self.V * other.V,
            x=self.x + other.x,
        )


class EWMClassicalController:
    """
    Strictly classical deterministic observation and arbitration layer operating
    on an ensemble of EWMBranch states (sensor fusion, oscillator phase-locking,
    multi-agent state arbitration).
    """

    @staticmethod
    def observe(branches: Sequence[EWMBranch]) -> Dict[str, object]:
        if not branches:
            raise ValueError("Ensemble must be non-empty.")
        weights = np.array([b.weight for b in branches], dtype=np.float64)
        w_sum = float(np.sum(weights))
        if w_sum <= 0.0:
            raise ValueError("Total ensemble weight sum(A_i * V_i) must be positive.")

        p = weights / w_sum
        x_obs = float(np.sum(p * np.array([b.x for b in branches])))
        t_obs = float(np.sum(p * np.array([b.t for b in branches])))
        f_obs = float(np.sum(p * np.array([b.f for b in branches])))
        lam_geom = float(math.exp(np.sum(p * np.log([b.lam for b in branches]))))

        # Circular phase average and coherence order parameter C in [0, 1]
        phasors = weights * np.exp(1j * np.array([b.phi for b in branches]))
        total_phasor = np.sum(phasors)
        phi_obs = float(np.angle(total_phasor) % (2.0 * math.pi))
        coherence = float(abs(total_phasor) / w_sum)

        # Shannon entropy S >= 0 (0 * ln 0 := 0)
        nz = p[p > 0.0]
        entropy = float(-np.sum(nz * np.log(nz)))

        # Deterministic winner-take-all readout
        winner_idx = int(np.argmax(weights))

        return {
            "x_obs": x_obs,
            "t_obs": t_obs,
            "f_obs": f_obs,
            "phi_obs_rad": phi_obs,
            "lam_geom": lam_geom,
            "coherence_C": coherence,
            "entropy_S": entropy,
            "winner_idx": winner_idx,
            "winner": branches[winner_idx],
        }


# ===========================================================================
# Section 2: Patent 1 v2 Mass-Knot Discrete Lattice (mass_knot_lattice)
# ===========================================================================

from dataclasses import dataclass
from typing import List, Tuple


def _to_signed_twos_comp(value: int, bits: int) -> int:
    """Wrap integer into signed two's-complement range [-2^(bits-1), 2^(bits-1)-1]."""
    mask = (1 << bits) - 1
    v = value & mask
    sign_bit = 1 << (bits - 1)
    if v & sign_bit:
        v -= 1 << bits
    return v


def mass_knot_taps_int(
    half_base: int,
    mode: int = 0,
    phase: int = 0,
    word_width: int = 24,
    conserving: bool = True,
) -> Tuple[int, int, int, int, int, int, int]:
    """
    Overflow-safe integer 7-site mass-knot excitation kernel mirroring the
    SystemVerilog `mass_knot_source` module (W+1 bit signed outputs).

    Offsets relative to center site j0:
      conserving=True  : [-h, -h, +h, +2h, +h, -h, -h]  (sum == 0 identically)
      conserving=False : [-h, -h, +h, +4h, +h, -h, -h]  (sum == +2h = +A)

    Operating modes:
      mode=0 : static amplitude h = half_base
      mode=1 : 16-cycle periodic waveform indexed by phase[3:2]:
                 0..3   -> +half_base
                 4..7   -> 0
                 8..11  -> -half_base
                 12..15 -> 0
    """
    if word_width < 4:
        raise ValueError("word_width must be >= 4.")
    min_hb = -(1 << (word_width - 2))
    max_hb = (1 << (word_width - 2)) - 1
    if not (min_hb <= half_base <= max_hb):
        raise ValueError(
            f"half_base={half_base} out of signed [{word_width - 1}-bit] range "
            f"[{min_hb}, {max_hb}]."
        )

    h = half_base
    if mode == 1:
        quadrant = (phase >> 2) & 0x3
        if quadrant == 0:
            h = half_base
        elif quadrant == 2:
            h = -half_base
        else:
            h = 0
    elif mode != 0:
        raise ValueError("mode must be 0 (static) or 1 (16-cycle).")

    out_bits = word_width + 1 if conserving else word_width + 2
    center = (h << 1) if conserving else (h << 2)
    taps = (-h, -h, h, center, h, -h, -h)
    return tuple(_to_signed_twos_comp(t, out_bits) for t in taps)  # type: ignore[return-value]


def mass_knot_taps_float(
    amplitude: float,
    mode: int = 0,
    phase: int = 0,
    conserving: bool = True,
) -> Tuple[float, float, float, float, float, float, float]:
    """
    Floating-point 7-site mass-knot excitation kernel (A = 2H):
      conserving=True  : [-A/2, -A/2, +A/2, +A, +A/2, -A/2, -A/2] (sum = 0)
      conserving=False : [-A/2, -A/2, +A/2, +2A, +A/2, -A/2, -A/2] (sum = +A)
    """
    a = amplitude
    if mode == 1:
        quadrant = (phase >> 2) & 0x3
        if quadrant == 0:
            a = amplitude
        elif quadrant == 2:
            a = -amplitude
        else:
            a = 0.0
    elif mode != 0:
        raise ValueError("mode must be 0 (static) or 1 (16-cycle).")

    half = a / 2.0
    center = a if conserving else 2.0 * a
    return (-half, -half, half, center, half, -half, -half)


@dataclass
class ConservationReport:
    """Verification report for discrete momentum conservation."""

    steps: int
    p_initial: int | float
    p_final: int | float
    max_abs_drift: int | float
    max_abs_u: int | float
    max_abs_pi: int | float
    conserved_exact: bool


class MassKnotLattice1D:
    """
    1D periodic symplectic Euler (kick-drift) discrete physical lattice.

    Supports two modes:
      - Integer shift/add/sub multiplier-free mode (`use_integer=True`), matching
        `mass_knot_lattice_top` RTL bit-for-bit using arbitrary-width or
        bounded signed state registers.
      - Floating-point reference mode (`use_integer=False`).
    """

    def __init__(
        self,
        num_sites: int = 16,
        j0: int = 8,
        use_integer: bool = True,
        word_width: int = 24,
        state_width: int = 40,
        c0sq_shift: int = 0,
        dt_shift: int = 4,
        dt_float: float = 0.0625,
        c0sq_float: float = 1.0,
        conserving: bool = True,
    ):
        if num_sites < 7:
            raise ValueError("Periodic ring requires num_sites >= 7 for 7-site kernel.")
        if c0sq_shift < 0 or dt_shift < 0:
            raise ValueError("Shift exponents must be non-negative.")

        self.num_sites = num_sites
        self.j0 = j0 % num_sites
        self.use_integer = use_integer
        self.word_width = word_width
        self.state_width = state_width
        self.c0sq_shift = c0sq_shift
        self.dt_shift = dt_shift
        self.dt_float = dt_float
        self.c0sq_float = c0sq_float
        self.conserving = conserving

        self.phase: int = 0
        self.step_count: int = 0

        if use_integer:
            self.u_int: List[int] = [0] * num_sites
            self.pi_int: List[int] = [0] * num_sites
        else:
            self.u_flt: List[float] = [0.0] * num_sites
            self.pi_flt: List[float] = [0.0] * num_sites

    def momentum_sum(self) -> int | float:
        if self.use_integer:
            return sum(self.pi_int)
        return sum(self.pi_flt)

    def step(self, half_base_or_amp: int | float, mode: int = 1) -> None:
        """Advance the lattice by one symplectic Euler kick-drift step."""
        n = self.num_sites
        j0 = self.j0
        offsets = (-3, -2, -1, 0, 1, 2, 3)

        if self.use_integer:
            taps = mass_knot_taps_int(
                half_base=int(half_base_or_amp),
                mode=mode,
                phase=self.phase,
                word_width=self.word_width,
                conserving=self.conserving,
            )
            src = [0] * n
            for off, val in zip(offsets, taps):
                src[(j0 + off) % n] = val

            pi_next = [0] * n
            u_next = [0] * n
            for j in range(n):
                lap = (self.u_int[(j + 1) % n] + self.u_int[(j - 1) % n]) - (
                    self.u_int[j] << 1
                )
                kick = self.pi_int[j] + (lap << self.c0sq_shift) + src[j]
                pi_next[j] = _to_signed_twos_comp(kick, self.state_width)
                drift = self.u_int[j] + (pi_next[j] >> self.dt_shift)
                u_next[j] = _to_signed_twos_comp(drift, self.state_width)

            self.pi_int = pi_next
            self.u_int = u_next
        else:
            taps_f = mass_knot_taps_float(
                amplitude=float(half_base_or_amp),
                mode=mode,
                phase=self.phase,
                conserving=self.conserving,
            )
            src_f = [0.0] * n
            for off, val_f in zip(offsets, taps_f):
                src_f[(j0 + off) % n] = val_f

            pi_next_f = [0.0] * n
            u_next_f = [0.0] * n
            for j in range(n):
                lap_f = (
                    self.u_flt[(j + 1) % n] - 2.0 * self.u_flt[j] + self.u_flt[(j - 1) % n]
                )
                pi_next_f[j] = self.pi_flt[j] + self.dt_float * (
                    self.c0sq_float * lap_f + src_f[j]
                )
                u_next_f[j] = self.u_flt[j] + self.dt_float * pi_next_f[j]

            self.pi_flt = pi_next_f
            self.u_flt = u_next_f

        self.phase = (self.phase + 1) & 0xF
        self.step_count += 1

    def run_and_check(
        self,
        steps: int,
        half_base_or_amp: int | float,
        mode: int = 1,
        float_tol: float = 1e-10,
    ) -> ConservationReport:
        """Run `steps` symplectic updates and verify momentum conservation."""
        p_init = self.momentum_sum()
        max_drift: int | float = 0 if self.use_integer else 0.0
        max_u: int | float = 0 if self.use_integer else 0.0
        max_pi: int | float = 0 if self.use_integer else 0.0

        for _ in range(steps):
            self.step(half_base_or_amp, mode=mode)
            p_curr = self.momentum_sum()
            drift = abs(p_curr - p_init)
            if drift > max_drift:
                max_drift = drift
            if self.use_integer:
                cur_u = max(abs(v) for v in self.u_int)
                cur_pi = max(abs(v) for v in self.pi_int)
            else:
                cur_u = max(abs(v) for v in self.u_flt)
                cur_pi = max(abs(v) for v in self.pi_flt)
            if cur_u > max_u:
                max_u = cur_u
            if cur_pi > max_pi:
                max_pi = cur_pi

        p_final = self.momentum_sum()
        conserved = (max_drift == 0) if self.use_integer else (max_drift <= float_tol)
        return ConservationReport(
            steps=steps,
            p_initial=p_init,
            p_final=p_final,
            max_abs_drift=max_drift,
            max_abs_u=max_u,
            max_abs_pi=max_pi,
            conserved_exact=conserved,
        )


# ===========================================================================
# Section 3: Patent 2 v2 Omega-Node Behavioral Model (omega_node)
# ===========================================================================

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np


MASK_64 = 0xFFFFFFFFFFFFFFFF
MASK_32 = 0xFFFFFFFF


@dataclass(frozen=True)
class OmegaNodeStepResult:
    """Single-cycle behavioral output of the Omega-Node 2:1 recursion ALU."""

    omega_next: int
    popcount: int
    qrs_metric: int
    symmetry_snap: bool


class OmegaNodeALU:
    """
    Software behavioral model of the 64-bit `omeganodealu` 2:1 recursion core.
    """

    def __init__(
        self,
        initial_omega: int = 0,
        initial_prev: int = 0,
        rtl_literal: bool = False,
        qrs_mask: int = 0x000FFFFF,
        qrs_threshold: int = 0x0000FFFF,
    ):
        self.omega_n: int = initial_omega & MASK_64
        self.omega_prev: int = initial_prev & MASK_64
        self.rtl_literal = rtl_literal
        self.qrs_mask = 0x0000FFFF if rtl_literal else (qrs_mask & MASK_32)
        self.qrs_threshold = 0x0000FFFF if rtl_literal else (qrs_threshold & MASK_32)
        self.snap_count: int = 0
        self.history: List[OmegaNodeStepResult] = []

    def reset(self) -> None:
        self.omega_n = 0
        self.omega_prev = 0

    def step(
        self, omega_n_override: int | None = None, omega_prev_override: int | None = None
    ) -> OmegaNodeStepResult:
        """Execute one deterministic 2:1 recursion cycle with legality gating."""
        cur = self.omega_n if omega_n_override is None else (omega_n_override & MASK_64)
        prv = self.omega_prev if omega_prev_override is None else (omega_prev_override & MASK_64)

        xor_state = cur ^ prv
        popcount = xor_state.bit_count()

        low_masked = cur & self.qrs_mask
        qrs_metric = ((popcount << 4) ^ low_masked) & MASK_32
        symmetry_snap = qrs_metric > self.qrs_threshold

        if symmetry_snap:
            omega_next = 0
            self.snap_count += 1
        else:
            omega_next = (cur + (prv >> 1) + popcount) & MASK_64

        self.omega_prev = cur
        self.omega_n = omega_next

        res = OmegaNodeStepResult(
            omega_next=omega_next,
            popcount=popcount,
            qrs_metric=qrs_metric,
            symmetry_snap=symmetry_snap,
        )
        self.history.append(res)
        return res


def omega_outputs_to_ewm_branches(
    results: Sequence[OmegaNodeStepResult],
    base_freq: float = 10.0,
) -> List[EWMBranch]:
    """
    Integration helper converting a sequence of OmegaNodeALU outputs into
    domain-valid EWMBranch states for arbitration by EWMClassicalController.
    Snapped (null-state) outputs receive zero amplitude A=0.
    """
    branches: List[EWMBranch] = []
    for idx, r in enumerate(results):
        if r.symmetry_snap or r.omega_next == 0:
            amp = 0.0
            val = 0.0
            phase = 0.0
            lam = 1.0
        else:
            amp = 0.1 + 0.9 * (r.popcount / 64.0)
            val = 1.0 / (1.0 + (r.qrs_metric / 65536.0))
            phase = ((r.omega_next & 0xFFFF) / 65536.0) * (2.0 * math.pi)
            lam = 1.0 + (r.popcount / 64.0)
        branches.append(
            EWMBranch(
                A=amp,
                f=base_freq + float(idx),
                phi=phase,
                t=float(idx),
                lam=lam,
                V=val,
                x=float(idx),
            )
        )
    return branches


def arbitrate_and_pack_oame(
    results: Sequence[OmegaNodeStepResult],
    tile_id: int = 0,
    frame_index: int = 0,
    temp_offset_c: float = 0.0,
    wdm_channels: int = 16,
    oam_modes: int = 16,
) -> Tuple[Dict[str, object], bytes]:
    """
    End-to-end Patent 2 integration helper:
      OmegaNodeALU outputs -> EWMClassicalController arbitration -> OAME packet.
    Returns (observation_dict, oame_packet_bytes).
    """
    branches = omega_outputs_to_ewm_branches(results)
    if sum(b.weight for b in branches) <= 0.0:
        raise ValueError("All OmegaNode outputs snapped/null; cannot arbitrate non-positive weight.")
    obs = EWMClassicalController.observe(branches)

    engine = E8LatticeEngine(wdm_channels=wdm_channels, oam_modes=oam_modes)
    winner: EWMBranch = obs["winner"]  # type: ignore[assignment]
    # Populate the winner-indexed E8 node (bounded mod 240) with normalized amplitude
    node_idx = int(obs["winner_idx"]) % engine.num_nodes  # type: ignore[arg-type]
    engine.state_tensor[node_idx] = min(max(winner.A, 0.0), 1.0)
    phase_rad = np.full(
        (engine.num_nodes, wdm_channels, oam_modes),
        float(obs["phi_obs_rad"]),  # type: ignore[arg-type]
        dtype=np.float64,
    )
    pkt = engine.pack_tile_packet(
        tile_id=tile_id,
        frame_index=frame_index,
        phase_rad=phase_rad,
        temp_offset_c=temp_offset_c,
    )
    return obs, pkt


# ===========================================================================
# Section 4: Patent 3 v2 Software Engine (software_engine)
# ===========================================================================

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


# ===========================================================================
# Section 5: Patent 3 v2 Resonance Codex (resonance_codex)
# ===========================================================================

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


# ===========================================================================
# Section 6: Patent 3 v2 6-Stage GLS Compiler (gls_compiler)
# ===========================================================================

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple



# ---------------------------------------------------------------------------
# Stage 1: Lexer / Tokenizer
# ---------------------------------------------------------------------------

KEYWORDS = frozenset(
    {"motif", "glyph", "transform", "interfere", "with", "chaos", "render", "codex"}
)

TOKEN_SPEC = [
    ("COMMENT", r"//[^\n]*"),
    ("WS", r"[ \t\r\n]+"),
    ("FLOAT", r"-?\d+\.\d+"),
    ("INT", r"-?0x[0-9a-fA-F]+|-?\d+"),
    ("STRING", r'"[^"]*"'),
    ("IDENT", r"[A-Za-z_][A-Za-z0-9_]*"),
    ("LBRACE", r"\{"),
    ("RBRACE", r"\}"),
    ("LPAREN", r"\("),
    ("RPAREN", r"\)"),
    ("COLON", r":"),
    ("SEMI", r";"),
    ("COMMA", r","),
    ("PIPE", r"\|"),
]
_MASTER_RE = re.compile("|".join(f"(?P<{name}>{pat})" for name, pat in TOKEN_SPEC))


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


class GLSCompileError(SyntaxError):
    """Raised on lexing, parsing, or symbol-resolution errors."""


def lex_gls(source: str) -> List[Token]:
    """Stage 1: Tokenize declarative .gls source text."""
    tokens: List[Token] = []
    line = 1
    line_start = 0
    pos = 0
    while pos < len(source):
        m = _MASTER_RE.match(source, pos)
        if m is None:
            col = pos - line_start + 1
            raise GLSCompileError(f"Unexpected character {source[pos]!r} at line {line}, col {col}")
        kind = m.lastgroup
        val = m.group()
        col = pos - line_start + 1
        if kind == "WS":
            newlines = val.count("\n")
            if newlines:
                line += newlines
                line_start = m.start() + val.rfind("\n") + 1
        elif kind == "COMMENT":
            pass
        elif kind == "IDENT" and val in KEYWORDS:
            tokens.append(Token("KW", val, line, col))
        else:
            tokens.append(Token(kind or "UNKNOWN", val, line, col))
        pos = m.end()
    tokens.append(Token("EOF", "", line, pos - line_start + 1))
    return tokens


# ---------------------------------------------------------------------------
# Stage 2: Recursive-Descent AST Parser
# ---------------------------------------------------------------------------

@dataclass
class ASTNode:
    kind: str


@dataclass
class PropertyNode(ASTNode):
    key: str
    values: List[object] = field(default_factory=list)


@dataclass
class CallNode(ASTNode):
    func: str
    args: List[object] = field(default_factory=list)


@dataclass
class BlockDecl(ASTNode):
    name: Optional[str]
    secondary_name: Optional[str] = None
    properties: List[PropertyNode] = field(default_factory=list)
    calls: List[CallNode] = field(default_factory=list)


@dataclass
class ProgramNode(ASTNode):
    blocks: List[BlockDecl] = field(default_factory=list)


class GLSParser:
    """Stage 2: Recursive-descent parser enforcing depth and node count guards."""

    def __init__(self, tokens: List[Token], max_depth: int = 8, max_nodes: int = 50_000):
        self.tokens = tokens
        self.pos = 0
        self.max_depth = max_depth
        self.max_nodes = max_nodes
        self.node_count = 0

    def _track_node(self) -> None:
        self.node_count += 1
        if self.node_count > self.max_nodes:
            raise GLSCompileError(f"AST node limit exceeded ({self.max_nodes}).")

    def _peek(self) -> Token:
        return self.tokens[self.pos]

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _expect(self, kind: str, value: Optional[str] = None) -> Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            exp = f"{kind}({value})" if value else kind
            raise GLSCompileError(
                f"Expected {exp}, got {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}"
            )
        return self._advance()

    def _parse_value(self) -> object:
        tok = self._peek()
        if tok.kind == "INT":
            self._advance()
            return int(tok.value, 0)
        if tok.kind == "FLOAT":
            self._advance()
            return float(tok.value)
        if tok.kind == "STRING":
            self._advance()
            return tok.value[1:-1]
        if tok.kind in ("IDENT", "KW"):
            self._advance()
            return tok.value
        raise GLSCompileError(
            f"Expected value token, got {tok.kind}({tok.value!r}) at line {tok.line}, col {tok.col}"
        )

    def parse(self) -> ProgramNode:
        self._track_node()
        blocks: List[BlockDecl] = []
        while self._peek().kind != "EOF":
            blocks.append(self._parse_block(depth=1))
        return ProgramNode(kind="ProgramNode", blocks=blocks)

    def _parse_block(self, depth: int) -> BlockDecl:
        if depth > self.max_depth:
            raise GLSCompileError(f"Max recursion depth exceeded ({self.max_depth}).")
        self._track_node()
        kw = self._expect("KW").value
        name: Optional[str] = None
        secondary: Optional[str] = None

        if kw in ("motif", "glyph", "transform", "render", "codex"):
            name = self._expect("IDENT").value
        elif kw == "interfere":
            name = self._expect("IDENT").value
            self._expect("KW", "with")
            secondary = self._expect("IDENT").value
        # `chaos` takes no header name

        self._expect("LBRACE")
        props: List[PropertyNode] = []
        calls: List[CallNode] = []

        while self._peek().kind != "RBRACE":
            if self._peek().kind == "EOF":
                raise GLSCompileError("Unterminated block; missing '}'.")
            ident = self._expect("IDENT")
            if self._peek().kind == "LPAREN":
                # Function call e.g. rotate(45);
                self._advance()
                args: List[object] = []
                if self._peek().kind != "RPAREN":
                    args.append(self._parse_value())
                    while self._peek().kind == "COMMA":
                        self._advance()
                        args.append(self._parse_value())
                self._expect("RPAREN")
                self._expect("SEMI")
                self._track_node()
                calls.append(CallNode(kind="CallNode", func=ident.value, args=args))
            else:
                # Property assignment e.g. base: hexagon; or resolution: 1280, 720;
                self._expect("COLON")
                vals: List[object] = [self._parse_value()]
                while self._peek().kind in ("COMMA", "PIPE"):
                    self._advance()
                    vals.append(self._parse_value())
                self._expect("SEMI")
                self._track_node()
                props.append(PropertyNode(kind="PropertyNode", key=ident.value, values=vals))

        self._expect("RBRACE")
        kind_map = {
            "motif": "MotifDecl",
            "glyph": "GlyphDecl",
            "transform": "TransformDecl",
            "interfere": "InterfereDecl",
            "chaos": "ChaosDecl",
            "render": "RenderDecl",
            "codex": "CodexDecl",
        }
        return BlockDecl(
            kind=kind_map[kw],
            name=name,
            secondary_name=secondary,
            properties=props,
            calls=calls,
        )


# ---------------------------------------------------------------------------
# Stage 3: Symbol Resolver & Codex Querier
# ---------------------------------------------------------------------------

@dataclass
class SymbolTable:
    motifs: Dict[str, BlockDecl] = field(default_factory=dict)
    glyphs: Dict[str, BlockDecl] = field(default_factory=dict)
    transforms: List[BlockDecl] = field(default_factory=list)
    interferences: List[BlockDecl] = field(default_factory=list)
    chaos_blocks: List[BlockDecl] = field(default_factory=list)
    renders: List[BlockDecl] = field(default_factory=list)
    codex_refs: Dict[str, BlockDecl] = field(default_factory=dict)
    resolved_codex_entries: Dict[str, object] = field(default_factory=dict)


def resolve_symbols(program: ProgramNode, codex: Optional[HarmonicCodex] = None) -> SymbolTable:
    """Stage 3: Resolve declared symbols and query optional HarmonicCodex."""
    sym = SymbolTable()
    for blk in program.blocks:
        if blk.kind == "MotifDecl" and blk.name:
            sym.motifs[blk.name] = blk
        elif blk.kind == "GlyphDecl" and blk.name:
            sym.glyphs[blk.name] = blk
        elif blk.kind == "TransformDecl":
            sym.transforms.append(blk)
        elif blk.kind == "InterfereDecl":
            sym.interferences.append(blk)
        elif blk.kind == "ChaosDecl":
            sym.chaos_blocks.append(blk)
        elif blk.kind == "RenderDecl":
            sym.renders.append(blk)
        elif blk.kind == "CodexDecl" and blk.name:
            sym.codex_refs[blk.name] = blk
            if codex is not None:
                entry = codex.get_by_name(blk.name)
                if entry is not None:
                    sym.resolved_codex_entries[blk.name] = entry
    return sym


# ---------------------------------------------------------------------------
# Stage 4: Evaluator & Scene Graph Builder
# ---------------------------------------------------------------------------

@dataclass
class SceneNode:
    name: str
    node_type: str
    params: Dict[str, List[object]] = field(default_factory=dict)
    transforms: List[Tuple[str, List[object]]] = field(default_factory=list)
    attractor_guard: Optional[str] = None


@dataclass
class SceneGraph:
    nodes: Dict[str, SceneNode] = field(default_factory=dict)
    edges: List[Tuple[str, str, str, float]] = field(default_factory=list)
    chaos_cfg: Dict[str, List[object]] = field(default_factory=dict)
    render_cfg: Dict[str, List[object]] = field(default_factory=dict)


def build_scene_graph(sym: SymbolTable) -> SceneGraph:
    """Stage 4: Evaluate symbols into a normalized SceneGraph."""
    sg = SceneGraph()

    for name, blk in sym.motifs.items():
        params = {p.key: p.values for p in blk.properties}
        sg.nodes[name] = SceneNode(name=name, node_type="motif", params=params)

    for name, blk in sym.glyphs.items():
        params = {p.key: p.values for p in blk.properties}
        sg.nodes[name] = SceneNode(name=name, node_type="glyph", params=params)

    for t_blk in sym.transforms:
        if t_blk.name and t_blk.name in sg.nodes:
            for c in t_blk.calls:
                sg.nodes[t_blk.name].transforms.append((c.func, c.args))

    for i_blk in sym.interferences:
        props = {p.key: p.values for p in i_blk.properties}
        mode = str(props.get("mode", ["overlap"])[0])
        threshold = float(props.get("threshold", [0.5])[0])  # type: ignore[arg-type]
        if i_blk.name and i_blk.secondary_name:
            sg.edges.append((i_blk.name, i_blk.secondary_name, mode, threshold))

    if sym.chaos_blocks:
        for p in sym.chaos_blocks[-1].properties:
            sg.chaos_cfg[p.key] = p.values
        # Mark attractor template guard when high sensitivity is requested
        sens = float(sg.chaos_cfg.get("sensitivity", [0.0])[0])  # type: ignore[arg-type]
        if sens > 0.0:
            for node in sg.nodes.values():
                node.attractor_guard = DEFAULT_ATTRACTOR_TEMPLATE

    if sym.renders:
        for p in sym.renders[-1].properties:
            sg.render_cfg[p.key] = p.values

    return sg


# ---------------------------------------------------------------------------
# Stage 5: Multi-Stage IR Lowering (Field -> Node -> Geometry -> Knot IR)
# ---------------------------------------------------------------------------

@dataclass
class FieldIR:
    entities: List[str]
    couplings: List[Tuple[str, str, str, float]]


@dataclass
class NodeIR:
    nodes: List[Dict[str, object]]
    couplings: List[Tuple[str, str, str, float]]


@dataclass
class GeometryIR:
    primitives: List[Dict[str, object]]
    interactions: List[Dict[str, object]]


@dataclass
class KnotIR:
    target: str
    resolution: Tuple[int, int]
    knot_ops: List[Dict[str, object]]
    attractor_guard: Optional[str]


def lower_to_knot_ir(
    sg: SceneGraph,
) -> Tuple[FieldIR, NodeIR, GeometryIR, KnotIR]:
    """Stage 5: Sequential lowering through Field IR -> Node IR -> Geometry IR -> Knot IR."""
    field_ir = FieldIR(entities=sorted(sg.nodes.keys()), couplings=list(sg.edges))

    node_ir = NodeIR(
        nodes=[
            {
                "name": n.name,
                "type": n.node_type,
                "params": n.params,
                "transforms": n.transforms,
                "attractor_guard": n.attractor_guard,
            }
            for n in sg.nodes.values()
        ],
        couplings=list(field_ir.couplings),
    )

    primitives = [
        {
            "id": nd["name"],
            "kind": nd["type"],
            "transform_count": len(nd["transforms"]),  # type: ignore[arg-type]
            "params": nd["params"],
        }
        for nd in node_ir.nodes
    ]
    interactions = [
        {"a": a, "b": b, "mode": mode, "threshold": thresh}
        for (a, b, mode, thresh) in node_ir.couplings
    ]
    geom_ir = GeometryIR(primitives=primitives, interactions=interactions)

    target = str(sg.render_cfg.get("target", ["python"])[0])
    res_vals = sg.render_cfg.get("resolution", [1024, 1024])
    resolution = (int(res_vals[0]), int(res_vals[1])) if len(res_vals) >= 2 else (1024, 1024)  # type: ignore[arg-type]

    knot_ops: List[Dict[str, object]] = []
    for p in geom_ir.primitives:
        knot_ops.append({"op": "EMIT_NODE", "id": p["id"], "kind": p["kind"]})
    for ix in geom_ir.interactions:
        knot_ops.append({"op": "INTERFERE", **ix})

    guard = next(
        (n.attractor_guard for n in sg.nodes.values() if n.attractor_guard), None
    )
    knot_ir = KnotIR(
        target=target,
        resolution=resolution,
        knot_ops=knot_ops,
        attractor_guard=guard,
    )
    return field_ir, node_ir, geom_ir, knot_ir


# ---------------------------------------------------------------------------
# Stage 6: Code Emitter (C++20 and Python)
# ---------------------------------------------------------------------------

def emit_cpp20(knot_ir: KnotIR) -> str:
    lines = [
        "// Auto-generated by omnifold_sdk.gls_compiler (Knot IR -> C++20)",
        "#pragma once",
        "#include <cstdint>",
        "#include <string_view>",
        "#include <vector>",
        "",
        "namespace omnifold::gls {",
        "",
        "struct KnotOp {",
        "    std::string_view op;",
        "    std::string_view label;",
        "    double threshold;",
        "};",
        "",
        f"inline constexpr int kWidth = {knot_ir.resolution[0]};",
        f"inline constexpr int kHeight = {knot_ir.resolution[1]};",
        f'inline constexpr std::string_view kAttractorGuard = "{knot_ir.attractor_guard or "none"}";',
        "",
        "inline std::vector<KnotOp> build_knot_program() {",
        "    return {",
    ]
    for op in knot_ir.knot_ops:
        label = op.get("id") or f"{op.get('a')}->{op.get('b')}:{op.get('mode')}"
        thresh = float(op.get("threshold", 0.0))  # type: ignore[arg-type]
        lines.append(f'        {{"{op["op"]}", "{label}", {thresh:.6f}}},')
    lines.extend(["    };", "}", "", "} // namespace omnifold::gls"])
    return "\n".join(lines) + "\n"


def emit_python(knot_ir: KnotIR) -> str:
    lines = [
        "# Auto-generated by omnifold_sdk.gls_compiler (Knot IR -> Python)",
        f"RESOLUTION = {knot_ir.resolution!r}",
        f"ATTRACTOR_GUARD = {knot_ir.attractor_guard!r}",
        f"KNOT_OPS = {knot_ir.knot_ops!r}",
        "",
        "def run_knot_program():",
        "    return {'resolution': RESOLUTION, 'attractor_guard': ATTRACTOR_GUARD, 'ops': KNOT_OPS}",
    ]
    return "\n".join(lines) + "\n"


@dataclass
class GLSCompileResult:
    """Complete output of the 6-stage .gls compiler pipeline."""

    tokens: List[Token]
    ast: ProgramNode
    symbols: SymbolTable
    scene_graph: SceneGraph
    field_ir: FieldIR
    node_ir: NodeIR
    geometry_ir: GeometryIR
    knot_ir: KnotIR
    emitted_code: str
    emit_target: str


def compile_gls(
    source: str,
    emit_target: str = "cpp20",
    codex: Optional[HarmonicCodex] = None,
    max_depth: int = 8,
    max_nodes: int = 50_000,
) -> GLSCompileResult:
    """Run all 6 stages of the declarative .gls compiler pipeline."""
    tokens = lex_gls(source)
    ast = GLSParser(tokens, max_depth=max_depth, max_nodes=max_nodes).parse()
    symbols = resolve_symbols(ast, codex=codex)
    sg = build_scene_graph(symbols)
    field_ir, node_ir, geom_ir, knot_ir = lower_to_knot_ir(sg)

    tgt = emit_target.lower()
    if tgt == "cpp20":
        code = emit_cpp20(knot_ir)
    elif tgt == "python":
        code = emit_python(knot_ir)
    else:
        raise ValueError(f"Unsupported emit_target {emit_target!r}; choose 'cpp20' or 'python'.")

    return GLSCompileResult(
        tokens=tokens,
        ast=ast,
        symbols=symbols,
        scene_graph=sg,
        field_ir=field_ir,
        node_ir=node_ir,
        geometry_ir=geom_ir,
        knot_ir=knot_ir,
        emitted_code=code,
        emit_target=tgt,
    )


# ===========================================================================
# Section 7: Comprehensive Self-Test & Demo Runner
# ===========================================================================

import json
import math
import unittest
from fractions import Fraction

import numpy as np



class TestCoreLattice(unittest.TestCase):
    def test_prime_exponent_rational_ops(self) -> None:
        a = PrimeExponentRational.from_fraction(Fraction(3, 4), num_primes=8)
        b = PrimeExponentRational.from_fraction(Fraction(10, 9), num_primes=8)
        self.assertEqual(a.mul(b).to_fraction(), Fraction(5, 6))
        self.assertEqual(a.div(b).to_fraction(), Fraction(27, 40))
        self.assertEqual(a.gcd(b).to_fraction(), Fraction(1, 36))
        self.assertEqual(a.lcm(b).to_fraction(), Fraction(30, 1))
        self.assertEqual(a.pow(3).to_fraction(), Fraction(27, 64))

    def test_prime_exponent_basis_overflow_rejected(self) -> None:
        # 23 is the 9th prime, outside num_primes=8
        with self.assertRaises(ValueError):
            PrimeExponentRational.from_fraction(Fraction(23, 2), num_primes=8)

    def test_gf257_full_period_permutation(self) -> None:
        stepper = GF257PhaseStepper(step=13, initial=0)
        seq = stepper.generate(257)
        self.assertEqual(len(set(seq)), 257)
        self.assertEqual(seq[-1], 0)
        with self.assertRaises(ValueError):
            GF257PhaseStepper(step=257)

    def test_e8_roots_and_diffusion_40x10(self) -> None:
        eng = E8LatticeEngine(wdm_channels=40, oam_modes=10)
        self.assertFalse(eng.is_divider_free_mean)
        self.assertEqual(eng.e8_coords.shape, (240, 8))
        norms = np.linalg.norm(eng.e8_coords, axis=1)
        self.assertTrue(np.allclose(norms, math.sqrt(2.0)))
        self.assertEqual(eng.neighbors.shape, (240, 16))

        eng.inject_phase_shock(target_node=42, magnitude=5.0, seed=42)
        float_before = float(np.sum(eng.state_tensor))
        events = eng.evaluate_and_rebalance_float(threshold=0.10, damping=0.35)
        float_after = float(np.sum(eng.state_tensor))
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["node"], 42)
        self.assertEqual(len(str(events[0]["hash"])), 64)
        self.assertLess(abs(float_after - float_before), 1e-10)

        delta_int = eng.rebalance_fixed_multiplier_free(target_node=42, damping_shift=2)
        self.assertEqual(delta_int, 0)

    def test_e8_power_of_two_divider_free_mode(self) -> None:
        eng = E8LatticeEngine(wdm_channels=16, oam_modes=16)
        self.assertTrue(eng.is_divider_free_mean)
        self.assertEqual(eng.mean_shift, 8)
        eng.inject_phase_shock(target_node=7, magnitude=3.0, seed=99)
        delta = eng.rebalance_fixed_multiplier_free(target_node=7, damping_shift=2)
        self.assertEqual(delta, 0)

    def test_oame_pack_unpack_round_trip(self) -> None:
        eng = E8LatticeEngine(wdm_channels=40, oam_modes=10)
        rng = np.random.default_rng(7)
        eng.state_tensor[:] = rng.uniform(0.0, 1.0, size=(240, 40, 10))
        phases = rng.uniform(0.0, 2.0 * np.pi, size=(240, 40, 10))
        temp_c = 1.25
        pkt = eng.pack_tile_packet(tile_id=5, frame_index=12, phase_rad=phases, temp_offset_c=temp_c)
        self.assertEqual(len(pkt), OAME_HEADER_SIZE + 240 * 40 * 10 * 3)
        self.assertEqual(len(pkt), 288_016)

        decoded = E8LatticeEngine.unpack_tile_packet(pkt, num_nodes=240, wdm_channels=40, oam_modes=10)
        self.assertEqual(decoded.tile_id, 5)
        self.assertEqual(decoded.frame_index, 12)
        self.assertAlmostEqual(decoded.temp_offset_c, temp_c, places=2)
        self.assertLess(np.max(np.abs(decoded.amp_norm - eng.state_tensor)), 1.0 / 255.0 + 1e-9)

        expected_phase = (phases + 0.05 * temp_c) % (2.0 * np.pi)
        diff = np.abs(np.angle(np.exp(1j * (decoded.phase_comp_rad - expected_phase))))
        self.assertLess(np.max(diff), 2.0 * np.pi / 65535.0 + 1e-6)

    def test_ewm_monoid_and_observation(self) -> None:
        b1 = EWMBranch(A=1.0, f=10.0, phi=math.radians(359.0), t=0.0, lam=2.0, V=1.0, x=0.0)
        b2 = EWMBranch(A=1.0, f=10.0, phi=math.radians(1.0), t=1.0, lam=8.0, V=1.0, x=4.0)
        b3 = EWMBranch(A=2.0, f=5.0, phi=math.radians(0.0), t=2.0, lam=4.0, V=0.5, x=2.0)

        lhs = b1.compose(b2).compose(b3)
        rhs = b1.compose(b2.compose(b3))
        self.assertAlmostEqual(lhs.A, rhs.A)
        self.assertAlmostEqual(lhs.lam, rhs.lam)
        self.assertAlmostEqual(lhs.x, rhs.x)

        obs = EWMClassicalController.observe([b1, b2])
        phi_obs = float(obs["phi_obs_rad"])  # type: ignore[arg-type]
        self.assertTrue(phi_obs < 1e-12 or abs(phi_obs - 2.0 * math.pi) < 1e-12)
        self.assertAlmostEqual(float(obs["lam_geom"]), 4.0)  # type: ignore[arg-type]
        self.assertGreater(float(obs["coherence_C"]), 0.999)  # type: ignore[arg-type]
        self.assertGreaterEqual(float(obs["entropy_S"]), 0.0)  # type: ignore[arg-type]


class TestPatent1MassKnotLattice(unittest.TestCase):
    def test_kernel_worst_case_overflow_safe(self) -> None:
        # W=24, worst-case half_base = -2^22 = -4,194,304, mode=1, phase=8 (negated)
        taps = mass_knot_taps_int(half_base=-4_194_304, mode=1, phase=8, word_width=24)
        self.assertEqual(taps[3], 8_388_608)
        self.assertEqual(sum(taps), 0)

    def test_kernel_non_conserving_embodiment(self) -> None:
        taps_i = mass_knot_taps_int(half_base=100, mode=0, conserving=False)
        self.assertEqual(sum(taps_i), 200)
        taps_f = mass_knot_taps_float(amplitude=2.0, mode=0, conserving=False)
        self.assertAlmostEqual(sum(taps_f), 2.0)

    def test_integer_ring_exact_momentum_conservation(self) -> None:
        # Mode 1, 500 steps
        lat1 = MassKnotLattice1D(num_sites=16, j0=8, use_integer=True, word_width=24, state_width=40)
        rep1 = lat1.run_and_check(steps=500, half_base_or_amp=1024, mode=1)
        self.assertTrue(rep1.conserved_exact)
        self.assertEqual(rep1.p_initial, 0)
        self.assertEqual(rep1.p_final, 0)
        self.assertEqual(rep1.max_abs_drift, 0)

        # Periodic wrap-around with nonzero initial momentum
        lat2 = MassKnotLattice1D(num_sites=16, j0=15, use_integer=True, word_width=24, state_width=40)
        lat2.pi_int[0] = 80
        rep2 = lat2.run_and_check(steps=200, half_base_or_amp=256, mode=1)
        self.assertTrue(rep2.conserved_exact)
        self.assertEqual(rep2.p_initial, 80)
        self.assertEqual(rep2.p_final, 80)

    def test_float_ring_momentum_conservation(self) -> None:
        lat = MassKnotLattice1D(num_sites=20, j0=2, use_integer=False, dt_float=0.05)
        rep = lat.run_and_check(steps=200, half_base_or_amp=1.5, mode=1)
        self.assertTrue(rep.conserved_exact)
        self.assertLess(rep.max_abs_drift, 1e-10)


class TestPatent2OmegaNode(unittest.TestCase):
    def test_rtl_literal_mode(self) -> None:
        alu = OmegaNodeALU(initial_omega=0x1234, initial_prev=0x00FF, rtl_literal=True)
        res = alu.step()
        expected_pop = (0x1234 ^ 0x00FF).bit_count()
        self.assertEqual(res.popcount, expected_pop)
        self.assertFalse(res.symmetry_snap)
        self.assertEqual(res.omega_next, 0x1234 + (0x00FF >> 1) + expected_pop)

    def test_calibrated_symmetry_snap_wipe(self) -> None:
        alu = OmegaNodeALU(
            initial_omega=0x00020000,
            initial_prev=0x00000001,
            rtl_literal=False,
            qrs_mask=0x000FFFFF,
            qrs_threshold=0x0000FFFF,
        )
        res = alu.step()
        self.assertTrue(res.symmetry_snap)
        self.assertEqual(res.omega_next, 0)
        self.assertEqual(alu.snap_count, 1)

    def test_omega_to_ewm_to_oame_bridge(self) -> None:
        alu = OmegaNodeALU(initial_omega=0x00AB, initial_prev=0x0013, rtl_literal=False)
        outputs = [alu.step() for _ in range(5)]
        obs, pkt = arbitrate_and_pack_oame(
            outputs, tile_id=3, frame_index=9, temp_offset_c=0.5, wdm_channels=16, oam_modes=16
        )
        self.assertIn("winner_idx", obs)
        self.assertEqual(len(pkt), OAME_HEADER_SIZE + 240 * 16 * 16 * 3)
        dec = E8LatticeEngine.unpack_tile_packet(pkt, num_nodes=240, wdm_channels=16, oam_modes=16)
        self.assertEqual(dec.tile_id, 3)
        self.assertEqual(dec.frame_index, 9)


class TestPatent3SoftwareEngine(unittest.TestCase):
    def test_harmonic_hash_round_trip_and_cache_size(self) -> None:
        fields = HarmonicHashFields(
            parity_flag=1,
            resonance_class=11,
            pos_4d=0x0ABCDEF,
            variance_meta=0x12345678,
        )
        key = HarmonicHash.encode(fields)
        self.assertEqual(HarmonicHash.decode(key), fields)

        # Convenience sector/phase/amp constructor
        f2 = HarmonicHashFields.from_sector_phase_amp(record_id=42, sector=5, phase_u16=32768, amp_u8=200)
        self.assertEqual(decode_harmonic_hash(HarmonicHash.encode(f2)), f2)

        # Exact footprint math: 1M records = 8,000,000 bytes (~7.63 MiB)
        self.assertEqual(HarmonicHash.memory_footprint_bytes(1_000_000), 8_000_000)
        self.assertAlmostEqual(HarmonicHash.memory_footprint_mib(1_000_000), 8_000_000 / (1024 * 1024))

    def test_parity_blacklist_filter_and_table(self) -> None:
        keys = [encode_harmonic_hash(i % 2, i % 16, i * 17, i * 31) for i in range(100)]
        table = HarmonicHashTable(keys)
        self.assertEqual(table.nbytes, 800)
        even_bit0 = table.filter_candidates(require_even_bit0=True, require_even_popcount=False)
        self.assertEqual(len(even_bit0), 50)
        even_both = parity_blacklist_filter(keys, require_even_bit0=True, require_even_popcount=True)
        for k in even_both:
            self.assertEqual(int(k) & 1, 0)
            self.assertEqual(int(k).bit_count() & 1, 0)

    def test_sacks_spiral_router(self) -> None:
        router = SacksSpiralRouter(multiplier=13, offset=7, modulus=40)
        self.assertEqual(router.h_d(0), 7)
        self.assertEqual(router.h_d(1), 20)
        self.assertEqual(router.h_d(2), 33)
        traj = router.generate_trajectory(40)
        self.assertEqual(len({p.h_d for p in traj}), 40)  # gcd(13, 40) == 1 -> full cycle
        self.assertTrue(all(0 <= p.octant_sector <= 7 for p in traj))
        buckets = router.bucket_by_octant(40)
        self.assertEqual(sum(len(v) for v in buckets.values()), 40)

    def test_modular_stream_mask_round_trip(self) -> None:
        msg = b"Omnifold SDK Patent 3 deterministic stream mask test"
        enc = ModularStreamMask(seed=2026, delta_den=19, modulus_q=256, table="pi")
        masked = enc.mask_bytes(msg)
        self.assertNotEqual(masked, msg)

        dec = ModularStreamMask(seed=2026, delta_den=19, modulus_q=256, table="pi")
        self.assertEqual(dec.mask_bytes(masked), msg)

        enc.hop_seed(new_delta_den=37, mix=5)
        self.assertEqual(enc.delta_den, 37)


class TestPatent3CodexAndGLSCompiler(unittest.TestCase):
    def test_resonance_codex_integrity_and_json_round_trip(self) -> None:
        codex = HarmonicCodex(version="1.2.0")
        k1 = encode_harmonic_hash(0, 3, 100, 200)
        k2 = encode_harmonic_hash(0, 7, 300, 400)
        e1 = codex.register("HexRing", k1, category="motif", payload={"sides": 6}, lyapunov_max=0.0)
        e2 = codex.register("ChaosGlyph", k2, category="glyph", payload={"freq": 42}, lyapunov_max=0.35)
        self.assertIsNone(e1.attractor_ref)
        self.assertEqual(e2.attractor_ref, DEFAULT_ATTRACTOR_TEMPLATE)
        self.assertTrue(codex.verify_all())
        self.assertEqual(codex.get_by_hash(k1), e1)
        self.assertEqual(codex.get_by_name("ChaosGlyph"), e2)
        self.assertEqual(len(codex.query_by_category("motif")), 1)

        raw = codex.to_json()
        restored = HarmonicCodex.from_json(raw, verify=True)
        self.assertEqual(len(restored), 2)
        self.assertEqual(restored.manifest_sha256(), codex.manifest_sha256())

        # Tamper detection
        tampered = json.loads(raw)
        tampered["entries"][0]["payload"]["sides"] = 99
        with self.assertRaises(ValueError):
            HarmonicCodex.from_json(json.dumps(tampered), verify=True)

    def test_gls_6stage_compiler_cpp20_and_python(self) -> None:
        codex = HarmonicCodex()
        codex.register("HeptCodex", encode_harmonic_hash(0, 1, 7, 13), category="codex")

        gls_source = """
        // Sample declarative .gls program
        motif HexBase {
            base: hexagon;
            recurse: 3;
        }
        glyph WaveSig {
            base: HexBase;
            phase: 1.57;
            radiance: 0.9;
        }
        transform HexBase {
            rotate(45);
            scale(2, 2);
        }
        interfere HexBase with WaveSig {
            mode: overlap;
            threshold: 0.65;
        }
        chaos {
            sample: medium;
            attractors: 7;
            sensitivity: 0.2;
        }
        codex HeptCodex {
            index: 1001;
            stability: 0.1;
        }
        render MainScene {
            target: cpp20;
            resolution: 1280, 720;
        }
        """
        res_cpp = compile_gls(gls_source, emit_target="cpp20", codex=codex)
        self.assertEqual(len(res_cpp.ast.blocks), 7)
        self.assertIn("HeptCodex", res_cpp.symbols.resolved_codex_entries)
        self.assertEqual(res_cpp.knot_ir.resolution, (1280, 720))
        self.assertEqual(res_cpp.knot_ir.attractor_guard, DEFAULT_ATTRACTOR_TEMPLATE)
        self.assertIn("namespace omnifold::gls", res_cpp.emitted_code)
        self.assertIn("INTERFERE", res_cpp.emitted_code)

        res_py = compile_gls(gls_source, emit_target="python", codex=codex)
        self.assertIn("KNOT_OPS =", res_py.emitted_code)
        self.assertIn("def run_knot_program():", res_py.emitted_code)

        # Syntax error check
        with self.assertRaises(GLSCompileError):
            compile_gls("motif Broken { base: circle")


if __name__ == "__main__":
    unittest.main()