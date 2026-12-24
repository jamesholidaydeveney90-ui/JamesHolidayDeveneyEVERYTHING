"""
omnifold_sdk.core_lattice
=========================
Verified / Baseline Computational Core derived from `omega_lattice_suite.py`
and cross-referenced against Patents 1 v2 and 2 v2.

VERIFICATION STATUS:
  - Verified mathematical & classical software algorithms:
      1. PrimeExponentRational : (Q+, *) ~= (direct sum Z, +) exact arithmetic
      2. GF257PhaseStepper     : Full-period additive recurrence mod 257
      3. E8LatticeEngine       : 240 minimal roots of norm sqrt(2) in R^8,
                                 16-neighbor float & fixed-point shift rebalancing,
                                 power-of-2 divider-free channel-mode option,
                                 SHA-256 anomaly audit logging, and binary OAME
                                 macro-tile packet pack/unpack
      4. EWMBranch / EWMClassicalController : Classical associative monoid
                                 composition separated from circular phase
                                 averaging, coherence C in [0, 1], Shannon
                                 entropy S >= 0, geometric mean lambda, and
                                 deterministic winner-take-all readout.

SCOPE & CREDIBILITY NOTE:
  Strictly implements verified classical mathematics, integer arithmetic, and
  signal/lattice algorithms. Makes NO claim to prove the Riemann Hypothesis,
  derive physical constants, replace Born-rule quantum mechanics, or achieve
  zero-variance quantum collapse.
"""

from __future__ import annotations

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
