"""
omnifold_sdk.mass_knot_lattice
==============================
Patent 1 v2 Software Behavioral Design Model:
  "Multiplier-Free Localized Excitation, Exact Prime-Exponent Arithmetic, and
   Hardware-Native Evolution of Discrete Physical Lattices"

VERIFICATION STATUS:
  - Prototype / behavioral software model faithfully mirroring the discrete
    symplectic Euler (kick-drift) equations and overflow-safe (W+1)-bit signed
    SystemVerilog RTL (`mass_knot_source` and `mass_knot_lattice_top`).
  - Full FPGA/ASIC synthesis metrics (LUT, DSP, F_max, power) remain pending
    EDA runs. This module makes NO unverified physics claims.
"""

from __future__ import annotations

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
