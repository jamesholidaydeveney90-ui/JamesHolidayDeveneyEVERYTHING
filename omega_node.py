"""
omnifold_sdk.omega_node
=======================
Patent 2 v2 Software Behavioral Design Model:
  "Weightless Field-Native Geometric Artificial Intelligence Node (Omega-Node),
   Classical EWM Arbitration Controller, and Binary Macro-Tile Packet Serialization"

VERIFICATION STATUS:
  - Behavioral software model of the 64-bit `omeganodealu` 2:1 history-compressing
    recursion core, XOR + POPCNT parity, Q_rs legality metric, and Symmetry Snap
    register-wipe trap.
  - RTL Verification Note (from Patent 2 v2 Section 5):
      In the literal Verilog snippet, `qrs_metric = (popcount << 4) ^ (omega_n[31:0] & 0xFFFF)`
      is bounded <= 0xFFFF, so `qrs_metric > 0xFFFF` cannot fire unless the mask,
      shift, or threshold is calibrated. This model supports BOTH:
        * `rtl_literal=True`  : exact bit-for-bit match to the draft Verilog snippet
        * `rtl_literal=False` : configurable `qrs_mask` and `qrs_threshold` for
                                testing Symmetry Snap register-wipe behavior.
  - CMOS area/power/latency figures in the patent draft are design targets pending
    formal EDA synthesis and static timing verification.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .core_lattice import E8LatticeEngine, EWMBranch, EWMClassicalController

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
