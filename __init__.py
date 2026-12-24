"""
omnifold_sdk
============
Modular, runnable Python package combining:
  - Verified baseline systems from `omega_lattice_suite.py` (`core_lattice`)
  - Patent 1 v2 behavioral design model (`mass_knot_lattice`)
  - Patent 2 v2 behavioral design model (`omega_node`)
  - Patent 3 v2 software execution engine, compiler, and taxonomy
    (`software_engine`, `gls_compiler`, `resonance_codex`)

CREDIBILITY & SCOPE NOTICE:
  - `core_lattice` implements verified classical mathematics, integer arithmetic,
    and signal/lattice algorithms.
  - `mass_knot_lattice` and `omega_node` are software behavioral models of the
    hardware RTL concepts in Patents 1 v2 and 2 v2; full FPGA/ASIC synthesis
    metrics (LUT, DSP, F_max, power) remain pending EDA verification.
  - `ModularStreamMask` is an experimental non-cryptographic PRNG/stream-masking
    primitive requiring standardized cryptographic evaluation (e.g., NIST SP
    800-22, TestU01, peer review) before any security-critical use.
  - No claim is made to prove the Riemann Hypothesis, derive physical constants,
    replace Born-rule quantum mechanics, or establish unproven PQC security.
"""

from .core_lattice import (
    OAME_HEADER_FMT,
    OAME_HEADER_SIZE,
    OAME_MAGIC,
    E8LatticeEngine,
    EWMBranch,
    EWMClassicalController,
    GF257PhaseStepper,
    OAMEPacket,
    PrimeExponentRational,
    generate_e8_roots,
)
from .gls_compiler import (
    GLSCompileError,
    GLSCompileResult,
    GLSParser,
    KnotIR,
    compile_gls,
    emit_cpp20,
    emit_python,
    lex_gls,
)
from .mass_knot_lattice import (
    ConservationReport,
    MassKnotLattice1D,
    mass_knot_taps_float,
    mass_knot_taps_int,
)
from .omega_node import (
    OmegaNodeALU,
    OmegaNodeStepResult,
    arbitrate_and_pack_oame,
    omega_outputs_to_ewm_branches,
)
from .resonance_codex import (
    DEFAULT_ATTRACTOR_TEMPLATE,
    CodexEntry,
    HarmonicCodex,
)
from .software_engine import (
    HarmonicHash,
    HarmonicHashFields,
    HarmonicHashTable,
    ModularStreamMask,
    SacksSpiralRouter,
    SpiralRoutePoint,
    decode_harmonic_hash,
    encode_harmonic_hash,
    parity_blacklist_filter,
)

__version__ = "1.0.0"

__all__ = [
    # Core / Verified
    "PrimeExponentRational",
    "GF257PhaseStepper",
    "E8LatticeEngine",
    "OAMEPacket",
    "OAME_MAGIC",
    "OAME_HEADER_FMT",
    "OAME_HEADER_SIZE",
    "generate_e8_roots",
    "EWMBranch",
    "EWMClassicalController",
    # Patent 1 v2
    "mass_knot_taps_int",
    "mass_knot_taps_float",
    "MassKnotLattice1D",
    "ConservationReport",
    # Patent 2 v2
    "OmegaNodeALU",
    "OmegaNodeStepResult",
    "omega_outputs_to_ewm_branches",
    "arbitrate_and_pack_oame",
    # Patent 3 v2
    "HarmonicHash",
    "HarmonicHashFields",
    "HarmonicHashTable",
    "encode_harmonic_hash",
    "decode_harmonic_hash",
    "parity_blacklist_filter",
    "SacksSpiralRouter",
    "SpiralRoutePoint",
    "ModularStreamMask",
    "CodexEntry",
    "HarmonicCodex",
    "DEFAULT_ATTRACTOR_TEMPLATE",
    "GLSCompileError",
    "GLSCompileResult",
    "GLSParser",
    "KnotIR",
    "lex_gls",
    "compile_gls",
    "emit_cpp20",
    "emit_python",
]
