# omnifold_sdk

Modular, runnable Python package implementing both the verified computational baseline from `omega_lattice_suite.py` and the software-implemented design models across Provisional Patents 1 v2, 2 v2, and 3 v2.

## Verification Status & Credibility Notice

| Module | Source Baseline | Status | Notes |
| --- | --- | --- | --- |
| `core_lattice.py` | `omega_lattice_suite.py` / Patents 1–2 v2 | Verified classical math & software | Exact prime-exponent rationals, `GF(257)` stepper, 240-root E8 lattice (float, Q10 fixed-point, power-of-2 divider-free option), SHA-256 audit log, `OAME` pack/unpack, classical `EWM` controller |
| `mass_knot_lattice.py` | Patent 1 v2 | Prototype / behavioral RTL model | 1D periodic symplectic Euler lattice, 7-site zero-sum kernel (float & overflow-safe `(W+1)`-bit integer modes). Full FPGA/ASIC synthesis metrics pending EDA runs |
| `omega_node.py` | Patent 2 v2 | Prototype / behavioral RTL model | 64-bit `omeganodealu` 2:1 recursion, XOR + POPCNT, `Q_rs` legality gating & Symmetry Snap wipe (supports both `rtl_literal` Verilog match and calibrated threshold mode). CMOS target metrics pending EDA synthesis |
| `software_engine.py` | Patent 3 v2 | Software design implementation | 64-bit `HarmonicHash` (8 bytes/record; 1M records = 8,000,000 bytes / ~7.63 MiB), O(1) parity blacklist filter, `SacksSpiralRouter` (`H_d(n) = (13n + 7) mod 40`), and `ModularStreamMask` |
| `gls_compiler.py` | Patent 3 v2 | Software design implementation | 6-stage `.gls` compiler (Lexer -> AST Parser -> Symbol Resolver -> Scene Graph -> Field/Node/Geometry/Knot IR -> C++20/Python emitter) |
| `resonance_codex.py` | Patent 3 v2 | Software design implementation | Versioned `HarmonicCodex` state taxonomy with SHA-256 entry/manifest integrity, bounded attractor fallback, and JSON export/import |

This package makes **no** claims to prove the Riemann Hypothesis, derive physical constants from heuristics, replace Born-rule quantum mechanics, or establish unproven post-quantum cryptographic security. `ModularStreamMask` is explicitly a non-cryptographic/experimental PRNG and stream-masking primitive requiring standardized cryptographic evaluation (e.g., NIST SP 800-22, TestU01, and peer review) prior to any security-critical deployment.

## Dependencies

- Python 3.10+ (standard library)
- `numpy`

## Running Tests

```bash
python3 -m unittest discover -s omnifold_sdk/tests -v
```

Or run the self-contained consolidated file directly:

```bash
python3 omnifold_sdk_complete.py
```
