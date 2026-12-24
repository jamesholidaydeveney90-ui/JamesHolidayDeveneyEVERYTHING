"""
Comprehensive unittest suite for `omnifold_sdk` covering:
  - Verified baseline core (`core_lattice`)
  - Patent 1 v2 discrete lattice (`mass_knot_lattice`)
  - Patent 2 v2 Omega-Node behavioral model & EWM/OAME bridge (`omega_node`)
  - Patent 3 v2 software engine, GLS compiler, and Resonance Codex
"""

from __future__ import annotations

import json
import math
import unittest
from fractions import Fraction

import numpy as np

from omnifold_sdk import (
    DEFAULT_ATTRACTOR_TEMPLATE,
    OAME_HEADER_SIZE,
    E8LatticeEngine,
    EWMBranch,
    EWMClassicalController,
    GF257PhaseStepper,
    GLSCompileError,
    HarmonicCodex,
    HarmonicHash,
    HarmonicHashFields,
    HarmonicHashTable,
    MassKnotLattice1D,
    ModularStreamMask,
    OmegaNodeALU,
    PrimeExponentRational,
    SacksSpiralRouter,
    arbitrate_and_pack_oame,
    compile_gls,
    decode_harmonic_hash,
    encode_harmonic_hash,
    mass_knot_taps_float,
    mass_knot_taps_int,
    parity_blacklist_filter,
)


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
