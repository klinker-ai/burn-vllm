//! F8_E4M3 host dequant checked bit-exact against the independent Python
//! reference in tools/f8_e4m3/gen_vectors.py, exhaustively over all 256 byte
//! values (fixtures: tools/f8_e4m3/vectors_generated.rs).

mod vectors {
    include!("../../../tools/f8_e4m3/vectors_generated.rs");
}

#[test]
fn matches_independent_reference_bit_exact_exhaustive() {
    let mut out = vec![0f32; 256];
    lm_loader::dequant(lm_loader::GgmlType::F8E4M3, &vectors::INPUT, &mut out).unwrap();
    for (j, (&got, &want_bits)) in out.iter().zip(vectors::EXPECTED_BITS.iter()).enumerate() {
        let want = f32::from_bits(want_bits);
        assert!(
            (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
            "byte 0x{:02x}: got {got:e} (bits {:08x}) want {want:e} (bits {want_bits:08x})",
            vectors::INPUT[j],
            got.to_bits()
        );
    }
}
