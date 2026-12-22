//! Q5_0 host dequant checked bit-exact against the independent Python
//! reference in tools/q5_0/gen_vectors.py (fixtures: tools/q5_0/vectors_generated.rs).

mod vectors {
    include!("../../../tools/q5_0/vectors_generated.rs");
}

#[test]
fn matches_independent_reference_bit_exact() {
    for (i, v) in vectors::VECTORS.iter().enumerate() {
        let mut out = vec![0f32; 32];
        lm_loader::dequant(lm_loader::GgmlType::Q5_0, &v.input, &mut out).unwrap();
        for (j, (&got, &want_bits)) in out.iter().zip(v.expected_bits.iter()).enumerate() {
            let want = f32::from_bits(want_bits);
            assert!(
                (got.is_nan() && want.is_nan()) || got.to_bits() == want.to_bits(),
                "vector {i} element {j}: got {got:e} (bits {:08x}) want {want:e} (bits {want_bits:08x})",
                got.to_bits()
            );
        }
    }
}
