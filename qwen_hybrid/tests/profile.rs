use qwen_hybrid::kernels::{f16_matvec, int4_matvec};
use qwen_hybrid::profile::{reset, snapshot};

#[test]
fn profile_records_kernel_time_and_checkpoint_counters() {
    reset();
    let _ = f16_matvec(&[1.0; 4], &[0; 32], 4).unwrap();
    let _ = int4_matvec(&[1.0; 64], &[0x11; 32], &[1.0], 1, 64).unwrap();
    let snap = snapshot();
    assert!(snap.f16_matvec_ms >= 0.0);
    assert!(snap.int4_matvec_ms >= 0.0);
    assert!(snap.f16_matvec_ms + snap.int4_matvec_ms > 0.0);
    assert!(snap.report().contains("profile_ms"));
}
