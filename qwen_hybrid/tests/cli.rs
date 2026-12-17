use std::process::Command;

#[test]
fn help_describes_the_standalone_cpu_runtime() {
    let output = Command::new(env!("CARGO_BIN_EXE_qwen-hybrid"))
        .arg("--help")
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("--model <CHECKPOINT_DIR>"));
    assert!(stdout.contains("--prompt <TEXT>"));
    assert!(stdout.contains("--max-new-tokens <COUNT>"));
    assert!(stdout.contains("--gpu-int4-check"));
    assert!(stdout.contains("--gpu-experts"));
    assert!(stdout.contains("--trim-working-set"));
}
