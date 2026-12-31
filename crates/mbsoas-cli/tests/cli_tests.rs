use std::process::Command;

#[test]
fn test_cli_pool_and_cmo_commands() {
    let bin = env!("CARGO_BIN_EXE_mbsoas");
    let out = Command::new(bin)
        .args(["pool", "--paths", "32", "--wam", "120", "--prepay", "hayre"])
        .output()
        .expect("run mbsoas pool");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let txt = String::from_utf8_lossy(&out.stdout);
    assert!(txt.contains("\"oas_bps\""));
    assert!(txt.contains("\"krd_sum\""));

    let cmo_out = Command::new(bin)
        .args(["cmo", "--paths", "16", "--wam", "60"])
        .output()
        .expect("run mbsoas cmo");
    assert!(
        cmo_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&cmo_out.stderr)
    );
    let cmo_txt = String::from_utf8_lossy(&cmo_out.stdout);
    assert!(cmo_txt.contains("\"PAC\""));
    assert!(cmo_txt.contains("\"IO\""));
    assert!(cmo_txt.contains("\"krd_sum\""));
    assert!(cmo_txt.contains("\"krd\""));
}

#[test]
fn test_cli_rejects_bad_arguments() {
    let bin = env!("CARGO_BIN_EXE_mbsoas");
    let out = Command::new(bin)
        .args(["bench-bin", "/nonexistent/file.bin"])
        .output()
        .expect("run missing bin");
    assert!(!out.status.success());
}
