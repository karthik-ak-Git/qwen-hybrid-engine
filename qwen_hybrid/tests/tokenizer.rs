use qwen_hybrid::tokenizer::Tokenizer;
use std::path::PathBuf;

#[test]
fn matches_qwen3_coder_tokenizer_ids() {
    let Some(root) = std::env::var_os("QWEN3_MODEL_DIR").map(PathBuf::from) else {
        eprintln!("skipped: set QWEN3_MODEL_DIR to the local Qwen3-Coder checkpoint");
        return;
    };
    let tokenizer = Tokenizer::from_file(&root.join("tokenizer.json")).unwrap();

    assert_eq!(
        tokenizer.encode("Hello, world!").unwrap(),
        [9707, 11, 1879, 0]
    );
    assert_eq!(
        tokenizer.decode(&[9707, 11, 1879, 0]).unwrap(),
        "Hello, world!"
    );
    assert_eq!(
        tokenizer
            .decode(&[151644, 872, 198, 13048, 151645])
            .unwrap(),
        "<|im_start|>user\nHi<|im_end|>"
    );
    assert_eq!(tokenizer.decode(&[]).unwrap(), "");
    assert_eq!(
        tokenizer
            .encode("fn main() { println!(\"hello\"); }")
            .unwrap(),
        [8822, 1887, 368, 314, 13751, 17223, 14990, 5038, 335]
    );
    assert_eq!(
        tokenizer.encode("<|im_start|>user\nHi<|im_end|>").unwrap(),
        [151644, 872, 198, 13048, 151645]
    );
    assert_eq!(
        tokenizer.encode("cafe\u{301} \u{1f984}").unwrap(),
        [924, 58858, 11162, 99, 226]
    );
    assert_eq!(
        tokenizer.encode("123456789").unwrap(),
        [16, 17, 18, 19, 20, 21, 22, 23, 24]
    );
}
