use qwen_hybrid::chat::render_chat;
use serde_json::json;

#[test]
fn renders_system_and_user_turns_with_exact_qwen3_markers() {
    let messages = [
        json!({"role":"system", "content":"Be brief."}),
        json!({"role":"user", "content":"Capital of France?"}),
    ];

    assert_eq!(
        render_chat(&messages, true).unwrap(),
        "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nCapital of France?<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn keeps_history_order_and_leaves_assistant_open_for_continuation() {
    let messages = [
        json!({"role":"user", "content":"1+1?"}),
        json!({"role":"assistant", "content":"2"}),
        json!({"role":"user", "content":"and 2+2?"}),
        json!({"role":"assistant", "content":"for i in"}),
    ];

    assert_eq!(
        render_chat(&messages, false).unwrap(),
        "<|im_start|>user\n1+1?<|im_end|>\n<|im_start|>assistant\n2<|im_end|>\n<|im_start|>user\nand 2+2?<|im_end|>\n<|im_start|>assistant\nfor i in"
    );
}

#[test]
fn joins_text_content_parts_and_rejects_non_text_parts() {
    let messages = [json!({"role":"user", "content":[
        {"type":"text", "text":"first "},
        {"type":"input_text", "text":"second"}
    ]})];
    assert_eq!(
        render_chat(&messages, true).unwrap(),
        "<|im_start|>user\nfirst second<|im_end|>\n<|im_start|>assistant\n"
    );
    let invalid = [json!({"role":"user", "content":[{"type":"image_url"}]})];
    assert!(render_chat(&invalid, true).is_err());
}

#[test]
fn groups_consecutive_tool_results_as_one_user_turn() {
    let messages = [
        json!({"role":"user", "content":"find x"}),
        json!({"role":"tool", "content":"first result"}),
        json!({"role":"tool", "content":"second result"}),
        json!({"role":"assistant", "content":"Found it."}),
    ];

    assert_eq!(
        render_chat(&messages, true).unwrap(),
        "<|im_start|>user\nfind x<|im_end|>\n<|im_start|>user\n<tool_response>\nfirst result\n</tool_response>\n<tool_response>\nsecond result\n</tool_response>\n<|im_end|>\n<|im_start|>assistant\nFound it.<|im_end|>\n<|im_start|>assistant\n"
    );
}
