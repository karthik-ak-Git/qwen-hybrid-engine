use qwen_hybrid::chat::render_chat_with_tools;
use serde_json::json;

#[test]
fn renders_tool_schema_calls_and_results() {
    let messages = [
        json!({"role":"user", "content":"Look up item x."}),
        json!({
            "role":"assistant",
            "tool_calls":[{"function":{"name":"lookup", "arguments":{"key":"x"}}}]
        }),
        json!({"role":"tool", "content":"value x"}),
    ];
    let tools = [json!({
        "type":"function",
        "function":{
            "name":"lookup",
            "description":"  Finds values.  ",
            "parameters":{
                "type":"object",
                "properties":{"key":{"type":"string", "description":"item key"}},
                "required":["key"]
            }
        }
    })];

    let prompt = render_chat_with_tools(&messages, Some(&tools), None, false).unwrap();
    assert_eq!(prompt, include_str!("fixtures/qwen3_tools.prompt"));
}

#[test]
fn rejects_malformed_tool_calls_instead_of_dropping_them() {
    let messages = [json!({"role":"assistant", "tool_calls":"not-an-array"})];

    assert!(render_chat_with_tools(&messages, None, None, false).is_err());
}

#[test]
fn empty_json_string_arguments_are_an_empty_object() {
    let messages = [
        json!({"role":"assistant", "tool_calls":[{"function":{"name":"lookup", "arguments":""}}]}),
    ];

    let prompt = render_chat_with_tools(&messages, None, None, false).unwrap();

    assert!(prompt.contains("<tool_call>\n<function=lookup>\n</function>\n</tool_call>"));
}

#[test]
fn tool_choice_none_suppresses_tool_definitions() {
    let messages = [json!({"role":"user", "content":"x"})];
    let tools = [json!({"type":"function", "function":{"name":"lookup"}})];

    let prompt = render_chat_with_tools(&messages, Some(&tools), Some("none"), true).unwrap();

    assert!(!prompt.contains("# Tools"));
    assert!(prompt.starts_with("<|im_start|>user\nx<|im_end|>\n"));
}
