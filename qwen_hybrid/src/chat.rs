use serde_json::{Map, Value};

const DEFAULT_SYSTEM: &str =
    "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";
const TOOL_RULES: &str = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
const REQUIRED_TOOL: &str = "\n\nYou must call one of the functions above. Do not answer directly.";

pub fn render_chat(messages: &[Value], add_generation_prompt: bool) -> Result<String, String> {
    render_chat_with_tools(messages, None, None, add_generation_prompt)
}

pub fn render_chat_with_tools(
    messages: &[Value],
    tools: Option<&[Value]>,
    tool_choice: Option<&str>,
    add_generation_prompt: bool,
) -> Result<String, String> {
    if messages.is_empty() {
        return Err("messages must not be empty".into());
    }
    let tools = if tool_choice == Some("none") {
        &[][..]
    } else {
        tools.unwrap_or_default()
    };

    let mut out = String::new();
    let mut start = 0;
    let mut has_system = false;
    if matches!(
        messages[0].get("role").and_then(Value::as_str),
        Some("system" | "developer")
    ) {
        out.push_str("<|im_start|>system\n");
        out.push_str(&content(&messages[0], 0)?);
        start = 1;
        has_system = true;
    } else if !tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        out.push_str(DEFAULT_SYSTEM);
        has_system = true;
    }

    if !tools.is_empty() {
        out.push_str(&render_tools(tools)?);
        if tool_choice == Some("required") {
            out.push_str(REQUIRED_TOOL);
        }
    }
    if has_system {
        out.push_str("<|im_end|>\n");
    }

    for (offset, message) in messages[start..].iter().enumerate() {
        let index = start + offset;
        let role = message
            .get("role")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("messages.{index}.role must be a string"))?;
        let role = if role == "developer" { "system" } else { role };
        let text = content(message, index)?;
        let calls = if role == "assistant" {
            match message.get("tool_calls") {
                None | Some(Value::Null) => None,
                Some(Value::Array(calls)) => Some(calls),
                Some(_) => return Err(format!("messages.{index}.tool_calls must be an array")),
            }
        } else {
            None
        };

        if let Some(calls) = calls.filter(|calls| !calls.is_empty()) {
            out.push_str("<|im_start|>assistant");
            if !text.trim().is_empty() {
                out.push('\n');
                out.push_str(text.trim());
                out.push('\n');
            }
            let single_newline =
                !text.trim().is_empty() && text.ends_with('\n') && !text.ends_with("\n\n");
            for (position, call) in calls.iter().enumerate() {
                let function = call.get("function").unwrap_or(call);
                let name = function
                    .get("name")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
                    .ok_or_else(|| {
                        format!("messages.{index}.tool_calls.{position} needs a function.name")
                    })?;
                let args = match function.get("arguments") {
                    None => Value::Object(Map::new()),
                    Some(Value::String(raw)) if raw.trim().is_empty() => Value::Object(Map::new()),
                    Some(Value::String(raw)) => {
                        serde_json::from_str::<Value>(raw).map_err(|_| {
                            format!(
                                "messages.{index}.tool_calls.{position} arguments are invalid JSON"
                            )
                        })?
                    }
                    Some(args) => args.clone(),
                };
                let args = args.as_object().ok_or_else(|| {
                    format!("messages.{index}.tool_calls.{position} arguments must be an object")
                })?;
                let lead = if position == 0 && single_newline {
                    ""
                } else {
                    "\n"
                };
                out.push_str(lead);
                out.push_str("<tool_call>\n<function=");
                out.push_str(name);
                out.push_str(">\n");
                for (key, value) in args {
                    out.push_str("<parameter=");
                    out.push_str(key);
                    out.push_str(">\n");
                    if let Some(raw) = value.as_str() {
                        out.push_str(raw);
                    } else if value.is_array() || value.is_object() {
                        out.push_str(&jinja_json(value));
                    } else {
                        out.push_str(&jinja_string(value));
                    }
                    out.push_str("\n</parameter>\n");
                }
                out.push_str("</function>\n</tool_call>");
            }
            out.push_str("<|im_end|>\n");
            continue;
        }

        match role {
            "system" | "user" | "assistant" => {
                let is_open_assistant =
                    !add_generation_prompt && index + 1 == messages.len() && role == "assistant";
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(&text);
                if !is_open_assistant {
                    out.push_str("<|im_end|>\n");
                }
            }
            "tool" => {
                let previous_is_tool = index > start
                    && messages[index - 1].get("role").and_then(Value::as_str) == Some("tool");
                let next_is_tool = messages
                    .get(index + 1)
                    .and_then(|next| next.get("role"))
                    .and_then(Value::as_str)
                    == Some("tool");
                if !previous_is_tool {
                    out.push_str("<|im_start|>user\n");
                }
                out.push_str("<tool_response>\n");
                out.push_str(&text);
                out.push_str("\n</tool_response>\n");
                if !next_is_tool {
                    out.push_str("<|im_end|>\n");
                }
            }
            other => return Err(format!("unsupported message role {other:?}")),
        }
    }

    if add_generation_prompt {
        out.push_str("<|im_start|>assistant\n");
    }
    Ok(out)
}

fn content(message: &Value, index: usize) -> Result<String, String> {
    match message.get("content") {
        None | Some(Value::Null) => Ok(String::new()),
        Some(Value::String(text)) => Ok(text.clone()),
        Some(Value::Array(parts)) => {
            let mut text = String::new();
            for (part_index, part) in parts.iter().enumerate() {
                let kind = part.get("type").and_then(Value::as_str);
                if !matches!(kind, Some("text" | "input_text")) {
                    return Err(format!(
                        "messages.{index}.content.{part_index} is not a supported text part"
                    ));
                }
                let value = part.get("text").and_then(Value::as_str).ok_or_else(|| {
                    format!("messages.{index}.content.{part_index}.text must be a string")
                })?;
                text.push_str(value);
            }
            Ok(text)
        }
        _ => Err(format!(
            "messages.{index}.content must be a string or text-part array"
        )),
    }
}

fn render_tools(tools: &[Value]) -> Result<String, String> {
    let mut out =
        String::from("\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>");
    for (index, tool) in tools.iter().enumerate() {
        let function = tool.get("function").unwrap_or(tool);
        let name = function.get("name").map(jinja_string).unwrap_or_default();
        out.push_str("\n<function>\n<name>");
        out.push_str(&name);
        out.push_str("</name>");
        if let Some(description) = function.get("description") {
            let description = jinja_string(description);
            out.push_str("\n<description>");
            out.push_str(description.trim());
            out.push_str("</description>");
        }
        out.push_str("\n<parameters>");
        if let Some(parameters) = function.get("parameters").and_then(Value::as_object) {
            if let Some(properties) = parameters.get("properties").and_then(Value::as_object) {
                for (key, field) in properties {
                    out.push_str("\n<parameter>\n<name>");
                    out.push_str(key);
                    out.push_str("</name>");
                    if let Some(kind) = field.get("type") {
                        out.push_str("\n<type>");
                        out.push_str(&jinja_string(kind));
                        out.push_str("</type>");
                    }
                    if let Some(description) = field.get("description") {
                        let description = jinja_string(description);
                        out.push_str("\n<description>");
                        out.push_str(description.trim());
                        out.push_str("</description>");
                    }
                    render_extra_keys(
                        &mut out,
                        field.as_object(),
                        &["name", "type", "description"],
                    );
                    out.push_str("\n</parameter>");
                }
            }
            render_extra_keys(&mut out, Some(parameters), &["type", "properties"]);
        }
        out.push_str("\n</parameters>");
        render_extra_keys(
            &mut out,
            function.as_object(),
            &["type", "name", "description", "parameters"],
        );
        out.push_str("\n</function>");
        if !tool.is_object() {
            return Err(format!("tools.{index} must be an object"));
        }
    }
    out.push_str("\n</tools>");
    out.push_str(TOOL_RULES);
    Ok(out)
}

fn render_extra_keys(out: &mut String, object: Option<&Map<String, Value>>, handled: &[&str]) {
    if let Some(object) = object {
        for (key, value) in object {
            if handled.contains(&key.as_str()) {
                continue;
            }
            out.push('\n');
            out.push('<');
            out.push_str(key);
            out.push('>');
            if value.is_array() || value.is_object() {
                out.push_str(&jinja_json(value));
            } else {
                out.push_str(&jinja_string(value));
            }
            out.push_str("</");
            out.push_str(key);
            out.push('>');
        }
    }
}

fn jinja_string(value: &Value) -> String {
    match value {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(value) => value.clone(),
        _ => value.to_string(),
    }
}

fn jinja_json(value: &Value) -> String {
    match value {
        Value::Array(values) => format!(
            "[{}]",
            values.iter().map(jinja_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(values) => format!(
            "{{{}}}",
            values
                .iter()
                .map(|(key, value)| format!(
                    "{}: {}",
                    serde_json::to_string(key).unwrap(),
                    jinja_json(value)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => serde_json::to_string(value).unwrap(),
    }
}
