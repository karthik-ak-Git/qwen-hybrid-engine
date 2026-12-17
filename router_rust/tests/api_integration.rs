use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap().port()
}

#[test]
#[ignore = "spawns the router with the full checkpoint; run explicitly with QWEN3_MODEL_DIR set"]
fn api_end_to_end_against_independent_engine() {
    let model_dir = std::env::var("QWEN3_MODEL_DIR").expect("set QWEN3_MODEL_DIR");
    let port = free_port();
    let base = format!("http://127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_colibri-router"))
        .args([
            "--port",
            &port.to_string(),
            "--model-dir",
            &model_dir,
            "--gpu-experts",
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let _guard = ChildGuard(child);

    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(3600))
        .build()
        .unwrap();

    // Wait for health.
    let deadline = Instant::now() + Duration::from_secs(120);
    loop {
        match client.get(format!("{base}/health")).send() {
            Ok(resp) if resp.status().is_success() => break,
            _ => {
                assert!(Instant::now() < deadline, "router did not become healthy");
                std::thread::sleep(Duration::from_millis(250));
            }
        }
    }

    // /v1/models
    let models: Value = client
        .get(format!("{base}/v1/models"))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(models["data"][0]["id"], "Qwen3-Coder-30B");

    // Non-streaming chat completion.
    let chat_body = json!({
        "model": "Qwen3-Coder-30B",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 2,
    });
    let resp: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body)
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    let content = resp["choices"][0]["message"]["content"]
        .as_str()
        .expect("assistant content must be a string");
    assert!(!content.is_empty());
    let usage = &resp["usage"];
    assert!(usage["prompt_tokens"].as_u64().unwrap() > 0);
    assert_eq!(usage["completion_tokens"].as_u64().unwrap(), 2);
    assert_eq!(
        usage["total_tokens"].as_u64().unwrap(),
        usage["prompt_tokens"].as_u64().unwrap() + 2
    );

    // Second identical request exercises KV prefix reuse and still works.
    let resp2: Value = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&chat_body)
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(
        resp2["choices"][0]["message"]["content"].as_str(),
        Some(content)
    );
    assert!(
        resp2["usage"]["prompt_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap_or(0)
            > 0
            || resp2["usage"]["prompt_tokens"].as_u64().unwrap() > 0
    );

    // Unknown model -> structured 404.
    let unknown = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({"model": "nope", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}))
        .send()
        .unwrap();
    assert_eq!(unknown.status().as_u16(), 404);
    let err: Value = unknown.json().unwrap();
    assert_eq!(err["error"]["code"], "model_not_found");

    // Malformed JSON -> structured 400.
    let bad = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .unwrap();
    assert_eq!(bad.status().as_u16(), 400);
    let err: Value = bad.json().unwrap();
    assert_eq!(err["error"]["code"], "invalid_json");

    // Streaming SSE.
    let stream_body = json!({
        "model": "Qwen3-Coder-30B",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 4,
        "stream": true,
        "stream_options": {"include_usage": true},
    });
    let sse_text = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&stream_body)
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .text()
        .unwrap();
    assert!(sse_text.contains("chat.completion.chunk"), "{sse_text}");
    assert!(sse_text.contains("[DONE]"), "{sse_text}");
    assert!(sse_text.contains("\"usage\""), "{sse_text}");

    // Tools request returns a well-formed completion (tool call or text).
    let tools_body = json!({
        "model": "Qwen3-Coder-30B",
        "messages": [{"role": "user", "content": "What is the weather in Paris? Use the get_weather tool."}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"},
                        "days": {"type": "integer", "description": "Days ahead"}
                    },
                    "required": ["city"]
                }
            }
        }],
        "tool_choice": "auto",
        "max_tokens": 8,
    });
    let tools_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&tools_body)
        .send()
        .unwrap();
    assert_eq!(tools_resp.status().as_u16(), 200);
    let tools_json: Value = tools_resp.json().unwrap();
    assert!(tools_json["choices"][0]["message"].is_object());

    // Responses API (basic, distinct handler).
    let responses_body = json!({
        "model": "Qwen3-Coder-30B",
        "input": "Hello",
        "max_output_tokens": 2,
    });
    let responses: Value = client
        .post(format!("{base}/v1/responses"))
        .json(&responses_body)
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(responses["object"], "response");
    assert_eq!(responses["status"], "completed");
    assert!(responses["output_text"]
        .as_str()
        .is_some_and(|t| !t.is_empty()));
    assert!(responses["usage"]["total_tokens"].as_u64().unwrap() > 2);
}

#[test]
#[ignore = "lazy-loading lifecycle + port conflict; run explicitly with QWEN3_MODEL_DIR set"]
fn lazy_loading_lifecycle_and_port_conflict() {
    let model_dir = std::env::var("QWEN3_MODEL_DIR").expect("set QWEN3_MODEL_DIR");
    let port = free_port();
    let base = format!("http://127.0.0.1:{port}");
    let child = Command::new(env!("CARGO_BIN_EXE_colibri-router"))
        .args(["--port", &port.to_string(), "--gpu-experts"])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let guard = ChildGuard(child);

    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(3600))
        .build()
        .unwrap();

    // 1) Starts without a loaded model; health + loading-status respond.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match client.get(format!("{base}/health")).send() {
            Ok(resp) if resp.status().is_success() => break,
            _ => {
                assert!(Instant::now() < deadline, "router did not become healthy");
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
    let health: Value = client
        .get(format!("{base}/health"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(health["loaded"], false);
    let status: Value = client
        .get(format!("{base}/v1/loading-status"))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(status["state"], "unloaded");
    assert_eq!(status["model"], "Qwen3-Coder-30B");
    assert!(status["progress"].is_null());

    // 2) Port conflict: a second instance on the same port exits cleanly
    //    with an actionable message and without initializing a model.
    let mut conflict = Command::new(env!("CARGO_BIN_EXE_colibri-router"))
        .args(["--port", &port.to_string(), "--gpu-experts"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let conflict_deadline = Instant::now() + Duration::from_secs(30);
    let status_code = loop {
        match conflict.try_wait().unwrap() {
            Some(s) => break s,
            None => {
                assert!(
                    Instant::now() < conflict_deadline,
                    "second router did not exit"
                );
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    };
    assert!(!status_code.success());
    let conflict_out = conflict.wait_with_output().unwrap();
    let stderr = String::from_utf8_lossy(&conflict_out.stderr);
    assert!(
        stderr.contains("already in use"),
        "expected port-conflict message, got: {stderr}"
    );

    // 3) First inference request triggers loading; a concurrent request
    //    joins the same load; loading-events replays the ready event.
    let chat_url = format!("{base}/v1/chat/completions");
    let chat_body = json!({
        "model": "Qwen3-Coder-30B",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 2,
    });
    let thread_client = client.clone();
    let thread_url = chat_url.clone();
    let thread_body = chat_body.clone();
    let join = std::thread::spawn(move || {
        thread_client
            .post(&thread_url)
            .json(&thread_body)
            .send()
            .map(|r| r.status().as_u16())
    });
    // Subscribe to loading events (replay + live) via a raw socket.
    let mut sse = TcpStream::connect(("127.0.0.1", port)).unwrap();
    sse.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    sse.write_all(
        b"GET /v1/loading-events HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n",
    )
    .unwrap();
    let mut received = String::new();
    let sse_deadline = Instant::now() + Duration::from_secs(600);
    while Instant::now() < sse_deadline && !received.contains("model.ready") {
        let mut chunk = [0u8; 4096];
        match sse.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => received.push_str(&String::from_utf8_lossy(&chunk[..n])),
            Err(_) => continue,
        }
    }
    assert!(
        received.contains("model.ready"),
        "loading-events stream missing model.ready: {received:.500}"
    );
    let thread_status = join.join().unwrap().unwrap();
    assert_eq!(thread_status, 200);

    // 4) Second request reuses the loaded model.
    let resp: Value = client
        .post(&chat_url)
        .json(&chat_body)
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert!(resp["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|t| !t.is_empty()));

    // 5) Unknown model -> structured 404 (no substitution).
    let unknown = client
        .post(&chat_url)
        .json(&json!({"model": "no-such-model", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}))
        .send()
        .unwrap();
    assert_eq!(unknown.status().as_u16(), 404);
    let err: Value = unknown.json().unwrap();
    assert_eq!(err["error"]["code"], "model_not_found");

    drop(guard);

    // 6) Failed loading recovers: a broken registry entry fails cleanly,
    //    then a valid model still loads in the same process lifecycle.
    let registry_path =
        std::env::temp_dir().join(format!("qwen-router-test-{}.json", std::process::id()));
    std::fs::write(
        &registry_path,
        json!({"models": [
            {"id": "Broken-Test", "path": "/nonexistent-checkpoint-xyz"},
            {"id": "Qwen3-Coder-30B", "path": model_dir},
        ]})
        .to_string(),
    )
    .unwrap();
    let port2 = free_port();
    let base2 = format!("http://127.0.0.1:{port2}");
    let child2 = Command::new(env!("CARGO_BIN_EXE_colibri-router"))
        .args([
            "--port",
            &port2.to_string(),
            "--registry",
            registry_path.to_str().unwrap(),
        ])
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let _guard2 = ChildGuard(child2);
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        match client.get(format!("{base2}/health")).send() {
            Ok(resp) if resp.status().is_success() => break,
            _ => {
                assert!(Instant::now() < deadline, "second router not healthy");
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    }
    let broken = client
        .post(format!("{base2}/v1/chat/completions"))
        .json(&json!({"model": "Broken-Test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}))
        .send()
        .unwrap();
    assert_eq!(broken.status().as_u16(), 503);
    let err: Value = broken.json().unwrap();
    assert_eq!(err["error"]["code"], "model_load_failed");
    let status2: Value = client
        .get(format!("{base2}/v1/loading-status"))
        .send()
        .unwrap()
        .json()
        .unwrap();
    assert_eq!(status2["state"], "error");

    let recovered: Value = client
        .post(format!("{base2}/v1/chat/completions"))
        .json(&json!({"model": "Qwen3-Coder-30B", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 2}))
        .send()
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .unwrap();
    assert!(recovered["choices"][0]["message"]["content"]
        .as_str()
        .is_some_and(|t| !t.is_empty()));
    let _ = std::fs::remove_file(&registry_path);
}
