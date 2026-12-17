use qwen_hybrid::{chat::render_chat, tokenizer::Tokenizer};
use serde_json::{json, Value};
use std::{io::stdin, path::Path};

fn main() -> Result<(), String> {
    let t =
        Tokenizer::from_file(&Path::new(&std::env::args().nth(1).unwrap()).join("tokenizer.json"))?;
    let pair: Vec<Vec<Value>> = serde_json::from_reader(stdin()).unwrap();
    let encode = |m: &[Value]| t.encode(&render_chat(m, true)?);
    let a = encode(&pair[0])?;
    let b = encode(&pair[1])?;
    let common = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let system = t.encode(pair[0][0]["content"].as_str().unwrap())?;
    let start = a.windows(system.len()).position(|s| s == system).unwrap();
    let mut questions = vec![];
    for (m, ids) in pair.iter().zip([&a, &b]) {
        let q = t.encode(m[1]["content"].as_str().unwrap())?;
        assert_eq!(&ids[common..common + q.len()], q);
        questions.push(q.len());
    }
    assert!(start + system.len() <= common);
    if std::env::args().nth(2).as_deref() == Some("--ids") {
        println!("{}", json!([a, b]));
        return Ok(());
    }
    println!(
        "{}",
        json!({"system":system.len(),"template_before_question":common-system.len(),
        "questions":questions,"first_mismatch":common,"totals":[a.len(),b.len()],
        "first_different_ids":[a[common],b[common]],"trailing_template":b.len()-common-questions[1]})
    );
    Ok(())
}
