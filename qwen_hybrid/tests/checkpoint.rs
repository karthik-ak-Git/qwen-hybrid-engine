use qwen_hybrid::checkpoint::Checkpoint;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn temp_dir() -> PathBuf {
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("qwen-hybrid-{id}"));
    fs::create_dir(&path).unwrap();
    path
}

fn write_shard(path: &PathBuf, name: &str, data: &[u8]) {
    let header = format!(
        "{{\"{name}\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[0,{}]}}}}",
        data.len(),
        data.len()
    );
    let mut json = header.into_bytes();
    while !json.len().is_multiple_of(8) {
        json.push(b' ');
    }
    let mut file = File::create(path).unwrap();
    file.write_all(&(json.len() as u64).to_le_bytes()).unwrap();
    file.write_all(&json).unwrap();
    file.write_all(data).unwrap();
}

#[test]
fn resolves_and_reads_tensors_across_shards() {
    let dir = temp_dir();
    write_shard(&dir.join("model-00001.safetensors"), "first", &[1, 2]);
    write_shard(&dir.join("model-00002.safetensors"), "second", &[3, 4, 5]);

    let checkpoint = Checkpoint::open(&dir).unwrap();
    let index = checkpoint.weight_index();
    assert_eq!(index.len(), 2);
    assert_eq!(index[0].name, "first");
    assert_eq!(index[0].shard_id, 0);
    assert_eq!(index[0].byte_length, 2);
    assert_eq!(index[1].name, "second");
    assert_eq!(index[1].shard_id, 1);
    let mut out = [0; 3];
    checkpoint.read_tensor("second", &mut out).unwrap();

    assert_eq!(out, [3, 4, 5]);
    let mut direct = [0; 3];
    checkpoint.read_indexed(&index[1], &mut direct).unwrap();
    assert_eq!(direct, out);
    let mut invalid = index[1].clone();
    invalid.byte_offset = u64::MAX;
    assert!(checkpoint.read_indexed(&invalid, &mut direct).is_err());
    assert!(checkpoint.tensor("missing").is_none());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn reads_only_a_selected_tensor_byte_range() {
    let dir = temp_dir();
    write_shard(&dir.join("model.safetensors"), "tensor", &[1, 2, 3, 4]);
    let checkpoint = Checkpoint::open(&dir).unwrap();
    let mut out = [0; 2];

    checkpoint.read_tensor_range("tensor", 1, &mut out).unwrap();

    assert_eq!(out, [2, 3]);
    assert!(checkpoint.read_tensor_range("tensor", 3, &mut out).is_err());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn rejects_duplicate_tensor_names_across_shards() {
    let dir = temp_dir();
    write_shard(&dir.join("a.safetensors"), "duplicate", &[1]);
    write_shard(&dir.join("b.safetensors"), "duplicate", &[2]);

    assert!(Checkpoint::open(&dir).is_err());

    fs::remove_dir_all(dir).unwrap();
}
