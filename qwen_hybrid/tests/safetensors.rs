use qwen_hybrid::safetensors::{DType, TensorIndex};
use std::io::Cursor;

fn fixture(header: &str, data: &[u8]) -> Cursor<Vec<u8>> {
    let mut json = header.as_bytes().to_vec();
    while !json.len().is_multiple_of(8) {
        json.push(b' ');
    }
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json);
    file.extend(data);
    Cursor::new(file)
}

#[test]
fn indexes_tensor_shape_dtype_and_byte_range() {
    let mut file = fixture(
        r#"{"embed":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"__metadata__":{"format":"pt"}}"#,
        &[0; 8],
    );

    let index = TensorIndex::read(&mut file).unwrap();
    let tensor = index.get("embed").unwrap();
    assert_eq!(tensor.dtype, DType::Bf16);
    assert_eq!(tensor.shape, [2, 2]);
    assert_eq!(tensor.offset, 0);
    assert_eq!(tensor.nbytes, 8);
}

#[test]
fn reads_only_the_requested_tensor_payload() {
    let payload = [10, 11, 12, 13, 20, 21, 22, 23];
    let mut file = fixture(
        r#"{"first":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"second":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}}"#,
        &payload,
    );
    let index = TensorIndex::read(&mut file).unwrap();
    let mut out = [0; 4];

    index.read_tensor(&mut file, "second", &mut out).unwrap();

    assert_eq!(out, [20, 21, 22, 23]);
}

#[test]
fn rejects_tensor_ranges_outside_the_file() {
    let mut file = fixture(
        r#"{"bad":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        &[0; 4],
    );

    assert!(TensorIndex::read(&mut file).is_err());
}

#[test]
fn rejects_shape_dtype_size_mismatch() {
    let mut file = fixture(
        r#"{"bad":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
        &[0; 4],
    );

    assert!(TensorIndex::read(&mut file).is_err());
}
