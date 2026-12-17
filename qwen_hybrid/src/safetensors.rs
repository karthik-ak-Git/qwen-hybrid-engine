use serde_json::Value;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

const MAX_HEADER_BYTES: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DType {
    Bool,
    U8,
    I8,
    F8E4M3,
    F8E5M2,
    F8E8M0,
    I16,
    U16,
    F16,
    Bf16,
    I32,
    U32,
    F32,
    F64,
    I64,
    U64,
}

impl DType {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "BOOL" => Self::Bool,
            "U8" => Self::U8,
            "I8" => Self::I8,
            "F8_E4M3" => Self::F8E4M3,
            "F8_E5M2" => Self::F8E5M2,
            "F8_E8M0" => Self::F8E8M0,
            "I16" => Self::I16,
            "U16" => Self::U16,
            "F16" => Self::F16,
            "BF16" => Self::Bf16,
            "I32" => Self::I32,
            "U32" => Self::U32,
            "F32" => Self::F32,
            "F64" => Self::F64,
            "I64" => Self::I64,
            "U64" => Self::U64,
            _ => return None,
        })
    }

    fn width(self) -> u64 {
        match self {
            Self::Bool | Self::U8 | Self::I8 | Self::F8E4M3 | Self::F8E5M2 | Self::F8E8M0 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::Bf16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::F64 | Self::I64 | Self::U64 => 8,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<u64>,
    /// Byte offset from the beginning of the Safetensors data section.
    pub offset: u64,
    pub nbytes: u64,
}

#[derive(Debug)]
pub struct TensorIndex {
    tensors: BTreeMap<String, TensorInfo>,
    pub data_start: u64,
    pub data_len: u64,
}

impl TensorIndex {
    pub fn read<R: Read + Seek>(reader: &mut R) -> Result<Self, String> {
        let file_len = reader.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
        if file_len < 8 {
            return Err("file is shorter than the Safetensors header prefix".into());
        }
        reader.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        let mut prefix = [0; 8];
        reader.read_exact(&mut prefix).map_err(|e| e.to_string())?;
        let header_len = u64::from_le_bytes(prefix);
        if header_len == 0 || header_len > MAX_HEADER_BYTES || header_len > file_len - 8 {
            return Err("invalid Safetensors header length".into());
        }

        let mut header = vec![0; header_len as usize];
        reader.read_exact(&mut header).map_err(|e| e.to_string())?;
        let root: Value = serde_json::from_slice(&header).map_err(|e| e.to_string())?;
        let object = root
            .as_object()
            .ok_or_else(|| "Safetensors header is not a JSON object".to_string())?;
        let data_start = 8 + header_len;
        let data_len = file_len - data_start;
        let mut tensors = BTreeMap::new();
        let mut ranges = Vec::new();

        for (name, value) in object {
            if name == "__metadata__" {
                if !value.is_object() {
                    return Err("Safetensors metadata is not an object".into());
                }
                continue;
            }
            let descriptor = value
                .as_object()
                .ok_or_else(|| format!("tensor {name} descriptor is not an object"))?;
            let dtype_name = descriptor
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| format!("tensor {name} has no dtype"))?;
            let dtype = DType::parse(dtype_name)
                .ok_or_else(|| format!("tensor {name} has unsupported dtype {dtype_name}"))?;
            let shape = descriptor
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| format!("tensor {name} has no shape"))?
                .iter()
                .map(|dim| {
                    dim.as_u64()
                        .ok_or_else(|| format!("tensor {name} has invalid shape"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let offsets = descriptor
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|offsets| offsets.len() == 2)
                .ok_or_else(|| format!("tensor {name} has invalid data_offsets"))?;
            let start = offsets[0]
                .as_u64()
                .ok_or_else(|| format!("tensor {name} has invalid start offset"))?;
            let end = offsets[1]
                .as_u64()
                .ok_or_else(|| format!("tensor {name} has invalid end offset"))?;
            let nbytes = end
                .checked_sub(start)
                .ok_or_else(|| format!("tensor {name} has reversed data_offsets"))?;
            if end > data_len {
                return Err(format!("tensor {name} data range exceeds the file"));
            }
            let elements = shape
                .iter()
                .try_fold(1u64, |n, &dim| n.checked_mul(dim))
                .ok_or_else(|| format!("tensor {name} shape overflows"))?;
            let expected = elements
                .checked_mul(dtype.width())
                .ok_or_else(|| format!("tensor {name} byte size overflows"))?;
            if expected != nbytes {
                return Err(format!(
                    "tensor {name} shape and dtype do not match its byte range"
                ));
            }
            ranges.push((start, end, name.as_str()));
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    offset: start,
                    nbytes,
                },
            );
        }

        ranges.sort_unstable_by_key(|range| range.0);
        if ranges.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err("Safetensors tensor data ranges overlap".into());
        }

        Ok(Self {
            tensors,
            data_start,
            data_len,
        })
    }

    pub fn read_tensor<R: Read + Seek>(
        &self,
        reader: &mut R,
        name: &str,
        out: &mut [u8],
    ) -> Result<usize, String> {
        let tensor = self
            .get(name)
            .ok_or_else(|| format!("tensor {name} is not indexed"))?;
        let nbytes = usize::try_from(tensor.nbytes)
            .map_err(|_| format!("tensor {name} is too large for this process"))?;
        if out.len() < nbytes {
            return Err(format!("buffer for tensor {name} is too small"));
        }
        let absolute = self
            .data_start
            .checked_add(tensor.offset)
            .ok_or_else(|| format!("tensor {name} file offset overflows"))?;
        reader
            .seek(SeekFrom::Start(absolute))
            .map_err(|e| e.to_string())?;
        reader
            .read_exact(&mut out[..nbytes])
            .map_err(|e| format!("reading tensor {name}: {e}"))?;
        Ok(nbytes)
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &TensorInfo)> {
        self.tensors
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}
