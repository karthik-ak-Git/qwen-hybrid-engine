use crate::layer::LayerKvCache;

#[test]
fn round_trip_and_reject_corruption() {
    let b = Boundary {
        path: std::env::temp_dir().join(format!("resume-{}.v3", std::process::id())),
        key: 81,
        width: 1,
    };
    let mut layers = [LayerKvCache::default(), LayerKvCache::default()];
    layers[0].restore(1, 2, vec![1., 2.], vec![3., 4.]).unwrap();
    let mut plane = vec![vec![5.], vec![6.]];
    b.save(&[1, 2], &plane, &layers[..1]).unwrap();
    layers[0] = LayerKvCache::default();
    plane[0][0] = 0.;
    assert_eq!(b.load(&[1, 2], &mut plane, &mut layers).unwrap(), 1);
    assert_eq!(plane[0][0], 5.);
    assert_eq!(layers[0].snapshot(1).unwrap().1, [3., 4.]);
    assert_eq!(layers[1].next_position(), 0);
    assert!(b.load(&[1, 3], &mut plane, &mut layers).is_err());
    let mut bytes = std::fs::read(&b.path).unwrap();
    bytes[20] ^= 1;
    std::fs::write(&b.path, bytes).unwrap();
    assert!(b.load(&[1, 2], &mut plane, &mut layers).is_err());
    std::fs::remove_file(b.path).unwrap();
}
use std::{
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    path::PathBuf,
};

pub(crate) struct Boundary {
    pub path: PathBuf,
    pub key: u64,
    pub width: usize,
}

fn checksum(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash = (*hash ^ b as u64).wrapping_mul(0x100000001b3);
    }
}

impl Boundary {
    pub fn save(
        &self,
        tokens: &[u32],
        plane: &[Vec<f32>],
        layers: &[LayerKvCache],
    ) -> io::Result<()> {
        let tmp = self
            .path
            .with_extension(format!("partial-{}", std::process::id()));
        let mut w = BufWriter::new(File::create_new(&tmp)?);
        let mut hash = self.key;
        let mut put = |bytes: &[u8]| {
            checksum(&mut hash, bytes);
            w.write_all(bytes)
        };
        put(b"V3L1")?;
        put(&(layers.len() as u64).to_le_bytes())?;
        for t in tokens {
            put(&t.to_le_bytes())?;
        }
        for x in plane.iter().flatten() {
            put(&x.to_le_bytes())?;
        }
        for layer in layers {
            let (k, v) = layer.snapshot(self.width).map_err(io::Error::other)?;
            for x in k.iter().chain(&v) {
                put(&x.to_le_bytes())?;
            }
        }
        w.write_all(&hash.to_le_bytes())?;
        w.flush()?;
        w.get_ref().sync_all()?;
        drop(w);
        std::fs::rename(tmp, &self.path)
    }

    pub fn load(
        &self,
        tokens: &[u32],
        plane: &mut [Vec<f32>],
        layers: &mut [LayerKvCache],
    ) -> io::Result<usize> {
        let mut r = BufReader::new(File::open(&self.path)?);
        let mut hash = self.key;
        let invalid = || io::Error::other("invalid V3 boundary or configuration");
        let mut get = |bytes: &mut [u8]| {
            r.read_exact(bytes)?;
            checksum(&mut hash, bytes);
            Ok::<_, io::Error>(())
        };
        let mut word = [0; 4];
        get(&mut word)?;
        if &word != b"V3L1" {
            return Err(invalid());
        }
        let mut count = [0; 8];
        get(&mut count)?;
        let n = usize::try_from(u64::from_le_bytes(count)).map_err(|_| invalid())?;
        if n == 0 || n > layers.len() {
            return Err(invalid());
        }
        for &t in tokens {
            get(&mut word)?;
            if u32::from_le_bytes(word) != t {
                return Err(invalid());
            }
        }
        let mut read_float = || {
            get(&mut word)?;
            Ok::<_, io::Error>(f32::from_le_bytes(word))
        };
        for x in plane.iter_mut().flatten() {
            *x = read_float()?;
        }
        let len = tokens.len().checked_mul(self.width).ok_or_else(invalid)?;
        for layer in &mut layers[..n] {
            let mut vector = || {
                (0..len)
                    .map(|_| read_float())
                    .collect::<io::Result<Vec<_>>>()
            };
            layer
                .restore(self.width, tokens.len(), vector()?, vector()?)
                .map_err(io::Error::other)?;
        }
        r.read_exact(&mut count)?;
        if hash != u64::from_le_bytes(count) || r.read(&mut word)? != 0 {
            return Err(invalid());
        }
        Ok(n)
    }
}
