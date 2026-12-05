//! Safe Rust bindings for the PACA lossless compression codec (`libpaca`).

use std::fmt;

pub const MIN_LEVEL: i32 = 1;
pub const MAX_LEVEL: i32 = 10;
pub const DEFAULT_LEVEL: i32 = 9;

const PACA_ERROR: usize = usize::MAX;

mod ffi {
    extern "C" {
        pub fn paca_max_compressed_size(src_len: usize) -> usize;
        pub fn paca_decompressed_size(src: *const u8, src_len: usize) -> usize;
        pub fn paca_compress(
            src: *const u8,
            src_len: usize,
            dst: *mut u8,
            dst_cap: usize,
            level: i32,
        ) -> usize;
        pub fn paca_decompress(
            src: *const u8,
            src_len: usize,
            dst: *mut u8,
            dst_cap: usize,
        ) -> usize;
    }
}

/// Errors returned by PACA compression or decompression operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PacaError {
    InvalidLevel(i32),
    CompressionFailed,
    CorruptedStream,
    DecompressionFailed,
}

impl fmt::Display for PacaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PacaError::InvalidLevel(lvl) => write!(
                f,
                "invalid PACA compression level {} (expected {}..={})",
                lvl, MIN_LEVEL, MAX_LEVEL
            ),
            PacaError::CompressionFailed => write!(f, "PACA compression failed"),
            PacaError::CorruptedStream => {
                write!(f, "invalid, truncated, or corrupted PACA frame")
            }
            PacaError::DecompressionFailed => {
                write!(f, "PACA decompression failed (payload or CRC32C mismatch)")
            }
        }
    }
}

impl std::error::Error for PacaError {}

/// Upper bound on compressed output size for `src_len` input bytes.
pub fn max_compressed_size(src_len: usize) -> usize {
    unsafe { ffi::paca_max_compressed_size(src_len) }
}

/// Validate a PACA frame header and return the exact uncompressed size.
pub fn decompressed_size(src: &[u8]) -> Result<usize, PacaError> {
    let dummy: u8 = 0;
    let ptr = if src.is_empty() { &dummy } else { src.as_ptr() };
    let sz = unsafe { ffi::paca_decompressed_size(ptr, src.len()) };
    if sz == PACA_ERROR {
        Err(PacaError::CorruptedStream)
    } else {
        Ok(sz)
    }
}

/// Compress `src` at `level` (`1..=9`), returning a framed PACA byte vector.
pub fn compress(src: &[u8], level: i32) -> Result<Vec<u8>, PacaError> {
    if !(MIN_LEVEL..=MAX_LEVEL).contains(&level) {
        return Err(PacaError::InvalidLevel(level));
    }

    let cap = max_compressed_size(src.len());
    let mut dst = vec![0u8; cap];
    let dummy: u8 = 0;
    let in_ptr = if src.is_empty() { &dummy } else { src.as_ptr() };

    let out_len = unsafe {
        ffi::paca_compress(in_ptr, src.len(), dst.as_mut_ptr(), dst.len(), level)
    };
    if out_len == 0 {
        return Err(PacaError::CompressionFailed);
    }
    dst.truncate(out_len);
    Ok(dst)
}

/// Decompress and CRC32C-verify a PACA frame `src`.
pub fn decompress(src: &[u8]) -> Result<Vec<u8>, PacaError> {
    let orig_len = decompressed_size(src)?;
    if orig_len == 0 {
        return Ok(Vec::new());
    }

    let mut dst = vec![0u8; orig_len];
    let got = unsafe {
        ffi::paca_decompress(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len())
    };
    if got == PACA_ERROR || got != orig_len {
        return Err(PacaError::DecompressionFailed);
    }
    Ok(dst)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_empty() {
        for lvl in [1, 3, 6, 8, 9, 10] {
            let comp = compress(&[], lvl).expect("compress empty");
            assert!(!comp.is_empty());
            assert_eq!(decompressed_size(&comp).unwrap(), 0);
            assert_eq!(decompress(&comp).unwrap(), Vec::<u8>::new());
        }
    }

    #[test]
    fn roundtrip_single_byte() {
        for byte in [0x00u8, 0x5Au8, 0xFFu8] {
            let comp = compress(&[byte], DEFAULT_LEVEL).unwrap();
            assert_eq!(decompressed_size(&comp).unwrap(), 1);
            assert_eq!(decompress(&comp).unwrap(), vec![byte]);
        }
    }

    #[test]
    fn roundtrip_text_all_levels() {
        let mut data = Vec::new();
        for i in 0..1000 {
            data.extend_from_slice(
                format!("PACA Rust binding test row #{}: alpha beta gamma\n", i).as_bytes(),
            );
        }
        for lvl in MIN_LEVEL..=MAX_LEVEL {
            let comp = compress(&data, lvl).unwrap();
            assert!(comp.len() < data.len());
            assert_eq!(decompressed_size(&comp).unwrap(), data.len());
            assert_eq!(decompress(&comp).unwrap(), data);
        }
    }

    #[test]
    fn roundtrip_incompressible_random() {
        // Deterministic splitmix64 PRNG
        let mut state: u64 = 0x5041_4341_2026_0001;
        let mut data = vec![0u8; 65537];
        for b in &mut data {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *b = (z ^ (z >> 31)) as u8;
        }
        for lvl in [1, 3, 9] {
            let comp = compress(&data, lvl).unwrap();
            assert_eq!(decompressed_size(&comp).unwrap(), data.len());
            assert_eq!(decompress(&comp).unwrap(), data);
        }
    }

    #[test]
    fn rejects_invalid_level() {
        assert_eq!(compress(b"abc", 0), Err(PacaError::InvalidLevel(0)));
        assert_eq!(compress(b"abc", 11), Err(PacaError::InvalidLevel(11)));
    }

    #[test]
    fn rejects_corrupted_and_truncated_frames() {
        let raw = b"rust-corruption-check-".repeat(512);
        let comp = compress(&raw, 6).unwrap();

        // Truncated
        assert!(decompress(&comp[..comp.len() / 2]).is_err());
        assert!(decompressed_size(&comp[..8]).is_err());

        // Header flip
        let mut bad_hdr = comp.clone();
        bad_hdr[0] ^= 0x01;
        assert!(decompress(&bad_hdr).is_err());

        // Payload flip
        let mut bad_pay = comp.clone();
        *bad_pay.last_mut().unwrap() ^= 0x80;
        assert!(decompress(&bad_pay).is_err());

        // Garbage & empty
        assert!(decompress(&[]).is_err());
        assert!(decompress(&[0xDE, 0xAD, 0xBE, 0xEF, 1, 2, 3, 4]).is_err());
    }
}
