//! The hash functions of spaCy and thinc: `murmurhash.mrmr.hash64`
//! (`MurmurHash64A`, used by `StringStore` with seed 1) and thinc's
//! `MurmurHash3_x86_128_uint64` (`NumpyOps.hash`, used by `HashEmbed`).

use super::symbols::SYMBOLS_BY_STR;

/// `MurmurHash64A(key, len, seed)` from `murmurhash/MurmurHash2.cpp`
/// (little-endian block reads, as on x86).
pub(super) fn murmurhash64a(key: &[u8], seed: u64) -> u64 {
    const M: u64 = 0xc6a4_a793_5bd1_e995;
    const R: u32 = 47;
    let len = key.len();
    let mut h = seed ^ (len as u64).wrapping_mul(M);
    let (blocks, tail) = key.as_chunks::<8>();
    for block in blocks {
        let mut k = u64::from_le_bytes(*block);
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h ^= k;
        h = h.wrapping_mul(M);
    }
    if !tail.is_empty() {
        for (i, &b) in tail.iter().enumerate().rev() {
            h ^= u64::from(b) << (8 * i);
        }
        h = h.wrapping_mul(M);
    }
    h ^= h >> R;
    h = h.wrapping_mul(M);
    h ^= h >> R;
    h
}

/// `hash_utf8`: `hash64(utf8, len, 1)`.
pub(super) fn hash_string(s: &str) -> u64 {
    murmurhash64a(s.as_bytes(), 1)
}

/// `get_string_id` / `StringStore.add`: `""` is 0, the reserved symbols
/// (`spacy.symbols.IDS`) are their symbol ids, anything else is hashed.
pub(super) fn string_id(s: &str) -> u64 {
    if s.is_empty() {
        return 0;
    }
    match SYMBOLS_BY_STR.binary_search_by(|(name, _)| (*name).cmp(s)) {
        Ok(i) => SYMBOLS_BY_STR[i].1,
        Err(_) => hash_string(s),
    }
}

/// thinc's `MurmurHash3_x86_128_uint64(val, seed, out)` (`numpy_ops.pyx`).
pub(super) fn murmur3_x86_128_u64(val: u64, seed: u32) -> [u32; 4] {
    let mut h1: u64 = val;
    h1 = h1.wrapping_mul(0x87c3_7b91_1142_53d5);
    h1 = h1.rotate_left(31);
    h1 = h1.wrapping_mul(0x4cf5_ad43_2745_937f);
    h1 ^= u64::from(seed);
    h1 ^= 8;
    let mut h2: u64 = u64::from(seed);
    h2 ^= 8;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 33;
    h2 = h2.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h2 ^= h2 >> 33;
    h2 = h2.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h2 ^= h2 >> 33;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    #[allow(clippy::cast_possible_truncation)]
    [(h1 & 0xffff_ffff) as u32, (h1 >> 32) as u32, (h2 & 0xffff_ffff) as u32, (h2 >> 32) as u32]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_ids() {
        // The hash in spaCy's documentation of `StringStore`.
        assert_eq!(string_id("coffee"), 3_197_928_453_018_144_401);
        assert_eq!(string_id(""), 0);
        assert_eq!(string_id("ORTH"), 65);
        assert!(SYMBOLS_BY_STR.is_sorted_by(|a, b| a.0 < b.0));
    }
}
