//! Address caches for COPY instruction address modes
//!
//! VCDIFF uses two types of address caches to efficiently encode addresses
//! in COPY instructions:
//!
//! - **Near Cache**: A ring buffer of recently used addresses. Addresses can be
//!   encoded as an offset from one of these cached addresses.
//!
//! - **Same Cache**: A larger cache organized by address modulo (size * 256).
//!   Addresses can be encoded as a single byte when they match a cached value.
//!
//! These caches significantly reduce the size of encoded addresses for data
//! with repeated patterns or nearby references.

/// Near cache for VCDIFF address encoding
///
/// Maintains a ring buffer of the most recently used addresses.
/// Addresses can be encoded as a base + offset where the base is
/// one of the cached addresses.
#[derive(Debug, Clone)]
pub struct NearCache {
    /// Ring buffer of cached addresses
    near: Vec<usize>,
    /// Next slot to write to (wraps around)
    next_slot: usize,
    /// Size of the cache
    size: usize,
}

impl NearCache {
    /// Creates a new near cache with the specified size.
    ///
    /// The default size per RFC 3284 is 4.
    #[inline]
    pub fn new(size: usize) -> Self {
        Self {
            near: vec![0; size],
            next_slot: 0,
            size,
        }
    }

    /// Returns the size of the cache.
    #[inline(always)]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Updates the cache with a new address.
    ///
    /// The address is stored in the next available slot, and the
    /// slot pointer advances (wrapping around if necessary).
    #[inline(always)]
    pub fn update(&mut self, address: usize) {
        if !self.near.is_empty() {
            self.near[self.next_slot] = address;
            self.next_slot = (self.next_slot + 1) % self.near.len();
        }
    }

    /// Gets an address from the cache.
    ///
    /// # Arguments
    /// * `m` - The cache slot index (0 to size-1)
    /// * `offset` - The offset to add to the cached address
    ///
    /// # Returns
    /// The computed address (cached_address + offset)
    #[inline(always)]
    pub fn get(&self, m: usize, offset: usize) -> usize {
        self.near[m].wrapping_add(offset)
    }
}

/// Same cache for VCDIFF address encoding
///
/// A larger cache organized by address modulo (size * 256).
/// When an address is used, it's stored at index (address % (size * 256)).
/// This allows single-byte encoding when the same address is reused.
#[derive(Debug, Clone)]
pub struct SameCache {
    /// Cache storage: size * 256 entries
    same: Vec<usize>,
    /// Size multiplier (actual cache size is size * 256)
    size: usize,
}

impl SameCache {
    /// Creates a new same cache with the specified size multiplier.
    ///
    /// The actual cache size will be `size * 256`.
    /// The default size per RFC 3284 is 3 (768 entries).
    #[inline]
    pub fn new(size: usize) -> Self {
        Self {
            same: vec![0; size * 256],
            size,
        }
    }

    /// Returns the size multiplier of the cache.
    #[inline(always)]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Updates the cache with a new address.
    ///
    /// The address is stored at index (address % (size * 256)).
    #[inline(always)]
    pub fn update(&mut self, address: usize) {
        if !self.same.is_empty() {
            let cache_size = self.size * 256;
            self.same[address % cache_size] = address;
        }
    }

    /// Gets an address from the cache.
    ///
    /// # Arguments
    /// * `m` - The size index (0 to size-1)
    /// * `offset` - The byte offset within that block (0-255)
    ///
    /// # Returns
    /// The cached address at index (m * 256 + offset)
    #[inline(always)]
    pub fn get(&self, m: usize, offset: u8) -> usize {
        self.same[m * 256 + offset as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_near_cache_basic() {
        let mut cache = NearCache::new(4);

        // Initially all zeros
        assert_eq!(cache.get(0, 0), 0);
        assert_eq!(cache.get(1, 0), 0);

        // Update and retrieve
        cache.update(100);
        assert_eq!(cache.get(0, 0), 100);
        assert_eq!(cache.get(0, 50), 150);

        // Fill the cache
        cache.update(200);
        cache.update(300);
        cache.update(400);

        // Ring buffer wraps around
        cache.update(500);
        assert_eq!(cache.get(0, 0), 500); // Slot 0 was overwritten
        assert_eq!(cache.get(1, 0), 200);
        assert_eq!(cache.get(2, 0), 300);
        assert_eq!(cache.get(3, 0), 400);
    }

    #[test]
    fn test_near_cache_empty() {
        let mut cache = NearCache::new(0);
        cache.update(100); // Should not panic
        assert_eq!(cache.size(), 0);
    }

    #[test]
    fn test_same_cache_basic() {
        let mut cache = SameCache::new(3);
        assert_eq!(cache.size(), 3);

        // Update with address 100
        cache.update(100);
        // 100 % 768 = 100, which is in block 0 at offset 100
        assert_eq!(cache.get(0, 100), 100);

        // Update with address 356 (256 + 100)
        cache.update(356);
        // 356 % 768 = 356, which is in block 1 at offset 100
        assert_eq!(cache.get(1, 100), 356);
    }

    #[test]
    fn test_same_cache_collision() {
        let mut cache = SameCache::new(3);

        cache.update(100);
        assert_eq!(cache.get(0, 100), 100);

        // 868 = 100 + 768, same slot
        cache.update(868);
        assert_eq!(cache.get(0, 100), 868); // Overwritten
    }

    #[test]
    fn test_same_cache_empty() {
        let mut cache = SameCache::new(0);
        cache.update(100); // Should not panic
        assert_eq!(cache.size(), 0);
    }
}
