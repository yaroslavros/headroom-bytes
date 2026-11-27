//! A packet buffer with space to prepend headers in place.
//!
//! ```
//! use bytes::BufMut;
//! use headroom_bytes::HeadroomBytesMut;
//!
//! let mut packet = HeadroomBytesMut::with_capacity(4, 5);
//! packet.put_slice(b"hello");
//!
//! let mut length = packet.try_prepend_uninit(2)?;
//! length.put_u16(5);
//! length.finish()?;
//! packet.try_prepend(b"HP")?;
//!
//! let framed = packet.freeze();
//! assert_eq!(framed.as_ref(), b"HP\0\x05hello");
//! # Ok::<(), headroom_bytes::PrependError>(())
//! ```
//!
//! # Splitting a received packet train
//!
//! After stripping a common header, the first nonempty front extraction can
//! inherit that headroom. The bytes just before a later child may still belong
//! to an earlier child. A child with its own disposable header can reclaim that
//! space by advancing its own view.
//!
//! ## Vectored output
//!
//! Prepend the first header in place. Give each later body a separately owned
//! header and pass one pair of [`std::io::IoSlice`]s per outgoing packet.
//!
//! ```
//! use std::io::IoSlice;
//! use bytes::{Buf, Bytes, BytesMut};
//! use headroom_bytes::HeadroomBytesMut;
//!
//! let mut train = HeadroomBytesMut::from(BytesMut::from(&b"\x02!AAABBBC"[..]));
//! let common_header_len = usize::from(train[0]);
//! train.advance(common_header_len);
//! let mut first = train.split_to_packet(3);
//! let second = train.split_to(3).freeze();
//! let third = train.freeze();
//!
//! first.try_prepend(b"1:")?;
//! let first = first.freeze();
//! let (first_header, first_body) = first.split_at(2);
//! let second_header = Bytes::from_static(b"2:");
//! let third_header = Bytes::from_static(b"3:");
//! let packets = [
//!     [IoSlice::new(first_header), IoSlice::new(first_body)],
//!     [IoSlice::new(&second_header), IoSlice::new(&second)],
//!     [IoSlice::new(&third_header), IoSlice::new(&third)],
//! ];
//! assert_eq!(&packets[0][1][..], b"AAA");
//! assert_eq!(&packets[1][1][..], b"BBB");
//! assert_eq!(&packets[2][1][..], b"C");
//! # Ok::<(), headroom_bytes::PrependError>(())
//! ```
//!
//! ## Contiguous output
//!
//! When the next body lacks enough headroom, copy only that body into a new
//! packet. Advancing the train then makes that space available to the next body.
//!
//! ```
//! use bytes::{Buf, BufMut, BytesMut};
//! use headroom_bytes::HeadroomBytesMut;
//!
//! fn take_body(train: &mut HeadroomBytesMut, n: usize, headroom: usize) -> HeadroomBytesMut {
//!     if train.headroom() >= headroom {
//!         train.split_to_packet(n)
//!     } else {
//!         let mut body = HeadroomBytesMut::with_capacity(headroom, n);
//!         body.put_slice(&train[..n]);
//!         train.advance(n);
//!         body
//!     }
//! }
//!
//! let mut train = HeadroomBytesMut::from(BytesMut::from(&b"\x02!AAABBBC"[..]));
//! let common_header_len = usize::from(train[0]);
//! train.advance(common_header_len);
//! let mut first = take_body(&mut train, 3, 2);
//! let mut second = take_body(&mut train, 3, 2);
//! let mut third = take_body(&mut train, 1, 2);
//! first.try_prepend(b"1:")?;
//! second.try_prepend(b"2:")?;
//! third.try_prepend(b"3:")?;
//! assert_eq!(first.freeze().as_ref(), b"1:AAA");
//! assert_eq!(second.freeze().as_ref(), b"2:BBB");
//! assert_eq!(third.freeze().as_ref(), b"3:C");
//! # Ok::<(), headroom_bytes::PrependError>(())
//! ```
//!
//! Use the explicit splits to transfer ownership. [`Buf::copy_to_bytes`]
//! copies the requested bytes and reclaims their space through `advance`.

use std::ops::{
    Bound::{Excluded, Included, Unbounded},
    Deref, DerefMut, RangeBounds,
};
use std::{fmt, mem};

use bytes::{Buf, BufMut, Bytes, BytesMut, buf::UninitSlice};

/// A mutable packet with spare space before and after its initialized bytes.
///
/// [`BufMut`] appends within the configured tailroom. [`Buf::advance`] returns
/// consumed bytes to headroom and fills any gap in the initialized prefix.
/// Starting with `H` bytes of headroom, `N` consecutive one-byte advances
/// take O(H + N) total work.
///
/// To strip an in-band header from a received [`BytesMut`], adopt the buffer
/// with [`From::from`], then parse or save the header fields before advancing
/// by the header's length. Advancing hides the header without erasing it,
/// preserves tailroom, and keeps all remaining bytes at their received
/// addresses. Use [`Self::try_prepend_uninit`] to write a replacement header.
///
/// [`BufMut`] and [`Self::try_extend_from_slice`] use only the current tailroom.
/// Growable methods such as [`Self::extend_from_slice`] may move the payload
/// when more tailroom is needed. A subsequent prepend preserves its new address.
///
/// ```
/// use bytes::BufMut;
/// use headroom_bytes::HeadroomBytesMut;
///
/// let mut packet = HeadroomBytesMut::with_capacity(2, 1);
/// packet.put_u8(b'A');
/// assert!(packet.try_extend_from_slice(b"BC").is_err());
/// packet.extend_from_slice(b"BC");
/// let payload = packet.as_ptr();
/// packet.try_prepend(b"H:")?;
/// assert_eq!(packet.as_ref(), b"H:ABC");
/// assert_eq!(packet[2..].as_ptr(), payload);
/// # Ok::<(), headroom_bytes::PrependError>(())
/// ```
pub struct HeadroomBytesMut {
    // The prefix and packet own adjacent, disjoint regions of one allocation.
    // Prefix capacity is total headroom and ends at the packet's start. Its
    // length records the contiguous initialized bytes from the allocation's
    // start. Even initialized prefix bytes are private to the packet.
    // When both capacities are zero, the handles may have no shared backing.
    // Growing that empty packet installs a newly split layout.
    prefix: BytesMut,
    packet: BytesMut,
    // Logical spare tail bytes, always within packet.capacity() - packet.len().
    tailroom: usize,
}

impl fmt::Debug for HeadroomBytesMut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeadroomBytesMut")
            .field("packet", &self.packet)
            .field("headroom", &self.headroom())
            .field("tailroom", &self.tailroom())
            .finish()
    }
}

/// An error while prepending a header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrependError {
    /// The header does not fit in the available headroom.
    InsufficientHeadroom {
        /// The number of bytes requested.
        requested: usize,
        /// The number of bytes of headroom available.
        available: usize,
    },
    /// A reservation was finished before all bytes were written through `BufMut`.
    IncompleteWrite {
        /// The number of bytes reserved for the header.
        expected: usize,
        /// The number of bytes recorded as written.
        written: usize,
    },
}

impl fmt::Display for PrependError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InsufficientHeadroom {
                requested,
                available,
            } => write!(
                f,
                "requested {requested} bytes of headroom with {available} available"
            ),
            Self::IncompleteWrite { expected, written } => {
                write!(f, "wrote {written} of {expected} reserved header bytes")
            }
        }
    }
}

impl std::error::Error for PrependError {}

/// An append exceeded the packet's logical tailroom.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TailroomError {
    /// The number of bytes requested.
    pub requested: usize,
    /// The number of bytes of tailroom available.
    pub available: usize,
}

impl fmt::Display for TailroomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "requested {} bytes of tailroom with {} available",
            self.requested, self.available
        )
    }
}

impl std::error::Error for TailroomError {}

impl HeadroomBytesMut {
    /// Creates an empty packet with the requested headroom and tailroom.
    ///
    /// # Panics
    ///
    /// Panics if the capacities sum to more than `isize::MAX` bytes, including
    /// when their sum would overflow `usize`.
    pub fn with_capacity(headroom: usize, payload_capacity: usize) -> Self {
        let (prefix, packet) = split_layout(headroom, payload_capacity);
        Self {
            prefix,
            packet,
            tailroom: payload_capacity,
        }
    }

    /// Returns the number of visible packet bytes.
    pub fn len(&self) -> usize {
        self.packet.len()
    }

    /// Returns whether the packet has any visible bytes.
    pub fn is_empty(&self) -> bool {
        self.packet.is_empty()
    }

    /// Returns the number of bytes available for prepending.
    pub fn headroom(&self) -> usize {
        self.prefix.capacity()
    }

    /// Returns the number of bytes available for appending.
    pub fn tailroom(&self) -> usize {
        self.tailroom
    }

    /// Returns the visible length plus tailroom.
    pub fn capacity(&self) -> usize {
        self.len() + self.tailroom()
    }

    /// Lends exactly the logical tailroom as potentially uninitialized bytes.
    /// Use [`Self::set_len`] to make newly initialized bytes visible.
    pub fn spare_capacity_mut(&mut self) -> &mut [mem::MaybeUninit<u8>] {
        &mut self.packet.spare_capacity_mut()[..self.tailroom]
    }

    /// Sets the visible length without allocating.
    /// Shrinking returns removed bytes to tailroom.
    ///
    /// # Safety
    /// On growth, every byte from the current length up to `new_len` must
    /// already be initialized.
    ///
    /// # Panics
    /// Panics if `new_len` exceeds [`Self::capacity`].
    pub unsafe fn set_len(&mut self, new_len: usize) {
        let old_len = self.len();
        if new_len <= old_len {
            self.truncate(new_len);
            return;
        }
        assert!(new_len <= self.capacity(), "length exceeds packet capacity");
        // SAFETY: The logical capacity is within the packet handle's capacity.
        // Existing bytes are initialized and the caller initialized the newly
        // visible range. This borrow exclusively owns access to that handle.
        unsafe { self.packet.set_len(new_len) };
        self.tailroom -= new_len - old_len;
    }

    /// Shortens the packet to `len`, returning removed bytes to tailroom.
    ///
    /// A length greater than or equal to the current length has no effect.
    /// Headroom and the addresses of surviving bytes are preserved.
    pub fn truncate(&mut self, len: usize) {
        let old_len = self.len();
        self.packet.truncate(len);
        self.tailroom += old_len - self.len();
    }

    /// Removes all visible bytes, returning their space to tailroom.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Appends `src` within the logical tailroom.
    ///
    /// If the entire slice does not fit, returns an error and leaves the
    /// packet unchanged.
    pub fn try_extend_from_slice(&mut self, src: &[u8]) -> Result<(), TailroomError> {
        let requested = src.len();
        let available = self.tailroom();
        if requested > available {
            return Err(TailroomError {
                requested,
                available,
            });
        }
        self.put_slice(src);
        Ok(())
    }

    /// Ensures at least `additional` bytes of logical tailroom.
    ///
    /// When growth is needed, allocates a new layout with the same headroom
    /// and copies the visible packet once. Capacity grows geometrically for
    /// repeated small appends.
    ///
    /// # Panics
    /// Panics if the required layout exceeds `isize::MAX` bytes, including
    /// when computing its size would overflow `usize`.
    pub fn reserve(&mut self, additional: usize) {
        if additional <= self.tailroom() {
            return;
        }

        let headroom = self.headroom();
        let required = self
            .len()
            .checked_add(additional)
            .expect("packet capacity overflow");
        let max_capacity = isize::MAX as usize - headroom;
        let doubled = self.capacity().saturating_mul(2).min(max_capacity);
        let mut grown = Self::with_capacity(headroom, required.max(doubled));
        grown.put_slice(self.as_ref());
        *self = grown;
    }

    /// Tries to make room for `additional` more bytes without allocating.
    ///
    /// Keeps the existing headroom and visible bytes. Reclaiming space may
    /// initialize unused headroom and move the packet within its allocation.
    /// Backing capacity outside this view can only be reclaimed once sibling
    /// views have been dropped. On failure the visible bytes, their addresses,
    /// and both logical capacities stay the same.
    ///
    /// ```
    /// use headroom_bytes::HeadroomBytesMut;
    ///
    /// let mut packet = HeadroomBytesMut::with_capacity(2, 8);
    /// packet.extend_from_slice(b"body");
    /// let tail = packet.split_off(4);
    /// assert!(!packet.try_reclaim(4));
    /// drop(tail);
    /// assert!(packet.try_reclaim(4));
    /// assert_eq!(packet.headroom(), 2);
    /// packet.try_extend_from_slice(b"tail").unwrap();
    /// assert_eq!(packet.as_ref(), b"bodytail");
    /// ```
    pub fn try_reclaim(&mut self, additional: usize) -> bool {
        if additional <= self.tailroom() {
            return true;
        }

        let headroom = self.headroom();
        let spare = self.packet.capacity() - self.len();
        if additional <= spare {
            self.tailroom = spare;
            return true;
        }
        // Two empty handles need not share a backing allocation. Skipping
        // that case also avoids allocating split metadata for a bare handle.
        if (headroom == 0 && self.packet.capacity() == 0)
            || additional > isize::MAX as usize - headroom - self.len()
        {
            return false;
        }

        self.join_packet_into_prefix();
        // The joined handle can only extend across a former sibling's region
        // if BytesMut establishes that the backing allocation is now unique.
        let reclaimed = self.prefix.try_reclaim(additional);
        self.packet = self.prefix.split_off(headroom);
        if reclaimed {
            self.tailroom = self.packet.capacity() - self.len();
        }
        reclaimed
    }

    /// Appends `src`, allocating and moving the packet if tailroom is too small.
    /// Use [`Self::try_extend_from_slice`] for a bounded append.
    pub fn extend_from_slice(&mut self, src: &[u8]) {
        self.reserve(src.len());
        self.put_slice(src);
    }

    /// Appends a copy of `range` from the original visible packet.
    /// Growth may move the packet.
    ///
    /// # Panics
    /// Panics if `range` is invalid for the visible packet or an endpoint
    /// overflows when converted to a half-open range.
    pub fn extend_from_within(&mut self, range: impl RangeBounds<usize>) {
        let len = self.len();
        let start = match range.start_bound() {
            Included(&start) => start,
            Excluded(&start) => start.checked_add(1).expect("range start overflow"),
            Unbounded => 0,
        };
        let end = match range.end_bound() {
            Included(&end) => end.checked_add(1).expect("range end overflow"),
            Excluded(&end) => end,
            Unbounded => len,
        };
        assert!(start <= end && end <= len, "range exceeds packet bounds");

        let additional = end - start;
        self.reserve(additional);
        // Reuse the validated offsets on the current backing store. The
        // inner append fits in the spare capacity just ensured by `reserve`.
        self.packet.extend_from_within(start..end);
        self.tailroom -= additional;
    }

    /// Changes the visible length. Growth may move the packet and fills the
    /// newly visible bytes with `value`. Shrinking returns bytes to tailroom.
    pub fn resize(&mut self, new_len: usize, value: u8) {
        if new_len <= self.len() {
            self.truncate(new_len);
        } else {
            let additional = new_len - self.len();
            self.reserve(additional);
            self.put_bytes(value, additional);
        }
    }

    /// Copies a header into headroom and makes it part of the packet.
    ///
    /// Existing packet bytes stay at their original addresses.
    pub fn try_prepend(&mut self, header: &[u8]) -> Result<(), PrependError> {
        let mut reservation = self.try_prepend_uninit(header.len())?;
        reservation.put_slice(header);
        reservation.finish().map(|_| ())
    }

    /// Prepends `n` zero bytes and returns the new header for in-place editing.
    pub fn try_prepend_zeroed(&mut self, n: usize) -> Result<&mut [u8], PrependError> {
        let mut reservation = self.try_prepend_uninit(n)?;
        reservation.put_bytes(0, n);
        reservation.finish()
    }

    /// Reserves `requested` bytes immediately before the visible packet.
    ///
    /// Returns an error if the request exceeds the available headroom.
    pub fn try_prepend_uninit(
        &mut self,
        requested: usize,
    ) -> Result<PrependReservation<'_>, PrependError> {
        let available = self.headroom();
        if requested > available {
            return Err(PrependError::InsufficientHeadroom {
                requested,
                available,
            });
        }
        Ok(PrependReservation {
            packet: self,
            len: requested,
            written: 0,
        })
    }

    /// Consumes the buffer and returns its initialized packet bytes.
    ///
    /// The returned bytes share the original allocation without a copy.
    pub fn freeze(self) -> Bytes {
        self.packet.freeze()
    }

    /// Releases the prefix and transfers the packet without copying.
    ///
    /// The visible bytes stay at their current addresses. The returned handle
    /// has normal [`BytesMut`] growth semantics.
    pub fn into_bytes_mut(self) -> BytesMut {
        self.packet
    }

    /// Splits off the right side starting `at` bytes from the visible start.
    /// Both sides keep their addresses. `self` keeps its headroom. If `at`
    /// falls in tailroom, the returned handle is empty.
    ///
    /// # Panics
    /// Panics if `at` exceeds [`Self::capacity`].
    pub fn split_off(&mut self, at: usize) -> BytesMut {
        assert!(at <= self.capacity(), "split exceeds packet capacity");
        let right = self.packet.split_off(at);
        self.tailroom = at - self.len();
        right
    }

    /// Extracts the first `at` visible bytes and their headroom without copying.
    /// A nonempty result has zero tailroom. The remainder keeps the original
    /// tailroom and starts with zero headroom. At zero, returns an empty packet
    /// without allocating and leaves `self` unchanged.
    ///
    /// # Panics
    /// Panics if `at` exceeds [`Self::len`].
    pub fn split_to_packet(&mut self, at: usize) -> Self {
        assert!(at <= self.len(), "split exceeds packet length");
        if at == 0 {
            return Self {
                prefix: BytesMut::new(),
                packet: BytesMut::new(),
                tailroom: 0,
            };
        }

        let packet = self.packet.split_to(at);
        let prefix = mem::replace(&mut self.prefix, self.packet.split_to(0));
        Self {
            prefix,
            packet,
            tailroom: 0,
        }
    }

    /// Extracts the first `at` visible bytes without copying. A nonempty
    /// extraction releases its headroom. At zero, leaves `self` unchanged.
    ///
    /// # Panics
    /// Panics if `at` exceeds [`Self::len`].
    pub fn split_to(&mut self, at: usize) -> BytesMut {
        self.split_to_packet(at).into_bytes_mut()
    }

    /// Extracts all visible bytes as a `BytesMut`, equivalent to
    /// [`split_to(self.len())`](Self::split_to).
    pub fn split(&mut self) -> BytesMut {
        self.split_to(self.len())
    }

    /// Joins a right sibling without copying if its start is immediately after
    /// the last visible byte in the same allocation. Keeps the headroom and
    /// adds any acquired spare capacity to tailroom.
    ///
    /// A zero-capacity input is a no-op. On failure, returns the original
    /// handle and leaves this packet unchanged.
    pub fn try_unsplit(&mut self, other: BytesMut) -> Result<(), BytesMut> {
        let acquired_tailroom = other.capacity() - other.len();
        self.packet.try_unsplit(other)?;
        self.tailroom += acquired_tailroom;
        Ok(())
    }

    /// Joins a right sibling in place when possible. Otherwise appends a copy
    /// of its visible bytes, which may also move the current packet if growth
    /// is needed. Keeps the current headroom in either case.
    pub fn unsplit(&mut self, other: BytesMut) {
        if let Err(other) = self.try_unsplit(other) {
            self.extend_from_slice(&other);
        }
    }

    fn join_packet_into_prefix(&mut self) {
        // The initialized prefix must reach the packet's start before the
        // join. Filling this gap fits in the prefix's existing capacity.
        self.prefix.resize(self.headroom(), 0);
        self.prefix
            .try_unsplit(mem::take(&mut self.packet))
            .expect("prefix and packet must be adjacent");
    }

    /// # Safety
    /// `len` must fit in the prefix's capacity, and its last `len` bytes must
    /// be initialized.
    unsafe fn commit_prepend(&mut self, len: usize) -> &mut [u8] {
        if len == 0 {
            return &mut self.packet[..0];
        }

        let mut header = self.prefix.split_off(self.prefix.capacity() - len);
        // SAFETY: The split gives `header` exactly `len` bytes of capacity at
        // the initialized suffix promised by the caller. It is disjoint from
        // the remaining prefix and packet, which are exclusively borrowed.
        unsafe { header.set_len(len) };

        // The header's full length ends at the packet's start in the same
        // allocation. `try_unsplit` joins these handles without copying.
        let packet = mem::replace(&mut self.packet, header);
        self.packet
            .try_unsplit(packet)
            .expect("header and packet must be adjacent");
        &mut self.packet[..len]
    }
}

impl From<BytesMut> for HeadroomBytesMut {
    /// Adopts the current view without copying. All spare capacity is
    /// tailroom, and headroom starts at zero.
    fn from(mut packet: BytesMut) -> Self {
        let prefix = packet.split_to(0);
        Self {
            prefix,
            tailroom: packet.capacity() - packet.len(),
            packet,
        }
    }
}

impl AsRef<[u8]> for HeadroomBytesMut {
    fn as_ref(&self) -> &[u8] {
        &self.packet
    }
}

impl AsMut<[u8]> for HeadroomBytesMut {
    fn as_mut(&mut self) -> &mut [u8] {
        &mut self.packet
    }
}

impl Deref for HeadroomBytesMut {
    type Target = [u8];

    fn deref(&self) -> &Self::Target {
        self.as_ref()
    }
}

impl DerefMut for HeadroomBytesMut {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.as_mut()
    }
}

impl Buf for HeadroomBytesMut {
    fn remaining(&self) -> usize {
        self.len()
    }

    fn chunk(&self) -> &[u8] {
        self.as_ref()
    }

    fn advance(&mut self, n: usize) {
        assert!(n <= self.len(), "cannot advance past the end of the packet");
        if n == 0 {
            return;
        }

        let start = self.headroom() + n;
        self.join_packet_into_prefix();
        // Keep the initialized prefix so the next advance can join immediately.
        self.packet = self.prefix.split_off(start);
    }
}

// SAFETY: The chunk exclusively borrows the packet's allocated spare capacity
// up to the logical tailroom. It may be uninitialized. `advance_mut` checks
// that bound and makes only the bytes initialized by the caller readable.
unsafe impl BufMut for HeadroomBytesMut {
    fn remaining_mut(&self) -> usize {
        self.tailroom()
    }

    unsafe fn advance_mut(&mut self, n: usize) {
        let len = self.len().checked_add(n).expect("packet length overflow");
        // SAFETY: The caller initialized the next `n` bytes in the exclusive
        // tail chunk, and `set_len` checks the logical capacity before growth.
        unsafe { self.set_len(len) };
    }

    fn chunk_mut(&mut self) -> &mut UninitSlice {
        UninitSlice::uninit(self.spare_capacity_mut())
    }
}

/// An exclusive, bounded writer for a header in the packet's headroom.
///
/// Dropping or forgetting a reservation preserves the packet's visible bytes
/// and capacities. Call [`Self::finish`] to commit a fully written header.
#[derive(Debug)]
#[must_use = "a reservation must be committed to prepend its header"]
pub struct PrependReservation<'a> {
    packet: &'a mut HeadroomBytesMut,
    len: usize,
    written: usize,
}

impl<'a> PrependReservation<'a> {
    /// Returns the unwritten suffix of the reservation for indexed writes.
    ///
    /// Accessing this slice does not update the number of bytes written. Use
    /// [`Self::assume_init`] to commit writes made directly through this slice.
    pub fn as_uninit_mut(&mut self) -> &mut [mem::MaybeUninit<u8>] {
        let start = self.packet.headroom() - self.len;
        let prefix = &mut self.packet.prefix;
        // The caller may deinitialize any slot in the returned slice. Limit
        // the initialized length before lending it, even if they abandon it.
        prefix.truncate(start);
        let offset = start - prefix.len() + self.written;
        &mut prefix.spare_capacity_mut()[offset..]
    }

    /// Commits a header written through `BufMut` and returns the new header.
    ///
    /// On a short write, returns an error and leaves the packet unchanged.
    pub fn finish(self) -> Result<&'a mut [u8], PrependError> {
        if self.written != self.len {
            return Err(PrependError::IncompleteWrite {
                expected: self.len,
                written: self.written,
            });
        }
        // SAFETY: `BufMut` only counts initialized bytes, and the raw slice
        // excludes counted bytes. The full reservation was checked against
        // headroom on creation, and consuming it transfers its exclusive borrow.
        Ok(unsafe { self.assume_init() })
    }

    /// Commits the entire reservation and returns the new header.
    ///
    /// # Safety
    /// Every byte of the reservation must be initialized, including protocol
    /// padding. Bytes written through `BufMut` are tracked. The caller must
    /// ensure that all bytes in the remaining suffix have been initialized.
    pub unsafe fn assume_init(self) -> &'a mut [u8] {
        // SAFETY: Creation checked that the reservation fits in the prefix.
        // The caller guarantees initialization of the entire suffix, and the
        // reservation owns the packet's exclusive borrow until it is consumed.
        unsafe { self.packet.commit_prepend(self.len) }
    }
}

// SAFETY: The chunk exclusively borrows the in-bounds, untracked suffix and
// may contain uninitialized bytes. `advance_mut` bounds the progress counter
// and counts only bytes the caller has initialized. No safe method can then
// overwrite those tracked bytes before commit.
unsafe impl BufMut for PrependReservation<'_> {
    fn remaining_mut(&self) -> usize {
        self.len - self.written
    }

    unsafe fn advance_mut(&mut self, n: usize) {
        assert!(
            n <= self.remaining_mut(),
            "cannot advance past the reservation"
        );
        // The caller initialized these `n` bytes in the exclusively borrowed
        // suffix. The check keeps the recorded length within the reservation.
        self.written += n;
    }

    fn chunk_mut(&mut self) -> &mut UninitSlice {
        UninitSlice::uninit(self.as_uninit_mut())
    }
}

/// A packet builder for codecs that write to a [`BytesMut`].
///
/// ```
/// use bytes::BytesMut;
/// use headroom_bytes::HeadroomBytesBuilder;
///
/// fn encode(out: &mut BytesMut) {
///     out.extend_from_slice(b"hello");
/// }
///
/// let mut builder = HeadroomBytesBuilder::with_capacity(4, 5);
/// encode(builder.body_mut());
/// let mut packet = builder.finish();
/// packet.try_prepend(&5_u16.to_be_bytes())?;
/// packet.try_prepend(b"HP")?;
/// assert_eq!(packet.freeze().as_ref(), b"HP\0\x05hello");
/// # Ok::<(), headroom_bytes::PrependError>(())
/// ```
pub struct HeadroomBytesBuilder {
    prefix: BytesMut,
    body: BytesMut,
}

impl HeadroomBytesBuilder {
    /// Preallocates headroom and an empty body in one data allocation.
    ///
    /// # Panics
    ///
    /// Panics if the capacities sum to more than `isize::MAX` bytes, including
    /// when their sum would overflow `usize`.
    pub fn with_capacity(headroom: usize, payload_capacity: usize) -> Self {
        let (prefix, body) = split_layout(headroom, payload_capacity);
        Self { prefix, body }
    }

    /// Lends the body to a codec, which can grow, split, or replace it.
    pub fn body_mut(&mut self) -> &mut BytesMut {
        &mut self.body
    }

    /// Builds a bounded packet with the original headroom and the current
    /// body's visible bytes and spare capacity.
    ///
    /// If the body is still adjacent to the reserved prefix, or the requested
    /// headroom is zero, the payload keeps its address. Otherwise finalization
    /// may allocate a new packet and copy the body's visible bytes.
    ///
    /// # Panics
    ///
    /// Panics if rebuilding requires a layout whose headroom and body capacity
    /// sum to more than `isize::MAX` bytes, including when their sum would
    /// overflow `usize`.
    pub fn finish(self) -> HeadroomBytesMut {
        let Self { mut prefix, body } = self;
        let headroom = prefix.capacity();
        if headroom == 0 {
            return body.into();
        }

        // Test adjacency with an empty handle at the prefix's end. This
        // leaves the reserved prefix uninitialized, even on a failed join.
        let mut adjacent = prefix.split_off(headroom);
        match adjacent.try_unsplit(body) {
            Ok(()) => HeadroomBytesMut {
                prefix,
                tailroom: adjacent.capacity() - adjacent.len(),
                packet: adjacent,
            },
            Err(detached) => {
                let mut packet = HeadroomBytesMut::with_capacity(headroom, detached.capacity());
                packet.put_slice(&detached);
                packet
            }
        }
    }
}

fn split_layout(headroom: usize, payload_capacity: usize) -> (BytesMut, BytesMut) {
    let capacity = headroom
        .checked_add(payload_capacity)
        .filter(|&capacity| capacity <= isize::MAX as usize)
        .expect("packet capacity overflow");
    let mut prefix = BytesMut::with_capacity(capacity);
    let body = prefix.split_off(headroom);
    (prefix, body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consecutive_advances_keep_headroom_initialized() {
        let mut packet = HeadroomBytesMut::with_capacity(40, 64);
        packet.put_bytes(b'x', 64);
        assert_eq!(packet.headroom() - packet.prefix.len(), 40);

        for reclaimed in 1..=64 {
            packet.advance(1);
            assert_eq!(packet.prefix.len(), 40 + reclaimed);
            // `resize` in the next advance has zero bytes to initialize.
            assert_eq!(packet.headroom() - packet.prefix.len(), 0);
        }
    }
}
