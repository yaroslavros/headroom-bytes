#[path = "support/allocations.rs"]
mod allocations;

use allocations::{Counts, measure};
use bytes::{Buf, BytesMut};
use headroom_bytes::HeadroomBytesMut;

#[test]
fn try_reclaim_never_allocates() {
    let mut packet = HeadroomBytesMut::with_capacity(3, 10);
    packet.extend_from_slice(b"body");
    let mut empty = packet.split_to_packet(0);
    let sibling = packet.split_off(4);

    let (empty_reclaimed, empty_counts) = measure(|| empty.try_reclaim(1));
    let (shared_reclaimed, shared_counts) = measure(|| packet.try_reclaim(6));
    drop(sibling);
    let (tail_reclaimed, tail_counts) = measure(|| packet.try_reclaim(6));

    let mut received = BytesMut::from(&b"xxxxxxxxxxxxxxxxxxxxxxxxHPbody!!"[..]);
    drop(received.split_to(24));
    let mut offset = HeadroomBytesMut::from(received);
    offset.advance(2);
    offset.truncate(4);
    let (shifted, shift_counts) = measure(|| offset.try_reclaim(6));

    assert_eq!(
        [empty_reclaimed, shared_reclaimed, tail_reclaimed, shifted],
        [false, false, true, true]
    );
    assert_eq!(
        [empty_counts, shared_counts, tail_counts, shift_counts],
        [Counts::default(); 4]
    );
}
