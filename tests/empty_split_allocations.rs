#[path = "support/allocations.rs"]
mod allocations;

use allocations::{Counts, measure};
use headroom_bytes::HeadroomBytesMut;

#[test]
fn empty_front_splits_do_not_allocate() {
    let mut packet = HeadroomBytesMut::with_capacity(8, 12);
    packet.try_extend_from_slice(b"body").unwrap();
    let mut empty = HeadroomBytesMut::with_capacity(8, 12);

    let (wrapped, wrapped_counts) = measure(|| packet.split_to_packet(0));
    let (plain, plain_counts) = measure(|| packet.split_to(0));
    let (all, all_counts) = measure(|| empty.split());

    assert!(wrapped.is_empty() && plain.is_empty() && all.is_empty());
    println!("split_to_packet(0): {wrapped_counts:?}");
    println!("split_to(0): {plain_counts:?}");
    println!("split() on an empty packet: {all_counts:?}");
    assert_eq!(
        [wrapped_counts, plain_counts, all_counts],
        [Counts::default(); 3]
    );
}
