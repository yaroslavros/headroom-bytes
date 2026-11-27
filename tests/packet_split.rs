use std::mem::MaybeUninit;
use std::ops::{Bound, RangeBounds};
use std::panic::{AssertUnwindSafe, catch_unwind};

use bytes::{Buf, BufMut, BytesMut};
use headroom_bytes::HeadroomBytesMut;

#[test]
fn adopt_split_receive_view_and_strip_common_header() {
    let mut received = BytesMut::with_capacity(24);
    received.extend_from_slice(b"keep\x02!AAABBBC");
    let sibling = received.split_to(4);
    let view_ptr = received.as_ptr();
    let bodies_ptr = received[2..].as_ptr();
    let tailroom = received.capacity() - received.len();

    let mut train = HeadroomBytesMut::from(received);
    assert_eq!(train.as_ptr(), view_ptr);
    assert_eq!(train.headroom(), 0);
    assert_eq!(train.tailroom(), tailroom);
    let header_len = usize::from(train[0]);
    let header_flag = train[1];
    train.advance(header_len);
    assert_eq!(train.as_ref(), b"AAABBBC");
    assert_eq!(train.as_ptr(), bodies_ptr);
    assert_eq!(train.headroom(), header_len);
    assert_eq!(train.tailroom(), tailroom);

    let mut replacement = train.try_prepend_uninit(header_len).unwrap();
    replacement.put_u8(0x10);
    replacement.put_u8(header_flag);
    replacement.finish().unwrap();
    let frozen = train.freeze();
    assert_eq!(frozen.as_ref(), b"\x10!AAABBBC");
    assert_eq!(frozen[header_len..].as_ptr(), bodies_ptr);
    assert_eq!(sibling.as_ref(), b"keep");
}

#[test]
fn split_to_packet_keeps_headroom_with_the_left_child() {
    let mut train = HeadroomBytesMut::with_capacity(2, 10);
    train.put_slice(b"AAA!BBB");
    let first_ptr = train.as_ptr();
    let second_ptr = train[4..].as_ptr();

    let mut first: HeadroomBytesMut = train.split_to_packet(3);
    assert_eq!(first.as_ref(), b"AAA");
    assert_eq!(first.as_ptr(), first_ptr);
    assert_eq!((first.headroom(), first.tailroom()), (2, 0));
    assert_eq!(train.as_ref(), b"!BBB");
    assert_eq!((train.headroom(), train.tailroom()), (0, 3));
    assert!(first.try_extend_from_slice(b"x").is_err());
    train.try_extend_from_slice(b"z").unwrap();
    assert!(train.try_prepend(b"x").is_err());

    let mut first_header = first.try_prepend_uninit(2).unwrap();
    first_header.as_uninit_mut().fill(MaybeUninit::new(b'1'));
    // SAFETY: The exclusive two-byte slice covers the entire reservation and
    // both slots were initialized before the mutable borrow ended.
    unsafe { first_header.assume_init() };

    train.advance(1);
    let mut second_header = train.try_prepend_uninit(1).unwrap();
    second_header.put_u8(b'2');
    second_header.finish().unwrap();

    let first = first.freeze();
    let second = train.freeze();
    assert_eq!(first.as_ref(), b"11AAA");
    assert_eq!(second.as_ref(), b"2BBBz");
    assert_eq!(first[2..].as_ptr(), first_ptr);
    assert_eq!(second[1..].as_ptr(), second_ptr);
}

#[test]
fn raw_front_extraction_keeps_the_remainder_live_during_growth() {
    let mut train = HeadroomBytesMut::with_capacity(2, 8);
    train.put_slice(b"AAABBB");
    let first_ptr = train.as_ptr();
    let second_ptr = train[3..].as_ptr();

    let mut first: BytesMut = train.split_to(3);
    assert_eq!(first.as_ref(), b"AAA");
    assert_eq!(first.as_ptr(), first_ptr);
    assert_eq!(first.capacity(), 3);
    assert_eq!((train.headroom(), train.tailroom()), (0, 2));
    first.extend_from_slice(b" grown");
    assert_eq!(first.as_ref(), b"AAA grown");
    assert_eq!(train.as_ref(), b"BBB");
    assert_eq!(train.as_ptr(), second_ptr);

    let second: BytesMut = train.split();
    assert_eq!(second.as_ref(), b"BBB");
    assert!(train.is_empty());
    assert_eq!((train.headroom(), train.tailroom()), (0, 2));
    train.put_slice(b"!!");
    assert_eq!(second.freeze().as_ptr(), second_ptr);
}

#[test]
fn split_off_respects_visible_and_spare_boundaries() {
    for offset in [Some(0), Some(2), Some(4), Some(6), None] {
        let mut received = BytesMut::with_capacity(10);
        received.extend_from_slice(b"HPabcd");
        let mut packet = HeadroomBytesMut::from(received);
        packet.advance(2);
        let capacity = packet.capacity();
        let at = offset.unwrap_or(capacity);
        let visible_at = at.min(4);
        let left_ptr = packet.as_ptr();
        let right_ptr = packet[visible_at..].as_ptr();

        let right: BytesMut = packet.split_off(at);
        assert_eq!(packet.as_ref(), &b"abcd"[..visible_at]);
        assert_eq!((packet.headroom(), packet.tailroom()), (2, at - visible_at));
        assert_eq!(packet.capacity(), at);
        assert_eq!(right.as_ref(), &b"abcd"[visible_at..]);
        assert_eq!(right.capacity(), capacity - at);
        let right = HeadroomBytesMut::from(right);
        assert_eq!(right.headroom(), 0);
        assert_eq!(right.tailroom(), capacity - at - right.len());

        let left = packet.freeze();
        let right = right.freeze();
        if !left.is_empty() {
            assert_eq!(left.as_ptr(), left_ptr);
        }
        if !right.is_empty() {
            assert_eq!(right.as_ptr(), right_ptr);
        }
    }
}

#[test]
fn zero_and_end_front_splits_preserve_the_correct_side() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 5);
    packet.put_slice(b"abc");
    let ptr = packet.as_ptr();
    assert!(packet.split_to(0).is_empty());
    let empty = packet.split_to_packet(0);
    assert!(empty.is_empty());
    assert_eq!((empty.headroom(), empty.tailroom()), (0, 0));
    assert_eq!((packet.headroom(), packet.tailroom()), (2, 2));
    assert_eq!(packet.as_ptr(), ptr);

    let front = packet.split_to_packet(packet.len());
    assert_eq!(front.as_ref(), b"abc");
    assert_eq!(front.freeze().as_ptr(), ptr);
    assert!(packet.is_empty());
    assert_eq!((packet.headroom(), packet.tailroom()), (0, 2));

    let mut empty = HeadroomBytesMut::with_capacity(2, 3);
    assert!(empty.split().is_empty());
    assert_eq!((empty.headroom(), empty.tailroom()), (2, 3));
    let raw = empty.split_off(0);
    assert!(raw.is_empty());
    assert!(raw.capacity() >= 3);
    assert_eq!((empty.headroom(), empty.tailroom()), (2, 0));
}

#[test]
fn empty_front_packet_can_grow_and_reclaim_headroom_independently() {
    let mut packet = HeadroomBytesMut::with_capacity(8, 12);
    packet.put_slice(b"original");
    let original = packet.as_ptr();

    let mut front = packet.split_to_packet(0);
    assert_eq!((front.headroom(), front.capacity()), (0, 0));
    front.extend_from_slice(b"!!body");
    let payload = front[2..].as_ptr();
    front.advance(2);
    front.try_prepend(b"HP").unwrap();
    let frozen = front.freeze();
    assert_eq!(frozen.as_ref(), b"HPbody");
    assert_eq!(frozen[2..].as_ptr(), payload);

    assert_eq!(packet.as_ref(), b"original");
    assert_eq!(packet.as_ptr(), original);
    assert_eq!((packet.headroom(), packet.tailroom()), (8, 4));
}

#[test]
fn invalid_split_offsets_panic_before_mutation() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 4);
    packet.put_slice(b"ab");
    let ptr = packet.as_ptr();
    assert!(catch_unwind(AssertUnwindSafe(|| packet.split_off(5))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| packet.split_to(3))).is_err());
    assert!(catch_unwind(AssertUnwindSafe(|| packet.split_to_packet(3))).is_err());
    assert_eq!(packet.as_ref(), b"ab");
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!((packet.headroom(), packet.tailroom()), (2, 2));
}

#[test]
fn split_after_abandoning_a_raw_reservation() {
    let mut packet = HeadroomBytesMut::from(BytesMut::from(&b"oldAAABBB"[..]));
    packet.advance(3);
    {
        let mut header = packet.try_prepend_uninit(3).unwrap();
        header.put_u8(b'x');
        header.as_uninit_mut().fill(MaybeUninit::uninit());
    }

    let mut first = packet.split_to_packet(3);
    first.advance(1);
    first.try_prepend(b"new!").unwrap();
    assert_eq!(first.freeze().as_ref(), b"new!AA");
    assert_eq!(packet.freeze().as_ref(), b"BBB");
}

#[test]
fn raw_tail_initialization_and_length_changes_stay_within_the_packet() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 5);
    packet.put_slice(b"ab");
    let ptr = packet.as_ptr();
    let spare = packet.spare_capacity_mut();
    assert_eq!(spare.len(), 3);
    spare[0].write(b'c');
    spare[1].write(b'd');
    // SAFETY: The two new bytes are initialized in the three-byte tail, and
    // the exclusive spare slice borrow has ended.
    unsafe { packet.set_len(4) };
    assert_eq!(packet.as_ref(), b"abcd");
    assert_eq!(packet.tailroom(), 1);
    // SAFETY: Shrinking merely hides initialized bytes.
    unsafe { packet.set_len(1) };
    assert_eq!(packet.as_ref(), b"a");
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!((packet.headroom(), packet.tailroom()), (2, 4));
    assert_eq!(packet.capacity(), 5);
    packet.try_prepend(b"HP").unwrap();
    assert_eq!(packet[2..].as_ptr(), ptr);
}

#[test]
fn strict_join_round_trips_a_visible_split_without_copying() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 8);
    packet.put_slice(b"abcd");
    let ptr = packet.as_ptr();
    let right_ptr = packet[2..].as_ptr();
    let right = packet.split_off(2);
    let acquired_tailroom = right.capacity() - right.len();
    assert_eq!(right.as_ptr(), right_ptr);
    packet.try_unsplit(right).unwrap();
    let right = packet.split_off(2);
    packet.unsplit(right);
    packet.try_unsplit(BytesMut::new()).unwrap();
    assert_eq!(packet.as_ref(), b"abcd");
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!(
        (packet.headroom(), packet.tailroom()),
        (2, acquired_tailroom)
    );
    packet.try_prepend(b"HP").unwrap();
    let frozen = packet.freeze();
    assert_eq!(frozen.as_ref(), b"HPabcd");
    assert_eq!(frozen[2..].as_ptr(), ptr);
    assert_eq!(frozen[4..].as_ptr(), right_ptr);
}

#[test]
fn strict_join_returns_an_empty_sibling_across_a_spare_gap() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 8);
    packet.put_slice(b"abcd");
    let ptr = packet.as_ptr();
    let right = packet.split_off(6);
    let capacity = right.capacity();
    let right_ptr = right.as_ptr();
    assert!(right.is_empty());
    assert!(capacity >= 2);
    let right = packet.try_unsplit(right).unwrap_err();
    assert_eq!(right.as_ptr(), right_ptr);
    assert_eq!(right.capacity(), capacity);
    assert_eq!(packet.as_ref(), b"abcd");
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!((packet.headroom(), packet.tailroom()), (2, 2));

    packet.put_slice(b"!!");
    packet.try_unsplit(right).unwrap();
    assert_eq!(packet.tailroom(), capacity);
    assert_eq!(packet.as_ref(), b"abcd!!");
    assert_eq!(packet.as_ptr(), ptr);
    packet.try_prepend(b"HP").unwrap();
    assert_eq!(packet[2..].as_ptr(), ptr);
}

#[test]
fn contiguous_train_copies_only_the_body_without_enough_headroom() {
    fn take_body(train: &mut HeadroomBytesMut, n: usize) -> HeadroomBytesMut {
        const HEADROOM: usize = 2;
        if train.headroom() >= HEADROOM {
            train.split_to_packet(n)
        } else {
            let mut body = HeadroomBytesMut::with_capacity(HEADROOM, n);
            body.put_slice(&train[..n]);
            train.advance(n);
            body
        }
    }

    let mut received = BytesMut::with_capacity(12);
    received.extend_from_slice(b"\x02!AAABBBC");
    let received_ptrs = [
        received[2..].as_ptr(),
        received[5..].as_ptr(),
        received[8..].as_ptr(),
    ];
    let tailroom = received.capacity() - received.len();
    let mut train = HeadroomBytesMut::from(received);
    let header_len = usize::from(train[0]);
    train.advance(header_len);

    let mut first = take_body(&mut train, 3);
    assert_eq!((first.headroom(), first.tailroom()), (2, 0));
    assert_eq!((train.headroom(), train.tailroom()), (0, tailroom));
    assert_eq!(first.as_ptr(), received_ptrs[0]);
    let mut second = take_body(&mut train, 3);
    assert_ne!(second.as_ptr(), received_ptrs[1]);
    assert_eq!((second.headroom(), second.tailroom()), (2, 0));
    assert_eq!((train.headroom(), train.tailroom()), (3, tailroom));
    assert_eq!(train.as_ptr(), received_ptrs[2]);
    let mut third = take_body(&mut train, 1);
    assert_eq!((third.headroom(), third.tailroom()), (3, 0));
    assert_eq!((train.headroom(), train.tailroom()), (0, tailroom));
    assert!(train.is_empty());

    let copied_ptr = second.as_ptr();
    first.try_prepend(b"1:").unwrap();
    second.try_prepend(b"2:").unwrap();
    third.try_prepend(b"3:").unwrap();
    let first = first.freeze();
    let second = second.freeze();
    let third = third.freeze();
    assert_eq!(first.as_ref(), b"1:AAA");
    assert_eq!(second.as_ref(), b"2:BBB");
    assert_eq!(third.as_ref(), b"3:C");
    assert_eq!(first[2..].as_ptr(), received_ptrs[0]);
    assert_eq!(second[2..].as_ptr(), copied_ptr);
    assert_eq!(third[2..].as_ptr(), received_ptrs[2]);
}

#[test]
fn buf_copy_to_bytes_reclaims_the_copied_range() {
    let mut packet = HeadroomBytesMut::from(BytesMut::from(&b"AAABBB"[..]));
    let ptr = packet.as_ptr();
    let right_ptr = packet[3..].as_ptr();
    let tailroom = packet.tailroom();
    let copied = packet.copy_to_bytes(3);
    assert_eq!(copied.as_ref(), b"AAA");
    assert_ne!(copied.as_ptr(), ptr);
    assert_eq!(packet.as_ref(), b"BBB");
    assert_eq!(packet.as_ptr(), right_ptr);
    assert_eq!((packet.headroom(), packet.tailroom()), (3, tailroom));
}

#[test]
fn reserve_moves_only_when_growth_is_needed_and_leaves_live_siblings_intact() {
    let mut packet = HeadroomBytesMut::with_capacity(1, 7);
    packet.put_slice(b"!AAABB");
    packet.advance(1);
    let ptr = packet.as_ptr();
    packet.reserve(0);
    packet.reserve(1);
    assert_eq!(packet.as_ref(), b"AAABB");
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!((packet.headroom(), packet.tailroom()), (2, 1));

    let sibling = packet.split_off(3);
    let sibling_ptr = sibling.as_ptr();
    packet.reserve(4);
    let grown = packet.as_ptr();
    assert_ne!(grown, ptr);
    assert_eq!(packet.as_ref(), b"AAA");
    assert_eq!(packet.headroom(), 2);
    assert!(packet.tailroom() >= 4);
    packet.try_extend_from_slice(b"1234").unwrap();
    packet.try_prepend(b"HP").unwrap();
    let packet = packet.freeze();
    assert_eq!(packet.as_ref(), b"HPAAA1234");
    assert_eq!(packet[2..].as_ptr(), grown);
    assert_eq!(sibling.as_ref(), b"BB");
    assert_eq!(sibling.freeze().as_ptr(), sibling_ptr);
}

#[test]
fn reserve_checks_overflow_before_replacing_the_layout() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 3);
    packet.put_slice(b"abc");
    let ptr = packet.as_ptr();
    for additional in [usize::MAX, isize::MAX as usize] {
        assert!(catch_unwind(AssertUnwindSafe(|| packet.reserve(additional))).is_err());
        assert_eq!(packet.as_ref(), b"abc");
        assert_eq!(packet.as_ptr(), ptr);
        assert_eq!((packet.headroom(), packet.tailroom()), (2, 0));
    }
}

#[test]
fn gets_tailroom_back_after_a_right_sibling_is_dropped() {
    let mut packet = HeadroomBytesMut::with_capacity(3, 10);
    packet.put_slice(b"body");
    let payload = packet.as_ptr();
    let mut sibling = packet.split_off(4);
    sibling.put_slice(b"keep");
    let sibling = sibling.freeze();
    let sibling_ptr = sibling.as_ptr();

    assert!(packet.try_reclaim(0));
    assert!(!packet.try_reclaim(6));
    assert_eq!(packet.as_ref(), b"body");
    assert_eq!(packet.as_ptr(), payload);
    assert_eq!((packet.headroom(), packet.tailroom()), (3, 0));
    assert_eq!(sibling.as_ref(), b"keep");
    assert_eq!(sibling.as_ptr(), sibling_ptr);

    drop(sibling);
    assert!(packet.try_reclaim(6));
    assert_eq!(packet.as_ptr(), payload);
    assert_eq!(packet.headroom(), 3);
    assert!(packet.tailroom() >= 6);
    packet.try_extend_from_slice(b"123456").unwrap();
    packet.try_prepend(b"HP:").unwrap();
    let frozen = packet.freeze();
    assert_eq!(frozen.as_ref(), b"HP:body123456");
    assert_eq!(frozen[3..].as_ptr(), payload);
}

#[test]
fn reclaim_can_move_a_split_view_without_losing_headroom() {
    let mut received = BytesMut::from(&b"xxxxxxxxxxxxxxxxxxxxxxxxHPbody!!"[..]);
    let base = received.as_ptr();
    let earlier = received.split_to(24);
    let mut packet = HeadroomBytesMut::from(received);
    packet.advance(2);
    packet.truncate(4);
    let payload = packet.as_ptr();

    assert!(!packet.try_reclaim(6));
    assert_eq!(packet.as_ptr(), payload);
    assert_eq!(earlier.as_ref(), b"xxxxxxxxxxxxxxxxxxxxxxxx");
    drop(earlier);

    assert!(packet.try_reclaim(6));
    assert_eq!(packet.headroom(), 2);
    assert_eq!(packet.as_ptr(), base.wrapping_add(2));
    assert_eq!(packet.as_ref(), b"body");
    let relocated = packet.as_ptr();
    packet.try_extend_from_slice(b"123456").unwrap();
    packet.try_prepend(b"!!").unwrap();
    let frozen = packet.freeze();
    assert_eq!(frozen.as_ref(), b"!!body123456");
    assert_eq!(frozen[2..].as_ptr(), relocated);
}

#[test]
fn failed_reclaim_leaves_a_packet_usable() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 4);
    packet.put_slice(b"body");
    let ptr = packet.as_ptr();
    let mut empty = packet.split_to_packet(0);
    assert!(empty.try_reclaim(0));
    assert!(!empty.try_reclaim(1));
    empty.extend_from_slice(b"reuse");
    assert_eq!(empty.freeze().as_ref(), b"reuse");

    assert!(!packet.try_reclaim(256));
    assert!(!packet.try_reclaim(usize::MAX));
    assert_eq!(packet.as_ref(), b"body");
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!((packet.headroom(), packet.tailroom()), (2, 0));
    packet.try_prepend(b"HP").unwrap();
    assert_eq!(packet.freeze().as_ref(), b"HPbody");
}

#[test]
fn repeated_small_extensions_grow_geometrically() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 0);
    let mut growths = 0;
    for _ in 0..128 {
        let capacity = packet.capacity();
        packet.extend_from_slice(b"a");
        if packet.capacity() > capacity {
            growths += 1;
            assert!(packet.capacity() >= 2 * capacity);
        }
    }
    assert!(growths <= 8);
    assert_eq!(packet.as_ref(), &[b'a'; 128]);
    assert_eq!(packet.headroom(), 2);
    let ptr = packet.as_ptr();
    packet.try_prepend(b"HP").unwrap();
    assert_eq!(packet[2..].as_ptr(), ptr);
}

#[test]
fn extend_from_within_supports_all_range_bounds_across_growth() {
    fn check(range: impl RangeBounds<usize>, expected: &[u8]) {
        let mut packet = HeadroomBytesMut::with_capacity(2, 4);
        packet.put_slice(b"abcd");
        let ptr = packet.as_ptr();
        packet.extend_from_within(range);
        assert_eq!(packet.as_ref(), expected);
        assert_eq!(packet.headroom(), 2);
        if expected.len() == 4 {
            assert_eq!(packet.as_ptr(), ptr);
            assert_eq!(packet.tailroom(), 0);
        } else {
            assert_ne!(packet.as_ptr(), ptr);
        }
        let ptr = packet.as_ptr();
        packet.try_prepend(b"HP").unwrap();
        assert_eq!(packet[2..].as_ptr(), ptr);
        assert_eq!(&packet[2..], expected);
    }

    check(.., b"abcdabcd");
    check(1..3, b"abcdbc");
    check(1..=3, b"abcdbcd");
    check(2.., b"abcdcd");
    check(..2, b"abcdab");
    check(..=2, b"abcdabc");
    check((Bound::Excluded(1), Bound::Unbounded), b"abcdcd");
    check(2..2, b"abcd");
}

#[test]
fn invalid_ranges_leave_the_packet_unchanged() {
    fn check(packet: &mut HeadroomBytesMut, range: impl RangeBounds<usize>) {
        let ptr = packet.as_ptr();
        assert!(catch_unwind(AssertUnwindSafe(|| packet.extend_from_within(range))).is_err());
        assert_eq!(packet.as_ptr(), ptr);
        assert_eq!(packet.as_ref(), b"abcd");
        assert_eq!((packet.headroom(), packet.tailroom()), (2, 0));
    }

    let mut packet = HeadroomBytesMut::with_capacity(2, 4);
    packet.put_slice(b"abcd");
    check(&mut packet, ..5);
    check(&mut packet, 5..);
    check(&mut packet, (Bound::Included(3), Bound::Excluded(2)));
    check(&mut packet, ..=usize::MAX);
    check(&mut packet, (Bound::Excluded(usize::MAX), Bound::Unbounded));
}

#[test]
fn resize_initializes_growth_and_returns_removed_bytes_to_tailroom() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 3);
    packet.put_slice(b"ab");
    let ptr = packet.as_ptr();
    packet.resize(3, b'c');
    assert_eq!(packet.as_ref(), b"abc");
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!(packet.tailroom(), 0);

    packet.resize(7, b'!');
    assert_eq!(packet.as_ref(), b"abc!!!!");
    assert_ne!(packet.as_ptr(), ptr);
    let ptr = packet.as_ptr();
    let capacity = packet.capacity();
    packet.resize(4, b'?');
    packet.resize(4, b'?');
    assert_eq!(packet.as_ref(), b"abc!");
    assert_eq!(packet.headroom(), 2);
    assert_eq!(packet.tailroom(), capacity - 4);
    assert_eq!(packet.as_ptr(), ptr);
    packet.try_prepend(b"HP").unwrap();
    assert_eq!(packet.freeze()[2..].as_ptr(), ptr);
}

#[test]
fn detached_join_returns_ownership_and_copying_join_keeps_headroom() {
    for left in [b"ab".as_slice(), b"".as_slice()] {
        let mut packet = HeadroomBytesMut::with_capacity(2, left.len());
        packet.put_slice(left);
        let ptr = packet.as_ptr();
        let other = BytesMut::from(&b"cd"[..]);
        let other_ptr = other.as_ptr();
        let other_capacity = other.capacity();
        let other = packet.try_unsplit(other).unwrap_err();
        assert_eq!(other.as_ref(), b"cd");
        assert_eq!(other.as_ptr(), other_ptr);
        assert_eq!(other.capacity(), other_capacity);
        assert_eq!(packet.as_ref(), left);
        assert_eq!(packet.as_ptr(), ptr);
        assert_eq!((packet.headroom(), packet.tailroom()), (2, 0));

        packet.unsplit(other);
        assert_eq!(&packet[..left.len()], left);
        assert_eq!(&packet[left.len()..], b"cd");
        assert_eq!(packet.headroom(), 2);
        let ptr = packet.as_ptr();
        packet.try_prepend(b"HP").unwrap();
        let frozen = packet.freeze();
        assert_eq!(&frozen[..2], b"HP");
        assert_eq!(frozen[2..].as_ptr(), ptr);
    }
}
