use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind};

use bytes::{Buf, BufMut, BytesMut};
use headroom_bytes::{
    HeadroomBytesBuilder, HeadroomBytesMut, PrependError, PrependReservation, TailroomError,
};

#[test]
fn proxy_round_trip_preserves_payload_address() {
    let mut packet = HeadroomBytesMut::with_capacity(9, 12);
    packet.put_slice(b"body");
    let payload = packet.as_ptr();

    packet.try_prepend(b"inner").unwrap();
    assert_eq!(packet[5..].as_ptr(), payload);
    packet.try_prepend(b"OUT").unwrap();
    assert_eq!(packet[8..].as_ptr(), payload);
    assert_eq!(packet.headroom(), 1);
    assert_eq!(packet.tailroom(), 8);

    let frozen = packet.freeze();
    assert_eq!(frozen.as_ref(), b"OUTinnerbody");
    assert_eq!(frozen[8..].as_ptr(), payload);
}

#[test]
fn prepend_with_empty_body() {
    for tailroom in [0, 3] {
        let mut packet = HeadroomBytesMut::with_capacity(4, tailroom);
        assert!(packet.is_empty());
        packet.try_prepend(b"head").unwrap();
        assert_eq!(packet.headroom(), 0);
        assert_eq!(packet.tailroom(), tailroom);
        assert_eq!(packet.freeze().as_ref(), b"head");
    }
}

#[test]
fn empty_packet_and_zero_byte_reservations() {
    let mut packet = HeadroomBytesMut::with_capacity(0, 0);
    assert_eq!(packet.remaining(), 0);
    assert!(packet.chunk().is_empty());
    assert_eq!(packet.remaining_mut(), 0);
    assert_eq!(packet.chunk_mut().len(), 0);

    let mut header = packet.try_prepend_uninit(0).unwrap();
    assert!(header.as_uninit_mut().is_empty());
    assert_eq!(header.chunk_mut().len(), 0);
    assert!(header.finish().unwrap().is_empty());
    packet.try_prepend(b"").unwrap();
    assert!(packet.try_prepend_zeroed(0).unwrap().is_empty());
    packet.advance(0);

    assert!(packet.freeze().is_empty());
}

#[test]
fn empty_prepend_preserves_nonempty_packet_and_capacities() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 5);
    packet.put_slice(b"body");
    let payload = packet.as_ptr();
    assert!(
        packet
            .try_prepend_uninit(0)
            .unwrap()
            .finish()
            .unwrap()
            .is_empty()
    );
    assert_eq!(packet.as_ref(), b"body");
    assert_eq!(packet.as_ptr(), payload);
    assert_eq!(packet.headroom(), 2);
    assert_eq!(packet.tailroom(), 1);
}

#[test]
fn all_prepend_methods_report_headroom_overruns() {
    let mut packet = HeadroomBytesMut::with_capacity(1, 3);
    packet.put_slice(b"abc");
    let error = PrependError::InsufficientHeadroom {
        requested: 2,
        available: 1,
    };
    assert_eq!(packet.try_prepend(b"xx").unwrap_err(), error);
    assert_eq!(packet.try_prepend_zeroed(2).unwrap_err(), error);
    assert_eq!(packet.try_prepend_uninit(2).unwrap_err(), error);
    assert_eq!(packet.as_ref(), b"abc");
    assert_eq!(packet.headroom(), 1);
    assert_eq!(packet.tailroom(), 0);

    packet.try_prepend(b"x").unwrap();
    assert_eq!(
        packet.try_prepend(b"y").unwrap_err(),
        PrependError::InsufficientHeadroom {
            requested: 1,
            available: 0,
        }
    );
    assert_eq!(packet.as_ref(), b"xabc");
}

#[test]
fn tail_writes_are_bounded() {
    fn encode<B: BufMut>(out: &mut B) {
        assert_eq!(out.remaining_mut(), 3);
        assert_eq!(out.chunk_mut().len(), 3);
        out.put_u16(0x1234);
        assert_eq!(out.remaining_mut(), 1);
        assert_eq!(out.chunk_mut().len(), 1);
        out.put_slice(b"!");
        assert_eq!(out.remaining_mut(), 0);
        assert_eq!(out.chunk_mut().len(), 0);
    }

    let mut packet = HeadroomBytesMut::with_capacity(2, 3);
    encode(&mut packet);
    assert!(catch_unwind(AssertUnwindSafe(|| packet.put_u8(b'?'))).is_err());
    assert_eq!(packet.as_ref(), b"\x12\x34!");
    assert_eq!(packet.headroom(), 2);
    assert_eq!(packet.tailroom(), 0);
}

#[test]
#[should_panic(expected = "packet capacity overflow")]
fn capacity_sum_overflow_panics() {
    HeadroomBytesMut::with_capacity(usize::MAX, 1);
}

#[test]
#[should_panic(expected = "packet capacity overflow")]
fn capacity_beyond_maximum_allocation_panics() {
    HeadroomBytesMut::with_capacity(isize::MAX as usize, 1);
}

#[test]
fn abandoned_reservations_preserve_packet_and_can_be_reused() {
    fn assert_unchanged(packet: &HeadroomBytesMut) {
        assert_eq!(packet.as_ref(), b"body");
        assert_eq!(packet.headroom(), 3);
        assert_eq!(packet.tailroom(), 1);
    }

    let mut packet = HeadroomBytesMut::with_capacity(3, 5);
    packet.put_slice(b"body");
    let payload = packet.as_ptr();
    let debug = format!("{packet:?}");

    {
        let mut header = packet.try_prepend_uninit(3).unwrap();
        header.put_u8(0x11);
    }
    assert_unchanged(&packet);

    let mut header = packet.try_prepend_uninit(3).unwrap();
    header.put_u8(0x22);
    assert_eq!(
        header.finish().unwrap_err(),
        PrependError::IncompleteWrite {
            expected: 3,
            written: 1,
        }
    );
    assert_unchanged(&packet);

    let unwind = catch_unwind(AssertUnwindSafe(|| {
        let mut header = packet.try_prepend_uninit(3).unwrap();
        header.put_u8(0x33);
        header.put_slice(b"oops");
    }));
    assert!(unwind.is_err());
    assert_unchanged(&packet);

    let mut header = packet.try_prepend_uninit(3).unwrap();
    header.put_u8(0x44);
    #[allow(
        clippy::forget_non_drop,
        reason = "Exercise the documented forget behavior"
    )]
    mem::forget(header);
    assert_unchanged(&packet);
    assert_eq!(format!("{packet:?}"), debug);

    packet.try_prepend(b"new").unwrap();
    assert_eq!(packet[3..].as_ptr(), payload);
    assert_eq!(packet.freeze().as_ref(), b"newbody");
}

#[test]
fn zeroed_prepend_and_mutable_slice_access() {
    let mut packet = HeadroomBytesMut::with_capacity(4, 4);
    packet.put_slice(b"abc");
    {
        let mut header = packet.try_prepend_uninit(4).unwrap();
        header.put_slice(b"xxxx");
    }

    let header = packet.try_prepend_zeroed(3).unwrap();
    assert_eq!(header, &[0, 0, 0]);
    header[1] = b'!';
    packet.as_mut()[3] = b'A';
    packet[5] = b'C';
    assert_eq!(packet.len(), 6);
    assert_eq!(packet.headroom(), 1);
    assert_eq!(packet.tailroom(), 1);
    assert_eq!(packet.freeze().as_ref(), b"\0!\0AbC");
}

#[test]
fn sequential_reservation_writes_in_wire_order() {
    let mut packet = HeadroomBytesMut::with_capacity(3, 4);
    packet.put_slice(b"body");
    let mut header = packet.try_prepend_uninit(3).unwrap();
    assert_eq!(header.remaining_mut(), 3);
    header.put_u16(0x1234);
    assert_eq!(header.chunk_mut().len(), 1);
    header.put_slice(b"!");
    assert_eq!(header.remaining_mut(), 0);
    assert_eq!(header.chunk_mut().len(), 0);
    assert!(header.as_uninit_mut().is_empty());
    assert_eq!(header.finish().unwrap(), b"\x12\x34!");
    assert_eq!(&packet[..], b"\x12\x34!body");
}

#[test]
fn indexed_reservation_initializes_out_of_order() {
    let mut packet = HeadroomBytesMut::with_capacity(3, 4);
    packet.put_slice(b"body");
    let mut header = packet.try_prepend_uninit(3).unwrap();
    let slots = header.as_uninit_mut();
    assert_eq!(slots.len(), 3);
    slots[2].write(0);
    slots[0].write(b'H');
    slots[1].write(b'P');
    assert_eq!(header.remaining_mut(), 3);

    // SAFETY: The three writes initialized every slot of the in-bounds
    // reservation, including the padding byte. The raw slice borrow has ended.
    assert_eq!(unsafe { header.assume_init() }, b"HP\0");
    assert_eq!(packet.freeze().as_ref(), b"HP\0body");
}

#[test]
fn mixed_writes_require_explicit_commit_for_untracked_bytes() {
    fn write_header(header: &mut PrependReservation<'_>) {
        header.put_u16(0x1234);
        let suffix = header.as_uninit_mut();
        assert_eq!(suffix.len(), 1);
        suffix[0].write(b'!');
        assert_eq!(header.remaining_mut(), 1);
    }

    let mut packet = HeadroomBytesMut::with_capacity(4, 5);
    packet.put_slice(b"body");
    let mut header = packet.try_prepend_uninit(3).unwrap();
    write_header(&mut header);
    assert_eq!(
        header.finish().unwrap_err(),
        PrependError::IncompleteWrite {
            expected: 3,
            written: 2,
        }
    );
    assert_eq!(packet.as_ref(), b"body");
    assert_eq!(packet.headroom(), 4);
    assert_eq!(packet.tailroom(), 1);

    let mut header = packet.try_prepend_uninit(3).unwrap();
    write_header(&mut header);
    // SAFETY: The first two bytes were initialized through `BufMut`, and
    // the indexed write initialized the only remaining in-bounds byte.
    unsafe { header.assume_init() };
    assert_eq!(packet.freeze().as_ref(), b"\x12\x34!body");
}

#[test]
fn replacement_spans_original_and_reclaimed_headroom() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 10);
    packet.put_slice(b"oldbody");
    let payload = packet[3..].as_ptr();

    assert!(catch_unwind(AssertUnwindSafe(|| packet.advance(8))).is_err());
    assert_eq!(packet.as_ref(), b"oldbody");
    packet.advance(3);
    assert_eq!(packet.headroom(), 5);
    assert_eq!(packet.tailroom(), 3);
    assert_eq!(packet.remaining(), 4);
    assert_eq!(packet.chunk(), b"body");
    assert_eq!(packet.as_ptr(), payload);

    packet.try_prepend(b"fresh").unwrap();
    assert_eq!(packet.as_ref(), b"freshbody");
    assert_eq!(packet[5..].as_ptr(), payload);
    assert_eq!(packet.headroom(), 0);
    assert_eq!(packet.tailroom(), 3);
    let frozen = packet.freeze();
    assert_eq!(frozen[5..].as_ptr(), payload);
}

#[test]
fn replacement_after_consuming_all_visible_bytes() {
    for tailroom in [0, 2] {
        let mut packet = HeadroomBytesMut::with_capacity(2, 3 + tailroom);
        packet.put_slice(b"old");
        packet.advance(3);
        assert!(packet.is_empty());
        assert_eq!(packet.headroom(), 5);
        assert_eq!(packet.tailroom(), tailroom);

        packet.try_prepend(b"fresh").unwrap();
        assert_eq!(packet.as_ref(), b"fresh");
        assert_eq!(packet.headroom(), 0);
        assert_eq!(packet.tailroom(), tailroom);
        packet.put_bytes(b'!', tailroom);
        assert_eq!(packet.freeze().as_ref(), &b"fresh!!"[..5 + tailroom]);
    }
}

#[test]
fn advance_reclaims_space_when_headroom_starts_at_zero() {
    let mut packet = HeadroomBytesMut::with_capacity(0, 4);
    packet.put_slice(b"abcd");
    let payload = packet[1..].as_ptr();
    assert_eq!(packet.get_u8(), b'a');
    assert_eq!(packet.headroom(), 1);
    assert_eq!(packet.tailroom(), 0);
    assert_eq!(packet.as_ptr(), payload);
    packet.try_prepend(b"A").unwrap();
    assert_eq!(packet.as_ref(), b"Abcd");
    assert_eq!(packet[1..].as_ptr(), payload);
}

#[test]
fn repeated_byte_reads_then_prepend_across_the_original_boundary() {
    let fields = [b'x'; 128];
    let mut packet = HeadroomBytesMut::with_capacity(6, fields.len() + 8);
    packet.put_slice(&fields);
    packet.put_slice(b"body");
    let payload = packet[fields.len()..].as_ptr();

    for field in fields {
        let next = packet[1..].as_ptr();
        assert_eq!(packet.get_u8(), field);
        assert_eq!(packet.as_ptr(), next);
    }
    assert_eq!(packet.as_ptr(), payload);
    assert_eq!(packet.headroom(), 6 + fields.len());
    assert_eq!(packet.tailroom(), 4);

    let mut empty = packet.try_prepend_uninit(0).unwrap();
    assert!(empty.as_uninit_mut().is_empty());
    assert!(empty.finish().unwrap().is_empty());

    let replacement = [b'H'; 6 + 128];
    packet.try_prepend(&replacement).unwrap();
    assert_eq!(packet.headroom(), 0);
    assert_eq!(packet.tailroom(), 4);
    assert_eq!(packet[replacement.len()..].as_ptr(), payload);
    let frozen = packet.freeze();
    assert_eq!(&frozen[..replacement.len()], &replacement);
    assert_eq!(&frozen[replacement.len()..], b"body");
    assert_eq!(frozen[replacement.len()..].as_ptr(), payload);
}

#[test]
fn abandoned_raw_reservation_can_deinitialize_reclaimed_bytes() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 14);
    packet.put_slice(b"secret!body");
    let payload = packet[7..].as_ptr();
    packet.advance(6);

    let debug = format!("{packet:?}");
    assert!(debug.contains("!body"));
    assert!(!debug.contains("secret"));
    {
        let mut header = packet.try_prepend_uninit(4).unwrap();
        assert!(format!("{header:?}").contains(&debug));
        header.put_slice(b"X");
        let suffix = header.as_uninit_mut();
        assert_eq!(suffix.len(), 3);
        suffix.fill(mem::MaybeUninit::uninit());
        assert_eq!(header.remaining_mut(), 3);
        assert!(format!("{header:?}").contains(&debug));
    }
    assert_eq!(format!("{packet:?}"), debug);
    assert_eq!(packet.headroom(), 8);
    assert_eq!(packet.tailroom(), 3);

    assert_eq!(packet.get_u8(), b'!');
    assert_eq!(packet.as_ptr(), payload);
    assert_eq!(packet.headroom(), 9);
    packet.try_prepend(b"newheader").unwrap();
    assert_eq!(packet.headroom(), 0);
    assert_eq!(packet.tailroom(), 3);
    assert_eq!(packet[9..].as_ptr(), payload);
    assert_eq!(packet.freeze().as_ref(), b"newheaderbody");
}

#[test]
fn checked_append_accepts_exact_fits_and_rejects_overruns_atomically() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 4);
    packet.try_extend_from_slice(b"ab").unwrap();
    let payload = packet.as_ptr();
    assert_eq!(
        packet.try_extend_from_slice(b"cde"),
        Err(TailroomError {
            requested: 3,
            available: 2,
        })
    );
    assert_eq!(packet.as_ref(), b"ab");
    assert_eq!(packet.as_ptr(), payload);
    assert_eq!(packet.headroom(), 2);
    assert_eq!(packet.tailroom(), 2);

    packet.try_extend_from_slice(b"cd").unwrap();
    packet.try_extend_from_slice(b"").unwrap();
    assert_eq!(packet.as_ref(), b"abcd");
    assert_eq!(packet.as_ptr(), payload);
    assert_eq!(packet.tailroom(), 0);
}

#[test]
fn truncate_after_prepend_returns_tailroom() {
    let mut packet = HeadroomBytesMut::with_capacity(4, 5);
    packet.put_slice(b"body");
    packet.try_prepend(b"HP").unwrap();
    let start = packet.as_ptr();

    packet.truncate(usize::MAX);
    packet.truncate(6);
    assert_eq!(packet.as_ref(), b"HPbody");
    assert_eq!(packet.tailroom(), 1);

    packet.truncate(4);
    assert_eq!(packet.as_ref(), b"HPbo");
    assert_eq!(packet.as_ptr(), start);
    assert_eq!(packet.headroom(), 2);
    assert_eq!(packet.tailroom(), 3);
    packet.put_slice(b"dy!");
    assert_eq!(packet.freeze().as_ref(), b"HPbody!");
}

#[test]
fn clear_keeps_reclaimed_headroom_and_allows_reuse() {
    let mut packet = HeadroomBytesMut::with_capacity(2, 8);
    packet.put_slice(b"oldbody");
    packet.advance(3);
    let start = packet.as_ptr();

    packet.clear();
    packet.clear();
    assert!(packet.is_empty());
    assert_eq!(packet.headroom(), 5);
    assert_eq!(packet.tailroom(), 5);
    packet.try_extend_from_slice(b"again").unwrap();
    assert_eq!(packet.as_ptr(), start);
    packet.try_prepend(b"fresh").unwrap();
    assert_eq!(packet[5..].as_ptr(), start);
    assert_eq!(packet.freeze().as_ref(), b"freshagain");
}

#[test]
fn into_bytes_mut_preserves_the_visible_packet_and_allows_growth() {
    let mut packet = HeadroomBytesMut::with_capacity(1, 4);
    packet.put_slice(b"body");
    packet.advance(1);
    let start = packet.as_ptr();

    let mut body = packet.into_bytes_mut();
    assert_eq!(body.as_ref(), b"ody");
    assert_eq!(body.as_ptr(), start);
    body.extend_from_slice(b" can grow");
    assert_eq!(body.as_ref(), b"ody can grow");
}

const BUILDER_HEADROOM: usize = 6;

fn check_builder_packet(
    mut packet: HeadroomBytesMut,
    body: &[u8],
    ptr: *const u8,
    tailroom: usize,
) {
    assert_eq!(packet.as_ref(), body);
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!(packet.headroom(), BUILDER_HEADROOM);
    assert_eq!(packet.tailroom(), tailroom);

    packet.try_prepend(b"IN").unwrap();
    assert_eq!(packet[2..].as_ptr(), ptr);
    packet.try_prepend(b"OUT").unwrap();
    assert_eq!(packet[5..].as_ptr(), ptr);
    assert_eq!(packet.headroom(), BUILDER_HEADROOM - 5);
    assert_eq!(packet.tailroom(), tailroom);

    let frozen = packet.freeze();
    assert_eq!(&frozen[..5], b"OUTIN");
    assert_eq!(&frozen[5..], body);
    assert_eq!(frozen[5..].as_ptr(), ptr);
}

#[test]
fn builder_reuses_in_capacity_encoding_through_freeze() {
    fn encode(body: &mut BytesMut) {
        body.extend_from_slice(b"body");
    }

    let mut builder = HeadroomBytesBuilder::with_capacity(BUILDER_HEADROOM, 12);
    let body = builder.body_mut();
    encode(body);
    let ptr = body.as_ptr();
    let tailroom = body.capacity() - body.len();
    check_builder_packet(builder.finish(), b"body", ptr, tailroom);
}

#[test]
fn builder_rebuilds_replaced_body_then_preserves_its_address() {
    let mut builder = HeadroomBytesBuilder::with_capacity(BUILDER_HEADROOM, 8);
    let mut replacement = BytesMut::with_capacity(19);
    replacement.extend_from_slice(b"replacement");
    let detached = replacement.as_ptr();
    let tailroom = replacement.capacity() - replacement.len();
    *builder.body_mut() = replacement;

    let packet = builder.finish();
    let ptr = packet.as_ptr();
    assert_ne!(ptr, detached);
    check_builder_packet(packet, b"replacement", ptr, tailroom);
}

#[test]
fn builder_finishes_a_body_that_grew() {
    let mut builder = HeadroomBytesBuilder::with_capacity(BUILDER_HEADROOM, 1);
    let body = builder.body_mut();
    let size = body.capacity() + 1;
    body.resize(size, b'G');
    let detached = body.as_ptr();
    let tailroom = body.capacity() - body.len();
    let packet = builder.finish();
    let ptr = packet.as_ptr();
    assert_ne!(ptr, detached);
    check_builder_packet(packet, &vec![b'G'; size], ptr, tailroom);
}

#[test]
fn builder_keeps_split_off_data_intact_when_rebuilding() {
    let mut builder = HeadroomBytesBuilder::with_capacity(BUILDER_HEADROOM, 12);
    let body = builder.body_mut();
    body.extend_from_slice(b"oldbody");
    let split = body.split_to(3);
    let detached = body.as_ptr();
    let tailroom = body.capacity() - body.len();

    let packet = builder.finish();
    let ptr = packet.as_ptr();
    assert_ne!(ptr, detached);
    check_builder_packet(packet, b"body", ptr, tailroom);
    assert_eq!(split.as_ref(), b"old");
}

#[test]
fn builder_uses_the_capacity_of_an_empty_replacement() {
    for capacity in [0, 7] {
        let mut builder = HeadroomBytesBuilder::with_capacity(BUILDER_HEADROOM, 12);
        let replacement = BytesMut::with_capacity(capacity);
        let tailroom = replacement.capacity();
        *builder.body_mut() = replacement;

        let mut packet = builder.finish();
        assert!(packet.is_empty());
        assert_eq!(packet.headroom(), BUILDER_HEADROOM);
        assert_eq!(packet.tailroom(), tailroom);
        packet.try_prepend(b"header").unwrap();
        packet.put_bytes(b'!', tailroom);
        assert_eq!(packet.headroom(), 0);
        assert_eq!(packet.tailroom(), 0);
        let frozen = packet.freeze();
        assert_eq!(&frozen[..6], b"header");
        assert_eq!(&frozen[6..], vec![b'!'; tailroom]);
    }
}

#[test]
fn builder_with_zero_headroom_reuses_a_replacement() {
    let mut builder = HeadroomBytesBuilder::with_capacity(0, 1);
    let mut replacement = BytesMut::with_capacity(8);
    replacement.extend_from_slice(b"body");
    let ptr = replacement.as_ptr();
    let tailroom = replacement.capacity() - replacement.len();
    *builder.body_mut() = replacement;

    let packet = builder.finish();
    assert_eq!(packet.as_ptr(), ptr);
    assert_eq!(packet.headroom(), 0);
    assert_eq!(packet.tailroom(), tailroom);
    let frozen = packet.freeze();
    assert_eq!(frozen.as_ref(), b"body");
    assert_eq!(frozen.as_ptr(), ptr);
}

#[test]
#[should_panic(expected = "packet capacity overflow")]
fn builder_rejects_oversized_layouts() {
    HeadroomBytesBuilder::with_capacity(isize::MAX as usize, 1);
}
