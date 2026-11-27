use std::hint::black_box;
use std::time::Duration;

use bytes::{Buf, BufMut, Bytes, BytesMut};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use headroom_bytes::HeadroomBytesMut;

const PAYLOAD_SIZES: [usize; 3] = [64, 1_500, 64 * 1024];
const HEADER: &[u8; 24] = b"outer123middle12inner123";
const OLD_HEADER: &[u8; 32] = b"0123456789abcdefghijklmnopqrstuv";
const REPLACEMENT: &[u8; 32] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ012345";
const SEGMENT_SIZE: usize = 1_500;
const FINAL_SEGMENT_SIZE: usize = 384;

// Keep memory use bounded for the largest inputs while amortizing timer cost.
// Batched timings exclude setup and destruction of inputs and outputs.
const BATCH: BatchSize = BatchSize::NumIterations(32);

fn payload(len: usize) -> Vec<u8> {
    (0..len).map(|index| (index % 251) as u8).collect()
}

fn filled_packet(headroom: usize, payload: &[u8]) -> HeadroomBytesMut {
    let mut packet = HeadroomBytesMut::with_capacity(headroom, payload.len());
    packet.put_slice(payload);
    packet
}

fn prepend_and_freeze(mut packet: HeadroomBytesMut, headers: &[&[u8]]) -> Bytes {
    for header in headers.iter().rev() {
        packet.try_prepend(header).unwrap();
    }
    packet.freeze()
}

fn copy_and_freeze(payload: &[u8], headers: &[&[u8]]) -> Bytes {
    let mut packet = BytesMut::with_capacity(HEADER.len() + payload.len());
    for header in headers {
        packet.extend_from_slice(header);
    }
    packet.extend_from_slice(payload);
    packet.freeze()
}

fn prepend_freeze(c: &mut Criterion) {
    let one = [&HEADER[..]];
    let three = [&HEADER[..8], &HEADER[8..16], &HEADER[16..]];
    let mut group = c.benchmark_group("prepend_freeze");
    for size in PAYLOAD_SIZES {
        let payload = payload(size);
        group.throughput(Throughput::Bytes(size as u64));
        for (style, headers) in [("one", one.as_slice()), ("three", three.as_slice())] {
            let prepared = filled_packet(HEADER.len(), &payload);
            let framed = prepend_and_freeze(prepared, headers);
            assert_eq!(framed, copy_and_freeze(&payload, headers));
            assert_eq!(&framed[..HEADER.len()], HEADER);
            assert_eq!(&framed[HEADER.len()..], payload);

            let case = format!("{size}B_{style}");
            group.bench_function(BenchmarkId::new("filled_prepend", &case), |b| {
                b.iter_batched_ref(
                    || Some(filled_packet(HEADER.len(), &payload)),
                    |packet| black_box(prepend_and_freeze(packet.take().unwrap(), headers)),
                    BATCH,
                );
            });
            group.bench_function(BenchmarkId::new("filled_copy", &case), |b| {
                b.iter_batched_ref(
                    || {
                        let mut body = BytesMut::with_capacity(size);
                        body.extend_from_slice(&payload);
                        body
                    },
                    |body| black_box(copy_and_freeze(body, headers)),
                    BATCH,
                );
            });
            group.bench_function(BenchmarkId::new("lifecycle_prepend", &case), |b| {
                b.iter_batched(
                    || payload.as_slice(),
                    |payload| {
                        let packet = filled_packet(HEADER.len(), payload);
                        black_box(prepend_and_freeze(packet, headers))
                    },
                    BATCH,
                );
            });
            // With the source bytes available, the copying path fills its
            // final allocation directly instead of staging another payload.
            group.bench_function(BenchmarkId::new("lifecycle_copy", &case), |b| {
                b.iter_batched(
                    || payload.as_slice(),
                    |payload| black_box(copy_and_freeze(payload, headers)),
                    BATCH,
                );
            });
        }
    }
    group.finish();
}

fn received_packet(headroom: usize, payload: &[u8]) -> HeadroomBytesMut {
    let mut packet = HeadroomBytesMut::with_capacity(headroom, OLD_HEADER.len() + payload.len());
    packet.put_slice(OLD_HEADER);
    packet.put_slice(payload);
    packet
}

fn strip_and_replace(mut packet: HeadroomBytesMut, bytewise: bool) -> (Bytes, [u8; 32]) {
    let previous_header = if bytewise {
        let mut header = [0; OLD_HEADER.len()];
        for byte in &mut header {
            *byte = packet.get_u8();
        }
        header
    } else {
        let header = packet[..OLD_HEADER.len()].try_into().unwrap();
        packet.advance(OLD_HEADER.len());
        header
    };
    packet.try_prepend(REPLACEMENT).unwrap();
    (packet.freeze(), previous_header)
}

fn strip_replace(c: &mut Criterion) {
    let mut group = c.benchmark_group("strip_replace");
    for size in PAYLOAD_SIZES {
        let payload = payload(size);
        for headroom in [0, 64, 256] {
            let bulk = strip_and_replace(received_packet(headroom, &payload), false);
            let bytewise = strip_and_replace(received_packet(headroom, &payload), true);
            assert_eq!(bulk, bytewise);
            assert_eq!(&bulk.1, OLD_HEADER);
            assert_eq!(&bulk.0[..REPLACEMENT.len()], REPLACEMENT);
            assert_eq!(&bulk.0[REPLACEMENT.len()..], payload);

            let case = format!("{size}B_headroom{headroom}");
            for (name, bytewise) in [("advance", false), ("bytewise", true)] {
                group.bench_function(BenchmarkId::new(name, &case), |b| {
                    b.iter_batched(
                        || received_packet(headroom, &payload),
                        |packet| black_box(strip_and_replace(packet, bytewise)),
                        BATCH,
                    );
                });
            }
        }
    }
    group.finish();
}

fn received_train(payload: &[u8]) -> HeadroomBytesMut {
    let mut received = BytesMut::with_capacity(HEADER.len() + payload.len());
    received.extend_from_slice(HEADER);
    received.extend_from_slice(payload);
    received.into()
}

fn segment_header(index: usize) -> [u8; 24] {
    let mut header = *HEADER;
    header[..2].copy_from_slice(&(index as u16).to_be_bytes());
    header
}

struct TrainOutput {
    packets: Vec<Bytes>,
    copied_payload: usize,
}

fn split_train(train: &mut HeadroomBytesMut, lengths: &[usize]) -> TrainOutput {
    train.advance(HEADER.len());
    let mut packets = Vec::with_capacity(lengths.len());
    let mut copied_payload = 0;
    for (index, &len) in lengths.iter().enumerate() {
        let header = segment_header(index);
        let mut child = if train.headroom() >= header.len() {
            train.split_to_packet(len)
        } else {
            let mut child = HeadroomBytesMut::with_capacity(header.len(), len);
            child.put_slice(&train[..len]);
            train.advance(len);
            copied_payload += len;
            child
        };
        child.try_prepend(&header).unwrap();
        packets.push(child.freeze());
    }
    TrainOutput {
        packets,
        copied_payload,
    }
}

fn copy_train(train: &mut HeadroomBytesMut, lengths: &[usize]) -> TrainOutput {
    train.advance(HEADER.len());
    let mut remaining: &[u8] = train.as_ref();
    let mut packets = Vec::with_capacity(lengths.len());
    let mut copied_payload = 0;
    for (index, &len) in lengths.iter().enumerate() {
        let (body, rest) = remaining.split_at(len);
        packets.push(copy_and_freeze(body, &[&segment_header(index)]));
        remaining = rest;
        copied_payload += body.len();
    }
    TrainOutput {
        packets,
        copied_payload,
    }
}

fn gro_contiguous(c: &mut Criterion) {
    let mut group = c.benchmark_group("gro_contiguous");
    for segments in [1, 8, 32] {
        let mut lengths = vec![SEGMENT_SIZE; segments];
        lengths[segments - 1] = FINAL_SEGMENT_SIZE;
        let payload = payload(lengths.iter().sum());
        let split = split_train(&mut received_train(&payload), &lengths);
        let copy = copy_train(&mut received_train(&payload), &lengths);
        assert_eq!(split.packets, copy.packets);
        assert_eq!(copy.copied_payload, payload.len());
        eprintln!(
            "GRO {segments} segments, payload bytes copied per train: split={}, copy_all={}",
            split.copied_payload, copy.copied_payload,
        );

        group.throughput(Throughput::Elements(segments as u64));
        group.bench_function(BenchmarkId::new("split_policy", segments), |b| {
            b.iter_batched_ref(
                || received_train(&payload),
                |train| black_box(split_train(train, &lengths)),
                BATCH,
            );
        });
        group.bench_function(BenchmarkId::new("copy_all", segments), |b| {
            b.iter_batched_ref(
                || received_train(&payload),
                |train| black_box(copy_train(train, &lengths)),
                BATCH,
            );
        });
    }
    group.finish();
}

/// Baseline that keeps the zeroed prefix inside a single initialized buffer.
struct OffsetPacket {
    buffer: BytesMut,
    start: usize,
}

impl OffsetPacket {
    fn with_capacity(headroom: usize, payload_capacity: usize) -> Self {
        let mut buffer = BytesMut::with_capacity(headroom + payload_capacity);
        buffer.resize(headroom, 0);
        Self {
            buffer,
            start: headroom,
        }
    }

    fn prepend(&mut self, header: &[u8]) {
        let start = self.start - header.len();
        self.buffer[start..self.start].copy_from_slice(header);
        self.start = start;
    }

    fn as_slice(&self) -> &[u8] {
        &self.buffer[self.start..]
    }
}

fn prefix_construction(c: &mut Criterion) {
    let mut group = c.benchmark_group("prefix_construction");
    for headroom in [24, 256, 4_096] {
        group.bench_function(BenchmarkId::new("split_handles", headroom), |b| {
            b.iter_batched(
                || headroom,
                |headroom| black_box(HeadroomBytesMut::with_capacity(headroom, SEGMENT_SIZE)),
                BATCH,
            );
        });
        group.bench_function(BenchmarkId::new("zeroed_offset", headroom), |b| {
            b.iter_batched(
                || headroom,
                |headroom| black_box(OffsetPacket::with_capacity(headroom, SEGMENT_SIZE)),
                BATCH,
            );
        });
    }
    group.finish();
}

fn repeated_prepends(c: &mut Criterion) {
    let payload = payload(SEGMENT_SIZE);
    let mut group = c.benchmark_group("repeated_prepends");
    for count in [3_u64, 16, 64] {
        let headers: Vec<_> = (0..count).map(u64::to_be_bytes).collect();
        let headroom = headers.len() * size_of::<u64>() + 16;
        let make_split = || filled_packet(headroom, &payload);
        let make_offset = || {
            let mut packet = OffsetPacket::with_capacity(headroom, payload.len());
            packet.buffer.extend_from_slice(&payload);
            packet
        };
        let prepend_split = |packet: &mut HeadroomBytesMut| {
            for header in headers.iter().rev() {
                packet.try_prepend(header).unwrap();
            }
        };
        let prepend_offset = |packet: &mut OffsetPacket| {
            for header in headers.iter().rev() {
                packet.prepend(header);
            }
        };

        let mut split = make_split();
        let mut offset = make_offset();
        assert!(offset.buffer[..headroom].iter().all(|&byte| byte == 0));
        prepend_split(&mut split);
        prepend_offset(&mut offset);
        assert_eq!(split.as_ref(), offset.as_slice());
        assert_eq!(
            &split[..headers.len() * size_of::<u64>()],
            headers.as_flattened()
        );
        assert_eq!(&split[headers.len() * size_of::<u64>()..], payload);

        group.throughput(Throughput::Elements(count));
        group.bench_function(BenchmarkId::new("split_handles", count), |b| {
            b.iter_batched_ref(
                make_split,
                |packet| {
                    prepend_split(packet);
                    black_box(packet.as_ref());
                },
                BATCH,
            );
        });
        group.bench_function(BenchmarkId::new("zeroed_offset", count), |b| {
            b.iter_batched_ref(
                make_offset,
                |packet| {
                    prepend_offset(packet);
                    black_box(packet.as_slice());
                },
                BATCH,
            );
        });
    }
    group.finish();
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(30)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_millis(1250));
    targets = prepend_freeze, strip_replace, gro_contiguous, prefix_construction, repeated_prepends
}
criterion_main!(benches);
