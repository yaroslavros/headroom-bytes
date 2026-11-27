# headroom-bytes

[![Crates.io][crates-badge]][crates-url]

[crates-badge]: https://img.shields.io/crates/v/headroom-bytes.svg
[crates-url]: https://crates.io/crates/headroom-bytes

[Documentation](https://docs.rs/headroom-bytes)

Reserve space before a payload, write protocol headers into that space, and freeze the packet into a contiguous `bytes::Bytes`. Each successful prepend keeps the payload at its original address.

```rust
use headroom_bytes::HeadroomBytesMut;

let mut packet = HeadroomBytesMut::with_capacity(2, 5);
packet.extend_from_slice(b"hello");
let length = u16::try_from(packet.len()).unwrap();
packet.try_prepend(&length.to_be_bytes()).unwrap();
assert_eq!(&packet.freeze()[..], b"\x00\x05hello");
```

For a received `BytesMut`, use `HeadroomBytesMut::from` and call `bytes::Buf::advance` to reclaim a parsed header as headroom. Use `split_to_packet` when the extracted front packet needs that headroom for a replacement header. Ordinary `split_to` and `split_off` return a `BytesMut`.

`BufMut` writes and `try_extend_from_slice` stay within the available tailroom. Growable operations such as `extend_from_slice` and `reserve` can relocate the payload.

Licensed under the [MIT License](LICENSE).
