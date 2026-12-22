#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "decoder",
    feature = "registry"
))]

use oxideav_av1::ivf::IvfReader;
use oxideav_av1::registry::{CODEC_ID_STR, make_decoder};
use oxideav_core::{
    CodecId, CodecParameters, DecodedFrame, Decoder, Error, ExecutionContext, Frame, Packet, PixelFormat,
    TimeBase,
};

#[derive(Debug, PartialEq, Eq)]
struct Picture {
    pts: Option<i64>,
    dimensions: Option<(u32, u32)>,
    format: Option<PixelFormat>,
    planes: Vec<(usize, Vec<u8>)>,
}

fn drain(decoder: &mut dyn Decoder, out: &mut Vec<Picture>) -> Result<(), Error> {
    loop {
        match decoder.receive_frame() {
            Ok(Frame::Video(frame)) => out.push(Picture {
                pts: frame.pts,
                dimensions: decoder.output_video_dimensions(),
                format: decoder.output_pixel_format(),
                planes: frame
                    .planes
                    .into_iter()
                    .map(|p| (p.stride, p.data))
                    .collect(),
            }),
            // A new output shape is announced in band; the pictures compared
            // here carry the reported size and layout themselves.
            Ok(Frame::StreamParams(_)) => continue,
            Ok(_) => panic!("AV1 returned a non-video frame"),
            Err(Error::NeedMore | Error::Eof) => return Ok(()),
            Err(error) => return Err(error),
        }
    }
}

fn packets(ivf: &[u8], split: bool) -> Vec<Packet> {
    if !split {
        let mut packet = Packet::new(0, TimeBase::new(1, 1000), ivf.to_vec());
        packet.pts = Some(17);
        return vec![packet];
    }
    IvfReader::new(ivf)
        .unwrap()
        .read_all()
        .unwrap()
        .into_iter()
        .enumerate()
        .map(|(i, record)| {
            let mut packet = Packet::new(0, TimeBase::new(1, 1000), record.payload);
            // Distinct packet timestamps also cover hidden + shown frames sharing
            // a temporal unit and the show-existing output's packet ownership.
            packet.pts = Some(i as i64 * 37 - 113);
            packet
        })
        .collect()
}

fn decode(ivf: &[u8], context: &ExecutionContext, split: bool) -> Result<Vec<Picture>, Error> {
    let params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
    let mut decoder = make_decoder(&params)?;
    decoder.set_execution_context(context);
    let mut out = Vec::new();
    for packet in packets(ivf, split) {
        decoder.send_packet(&packet)?;
        drain(decoder.as_mut(), &mut out)?;
    }
    decoder.flush()?;
    drain(decoder.as_mut(), &mut out)?;
    assert!(matches!(decoder.receive_frame(), Err(Error::Eof)));
    Ok(out)
}

fn corpus() -> Vec<(String, Vec<u8>)> {
    // Reuse the existing corpus's hex declarations instead of copying its
    // encoded streams into a second fixture collection. Only *_IVF concat
    // literals are selected; expected-pixel/hash literals are never inputs.
    let mut inputs = Vec::new();
    for declaration in include_str!("fixture_conformance.rs")
        .split("const ")
        .skip(1)
    {
        let Some((name, value)) = declaration.split_once(": &str = concat!(") else {
            continue;
        };
        if !name.ends_with("_IVF") {
            continue;
        }
        let body = value
            .split_once(");")
            .expect("complete corpus concat literal")
            .0;
        let hex: String = body.split('"').skip(1).step_by(2).collect();
        assert_eq!(hex.len() % 2, 0, "{name}");
        let bytes: Vec<_> = hex
            .as_bytes()
            .chunks_exact(2)
            .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
            .collect();
        assert!(bytes.starts_with(b"DKIF"), "{name}");
        inputs.push((name.into(), bytes));
    }
    for (name, bytes) in [
        (
            "odd_420",
            include_bytes!("decoded_format/a_420_33x17.ivf").as_slice(),
        ),
        (
            "odd_420_10bit",
            include_bytes!("decoded_format/b_420p10_47x31.ivf").as_slice(),
        ),
        (
            "odd_gray",
            include_bytes!("decoded_format/c_gray_34x18.ivf").as_slice(),
        ),
        (
            "odd_444",
            include_bytes!("decoded_format/d_444_35x19.ivf").as_slice(),
        ),
    ] {
        inputs.push((name.into(), bytes.to_vec()));
    }
    assert!(
        inputs.len() > 50,
        "reuse the full conformance corpus, not a token sample"
    );
    inputs
}

#[test]
fn deterministic_frame_thread_stress_matches_every_serial_picture() {
    let budgets = [
        ExecutionContext::with_threads(2),
        ExecutionContext::with_threads(4),
        ExecutionContext::with_threads(8),
        ExecutionContext::auto(),
    ];
    let inputs = corpus();
    let mut comparisons = 0;
    for (name, ivf) in &inputs {
        let serial_whole = decode(ivf, &ExecutionContext::serial(), false)
            .unwrap_or_else(|e| panic!("{name}: serial whole {e}"));
        let serial_split = decode(ivf, &ExecutionContext::serial(), true)
            .unwrap_or_else(|e| panic!("{name}: serial split {e}"));
        for repeat in 0..8 {
            let split = repeat % 2 != 0;
            let expected = if split { &serial_split } else { &serial_whole };
            for budget in &budgets {
                let actual = decode(ivf, budget, split).unwrap_or_else(|e| {
                    panic!("{name}, repeat {repeat}, budget {}: {e}", budget.threads)
                });
                assert_eq!(
                    &actual, expected,
                    "{name}, repeat {repeat}, budget {}, split {split}",
                    budget.threads
                );
                comparisons += actual.len();
            }
        }
    }
    eprintln!(
        "frame-thread stress: {} streams, 8 repetitions, budgets 2/4/8/auto, {comparisons} byte-exact picture comparisons",
        inputs.len()
    );
}

#[test]
fn completed_pictures_survive_slot_reuse_reset_and_decoder_drop() {
    let inputs = corpus();
    for name in [
        "SELF_PYR_64X64_Q60_LEN17_DEEP_IVF",
        "R427_SELF_GOP_64X64_Q60_10BIT_420_IVF",
        "FILM_GRAIN_GOP_176X144_IVF",
        "SHOW_EXISTING_FRAME_IVF",
    ] {
        let (_, ivf) = inputs.iter().find(|(n, _)| n == name).unwrap();
        let reference = decode(ivf, &ExecutionContext::serial(), true).unwrap();
        for threads in [1, 4] {
            let mut dec = make_decoder(&CodecParameters::video(CodecId::new(CODEC_ID_STR))).unwrap();
            dec.set_execution_context(&ExecutionContext::with_threads(threads));
            for packet in packets(ivf, true) {
                dec.send_packet(&packet).unwrap();
            }
            dec.flush().unwrap();
            let mut frames = Vec::new();
            loop {
                match dec.receive_decoded() {
                    Ok(DecodedFrame::Owned(Frame::StreamParams(_))) => continue,
                    Ok(frame) => frames.push((frame, dec.output_video_dimensions(), dec.output_pixel_format())),
                    Err(Error::Eof) => break,
                    _ => panic!("failed to drain {name}"),
                }
            }
            dec.reset().unwrap();
            drop(dec);
            assert_eq!(frames.len(), reference.len());
            let mut shared = false;
            for ((frame, dims, format), expected) in frames.into_iter().zip(&reference) {
                assert_eq!((dims, format), (expected.dimensions, expected.format));
                match frame {
                    DecodedFrame::Picture(picture) => {
                        shared = true;
                        assert_eq!(picture.pts(), expected.pts);
                        assert_eq!(picture.plane_count(), expected.planes.len());
                        let mut bytes = 0;
                        for (plane, (stride, data)) in expected.planes.iter().enumerate() {
                            bytes += data.len();
                            assert_eq!(picture.rows(plane) * stride, data.len());
                            for (row, pixels) in data.chunks_exact(*stride).enumerate() {
                                assert_eq!(picture.row(plane, row), Some(pixels), "{name}");
                            }
                            assert!(picture.row(plane, picture.rows(plane)).is_none());
                        }
                        assert!(picture.retained_bytes() >= bytes);
                        assert_eq!(picture.rows(picture.plane_count()), 0);
                        assert!(picture.row(picture.plane_count(), 0).is_none());
                    }
                    DecodedFrame::Owned(Frame::Video(video)) => {
                        assert_eq!(video.pts, expected.pts);
                        assert_eq!(video.planes.len(), expected.planes.len());
                        for (p, (stride, data)) in video.planes.iter().zip(&expected.planes) {
                            assert_eq!(p.stride, *stride);
                            assert_eq!(&p.data, data);
                        }
                    }
                    _ => panic!("non-video frame in {name}"),
                }
            }
            if !name.contains("GRAIN") && cfg!(target_endian = "little") {
                assert!(shared, "no reference-backed output in {name}");
            }
        }
    }
}

#[test]
fn discarded_preroll_preserves_every_retained_picture_and_its_timestamp() {
    let fixtures = corpus();
    for name in [
        "SELF_PYR_64X64_Q60_LEN17_DEEP_IVF",
        "R427_SELF_GOP_64X64_Q60_10BIT_420_IVF",
        "FILM_GRAIN_GOP_176X144_IVF",
        "SHOW_EXISTING_FRAME_IVF",
    ] {
        let (_, ivf) = fixtures.iter().find(|(n, _)| n == name).unwrap();
        let reference = decode(ivf, &ExecutionContext::serial(), true).unwrap();
        let mut input = packets(ivf, true);
        assert!(reference.len() > 1);
        for threads in [1, 4] {
            for prefix in [true, false] {
                let mut dec = make_decoder(&CodecParameters::video(CODEC_ID_STR.into())).unwrap();
                dec.set_execution_context(&ExecutionContext::with_threads(threads));
                let mut out = Vec::new();
                let end = input.len() - 1;
                for (i, packet) in input.iter_mut().enumerate() {
                    // Also interleave discards with output still on workers.
                    packet.flags.discard = if prefix { i < end } else { i % 2 == 1 };
                    dec.send_packet(packet).unwrap();
                    drain(dec.as_mut(), &mut out).unwrap();
                }
                dec.flush().unwrap();
                drain(dec.as_mut(), &mut out).unwrap();
                let expected: Vec<_> = reference
                    .iter()
                    .filter(|f| input.iter().any(|p| p.pts == f.pts && !p.flags.discard))
                    .collect();
                assert!(!expected.is_empty() && expected.len() < reference.len(), "{name}");
                assert_eq!(out.iter().collect::<Vec<_>>(), expected, "{name}, {threads}");
            }
        }
    }
}

#[test]
fn timed_discard_preserves_output_order_without_emitting_preroll_pixels() {
    let inputs = corpus();
    for name in [
        "SELF_PYR_64X64_Q60_LEN17_DEEP_IVF",
        "R427_SELF_GOP_64X64_Q60_10BIT_420_IVF",
        "FILM_GRAIN_GOP_176X144_IVF",
        "SHOW_EXISTING_FRAME_IVF",
    ] {
        let (_, ivf) = inputs.iter().find(|(n, _)| n == name).unwrap();
        let reference = decode(ivf, &ExecutionContext::serial(), true).unwrap();
        for threads in [1, 4] {
            let mut params = CodecParameters::video(CODEC_ID_STR.into());
            params.options.insert("preroll_events", "true");
            let mut dec = make_decoder(&params).unwrap();
            dec.set_execution_context(&ExecutionContext::with_threads(threads));
            let mut input = packets(ivf, true);
            for (i, packet) in input.iter_mut().enumerate() {
                packet.flags.discard = i % 2 == 0;
                dec.send_packet(packet).unwrap();
            }
            dec.flush().unwrap();
            for picture in &reference {
                let discarded = input.iter().find(|p| p.pts == picture.pts).unwrap().flags.discard;
                let next = loop {
                    match dec.receive_decoded().unwrap() {
                        DecodedFrame::Owned(Frame::StreamParams(_)) => continue,
                        output => break output,
                    }
                };
                let frame = match next {
                    DecodedFrame::Owned(Frame::PrerollComplete { pts }) => {
                        assert!(discarded);
                        assert_eq!(Some(pts), picture.pts);
                        continue;
                    }
                    DecodedFrame::Owned(Frame::Video(frame)) => frame,
                    DecodedFrame::Picture(frame) => frame.to_video_frame(),
                    _ => panic!("unexpected non-video output"),
                };
                assert!(!discarded);
                assert_eq!(frame.pts, picture.pts);
                assert_eq!(frame.planes.len(), picture.planes.len());
                for (i, plane) in frame.planes.iter().enumerate() {
                    assert_eq!(plane.stride, picture.planes[i].0);
                    assert_eq!(plane.data, picture.planes[i].1, "{name} plane {i}");
                }
            }
            assert!(matches!(dec.receive_decoded(), Err(Error::Eof)));
            dec.reset().unwrap();
            dec.send_packet(&input[0]).unwrap();
            dec.reset().unwrap();
            assert!(matches!(dec.receive_decoded(), Err(Error::NeedMore)));
        }
    }
}

#[test]
fn timed_discard_does_not_replace_the_next_picture_in_an_arena() {
    let (_, ivf) = corpus().into_iter().find(|(n, _)| n == "TINY_I_ONLY_16X16_IVF").unwrap();
    let mut params = CodecParameters::video(CODEC_ID_STR.into());
    params.options.insert("preroll_events", "true");
    let mut dec = make_decoder(&params).unwrap();
    let mut packet = packets(&ivf, false).pop().unwrap();
    packet.flags.discard = true;
    dec.send_packet(&packet).unwrap();
    packet.pts = Some(200);
    packet.flags.discard = false;
    dec.send_packet(&packet).unwrap();
    let output = dec.receive_arena_frame().unwrap();
    assert_eq!(output.header().height, 16);
    assert!(matches!(dec.receive_arena_frame(), Err(Error::NeedMore)));
}

#[test]
fn discarding_a_whole_key_packet_still_allows_show_existing() {
    let (_, ivf) = corpus()
        .into_iter()
        .find(|(name, _)| name == "TINY_I_ONLY_16X16_IVF")
        .unwrap();
    let reference = decode(&ivf, &ExecutionContext::serial(), false).unwrap();
    let mut packet = packets(&ivf, false).pop().unwrap();
    packet.flags.discard = true;
    for threads in [1, 4] {
        let mut dec = make_decoder(&CodecParameters::video(CODEC_ID_STR.into())).unwrap();
        dec.set_execution_context(&ExecutionContext::with_threads(threads));
        dec.send_packet(&packet).unwrap();
        assert!(matches!(dec.receive_frame(), Err(Error::NeedMore)));
        let mut replay = Packet::new(0, packet.time_base, vec![0x1a, 0x01, 0x88]);
        replay.flags.discard = true;
        dec.send_packet(&replay).unwrap();
        replay.flags.discard = false;
        replay.pts = Some(211);
        dec.send_packet(&replay).unwrap();
        dec.flush().unwrap();
        let mut out = Vec::new();
        drain(dec.as_mut(), &mut out).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pts, replay.pts);
        assert_eq!(out[0].planes, reference[0].planes);
    }
}

#[test]
fn first_key_needs_no_following_packet_on_open_or_reset() {
    let (_, ivf) = corpus()
        .into_iter()
        .find(|(name, _)| name == "SELF_PYR_64X64_Q60_LEN17_DEEP_IVF")
        .unwrap();
    let reference = decode(&ivf, &ExecutionContext::serial(), true).unwrap();
    let input = packets(&ivf, true);
    let mut dec = make_decoder(&CodecParameters::video(CODEC_ID_STR.into())).unwrap();
    dec.set_execution_context(&ExecutionContext::with_threads(4));
    for _ in 0..2 {
        let mut out = Vec::new();
        dec.send_packet(&input[0]).unwrap();
        drain(dec.as_mut(), &mut out).unwrap();
        assert_eq!(out, reference[..1]);
        for packet in &input[1..] {
            dec.send_packet(packet).unwrap();
            drain(dec.as_mut(), &mut out).unwrap();
        }
        dec.flush().unwrap();
        drain(dec.as_mut(), &mut out).unwrap();
        assert_eq!(out, reference);
        dec.reset().unwrap();
    }
}

#[test]
fn changing_budgets_preserves_pending_output_and_reference_state() {
    let (_, ivf) = corpus()
        .into_iter()
        .find(|(name, _)| name == "SELF_PYR_64X64_Q60_LEN17_DEEP_IVF")
        .unwrap();
    let expected = decode(&ivf, &ExecutionContext::serial(), true).unwrap();
    let params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
    let mut decoder = make_decoder(&params).unwrap();
    decoder.set_execution_context(&ExecutionContext::with_threads(8));
    let mut out = Vec::new();
    for (i, packet) in packets(&ivf, true).into_iter().enumerate() {
        decoder.send_packet(&packet).unwrap();
        if i % 4 == 1 {
            decoder.set_execution_context(&ExecutionContext::serial());
        }
        if i % 4 == 3 {
            decoder.set_execution_context(&ExecutionContext::with_threads(4));
        }
        drain(decoder.as_mut(), &mut out).unwrap();
    }
    decoder.flush().unwrap();
    drain(decoder.as_mut(), &mut out).unwrap();
    assert_eq!(out, expected);
}

#[test]
fn reset_discards_inflight_output_and_keeps_sequence_configuration() {
    let (_, ivf) = corpus()
        .into_iter()
        .find(|(name, _)| name == "SELF_PYR_64X64_Q60_LEN17_DEEP_IVF")
        .unwrap();
    let expected = decode(&ivf, &ExecutionContext::serial(), true).unwrap();
    let params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
    let mut decoder = make_decoder(&params).unwrap();
    decoder.set_execution_context(&ExecutionContext::with_threads(8));
    for packet in packets(&ivf, true).into_iter().take(4) {
        decoder.send_packet(&packet).unwrap();
    }
    decoder.reset().unwrap();
    let mut out = Vec::new();
    for packet in packets(&ivf, true) {
        decoder.send_packet(&packet).unwrap();
        drain(decoder.as_mut(), &mut out).unwrap();
    }
    decoder.flush().unwrap();
    drain(decoder.as_mut(), &mut out).unwrap();
    assert_eq!(out, expected);
}

#[test]
fn malformed_input_returns_an_error_without_stranding_dependents() {
    let (_, ivf) = corpus()
        .into_iter()
        .find(|(name, _)| name == "SELF_PYR_64X64_Q60_LEN17_DEEP_IVF")
        .unwrap();
    let mut units = packets(&ivf, true);
    // Keep the header and most tile bytes, but truncate an arithmetic payload.
    let cut = units[0].data.len().saturating_sub(3);
    units[0].data.truncate(cut);
    for threads in [2, 4, 8] {
        let params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
        let mut decoder = make_decoder(&params).unwrap();
        decoder.set_execution_context(&ExecutionContext::with_threads(threads));
        let mut failed = false;
        let mut out = Vec::new();
        for packet in &units {
            if decoder.send_packet(packet).is_err() || drain(decoder.as_mut(), &mut out).is_err() {
                failed = true;
                break;
            }
        }
        if !failed {
            failed = decoder.flush().is_err() || drain(decoder.as_mut(), &mut out).is_err();
        }
        assert!(
            failed,
            "truncated coded frame must fail at budget {threads}"
        );
    }
}

#[test]
fn show_existing_key_refresh_preserves_snapshot_and_packet_timestamps() {
    let (_, ivf) = corpus()
        .into_iter()
        .find(|(name, _)| name == "TINY_I_ONLY_16X16_IVF")
        .unwrap();
    let mut input = packets(&ivf, true);
    for pts in [1001, 1002] {
        // OBU_FRAME_HEADER, one payload byte: show_existing_frame=1,
        // frame_to_show_map_idx=0, then trailing_bits(). A shown KEY
        // reloads its saved state and aliases that same version to all slots.
        let mut packet = Packet::new(0, TimeBase::new(1, 1000), vec![0x1a, 0x01, 0x88]);
        packet.pts = Some(pts);
        input.push(packet);
    }
    let mut expected = None;
    for context in [
        ExecutionContext::serial(),
        ExecutionContext::with_threads(2),
        ExecutionContext::with_threads(4),
        ExecutionContext::with_threads(8),
        ExecutionContext::auto(),
    ] {
        let params = CodecParameters::video(CodecId::new(CODEC_ID_STR));
        let mut decoder = make_decoder(&params).unwrap();
        decoder.set_execution_context(&context);
        let mut output = Vec::new();
        for packet in &input {
            decoder.send_packet(packet).unwrap();
            assert_eq!(decoder.output_video_dimensions(), Some((16, 16)));
            drain(decoder.as_mut(), &mut output).unwrap();
        }
        decoder.flush().unwrap();
        drain(decoder.as_mut(), &mut output).unwrap();
        assert_eq!(output.len(), 3);
        assert_eq!(
            output.iter().map(|frame| frame.pts).collect::<Vec<_>>(),
            vec![input[0].pts, Some(1001), Some(1002)]
        );
        assert_eq!(output[0].planes, output[1].planes);
        assert_eq!(output[1].planes, output[2].planes);
        if let Some(expected) = &expected {
            assert_eq!(&output, expected);
        } else {
            expected = Some(output);
        }
    }
}
