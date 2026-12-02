//! Golden WAV-header test: the bytes `write_wav_bytes` produces must be a
//! valid 16-bit PCM WAV at 24 kHz with the exact sample count, and must
//! round-trip through `hound` with the same samples (within 16-bit
//! quantization).

use chatterbox_core::audio::write_wav_bytes;

#[test]
fn wav_header_is_valid_riff() {
    let samples: Vec<f32> = (0..2400).map(|i| (i as f32 / 2400.0 - 0.5) * 0.8).collect();
    let bytes = write_wav_bytes(&samples, 24_000).unwrap();
    assert_eq!(&bytes[0..4], b"RIFF");
    assert_eq!(&bytes[8..12], b"WAVE");
    assert_eq!(&bytes[12..16], b"fmt ");
    assert_eq!(&bytes[36..40], b"data");
    // fmt: audio format 1 (PCM), 1 channel, 24 kHz, 16 bits.
    assert_eq!(u16::from_le_bytes(bytes[20..22].try_into().unwrap()), 1);
    assert_eq!(u16::from_le_bytes(bytes[22..24].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(bytes[24..28].try_into().unwrap()),
        24_000
    );
    assert_eq!(u16::from_le_bytes(bytes[34..36].try_into().unwrap()), 16);
    // data chunk size = samples * 2 bytes.
    assert_eq!(
        u32::from_le_bytes(bytes[40..44].try_into().unwrap()),
        2400 * 2
    );
    assert_eq!(bytes.len(), 44 + 2400 * 2);
}

#[test]
fn wav_roundtrips_through_hound() {
    let samples: Vec<f32> = (0..480)
        .map(|i| (i as f32 / 480.0 * 2.0 - 1.0) * 0.5)
        .collect();
    let bytes = write_wav_bytes(&samples, 24_000).unwrap();
    let mut cursor = std::io::Cursor::new(bytes);
    let mut reader = hound::WavReader::new(&mut cursor).unwrap();
    assert_eq!(reader.spec().sample_rate, 24_000);
    let back: Vec<f32> = reader
        .samples::<i16>()
        .map(|s| s.unwrap() as f32 / i16::MAX as f32)
        .collect();
    assert_eq!(back.len(), samples.len());
    for (a, b) in samples.iter().zip(back.iter()) {
        assert!((a - b).abs() < 1e-4, "{a} vs {b}");
    }
}
