//! Reads 16 kHz mono 16-bit PCM WAV files, the only format the fetch script writes.

pub fn parse(b: &[u8]) -> Result<Vec<f32>, String> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let u16_at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
    let (mut i, mut format_ok) = (12, false);
    while i + 8 <= b.len() {
        let (id, len) = (&b[i..i + 4], u32_at(i + 4) as usize);
        let body = i + 8;
        let end = body.saturating_add(len).min(b.len());
        if id == b"fmt " {
            if end - body < 16 {
                return Err("short fmt chunk".into());
            }
            let got = (u16_at(body), u16_at(body + 2), u32_at(body + 4), u16_at(body + 14));
            if got != (1, 1, 16_000, 16) {
                return Err(format!("need PCM, mono, 16000 Hz, 16-bit; got {got:?}"));
            }
            format_ok = true;
        } else if id == b"data" {
            if !format_ok {
                return Err("data before fmt".into());
            }
            return Ok(b[body..end].chunks_exact(2).map(|s| i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0).collect());
        }
        i = body.saturating_add(len).saturating_add(len & 1);
    }
    Err("no audio data".into())
}

#[cfg(test)]
mod tests {
    use super::parse;

    fn wav(rate: u32, samples: &[i16]) -> Vec<u8> {
        let mut b = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        b.extend(16u32.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(1u16.to_le_bytes());
        b.extend(rate.to_le_bytes());
        b.extend((rate * 2).to_le_bytes());
        b.extend(2u16.to_le_bytes());
        b.extend(16u16.to_le_bytes());
        b.extend(b"data");
        b.extend((samples.len() as u32 * 2).to_le_bytes());
        samples.iter().for_each(|s| b.extend(s.to_le_bytes()));
        b
    }

    #[test]
    fn reads_samples() {
        assert_eq!(parse(&wav(16_000, &[0, 16384, -32768])).unwrap(), [0.0, 0.5, -1.0]);
    }

    #[test]
    fn refuses_other_rates_and_junk() {
        assert!(parse(&wav(44_100, &[0])).is_err());
        assert!(parse(b"hello").is_err());
    }
}
