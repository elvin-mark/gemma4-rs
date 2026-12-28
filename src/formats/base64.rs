use crate::error::{Error, Result};

/// Decode standard RFC 4648 base64 (ignoring ASCII whitespace).
pub fn decode(input: &str) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    let mut pad = 0usize;
    let mut finished = false;

    for &b in input.as_bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if finished {
            return Err(Error::Media("unexpected data after base64 padding".into()));
        }
        let val = match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'+' | b'-' | b'/' | b'_' => {
                if pad > 0 {
                    return Err(Error::Media("invalid base64 padding position".into()));
                }
                match b {
                    b'A'..=b'Z' => b - b'A',
                    b'a'..=b'z' => b - b'a' + 26,
                    b'0'..=b'9' => b - b'0' + 52,
                    b'+' | b'-' => 62,
                    _ => 63,
                }
            }
            b'=' => {
                if count < 2 {
                    return Err(Error::Media("invalid base64 padding position".into()));
                }
                pad += 1;
                0
            }
            _ => return Err(Error::Media(format!("invalid base64 byte: {b}"))),
        };
        buf[count] = val;
        count += 1;
        if count == 4 {
            let n = ((buf[0] as u32) << 18)
                | ((buf[1] as u32) << 12)
                | ((buf[2] as u32) << 6)
                | (buf[3] as u32);
            out.push(((n >> 16) & 0xFF) as u8);
            if pad < 2 {
                out.push(((n >> 8) & 0xFF) as u8);
            }
            if pad < 1 {
                out.push((n & 0xFF) as u8);
            }
            if pad > 0 {
                finished = true;
            }
            count = 0;
            pad = 0;
        }
    }
    if count != 0 {
        return Err(Error::Media("truncated base64 input".into()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_standard_base64() {
        assert_eq!(decode("SGVsbG8gd29ybGQ=").unwrap(), b"Hello world");
        assert_eq!(decode("YWJj").unwrap(), b"abc");
        assert_eq!(decode("YWI=").unwrap(), b"ab");
        assert_eq!(decode("YQ==").unwrap(), b"a");
        assert_eq!(decode("").unwrap(), b"");
        assert_eq!(decode("SGVs\nbG8=\r\n").unwrap(), b"Hello");
    }

    #[test]
    fn rejects_malformed_base64_inputs() {
        for bad in [
            "A",        // truncated 1-char quantum
            "AB",       // missing padding / truncated
            "ABC",      // missing padding / truncated
            "!!!!",     // invalid characters
            "SGVs$G8=", // invalid char mid-stream
            "A===",     // excessive padding
            "=AAA",     // leading padding
            "SGVs=G8=", // padding in middle
        ] {
            assert!(decode(bad).is_err(), "expected Err for {bad:?}");
        }
    }
}
