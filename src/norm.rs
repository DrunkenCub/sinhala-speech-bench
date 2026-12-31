//! Text normalisation applied to both the reference and the answer before scoring.

/// Lowercase Latin, drop punctuation and joiners, compose split Sinhala vowel signs, collapse spaces.
///
/// Joiners (ZWJ, ZWNJ) only change how a cluster is drawn and annotators use them unevenly, so they are not scored.
/// Sinhala vowel signs and the hal kirima are kept: dropping them would hide real mistakes.
pub fn normalize(s: &str) -> String {
    let mut out: Vec<char> = Vec::with_capacity(s.len());
    for c in s.chars().flat_map(char::to_lowercase) {
        if c.is_whitespace() {
            if out.last().is_some_and(|&l| l != ' ') {
                out.push(' ');
            }
            continue;
        }
        if !keep(c) {
            continue;
        }
        match out.last().and_then(|&l| compose(l, c)) {
            Some(joined) => *out.last_mut().unwrap() = joined,
            None => out.push(c),
        }
    }
    if out.last() == Some(&' ') {
        out.pop();
    }
    out.into_iter().collect()
}

fn keep(c: char) -> bool {
    // U+0DF4 is the kunddaliya, a punctuation mark inside the Sinhala block
    (('\u{0D80}'..='\u{0DFF}').contains(&c) && c != '\u{0DF4}') || c.is_alphanumeric()
}

/// The canonical compositions of the Sinhala block (what NFC does for it).
fn compose(a: char, b: char) -> Option<char> {
    match (a, b) {
        ('\u{0DD9}', '\u{0DCA}') => Some('\u{0DDA}'),
        ('\u{0DD9}', '\u{0DCF}') => Some('\u{0DDC}'),
        ('\u{0DDC}', '\u{0DCA}') => Some('\u{0DDD}'),
        ('\u{0DD9}', '\u{0DDF}') => Some('\u{0DDE}'),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::normalize;

    #[test]
    fn punctuation_spaces_and_case() {
        assert_eq!(normalize("  Halong  Bay, එකේ. "), "halong bay එකේ");
        assert_eq!(normalize("...?!"), "");
    }

    #[test]
    fn vowel_signs_survive() {
        assert_eq!(normalize("කියන්නීය"), "කියන්නීය");
        assert_ne!(normalize("කි"), normalize("කී"));
    }

    #[test]
    fn joiners_do_not_count() {
        assert_eq!(normalize("අමනුෂ්\u{200D}ය"), normalize("අමනුෂ්ය"));
    }

    #[test]
    fn split_vowel_signs_are_composed() {
        assert_eq!(normalize("ක\u{0DD9}\u{0DCF}\u{0DCA}"), "ක\u{0DDD}");
        assert_eq!(normalize("ක\u{0DD9}\u{0DCA}"), "ක\u{0DDA}");
    }
}
