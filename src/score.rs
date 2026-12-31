//! Word and character error rates with bootstrap confidence intervals.
use crate::norm::normalize;

/// Mistakes and reference lengths of one clip.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counts {
    pub word_err: usize,
    pub words: usize,
    pub char_err: usize,
    pub chars: usize,
    /// Characters with spaces removed: Sinhala word breaks are written unevenly.
    pub ns_err: usize,
    pub ns_chars: usize,
    pub empty: bool,
}

pub fn count(reference: &str, answer: &str) -> Counts {
    let (r, h) = (normalize(reference), normalize(answer));
    let (rw, hw): (Vec<&str>, Vec<&str>) = (r.split(' ').filter(|w| !w.is_empty()).collect(), h.split(' ').filter(|w| !w.is_empty()).collect());
    let (rc, hc): (Vec<char>, Vec<char>) = (r.chars().collect(), h.chars().collect());
    let ns = |v: &[char]| v.iter().copied().filter(|&c| c != ' ').collect::<Vec<char>>();
    let (rn, hn) = (ns(&rc), ns(&hc));
    Counts {
        word_err: distance(&rw, &hw),
        words: rw.len(),
        char_err: distance(&rc, &hc),
        chars: rc.len(),
        ns_err: distance(&rn, &hn),
        ns_chars: rn.len(),
        empty: h.is_empty(),
    }
}

/// Levenshtein distance.
pub fn distance<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut diag = row[0];
        row[0] = i + 1;
        for (j, y) in b.iter().enumerate() {
            let sub = diag + usize::from(x != y);
            diag = row[j + 1];
            row[j + 1] = sub.min(diag + 1).min(row[j] + 1);
        }
    }
    row[b.len()]
}

#[derive(Clone, Debug)]
pub struct Summary {
    pub clips: usize,
    pub empty: usize,
    pub wer: f64,
    pub wer_ci: (f64, f64),
    pub cer: f64,
    pub cer_ns: f64,
}

pub fn summarize(clips: &[Counts]) -> Summary {
    let pct = |e: usize, n: usize| if n == 0 { 0.0 } else { 100.0 * e as f64 / n as f64 };
    let sum = |f: fn(&Counts) -> usize| clips.iter().map(f).sum::<usize>();
    Summary {
        clips: clips.len(),
        empty: clips.iter().filter(|c| c.empty).count(),
        wer: pct(sum(|c| c.word_err), sum(|c| c.words)),
        wer_ci: bootstrap(clips, 1000),
        cer: pct(sum(|c| c.char_err), sum(|c| c.chars)),
        cer_ns: pct(sum(|c| c.ns_err), sum(|c| c.ns_chars)),
    }
}

/// 95% interval of the word error rate, resampling whole clips. Fixed seed: the same input gives the same interval.
fn bootstrap(clips: &[Counts], rounds: usize) -> (f64, f64) {
    if clips.is_empty() {
        return (0.0, 0.0);
    }
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut rates: Vec<f64> = (0..rounds)
        .map(|_| {
            let (mut e, mut n) = (0, 0);
            for _ in 0..clips.len() {
                let c = &clips[(next() % clips.len() as u64) as usize];
                e += c.word_err;
                n += c.words;
            }
            100.0 * e as f64 / n.max(1) as f64
        })
        .collect();
    rates.sort_by(f64::total_cmp);
    (rates[rounds * 25 / 1000], rates[rounds * 975 / 1000 - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distances() {
        let d = |a: &str, b: &str| distance(&a.chars().collect::<Vec<_>>(), &b.chars().collect::<Vec<_>>());
        assert_eq!(d("kitten", "sitting"), 3);
        assert_eq!(d("", "abc"), 3);
        assert_eq!(d("abc", ""), 3);
        assert_eq!(d("abc", "abc"), 0);
    }

    #[test]
    fn a_word_break_costs_words_but_not_letters() {
        let c = count("අප ගේ", "අපගේ");
        assert_eq!((c.word_err, c.words), (2, 2));
        assert_eq!(c.ns_err, 0);
    }

    #[test]
    fn an_empty_answer_is_all_wrong() {
        let c = count("එක දෙක", "");
        assert!(c.empty);
        assert_eq!(c.word_err, 2);
        assert_eq!(c.char_err, c.chars);
    }

    #[test]
    fn interval_holds_the_rate() {
        let clips: Vec<Counts> = (0..200).map(|i| Counts { word_err: i % 3, words: 5, ..Default::default() }).collect();
        let s = summarize(&clips);
        assert!(s.wer_ci.0 < s.wer && s.wer < s.wer_ci.1);
    }
}
