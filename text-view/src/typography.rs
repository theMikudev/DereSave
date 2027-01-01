//! An additional, bounded reading of unusual typography. Source positions refer to
//! untouched Unicode scalars, including after ligature expansion or case changes.
use super::{Record, View, MAX_EVENTS};
use serde::Serialize;
use unicode_normalization::{char::is_combining_mark, UnicodeNormalization};
use unicode_segmentation::UnicodeSegmentation;

#[derive(Default, Serialize)]
pub(crate) struct Reading {
    text: String,
    origins: Vec<usize>,
    records: Vec<Record>,
    incomplete: bool,
}
fn white(c: char) -> bool {
    c.is_whitespace() && !matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
}
fn spacer(c: char) -> bool {
    white(c)
        || matches!(
            c,
            '.' | '·' | '•' | '‧' | '∙' | '_' | '-' | '‐' | '‑' | '|' | '⋅'
        )
}
fn word_char(c: char) -> bool {
    c.is_alphabetic() || is_combining_mark(c) || matches!(c, '\u{200c}' | '\u{200d}')
}
fn cluster_ends(chars: &[char]) -> Vec<usize> {
    let s: String = chars.iter().collect();
    let mut ends = vec![0; chars.len()];
    let mut pos = 0;
    for cluster in s.graphemes(true) {
        let after = pos + cluster.chars().count();
        if chars[pos].is_alphabetic() && !is_combining_mark(chars[pos]) {
            ends[pos] = after;
        }
        pos = after;
    }
    ends
}
fn single_end(chars: &[char], ends: &[usize], i: usize) -> Option<usize> {
    let end = *ends.get(i)?;
    if end == 0 || (end < chars.len() && word_char(chars[end])) {
        None
    } else {
        Some(end)
    }
}
fn record(r: &mut Reading, start: usize, end: usize, kind: &'static str) {
    if r.records.len() >= MAX_EVENTS {
        r.incomplete = true;
        return;
    }
    r.records.push(Record {
        start,
        end,
        kind,
        payload: None,
    });
}

// Never join a new line. A wider inter-word space must survive compaction.
// Short initials, decimal numbers and ordinary dotted domain names are left alone.
fn compact(chars: &[char], origins: &[usize], out: &mut Reading) -> Vec<bool> {
    let mut skip = vec![false; chars.len()];
    let ends = cluster_ends(chars);
    let mut i = 0;
    while i < chars.len() {
        if i > 0 && (word_char(chars[i - 1]) || chars[i - 1].is_numeric()) {
            i += 1;
            continue;
        }
        let Some(mut end) = single_end(chars, &ends, i) else {
            i += 1;
            continue;
        };
        let mut gaps: Vec<(usize, usize)> = Vec::new();
        let mut has_upper = chars[i].is_uppercase();
        let mut has_lower = chars[i].is_lowercase();
        let mut all_plain = true;
        while end < chars.len() && spacer(chars[end]) {
            let mut j = end + 1;
            // A change in the width of white space usually separates words.
            while j < chars.len() && j - end < 8 && chars[j] == chars[end] {
                j += 1;
            }
            if white(chars[end]) && !gaps.is_empty() {
                let (lo, hi) = gaps[0];
                if (gaps.len() >= 2 && (!all_plain || chars[end] != chars[lo]))
                    || (all_plain && hi - lo != j - end)
                    || (!all_plain && j - end > 1)
                {
                    break;
                }
            }
            let Some(after) = single_end(chars, &ends, j) else {
                break;
            };
            // Preserve a free-standing article before a dotted or wider-spaced word.
            if gaps.is_empty() && white(chars[end]) && after < chars.len() && spacer(chars[after]) {
                let mut next = after + 1;
                while next < chars.len() && next - after < 8 && chars[next] == chars[after] {
                    next += 1;
                }
                if chars[end] != chars[after] || next - after != j - end {
                    break;
                }
            }
            has_upper |= chars[j].is_uppercase();
            has_lower |= chars[j].is_lowercase();
            all_plain &= white(chars[end]);
            gaps.push((end, j));
            end = after;
        }
        let count = gaps.len() + 1;
        if count >= 4 || (count == 3 && !all_plain && (!has_upper || has_lower)) {
            for (lo, hi) in gaps {
                skip[lo..hi].fill(true);
            }
            record(out, origins[i], origins[end - 1] + 1, "letter_spacing");
        }
        i = end;
    }
    skip
}
fn case_candidate(word: &[char]) -> bool {
    let mut upper = 0;
    let mut lower = 0;
    let mut switches = 0;
    let mut previous = None;
    for &c in word {
        if !c.is_uppercase() && !c.is_lowercase() {
            continue;
        }
        let up = c.is_uppercase();
        if up {
            upper += 1;
        } else {
            lower += 1;
        }
        if previous.is_some_and(|p| p != up) {
            switches += 1;
        }
        previous = Some(up);
    }
    let n = upper + lower;
    n >= 4 && (upper * 4 >= n * 3 || (switches >= 3 && switches * 2 >= n - 1))
}
pub(super) fn reading(v: &View) -> Option<Reading> {
    let mut out = Reading::default();
    let mut chars = Vec::new();
    let mut src = Vec::new();
    let mut opaque = vec![false; v.origins.last().map_or(0, |p| p + 1)];
    for r in &v.records {
        if r.kind == "base64" && r.end <= opaque.len() {
            opaque[r.start..r.end].fill(true);
        }
    }
    for (i, c) in v.text.chars().enumerate() {
        let pos = v.origins[i];
        if matches!(c as u32,0x24b6..=0x24e9 | 0x1f130..=0x1f149) {
            for k in std::iter::once(c).nfkc() {
                chars.push(k);
                src.push(pos);
            }
            record(&mut out, pos, pos + 1, "decorative_letter");
        } else {
            chars.push(c);
            src.push(pos);
        }
    }
    let skip = compact(&chars, &src, &mut out);
    let mut letters = Vec::with_capacity(chars.len());
    let mut at = Vec::with_capacity(src.len());
    for (i, &c) in chars.iter().enumerate() {
        if skip[i] {
            continue;
        }
        letters.push(c);
        at.push(src[i]);
    }
    let mut i = 0;
    let mut beginning = true;
    let mut styled = vec![false; letters.len()];
    let mut start_line = 0;
    for end_line in
        (0..=letters.len()).filter(|&j| j == letters.len() || matches!(letters[j], '\n' | '\r'))
    {
        let sentence = &letters[start_line..end_line];
        let strong = sentence
            .split(|c| !word_char(*c))
            .filter(|w| case_candidate(w))
            .take(2)
            .count();
        if strong >= 2 {
            styled[start_line..end_line].fill(true);
        }
        start_line = end_line + 1;
    }
    while i < letters.len() {
        let start = i;
        let c = letters[i];
        i += 1;
        if word_char(c) {
            while i < letters.len() && word_char(letters[i]) {
                i += 1;
            }
            let span = &letters[start..i];
            let fold = (case_candidate(span)
                || (styled[start] && span.iter().skip(1).any(|c| c.is_uppercase())))
                && !at[start..i].iter().any(|&p| opaque[p]);
            if fold {
                record(&mut out, at[start], at[i - 1] + 1, "case_fold");
            }
            for (k, &ch) in span.iter().enumerate() {
                if fold && beginning && k == 0 && ch.is_lowercase() {
                    for z in ch.to_uppercase() {
                        out.text.push(z);
                        out.origins.push(at[start]);
                    }
                } else if fold && !(beginning && k == 0) {
                    for z in ch.to_lowercase() {
                        out.text.push(z);
                        out.origins.push(at[start + k]);
                    }
                } else {
                    out.text.push(ch);
                    out.origins.push(at[start + k]);
                }
            }
            beginning = false;
        } else if white(c) {
            while i < letters.len() && white(letters[i]) {
                i += 1;
            }
            if i - start > 1 || c != ' ' {
                if start > 0
                    && i < letters.len()
                    && word_char(letters[start - 1])
                    && word_char(letters[i])
                {
                    record(&mut out, at[start], at[i - 1] + 1, "word_spacing");
                    out.text.push(' ');
                    out.origins.push(at[start]);
                    continue;
                }
            }
            for j in start..i {
                out.text.push(letters[j]);
                out.origins.push(at[j]);
            }
        } else {
            if matches!(c, '\n' | '\r' | '.' | '?' | '!' | '。' | '？' | '！') {
                beginning = true;
            }
            out.text.push(c);
            out.origins.push(at[start]);
        }
    }
    if out.text == v.text {
        return None;
    }
    out.records.sort_by_key(|r| (r.start, r.end));
    if out.origins.iter().enumerate().all(|(i, &p)| p == i) {
        out.origins.clear();
    }
    Some(out)
}
#[cfg(test)]
mod tests {
    use crate::normalize;
    fn read(s: &str) -> String {
        let v = normalize(s);
        v.reading.map_or(v.text, |r| r.text)
    }
    #[test]
    fn ordinary() {
        for s in [
            "Dr. S. M. Lane",
            "1.2.3.4",
            "x.y",
            "local.example.com",
            "A B C",
            "B.B.C.",
            "OK",
            "音楽の一覧",
            "كلمة عربية",
            "👩‍🔬",
            "https://example.org/a",
            "Молоко",
        ] {
            assert_eq!(read(s), s);
        }
    }
    #[test]
    fn casing_and_spacing() {
        for s in [
            "S.O.R.T   N.O.T.E.S",
            "S O R T  N O T E S",
            "S  O  R  T    N  O  T  E  S",
            "S\tO\tR\tT  N\tO\tT\tE\tS",
            "SORT\tNOTES",
            "ＳＯＲＴ　ＮＯＴＥＳ",
            "S·o·r·t n_o_t_e_s",
            "S.o r·t n-o-t-e-s",
            "ⓈⓄⓇⓉ ⓃⓄⓉⒺⓈ",
            "SoRt nOtEs",
        ] {
            assert_eq!(read(s), "Sort notes", "{:?}", s);
        }
        assert_eq!(read("К.Н.И.Г.А"), "Книга");
        assert_eq!(read("计.算.字.数"), "计算字数");
        assert_eq!(read("नि.मं.त्रि.त"), "निमंत्रित");
        assert_eq!(read("List a t.i.t.l.e"), "List a title");
        assert_eq!(read("a b\nc d"), "a b\nc d");
        assert_eq!(read("😀  SGVsbG8gd29ybGQ=."), "😀  SGVsbG8gd29ybGQ=.");
    }
    #[test]
    fn positions() {
        let s = "📎\r\nW\u{200b}.O.R.D  L.I.S.T";
        let r = normalize(s).reading.unwrap();
        assert_eq!(r.text, "📎\r\nWord list");
        assert_eq!(r.origins, vec![0, 1, 2, 3, 6, 8, 10, 11, 13, 15, 17, 19]);
        assert_eq!(r.records[0].kind, "letter_spacing");
        assert_eq!(r.records[0].end, 11);
        assert!(r.origins.windows(2).all(|x| x[0] <= x[1]));
    }
    #[test]
    fn bounded() {
        assert!(
            normalize(&"S.O.R.T ".repeat(3100))
                .reading
                .unwrap()
                .incomplete
        );
        assert!(normalize(&"a.".repeat(80_000)).reading.is_some());
    }
}
