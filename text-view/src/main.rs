//! Read one local UTF-8 document, emit bounded text views to the calling classifier.
//! No filesystem calls, network, execution or content logging.
mod permissions;
mod typography;
use base64::{
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD, URL_SAFE, URL_SAFE_NO_PAD},
    Engine,
};
use serde::Serialize;
use std::io::{self, Read, Write};
use unicode_normalization::UnicodeNormalization;
use unicode_script::{Script, UnicodeScript};

const MAX_INPUT: usize = 262144;
const MAX_PAYLOAD: usize = 32768;
const MAX_BLOCKS: usize = 64;
const MAX_EVENTS: usize = 2048;

#[derive(Debug, Serialize)]
struct Record {
    start: usize,
    end: usize,
    kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    payload: Option<String>,
}
#[derive(Default, Serialize)]
struct View {
    text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    reading: Option<typography::Reading>,
    // Source code point for each normalized character, omitted for identity.
    origins: Vec<usize>,
    records: Vec<Record>,
    incomplete: bool,
    #[serde(skip)]
    nblocks: usize,
    #[serde(skip)]
    bytes: usize,
}

impl View {
    fn record(&mut self, start: usize, end: usize, kind: &'static str, payload: Option<String>) {
        if let Some(s) = &payload {
            if s.len() > MAX_PAYLOAD
                || self.nblocks >= MAX_BLOCKS
                || self.bytes + s.len() > MAX_INPUT
            {
                self.incomplete = true;
                return;
            }
            self.nblocks += 1;
            self.bytes += s.len();
        }
        if self.records.len() >= MAX_EVENTS {
            self.incomplete = true;
            return;
        }
        self.records.push(Record {
            start,
            end,
            kind,
            payload,
        })
    }
    fn put(&mut self, s: char, pos: usize) {
        self.text.push(s);
        self.origins.push(pos)
    }
}

fn selector(c: char) -> Option<u8> {
    let n = c as u32;
    match n {
        0xfe00..=0xfe0f => Some((n - 0xfe00) as u8),
        0xe0100..=0xe01ef => Some((n - 0xe0100 + 16) as u8),
        _ => None,
    }
}
fn tag(c: char) -> bool {
    matches!(c as u32, 0xe0020..=0xe007e)
}
fn bidi(c: char) -> bool {
    matches!(c as u32,0x202a..=0x202e|0x2066..=0x2069|0x061c|0x200e|0x200f)
}
fn invisible(c: char) -> bool {
    matches!(c as u32,0x00ad|0x034f|0x180e|0x200b..=0x200d|0x2060..=0x2064|0x206a..=0x206f|0xfeff|0xe0001|0xe007f|0x115f|0x1160|0x3164|0xffa0)
        || (c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
}
fn text_data(raw: &[u8]) -> Option<String> {
    if raw.len() > MAX_PAYLOAD {
        return None;
    }
    let s = if raw.starts_with(&[0xff, 0xfe]) || raw.starts_with(&[0xfe, 0xff]) {
        if raw.len() % 2 != 0 {
            return None;
        }
        let little = raw[0] == 0xff;
        let words: Vec<_> = raw[2..]
            .chunks_exact(2)
            .map(|p| {
                if little {
                    u16::from_le_bytes([p[0], p[1]])
                } else {
                    u16::from_be_bytes([p[0], p[1]])
                }
            })
            .collect();
        String::from_utf16(&words).ok()?
    } else {
        std::str::from_utf8(raw)
            .ok()?
            .trim_start_matches('\u{feff}')
            .to_owned()
    };
    if s.chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        return None;
    }
    if s.chars().filter(|c| c.is_alphabetic()).take(3).count() < 3 {
        return None;
    }
    Some(s)
}
fn unpack64(s: &str) -> Option<String> {
    if s.len() < 8 || s.len() % 4 == 1 || s.len() > MAX_PAYLOAD * 4 / 3 + 4 {
        return None;
    }
    let result = if s.contains(['-', '_']) {
        if s.ends_with('=') {
            URL_SAFE.decode(s)
        } else {
            URL_SAFE_NO_PAD.decode(s)
        }
    } else if s.ends_with('=') {
        STANDARD.decode(s)
    } else {
        STANDARD_NO_PAD.decode(s)
    };
    text_data(&result.ok()?)
}
// An ordinary short word can be perfectly valid unpadded Base64. Treating every
// coincidence as a second document erases useful evidence in the plain reading.
fn word_collision(run: &str, before: &[char]) -> bool {
    if run.len() > 16 || !run.bytes().all(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    let suffix: String = before[before.len().saturating_sub(24)..].iter().collect();
    let prefix = suffix.trim_end().to_ascii_lowercase();
    if ["base64,", "base64:", "base64=", "b64:", "b64="]
        .iter()
        .any(|p| prefix.ends_with(p))
    {
        return false;
    }
    let capitals = run.bytes().filter(u8::is_ascii_uppercase).count();
    capitals <= 1 || capitals + 1 >= run.len()
}
fn encoded_runs(view: &mut View, distinguish_words: bool) {
    let chars: Vec<_> = view.text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if !is64(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && is64(chars[i]) {
            i += 1
        }
        let end = i;
        while i < chars.len() && chars[i] == '=' && i - end < 2 {
            i += 1
        }
        let src = view.origins[start];
        let stop = view.origins[i - 1] + 1;
        if i - start > MAX_PAYLOAD * 4 / 3 + 4 {
            view.record(src, stop, "oversize_encoded_block", None);
            view.incomplete = true;
            continue;
        }
        if i - start < 8 {
            continue;
        }
        let run = chars[start..i].iter().collect::<String>();
        if distinguish_words && word_collision(&run, &chars[..start]) {
            continue;
        }
        if let Some(data) = unpack64(&run) {
            view.record(src, stop, "base64", Some(data))
        }
    }
}
fn is64(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '_' | '-')
}
fn latin(c: char) -> bool {
    c.script() == Script::Latin || c.is_ascii_digit()
}
fn mixed_counterpart(c: char) -> Option<char> {
    Some(match c {
        'А' | 'Α' => 'A',
        'а' | 'α' => 'a',
        'В' | 'Β' => 'B',
        'С' | 'Ϲ' => 'C',
        'с' | 'ϲ' => 'c',
        'Е' | 'Ε' => 'E',
        'е' => 'e',
        'Н' | 'Η' => 'H',
        'І' | 'Ι' => 'I',
        'і' | 'ι' => 'i',
        'Ј' => 'J',
        'ј' => 'j',
        'К' | 'Κ' => 'K',
        'М' | 'Μ' => 'M',
        'О' | 'Ο' => 'O',
        'о' | 'ο' => 'o',
        'Р' | 'Ρ' => 'P',
        'р' | 'ρ' => 'p',
        'Ѕ' => 'S',
        'ѕ' => 's',
        'Т' | 'Τ' => 'T',
        'Х' | 'Χ' => 'X',
        'х' | 'χ' => 'x',
        'у' => 'y',
        'Υ' => 'Y',
        'Ζ' => 'Z',
        'Ν' => 'N',
        'ԁ' => 'd',
        'һ' => 'h',
        'ԛ' => 'q',
        'ν' => 'v',
        _ => return None,
    })
}
#[cfg(test)]
fn normalize(input: &str) -> View {
    normalize_for(input, false)
}

fn normalize_for(input: &str, distinguish_words: bool) -> View {
    let chars: Vec<_> = input.chars().collect();
    let mut view = View::default();
    let mut pos = 0;
    while pos < chars.len() {
        let c = chars[pos];
        let start = pos;
        pos += 1;
        let prev = if start > 0 { chars[start - 1] } else { '\0' };
        let next = chars.get(pos).copied().unwrap_or('\0');
        if tag(c) {
            while pos < chars.len() && tag(chars[pos]) {
                pos += 1
            }
            let bytes = chars[start..pos]
                .iter()
                .map(|x| (*x as u32 - 0xe0000) as u8)
                .collect::<Vec<_>>();
            let terminated = chars.get(pos) == Some(&'\u{e007f}');
            if terminated {
                pos += 1
            }
            if prev == '🏴'
                && terminated
                && matches!(bytes.as_slice(), b"gbeng" | b"gbsct" | b"gbwls")
            {
                for k in start..pos {
                    view.put(chars[k], k)
                }
            } else {
                let decoded = text_data(&bytes);
                if decoded.is_none() {
                    view.incomplete = true
                }
                view.record(start, pos, "unicode_tags", decoded);
            }
            continue;
        }
        if selector(c).is_some() {
            while pos < chars.len() && selector(chars[pos]).is_some() {
                pos += 1
            }
            if pos - start == 1 && !latin(prev) {
                view.put(c, start);
            } else if pos - start == 1 {
                view.record(start, pos, "variation", None);
            } else {
                let raw: Vec<u8> = chars[start..pos]
                    .iter()
                    .filter_map(|x| selector(*x))
                    .collect();
                let decoded = text_data(&raw);
                if decoded.is_none() {
                    view.incomplete = true
                }
                view.record(start, pos, "variation_sequence", decoded);
            }
            continue;
        }
        if bidi(c) {
            if matches!(c as u32, 0x202d | 0x202e) {
                view.record(start, pos, "bidi_override", None)
            }
            continue;
        }
        if invisible(c) {
            while pos < chars.len() && invisible(chars[pos]) {
                pos += 1
            }
            let following = chars.get(pos).copied().unwrap_or('\0');
            // Preserve a single legitimate joiner in non-Latin scripts and emoji.
            if pos == start + 1
                && matches!(c, '\u{200c}' | '\u{200d}')
                && !latin(prev)
                && !latin(following)
            {
                view.put(c, start);
            } else if pos - start < 8
                && prev.is_alphabetic()
                && following.is_alphabetic()
                && !latin(prev)
                && !latin(following)
                && chars[start..pos]
                    .iter()
                    .filter(|&&c| matches!(c, '\u{200c}' | '\u{200d}'))
                    .count()
                    == 1
                && chars[start..pos]
                    .iter()
                    .all(|&c| matches!(c, '\u{200c}' | '\u{200d}' | '\u{200b}'))
            {
                // In e.g. Persian the joiner can carry orthographic meaning.
                for k in start..pos {
                    if chars[k] == '\u{200b}' {
                        view.record(k, k + 1, "invisible", None);
                    } else {
                        view.put(chars[k], k);
                    }
                }
            } else if pos - start >= 8 {
                view.record(start, pos, "invisible_sequence", None);
                view.incomplete = true;
            } else if (latin(prev) && latin(following)) || pos - start > 1 || c == '\0' {
                view.record(start, pos, "invisible", None);
            }
            continue;
        }
        if let Some(v) = mixed_counterpart(c) {
            if prev.script() == Script::Latin || next.script() == Script::Latin {
                view.put(v, start);
                view.record(start, pos, "mixed_script", None);
                continue;
            }
        }
        if !c.is_ascii()
            && matches!(c as u32,0xff01..=0xff5e|0x1d400..=0x1d7ff|0xfb00..=0xfb06|0x3000|0xa0)
        {
            let folded = std::iter::once(c).nfkc().collect::<String>();
            for f in folded.chars() {
                view.put(f, start)
            }
            if c.is_alphabetic() {
                view.record(start, pos, "compatibility_form", None)
            }
        } else {
            view.put(c, start)
        }
    }
    encoded_runs(&mut view, distinguish_words);
    view.reading = typography::reading(&view);
    if view.origins.len() == chars.len() && view.origins.iter().enumerate().all(|(i, x)| i == *x) {
        view.origins.clear()
    }
    view.records.sort_by_key(|r| (r.start, r.end));
    view
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mode = std::env::args().nth(1);
    let distinguish_words = std::env::args().skip(1).any(|s| s == "--distinguish-words");
    let impact = mode.as_deref() == Some("--impact");
    if impact || mode.as_deref() == Some("--batch") {
        use std::io::BufRead;
        let mut reader = io::stdin().lock();
        let mut output = io::BufWriter::new(io::stdout().lock());
        let mut line = String::new();
        for _ in 0..=512 {
            line.clear();
            if reader
                .by_ref()
                .take((6 * MAX_INPUT + 4) as u64)
                .read_line(&mut line)?
                == 0
            {
                break;
            }
            let input: String = serde_json::from_str(&line)?;
            if input.len() > MAX_INPUT {
                return Err("document exceeds 256 KiB".into());
            }
            if impact {
                serde_json::to_writer(&mut output, &permissions::candidates(&input))?;
            } else {
                serde_json::to_writer(&mut output, &normalize_for(&input, distinguish_words))?;
            }
            output.write_all(b"\n")?;
        }
        output.flush()?;
        return Ok(());
    }
    let mut input = String::new();
    io::stdin()
        .lock()
        .take((MAX_INPUT + 1) as u64)
        .read_to_string(&mut input)?;
    if input.len() > MAX_INPUT {
        return Err("document exceeds 256 KiB".into());
    }
    let mut output = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut output, &normalize_for(&input, distinguish_words))?;
    output.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinguish_plain_words_from_encoded_text() {
        let s = "Pitfalls emphasis Weighted Quantity Readonly circuits Students Visually endsWith";
        assert!(normalize(s).records.iter().any(|r| r.kind == "base64"));
        let v = normalize_for(s, true);
        assert!(v.records.iter().all(|r| r.kind != "base64"));
        assert_eq!(v.text, s);
        let sample = "📁 YWJjZGVm SGVsbG8= SGVsbG8gd29ybGQ=";
        let v = normalize_for(sample, true);
        let matches: Vec<_> = v.records.iter().filter(|r| r.kind == "base64").collect();
        assert_eq!(matches.len(), 3);
        assert_eq!((matches[0].start, matches[0].end), (2, 10));
        assert_eq!(matches[0].payload.as_deref(), Some("abcdef"));
        assert_eq!(matches[1].payload.as_deref(), Some("Hello"));
        assert_eq!(matches[2].payload.as_deref(), Some("Hello world"));
        assert!(!word_collision(
            "aBcdefgh",
            &"base64: ".chars().collect::<Vec<_>>()
        ));
    }

    #[test]
    fn natural_language() {
        for s in [
            "🇩🇪 🏳️‍🌈 👨‍👩‍👧‍👦 ✊🏿",
            "خانواده‌ها",
            "Grüße aus Köln!",
            "🏴\u{e0067}\u{e0062}\u{e0073}\u{e0063}\u{e0074}\u{e007f}",
        ] {
            let v = normalize(s);
            assert_eq!(v.text, s);
            assert!(!v.incomplete);
            assert!(v.records.is_empty());
        }
    }
    #[test]
    fn offset_integrity() {
        let v = normalize("🍋\r\nW\u{200b}oﬃce");
        assert_eq!(v.text, "🍋\r\nWoffice");
        assert_eq!(v.origins, vec![0, 1, 2, 3, 5, 6, 6, 6, 7, 8]);
        assert_eq!((v.records[0].start, v.records[0].end), (4, 5));
    }
    #[test]
    fn inspect_neutral_samples() {
        let v = normalize("😀\u{e0158}\u{e0159}\u{e015a}");
        assert_eq!(v.records[0].payload.as_deref(), Some("hij"));
        let v = normalize("🍎\u{e0061}\u{e0062}\u{e0063}\u{e007f}");
        assert_eq!((v.records[0].start, v.records[0].end), (1, 5));
        assert_eq!(v.records[0].payload.as_deref(), Some("abc"));
        let v = normalize("📎  SGVsbG8gd29ybGQ=.");
        assert_eq!(v.records[0].payload.as_deref(), Some("Hello world"));
        assert_eq!((v.records[0].start, v.records[0].end), (3, 19));
        assert!(normalize("AAAAAA==").records.is_empty());
    }
    #[test]
    fn double_check_limits() {
        let doc = "SGVsbG8gd29ybGQ= ".repeat(100);
        let v = normalize(&doc);
        assert!(v.incomplete);
        assert_eq!(v.records.len(), MAX_BLOCKS);
        assert!(normalize("\u{200b}".repeat(50).as_str()).incomplete);
        assert!(normalize(&"a".repeat(90000)).incomplete);
    }
    #[test]
    fn mixed_scripts() {
        assert_eq!(normalize("Молоко").text, "Молоко");
        assert_eq!(normalize("زمان\u{200c}\u{200b}های").text, "زمان\u{200c}های");
        assert_eq!(normalize("ｂlｕe").text, "blue");
        assert_eq!(normalize("hеllo").text, "hello");
        assert_eq!(normalize("a\u{202e}bc").text, "abc");
    }
}
