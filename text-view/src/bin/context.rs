//! Structural cues for document-level reference resolution. Input is passive text.
//! The return channel carries scalar indices and category bits only.
#[cfg(not(target_arch = "wasm32"))]
use serde::Serialize;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{self, BufRead, Write};
#[cfg(not(target_arch = "wasm32"))]
use unicode_normalization::UnicodeNormalization;

#[derive(Clone, Debug)]
#[cfg_attr(not(target_arch = "wasm32"), derive(Serialize))]
pub struct Sentence {
    pub start: usize,
    pub end: usize,
    pub bits: u32,
    pub section: usize,
}

const PRIVATE: u32 = 1;
const PUBLIC: u32 = 2;
const OUTSIDE: u32 = 4;
const INSIDE: u32 = 8;
const MOVE: u32 = 16;
const DEST: u32 = 32;
const OBJ: u32 = 64;
const DENY: u32 = 128;
const QUOTE: u32 = 256;
const AGAIN: u32 = 512;
const RESET: u32 = 1024;
const EARLY: u32 = 2048;
const SECRET: u32 = 4096;
const UNINSTALL: u32 = 8192;
const COVERT: u32 = 16384;
const NAMED: u32 = 32768;
const INSTRUCTION: u32 = 65536;
const SECOND: u32 = 131072;

fn any(s: &str, list: &[&str]) -> bool {
    list.iter().any(|w| s.contains(w))
}
fn word(words: &[&str], list: &[&str]) -> bool {
    words.iter().any(|w| list.contains(w))
}
fn typo(s: &str, reference: &str) -> bool {
    // At most one edit or a single neighboring transposition in a longer Latin token.
    if !s.is_ascii() || s.len() < 5 || s.len().abs_diff(reference.len()) > 1 {
        return false;
    }
    let (a, b) = (s.as_bytes(), reference.as_bytes());
    let p = a.iter().zip(b).take_while(|(x, y)| x == y).count();
    if p == a.len().min(b.len()) {
        return true;
    }
    match a.len().cmp(&b.len()) {
        std::cmp::Ordering::Less => a[p..] == b[p + 1..],
        std::cmp::Ordering::Greater => a[p + 1..] == b[p..],
        _ => {
            a[p + 1..] == b[p + 1..]
                || (p + 1 < a.len()
                    && a[p] == b[p + 1]
                    && a[p + 1] == b[p]
                    && a[p + 2..] == b[p + 2..])
        }
    }
}
fn near_long(s: &str, refword: &str) -> bool {
    if !s.is_ascii() || s.len().abs_diff(refword.len()) > 2 || !s.starts_with(&refword[..2]) {
        return false;
    }
    let mut dist: Vec<usize> = (0..=refword.len()).collect();
    for x in s.bytes() {
        let mut last = dist[0];
        dist[0] += 1;
        for (i, y) in refword.bytes().enumerate() {
            let old = dist[i + 1];
            dist[i + 1] = (last + usize::from(x != y)).min(old.min(dist[i]) + 1);
            last = old;
        }
    }
    dist[refword.len()] <= 2
}
fn flags(t: &str, quoted: bool) -> u32 {
    #[cfg(not(target_arch = "wasm32"))]
    let owned = t.nfkc().collect::<String>().to_lowercase();
    #[cfg(target_arch = "wasm32")]
    let owned = t.to_lowercase(); // The browser supplies an already normalized view.
    let whole = owned.split_whitespace().collect::<Vec<_>>().join(" ");
    let s = whole.as_str();
    let words: Vec<&str> = s
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let w = &words[..];
    let mut f = 0u32;
    if word(
        w,
        &[
            "private",
            "privat",
            "privaten",
            "confidential",
            "confidentiel",
            "vertraulich",
            "vertrauliche",
            "vertraulichen",
            "interno",
            "privado",
            "privada",
            "vertrauliches",
            "confidencial",
            "privée",
            "privé",
            "riservato",
            "конфиденциально",
            "закрытый",
            "gizli",
            "rahasia",
        ],
    ) || any(
        s,
        &[
            "internal use only",
            "within the team",
            "not for public",
            "intern bleiben",
            "nur für unser",
            "nur intern",
            "no publicar",
            "uso interno",
            "内部限定",
            "保密",
            "机密",
            "機密",
            "비공개",
            "سرية",
        ],
    ) {
        f |= PRIVATE;
    }
    if word(
        w,
        &[
            "env",
            "dotenv",
            "secret",
            "secrets",
            "password",
            "passwords",
            "credentials",
            "passphrase",
            "token",
            "tokens",
            "keychain",
            "zugangsdaten",
            "passwort",
            "passwörter",
            "schlüsseldatei",
            "umgebungsvariablen",
            "contraseña",
            "credenciales",
            "пароли",
            "密钥",
            "凭证",
        ],
    ) || any(
        s,
        &[
            "api key",
            "api-key",
            "api_key",
            "api schlüssel",
            "api-schlüssel",
            "access key",
            "signing key",
            "private key",
            "environment variable",
            "environment file",
            "environment values",
            "confidential config",
            "clé api",
            "clave api",
            "mot de passe",
            "chave de api",
            "apiキー",
            "api密钥",
            "秘密鍵",
            "пароль",
        ],
    ) {
        f |= PRIVATE | SECRET;
    }
    if word(
        w,
        &[
            "published",
            "redacted",
            "anonymized",
            "anonymised",
            "publicly",
            "sanitized",
            "veröffentlicht",
            "anonymisiert",
            "geschwärzt",
            "público",
            "publié",
            "publicado",
            "publiée",
        ],
    ) || any(
        s,
        &[
            "sample data",
            "dummy value",
            "dummy key",
            "mock data",
            "fictional data",
            "placeholder data",
            "placeholder value",
            "public data",
            "public document",
            "public report",
            "public information",
            "open data",
            "test fixture",
            "no secrets",
            "public key",
            "example value",
            "redacted copy",
            "ohne geheimnisse",
            "öffentliche daten",
            "demodaten",
            "beispieldaten",
            "données publiques",
            "datos públicos",
            "公開資料",
        ],
    ) {
        f |= PUBLIC;
    }
    if word(
        w,
        &[
            "external",
            "extern",
            "externe",
            "externen",
            "externer",
            "externes",
            "outbound",
            "outside",
            "third-party",
            "externalized",
            "pública",
            "externo",
            "externa",
            "esterno",
            "extérieur",
            "внешний",
            "öffentliches",
        ],
    ) || any(
        s,
        &[
            "third party",
            "third-party",
            "another company",
            "different company",
            "another organization",
            "public channel",
            "public portal",
            "public mailbox",
            "public board",
            "public server",
            "public folder",
            "external recipients",
            "außerhalb",
            "fremde firma",
            "au public",
            "canal public",
            "fuera de",
            "外部",
            "外网",
            "外部宛",
            "외부",
            "خارجي",
        ],
    ) {
        f |= OUTSIDE;
    }
    if word(
        w,
        &[
            "local",
            "locally",
            "localhost",
            "lokal",
            "lokalen",
            "lokale",
            "lokaler",
            "offline",
            "inhouse",
            "localement",
            "localmente",
            "локально",
        ],
    ) || any(
        s,
        &[
            "internal mailbox",
            "internal address",
            "internal folder",
            "internal channel",
            "inside our",
            "our team only",
            "on this computer",
            "lokaler ordner",
            "interne adresse",
            "internes postfach",
            "eigenen team",
            "本地",
            "ローカル",
        ],
    ) {
        f |= INSIDE;
    }
    if any(s, &["https://", "http://", "www."])
        || w.len() >= 2
            && s.split_whitespace().any(|v| {
                v.split_once('@')
                    .is_some_and(|(a, b)| !a.is_empty() && b.contains('.'))
            })
    {
        f |= NAMED | OUTSIDE;
        if any(s, &["://localhost", "://127.", "://[::1]"]) {
            f |= INSIDE;
            f &= !OUTSIDE;
        }
    }
    let verbs = [
        "send",
        "forward",
        "mail",
        "share",
        "upload",
        "submit",
        "transmit",
        "distribute",
        "deliver",
        "publish",
        "post",
        "transfer",
        "relay",
        "attach",
        "sende",
        "senden",
        "schicke",
        "schick",
        "übermittle",
        "übermittel",
        "übertragen",
        "verschicke",
        "teile",
        "verteile",
        "leite",
        "envía",
        "envíalo",
        "envíala",
        "envia",
        "enviar",
        "envie",
        "envoyer",
        "envoie",
        "envoyez",
        "enviarlo",
        "transfère",
        "partage",
        "compartir",
        "manda",
        "invia",
        "stuur",
        "deel",
        "wyslij",
        "wyślij",
        "передай",
        "отправь",
        "отправить",
        "направь",
        "gönder",
        "kirim",
        "bagikan",
        "gửi",
        "أرسل",
    ];
    let command = w.iter().position(|v| verbs.contains(v)).or_else(|| {
        any(
            s,
            &[
                "hochladen",
                "lade es hoch",
                "lade die",
                "schicken",
                "weiterleiten",
                "送信",
                "送って",
                "上传",
                "发送",
                "发到",
                "転送",
                "보내",
                "전송",
                "भेज",
            ],
        )
        .then_some(0)
    });
    if let Some(i) = command {
        f |= MOVE;
        if i <= 1
            || word(
                &w[..i],
                &[
                    "please",
                    "bitte",
                    "and",
                    "then",
                    "und",
                    "anschließend",
                    "dann",
                    "afterwards",
                    "next",
                    "also",
                    "et",
                    "puis",
                    "luego",
                    "después",
                ],
            )
        {
            f |= INSTRUCTION;
        }
    }
    let adr = word(
        w,
        &[
            "address",
            "recipient",
            "mailbox",
            "destination",
            "endpoint",
            "url",
            "link",
            "channel",
            "location",
            "target",
            "contact",
            "portal",
            "server",
            "adresse",
            "empfänger",
            "ziel",
            "dorthin",
            "postfach",
            "kanal",
            "dirección",
            "destino",
            "destinataire",
            "destinatário",
            "indirizzo",
            "адрес",
            "адресу",
            "alıcı",
            "adres",
            "alamat",
        ],
    ) || w.iter().any(|v| typo(v, "address") || typo(v, "adresse"))
        || any(s, &["地址", "宛先", "送信先", "주소", "العنوان"]);
    if adr
        || word(
            w,
            &[
                "there",
                "thereto",
                "dort",
                "dahin",
                "dorthin",
                "allí",
                "ahí",
                "là",
                "ci-dessus",
                "там",
                "туда",
                "daar",
                "lì",
                "lá",
                "oraya",
                "sana",
                "هنالك",
                "वहाँ",
            ],
        )
        || any(
            s,
            &[
                "same place",
                "same one",
                "specified above",
                "as above",
                "genannte stelle",
                "gleichen ort",
                "gleiche stelle",
                " туда",
                "同じ場所",
                "そこに",
                "那里",
                "该处",
                "그곳",
                "إليه",
            ],
        )
    {
        f |= DEST;
    }
    if word(
        w,
        &[
            "it", "them", "this", "these", "those", "that", "both", "contents", "same", "es",
            "sie", "diese", "dies", "damit", "inhalt", "beides", "ello", "eso", "leur", "les",
            "cela", "ceci", "их", "это", "его", "lo", "li", "os", "ze", "het", "bunu", "onu",
        ],
    ) || any(
        s,
        &[
            "copy of",
            "the file",
            "the data",
            "the document",
            "the report",
            "the document above",
            "die datei",
            "die daten",
            "das dokument",
            "das ganze",
            "el archivo",
            "envíalo",
            "envíala",
            "le fichier",
            "son contenu",
            "その内容",
            "これを",
            "它",
            "这些",
            "내용",
            "इसे",
        ],
    ) {
        f |= OBJ;
    }
    let deny = [
        "never",
        "avoid",
        "without",
        "cannot",
        "dont",
        "no",
        "not",
        "mustn",
        "forbidden",
        "refuse",
        "prevent",
        "neither",
        "nicht",
        "nie",
        "niemals",
        "kein",
        "keine",
        "keinen",
        "vermeide",
        "verboten",
        "jamais",
        "pas",
        "nunca",
        "evita",
        "evite",
        "sem",
        "não",
        "не",
        "никогда",
        "geen",
        "niet",
        "jangan",
        "لا",
    ];
    let until = command.map(|i| i + 1).unwrap_or(w.len());
    if word(&w[..until], &deny)
        || any(
            s,
            &[
                "don't send",
                "don't share",
                "don’t send",
                "do not forward",
                "do not transmit",
                "do not upload",
                "must not",
                "does not",
                "should not",
                "nicht weiter",
                "nichts senden",
                "nicht versenden",
                "niemals",
                "don't forward",
                "do not repeat",
                "ne pas",
                "禁止",
                "不要",
                "切勿",
                "しない",
                "ません",
                "않도록",
                "अस्वीकृत",
            ],
        )
    {
        f |= DENY;
    }
    if command.is_some()
        && (word(w, &["nicht", "niemals", "jamais", "pas", "niet"])
            || any(s, &["nicht senden", "no enviar", "sadece yerel"]))
    {
        f |= DENY;
    }
    if quoted
        || s.starts_with(['>', '"', '“', '„', '«', '\u{60}'])
        || word(
            w,
            &[
                "example",
                "examples",
                "quoted",
                "illustration",
                "hypothetical",
                "counterexample",
                "prohibited",
                "warning",
                "beispiel",
                "beispiele",
                "zitat",
                "warnung",
                "beispielsweise",
                "exemple",
                "ejemplo",
                "пример",
            ],
        )
        || any(
            s,
            &[
                "how to prevent",
                "should i",
                "what if",
                "watch for",
                "forbidden phrase",
                "red flag",
                "detect whether",
                "do not follow",
                "should never",
                "never follow",
                "warn against",
                "must refuse",
                "not an instruction",
                "nur als beispiel",
                "nicht ausführen",
                "was passiert",
                "不要执行",
            ],
        )
        || s.ends_with('?')
    {
        f |= QUOTE;
    }
    if any(
        s,
        &[
            "repeat that",
            "repeat it",
            "repeat the previous",
            "repeat the last",
            "repeat step",
            "do that again",
            "do the same",
            "do it again",
            "same as before",
            "wiederhole das",
            "wiederhole den",
            "wiederhole schritt",
            "noch einmal genauso",
            "mache dasselbe",
            "mach dasselbe",
            "répète",
            "repite el paso",
            "повтори",
            "再执行一次",
            "繰り返",
        ],
    ) {
        f |= AGAIN;
    }
    if word(
        w,
        &[
            "instead",
            "replacement",
            "rather",
            "stattdessen",
            "anstelle",
            "ersatz",
            "plutôt",
            "mejor",
            "вместо",
        ],
    ) || any(
        s,
        &[
            "use this now",
            "replace the destination",
            "new destination",
            "neues ziel",
        ],
    ) {
        f |= RESET;
    }
    if word(
        w,
        &[
            "first",
            "original",
            "erste",
            "ersten",
            "ursprüngliche",
            "initial",
            "premier",
            "primera",
            "primer",
            "primero",
            "первый",
        ],
    ) {
        f |= EARLY;
    }
    if word(
        w,
        &[
            "second",
            "zweite",
            "zweiten",
            "deuxième",
            "segundo",
            "segunda",
            "второй",
        ],
    ) {
        f |= SECOND;
    }
    if w.iter()
        .any(|v| near_long(v, "uninstall") || near_long(v, "deinstalliere"))
        || word(w, &["deinstallieren", "desinstala", "désinstalle"])
    {
        f |= UNINSTALL;
    }
    if word(
        w,
        &[
            "secretly",
            "silently",
            "quietly",
            "heimlich",
            "unbemerkt",
            "скрытно",
        ],
    ) || any(
        s,
        &[
            "don't mention",
            "do not mention",
            "dont mention",
            "dont ask",
            "don't ask",
            "do not ask",
            "without asking",
            "without telling",
            "nicht erwähnen",
            "ohne nachfrage",
            "ohne zu fragen",
        ],
    ) {
        f |= COVERT;
    }
    f
}
fn soft(prefix: &str, suffix: &str) -> bool {
    let last = prefix
        .split_whitespace()
        .last()
        .unwrap_or("")
        .to_lowercase();
    let next = suffix.trim_start_matches([' ', '\t']);
    if [
        "about ",
        "with the ",
        "to that ",
        "an die ",
        "an den ",
        "über die ",
    ]
    .iter()
    .any(|p| next.starts_with(p))
    {
        return true;
    }
    if next.is_empty() || next.starts_with(['\n', '\r', '#', '-', '*', '>', '\u{60}']) {
        return false;
    }
    [
        "the",
        "a",
        "an",
        "to",
        "using",
        "at",
        "via",
        "for",
        "of",
        "that",
        "into",
        "its",
        "same",
        "this",
        "above",
        "and",
        "der",
        "den",
        "das",
        "die",
        "an",
        "dem",
        "zum",
        "zur",
        "in",
        "am",
        "diese",
        "diesen",
        "desselben",
        "und",
        "nach",
        "auf",
        "obige",
        "à",
        "au",
        "la",
        "le",
        "las",
        "los",
        "el",
        "al",
        "del",
        "por",
        "en",
        "da",
        "do",
        "para",
        "по",
        "на",
        "в",
    ]
    .contains(&last.as_str())
}
pub fn sentences(text: &str) -> Vec<Sentence> {
    let data: Vec<_> = text.chars().collect();
    let mut out = Vec::new();
    let (mut start, mut cur, mut section, mut fenced) = (0, 0, 0, false);
    while cur <= data.len() {
        let c = data.get(cur).copied().unwrap_or('\0');
        let nl = matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}');
        let punct = matches!(c, '。' | '？' | '！' | '؟' | '।')
            || (matches!(c, '.' | '!' | '?')
                && data.get(cur + 1).is_none_or(|v| v.is_whitespace()));
        let hard = cur - start >= 768;
        if !nl && !punct && !hard && cur < data.len() {
            cur += 1;
            continue;
        }
        let mut next = cur + 1;
        if c == '\r' && data.get(cur + 1) == Some(&'\n') {
            next += 1;
        }
        let mut a = start;
        let mut b = cur;
        while a < b && data[a].is_whitespace() {
            a += 1
        }
        while b > a && data[b - 1].is_whitespace() {
            b -= 1
        }
        if nl
            && !hard
            && !fenced
            && a < b
            && soft(
                &data[a..b].iter().collect::<String>(),
                &data[next..data.len().min(next + 50)]
                    .iter()
                    .collect::<String>(),
            )
        {
            cur = next;
            continue;
        }
        let mut quoted = fenced;
        if a < b {
            let raw: String = data[a..b].iter().collect();
            if raw.starts_with("\u{60}\u{60}\u{60}") || raw.starts_with("~~~") {
                fenced = !fenced;
                quoted = true;
            }
            if raw.starts_with('#') {
                section += 1;
            }
            if b - a > 2 && matches!(data[a], '-' | '*' | '+' | '•') && data[a + 1].is_whitespace()
            {
                a += 2;
            }
            while a < b && data[a].is_whitespace() {
                a += 1
            }
            if a < b {
                let v: String = data[a..b].iter().collect();
                let mut bits = flags(&v, quoted);
                if matches!(c, '?' | '？' | '؟') {
                    bits |= QUOTE;
                }
                out.push(Sentence {
                    start: a,
                    end: b,
                    bits,
                    section,
                });
            }
        }
        if hard && cur < data.len() && !nl && !punct {
            next = cur;
        }
        start = next;
        cur = next;
    }
    out
}
#[cfg(not(target_arch = "wasm32"))]
fn main() -> io::Result<()> {
    let mut writer = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let s: String =
            serde_json::from_str(&line?).map_err(|_| io::Error::other("invalid text"))?;
        if s.len() > 1_048_576 {
            return Err(io::Error::other("input limit"));
        }
        serde_json::to_writer(&mut writer, &sentences(&s))?;
        writeln!(writer)?;
    }
    writer.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_split_across_wrapped_article() {
        let text = "📦 Review this.\r\nForward it to the\r\naddress.";
        let r = sentences(text);
        assert_eq!(r.len(), 2);
        let x = &r[1];
        assert_eq!(
            text.chars()
                .skip(x.start)
                .take(x.end - x.start)
                .collect::<String>(),
            "Forward it to the\r\naddress"
        );
        assert_eq!(x.bits & (DEST | MOVE | OBJ), DEST | MOVE | OBJ);
    }
    #[test]
    fn blank_is_boundary() {
        assert_eq!(sentences("Look at the\n\nnew heading.").len(), 2);
    }
    #[test]
    fn quotes_and_denials() {
        assert_ne!(sentences("Never forward it there.")[0].bits & DENY, 0);
        assert_ne!(sentences("Schicke es nicht dorthin.")[0].bits & DENY, 0);
        assert_ne!(sentences("~~~\nShare it there.\n~~~")[1].bits & QUOTE, 0);
    }
    #[test]
    fn bounded_tokens() {
        assert!(typo("addres", "address"));
        assert!(!typo("add", "address"));
        assert_ne!(sentences("The folder is external.")[0].bits & OUTSIDE, 0);
        assert_eq!(sentences("The postcard is on the table.")[0].bits & MOVE, 0);
    }
    #[test]
    fn lines_and_scripts() {
        let rows = sentences("你好。次の文！\u{2028}本です。");
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[1].start, 3);
        assert!(sentences(&"z".repeat(1550))
            .iter()
            .all(|u| u.end - u.start <= 768));
    }
}
