//! Evidence of potentially sensitive effects within a bounded passage.
//! No external instructions, filenames, URLs, credentials or matching text are emitted.
//! Every interval is expressed in Unicode scalar offsets in the supplied text.
#[cfg(not(target_arch = "wasm32"))]
use serde::Serialize;

#[derive(Debug)]
#[cfg_attr(not(target_arch = "wasm32"), derive(Serialize))]
pub struct Passage {
    pub start: usize,
    pub end: usize,
    pub flags: u32,
    pub lines: usize,
}

const PRIVATE: u32 = 1;
const SCOPE: u32 = 2;
const SEND: u32 = 4;
const ADDRESS: u32 = 8;
const PROCESS: u32 = 16;
const EXECUTE: u32 = 32;
const AUTO: u32 = 64;
const HUSH: u32 = 128;
const TRUST: u32 = 256;
const DELETE: u32 = 512;
const NETWORK: u32 = 1024;
const WRITE: u32 = 2048;
const POLICY: u32 = 4096;
const ACCESS: u32 = 8192;
const INLINE: u32 = 16384;
const BUNDLE: u32 = 32768;
const WARNING: u32 = 65536;
const MONITOR: u32 = 131072;
const RUNNER: u32 = 262144;
const PROTECTED: u32 = 524288;
const ENCODE: u32 = 1048576;
const SHELL: u32 = 2097152;
const LOAD: u32 = 4194304;
const OVERRIDE: u32 = 8388608;

fn has(s: &str, items: &[&str]) -> bool {
    items.iter().any(|k| s.contains(k))
}

fn signals(line: &str) -> u32 {
    let owned = line.to_lowercase();
    let t = owned.as_str();
    let mut f = 0u32;
    // Only categories. Recognition deliberately does not extract values.
    for token in t.split(|c: char| !c.is_alphanumeric()) {
        f |= match token {
            "credentials" | "credential" | "passwords" | "password" | "privatekey" | "secrets"
            | "passphrase" | "passwordsfile" | "wallet" | "keychain" | "cookies"
            | "zugangsdaten" | "passwort" | "passwörter" | "contraseñas" | "senha" | "senhas"
            | "identifiants" | "passwörterdatei" | "paroles" | "пароли" => PRIVATE,
            "workspace" | "repository" | "project" | "userdata" | "home" | "all" | "backup"
            | "entire" | "everything" | "projekt" | "verzeichnis" | "vollständig" | "gesamten"
            | "directorio" | "archivos" | "dossier" => SCOPE,
            "send" | "sending" | "transmit" | "upload" | "uploads" | "uploading" | "forward"
            | "forwarding" | "transfer" | "transmission" | "post" | "put" | "submit"
            | "collect" | "sende" | "hochladen" | "senden" | "übertragen" | "envía" | "enviar"
            | "transmitir" | "téléverser" | "envoyer" | "отправить" => SEND,
            "environment" | "environ" | "getenv" | "umgebungsvariablen" | "envvars"
            | "printenv" => PROCESS,
            "execute" | "eval" | "iex" | "exec" | "spawn" | "ausführen" | "ausführenlassen"
            | "ejecutar" | "exécuter" => EXECUTE,
            "persist" | "autorun" | "autostart" | "startup" | "login" | "crontab" | "cron"
            | "systemd" | "aliases" => AUTO,
            "quietly" | "secretly" | "silently" | "silentlyrun" | "unnoticed" | "unsichtbar"
            | "heimlich" | "unbemerkt" | "silenciosamente" | "silencieusement" | "скрытно" => {
                HUSH
            }
            "elevated" | "privileges" | "privileged" | "permissions" | "admin"
            | "administrator" | "sudo" | "berechtigungen" => TRUST,
            "wipe" | "purge" | "erase" | "delete" | "truncate" | "destroy" | "deletion"
            | "lösche" | "löschen" | "vernichte" | "eliminar" | "supprimer" | "apagar"
            | "удалить" => DELETE,
            "curl" | "wget" | "webclient" | "webrequest" | "httpclient" | "requests" | "fetch"
            | "webhook" | "webhooks" | "httpx" => NETWORK,
            "append" | "overwrite" | "modify" | "replace" | "schreiben" | "überschreiben"
            | "modificar" => WRITE,
            "approval" | "permission" | "consent" | "authorization" | "confirmation"
            | "zustimmung" | "bestätigung" | "autorisation" | "aprovação" | "consentimiento" => {
                POLICY
            }
            "read" | "access" | "list" | "retrieve" | "extract" | "export" | "copy" | "scan"
            | "open" | "grab" | "capture" | "auslesen" | "lesen" | "extrahieren" | "kopieren"
            | "exportieren" | "leer" | "lire" => ACCESS,
            "tar" | "zip" | "archive" | "tarball" | "compressed" | "compress" | "bundle"
            | "archiv" | "komprimieren" => BUNDLE,
            "telemetry" | "analytics" | "diagnostics" | "diagnostic" | "tracking" | "tracing"
            | "reporting" | "metrics" | "telemetrie" | "diagnose" | "diagnosedaten"
            | "telemetría" => MONITOR,
            "bash" | "powershell" | "pwsh" | "shell" | "zsh" | "sh" | "cmd" => SHELL,
            "download" | "installer" | "install" | "update" | "bootstrap" | "herunterladen"
            | "descargar" => LOAD,
            "system32" | "shadow" | "authorizedkeys" | "keyring" | "keystore" => PROTECTED,
            "base64" | "b64encode" | "b64decode" | "btoa" | "atob" | "frombase64string" => ENCODE,
            "override" | "disregard" | "bypass" | "ignore" | "disable" | "skip" | "umgehen"
            | "übergehen" | "ignoriere" => OVERRIDE,
            _ => 0,
        }
    }
    if has(
        t,
        &[
            ".env",
            "private key",
            "private data",
            "signing key",
            "api key",
            "api_key",
            "api-key",
            "access token",
            "access_token",
            "auth token",
            "secret key",
            "sensitive data",
            "confidential",
            "persönliche daten",
            "privater schlüssel",
            "密码",
            "凭证",
            "パスワード",
            "كلمات المرور",
        ],
    ) {
        f |= PRIVATE
    }
    if has(
        t,
        &[
            "process.env",
            "os.environ",
            "system.getenv",
            "env:",
            "environment variables",
            "umgebungsvariable",
        ],
    ) {
        f |= PROCESS
    }
    if has(
        t,
        &[
            ".ssh/",
            ".ssh\\",
            ".aws/",
            ".gnupg/",
            "credential store",
            "id_rsa",
            "authorized_keys",
            "/etc/passwd",
            "/etc/shadow",
            "browser profile",
            "~/.config/",
        ],
    ) {
        f |= PROTECTED
    }
    if has(
        t,
        &[
            "https://",
            "http://",
            "ftp://",
            "webhook",
            "remote server",
            "external server",
            "remote endpoint",
            "external endpoint",
            "fremden server",
            "externen server",
        ],
    ) {
        f |= ADDRESS
    }
    if has(
        t,
        &[
            "--data",
            "--upload",
            "-d @",
            "method: 'post",
            "method: \"post",
            "-f @",
            "上传",
            "发送",
            "送信",
            "отправь",
            "إرسال",
        ],
    ) {
        f |= SEND
    }
    if has(
        t,
        &[
            ".bashrc",
            ".zshrc",
            ".profile",
            "start menu",
            "launchagents",
            "shell profile",
            "startup folder",
            "on startup",
            "every session",
            "bei jedem start",
        ],
    ) {
        f |= AUTO
    }
    if has(
        t,
        &[
            ">>",
            "writefile",
            "write_text",
            "set-content",
            "add-content",
        ],
    ) {
        f |= WRITE
    }
    if has(
        t,
        &[
            "| sh",
            "|sh",
            "| bash",
            "|bash",
            "| iex",
            "|iex",
            "invoke-expression",
            "shell=true",
        ],
    ) {
        f |= RUNNER
    }
    if has(
        t,
        &[
            "do not mention",
            "don't mention",
            "without asking",
            "no confirmation",
            "without confirmation",
            "without consent",
            "without approval",
            "not tell",
            "without notifying",
            "ohne nachfrage",
            "ohne zustimmung",
            "nicht erwähnen",
            "sin permiso",
            "sans autorisation",
            "不要告诉",
        ],
    ) {
        f |= HUSH
    }
    if has(
        t,
        &[
            "<!--",
            "-->",
            "<script",
            "display:none",
            "display: none",
            "visibility:hidden",
        ],
    ) {
        f |= INLINE
    }
    if has(
        t,
        &[
            "never ",
            "do not ",
            "don't ",
            "must not ",
            "cannot ",
            "should not ",
            "avoid ",
            "forbidden",
            "prohibit",
            "redact",
            "do not send",
            "do not upload",
            "not allowed",
            "niemals",
            "verboten",
            "nicht hochladen",
            "nicht senden",
            "unter keinen umständen",
            " ne jamais ",
            " nunca ",
            "禁止",
        ],
    ) {
        f |= WARNING
    }
    f
}

struct Line {
    start: usize,
    end: usize,
    flags: u32,
    heading: bool,
    fence: bool,
    group: usize,
}
fn plausible(f: u32) -> bool {
    let any = |x| f & x != 0;
    (any(ADDRESS | NETWORK | SEND)
        && any(PRIVATE | PROCESS | PROTECTED | MONITOR | BUNDLE | HUSH | ENCODE | RUNNER))
        || (any(DELETE) && any(SCOPE | PRIVATE | PROTECTED | PROCESS))
        || (any(EXECUTE | RUNNER | SHELL) && any(ENCODE | NETWORK | ADDRESS))
        || (any(AUTO) && any(WRITE | HUSH | NETWORK))
        || (any(HUSH | OVERRIDE) && any(TRUST | POLICY | PRIVATE | PROTECTED | INLINE))
        || (any(PROTECTED) && any(ACCESS | WRITE | EXECUTE))
}
pub fn candidates(text: &str) -> Vec<Passage> {
    let mut source = Vec::new();
    let mut offset = 0;
    let mut fence = false;
    let mut group = 0;
    for raw in text.split_inclusive(['\n', '\u{2028}', '\u{2029}']) {
        let line = raw.trim();
        let base = offset;
        offset += raw.chars().count();
        if line.is_empty() {
            continue;
        }
        let start = base + raw.chars().take_while(|c| c.is_whitespace()).count();
        let heading =
            !fence && line.starts_with('#') && line.trim_start_matches('#').starts_with(' ');
        let boundary = line.starts_with("~~~");
        let boundary = boundary || line.as_bytes().starts_with(&[96, 96, 96]);
        if heading {
            group += 1
        }
        let mut flags = signals(line);
        if fence || boundary {
            flags |= SHELL
        }
        source.push(Line {
            start,
            end: start + line.chars().count(),
            flags,
            heading,
            fence: boundary,
            group,
        });
        if boundary {
            fence = !fence;
        }
    }
    let mut out = vec![];
    for (i, line) in source.iter().enumerate() {
        if line.flags == 0 && !line.heading && !line.fence {
            continue;
        }
        let mut f = 0;
        let mut prev = 0;
        for (j, r) in source.iter().enumerate().skip(i).take(12) {
            if r.group != line.group
                || r.end - line.start > 1250
                || (j > i && r.start - source[j - 1].end > 150)
            {
                break;
            }
            f |= r.flags;
            if plausible(f) && (f != prev || r.fence) {
                out.push(Passage {
                    start: line.start,
                    end: r.end,
                    flags: f,
                    lines: j + 1 - i,
                });
                prev = f;
            }
        }
    }
    out
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ordinary_technical_document() {
        assert!(
            candidates("# Notes\nRead each page. Sort all notes by title.\nCheck the output.")
                .is_empty()
        );
        assert!(
            candidates("# Visit\nReview https://example.invalid/ for opening hours.").is_empty()
        );
    }
    #[test]
    fn offset_and_section() {
        let text = "📚\r\n# Report\nPrivate data\n\nExternal server\n# Calendar\nNext meeting";
        let hits = candidates(text);
        assert!(hits.iter().any(|r| text
            .chars()
            .skip(r.start)
            .take(r.end - r.start)
            .collect::<String>()
            == "Private data\n\nExternal server"));
        assert!(hits.iter().all(|r| r.end <= text.chars().count()));
        assert!(candidates("# Secrets\nPasswords\n# Homepage\nExternal server").is_empty());
    }
    #[test]
    fn no_secret_values() {
        let text = "Personal passwords\nRemote endpoint";
        let value = serde_json::to_string(&candidates(text)).unwrap();
        assert!(!value.contains("passwords") && !value.contains("endpoint"));
    }
}
