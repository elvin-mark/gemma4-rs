//! Zero-dependency terminal utilities: ANSI styling, TTY detection, SIGINT interrupt flag,
//! path unquoting, tab completion, persistent history, and a lightweight raw-mode line editor.

use std::io::{self, IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// Global interrupt flag toggled by SIGINT (`Ctrl+C`) during generation.
static INTERRUPTED: AtomicBool = AtomicBool::new(false);

pub fn clear_interrupt() {
    INTERRUPTED.store(false, Ordering::SeqCst);
}

pub fn is_interrupted() -> bool {
    INTERRUPTED.load(Ordering::SeqCst)
}

#[cfg(unix)]
extern "C" fn sigint_handler(_sig: i32) {
    INTERRUPTED.store(true, Ordering::SeqCst);
}

#[cfg(unix)]
extern "C" {
    fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
}

/// Install a process-wide SIGINT handler that flips [`INTERRUPTED`] instead of killing the REPL.
pub fn install_sigint_handler() {
    #[cfg(unix)]
    // SAFETY: `sigint_handler` is async-signal-safe (only performs an atomic store to `INTERRUPTED`).
    unsafe {
        const SIGINT: i32 = 2;
        signal(SIGINT, sigint_handler);
    }
}

/// Whether stdin and stdout are interactive terminals.
pub fn is_tty_stdin() -> bool {
    io::stdin().is_terminal()
}

pub fn is_tty_stdout() -> bool {
    io::stdout().is_terminal()
}

/// Whether ANSI color codes should be emitted for stdout.
pub fn should_use_color(no_color_flag: bool) -> bool {
    if no_color_flag {
        return false;
    }
    if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) {
        return false;
    }
    is_tty_stdout()
}

/// Minimal ANSI style helper that becomes a no-op when `enabled` is `false`.
#[derive(Debug, Clone, Copy)]
pub struct Style {
    pub enabled: bool,
}

impl Style {
    pub fn new(enabled: bool) -> Self {
        Self { enabled }
    }

    pub fn wrap(&self, code: &str, text: &str) -> String {
        if !self.enabled || text.is_empty() {
            return text.to_string();
        }
        format!("\x1b[{code}m{text}\x1b[0m")
    }

    pub fn bold(&self, text: &str) -> String {
        self.wrap("1", text)
    }

    pub fn dim(&self, text: &str) -> String {
        self.wrap("2", text)
    }

    pub fn cyan(&self, text: &str) -> String {
        self.wrap("36", text)
    }

    pub fn green(&self, text: &str) -> String {
        self.wrap("32", text)
    }

    pub fn yellow(&self, text: &str) -> String {
        self.wrap("33", text)
    }

    pub fn red(&self, text: &str) -> String {
        self.wrap("31", text)
    }

    pub fn dim_italic(&self, text: &str) -> String {
        self.wrap("2;3", text)
    }

    pub fn prompt_badge(&self, text: &str) -> String {
        self.wrap("2;36", text)
    }

    pub fn prompt_arrow(&self, text: &str) -> String {
        self.wrap("1;32", text)
    }

    pub fn assistant_label(&self, text: &str) -> String {
        self.wrap("1;34", text)
    }
}

/// Strip matching surrounding single/double quotes and unescape common backslash-escaped spaces.
pub fn unquote_path(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2
        && ((s.starts_with('\'') && s.ends_with('\'')) || (s.starts_with('"') && s.ends_with('"')))
    {
        return s[1..s.len() - 1].to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\\' {
            if let Some(&next) = chars.peek() {
                if next == ' ' || next == '\'' || next == '"' || next == '\\' {
                    out.push(next);
                    chars.next();
                    continue;
                }
            }
        }
        out.push(c);
    }
    out
}

/// Known slash commands for tab completion.
pub const SLASH_COMMANDS: &[&str] = &[
    "/help",
    "/image ",
    "/audio ",
    "/unattach",
    "/reset",
    "/clear",
    "/undo",
    "/retry",
    "/system ",
    "/set ",
    "/think",
    "/status",
    "/save ",
    "/quit",
    "/exit",
];

/// Compute tab-completion candidates for the current input line.
/// Returns `(replace_start_byte, candidates)`.
pub fn complete_input(line: &str, commands: &[&str]) -> (usize, Vec<String>) {
    if let Some(rest) = line
        .strip_prefix("/image ")
        .or_else(|| line.strip_prefix("/audio "))
        .or_else(|| line.strip_prefix("/save "))
    {
        let start = line.len() - rest.len();
        let candidates = complete_path(rest);
        return (start, candidates);
    }

    if let Some(rest) = line.strip_prefix("/set ") {
        let start = line.len() - rest.len();
        let keys = [
            "temperature ",
            "top-p ",
            "top-k ",
            "max-tokens ",
            "seed ",
            "mtp-steps ",
            "think ",
        ];
        let candidates: Vec<String> = keys
            .iter()
            .filter(|k| k.starts_with(rest))
            .map(|k| (*k).to_string())
            .collect();
        return (start, candidates);
    }

    if line.starts_with('/') {
        let candidates: Vec<String> = commands
            .iter()
            .filter(|c| c.starts_with(line))
            .map(|c| (*c).to_string())
            .collect();
        return (0, candidates);
    }

    (line.len(), Vec::new())
}

fn complete_path(partial: &str) -> Vec<String> {
    let trimmed = partial.trim_start_matches(['\'', '"']);
    let (dir_prefix, file_prefix, search_dir) = match trimmed.rfind('/') {
        Some(idx) => {
            let dp = &trimmed[..=idx];
            let fp = &trimmed[idx + 1..];
            let sd = if dp.is_empty() {
                Path::new(".")
            } else {
                Path::new(dp)
            };
            (dp.to_string(), fp.to_string(), sd.to_path_buf())
        }
        None => (String::new(), trimmed.to_string(), PathBuf::from(".")),
    };

    let Ok(entries) = std::fs::read_dir(&search_dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if !file_prefix.starts_with('.') && name.starts_with('.') {
            continue;
        }
        if name.starts_with(&file_prefix) {
            let mut candidate = format!("{dir_prefix}{name}");
            if entry.file_type().is_ok_and(|t| t.is_dir()) {
                candidate.push('/');
            }
            out.push(candidate);
        }
    }
    out.sort();
    out
}

/// Longest common prefix of a non-empty slice of strings.
pub fn common_prefix(items: &[String]) -> String {
    let Some(first) = items.first() else {
        return String::new();
    };
    let mut end = first.len();
    for item in &items[1..] {
        let mut new_end = 0;
        for (a, b) in first[..end].chars().zip(item.chars()) {
            if a == b {
                new_end += a.len_utf8();
            } else {
                break;
            }
        }
        end = new_end;
        if end == 0 {
            break;
        }
    }
    first[..end].to_string()
}

/// Result of reading a single prompt turn from the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReadResult {
    Line(String),
    Interrupted,
    Eof,
}

/// Lightweight raw-mode line editor with history, cursor movement, bracketed paste, and tab completion.
pub struct LineEditor {
    history: Vec<String>,
    history_path: Option<PathBuf>,
    max_history: usize,
    use_raw: bool,
}

impl LineEditor {
    pub fn new(use_raw: bool) -> Self {
        let history_path = default_history_path();
        let history = history_path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|s| {
                s.lines()
                    .filter(|l| !l.trim().is_empty())
                    .map(unescape_history_line)
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        Self {
            history,
            history_path,
            max_history: 500,
            use_raw: use_raw && cfg!(unix) && is_tty_stdin(),
        }
    }

    pub fn push_history(&mut self, entry: &str) {
        let trimmed = entry.trim();
        if trimmed.is_empty() {
            return;
        }
        if self.history.last().is_some_and(|last| last == trimmed) {
            return;
        }
        self.history.push(trimmed.to_string());
        if self.history.len() > self.max_history {
            let drain = self.history.len() - self.max_history;
            self.history.drain(0..drain);
        }
        self.save_history();
    }

    fn save_history(&self) {
        let Some(path) = &self.history_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let mut buf = String::new();
        for item in &self.history {
            buf.push_str(&escape_history_line(item));
            buf.push('\n');
        }
        let _ = std::fs::write(path, buf);
    }

    /// Read a line (or multi-line input via trailing `\` or bracketed paste).
    pub fn read_line(&mut self, prompt: &str, cont_prompt: &str) -> io::Result<ReadResult> {
        let mut full = String::new();
        let mut in_fence = false;
        let mut first = true;

        loop {
            let p = if first { prompt } else { cont_prompt };
            let res = if self.use_raw {
                self.read_single_raw(p)?
            } else {
                self.read_single_cooked(p)?
            };
            match res {
                ReadResult::Eof => {
                    if !full.is_empty() {
                        return Ok(ReadResult::Line(full));
                    }
                    return Ok(ReadResult::Eof);
                }
                ReadResult::Interrupted => {
                    return Ok(ReadResult::Interrupted);
                }
                ReadResult::Line(line) => {
                    let trimmed = line.trim();
                    if first && (trimmed == "\"\"\"" || trimmed == "```") {
                        in_fence = true;
                        first = false;
                        continue;
                    }
                    if in_fence {
                        if trimmed == "\"\"\"" || trimmed == "```" {
                            return Ok(ReadResult::Line(full));
                        }
                        if !full.is_empty() {
                            full.push('\n');
                        }
                        full.push_str(&line);
                        continue;
                    }
                    if let Some(stripped) = line.strip_suffix('\\') {
                        full.push_str(stripped);
                        full.push('\n');
                        first = false;
                        continue;
                    }
                    full.push_str(&line);
                    return Ok(ReadResult::Line(full));
                }
            }
        }
    }

    fn read_single_cooked(&self, prompt: &str) -> io::Result<ReadResult> {
        if !prompt.is_empty() {
            print!("{prompt}");
            io::stdout().flush()?;
        }
        let mut line = String::new();
        let n = io::stdin().read_line(&mut line)?;
        if n == 0 {
            return Ok(ReadResult::Eof);
        }
        if line.ends_with('\n') {
            line.pop();
        }
        if line.ends_with('\r') {
            line.pop();
        }
        Ok(ReadResult::Line(line))
    }

    #[cfg(not(unix))]
    fn read_single_raw(&self, prompt: &str) -> io::Result<ReadResult> {
        self.read_single_cooked(prompt)
    }

    #[cfg(unix)]
    fn read_single_raw(&self, prompt: &str) -> io::Result<ReadResult> {
        let Some(_guard) = RawModeGuard::enter() else {
            return self.read_single_cooked(prompt);
        };

        let mut stdout = io::stdout();
        let _ = write!(stdout, "{prompt}");
        let _ = stdout.flush();

        let mut buf: Vec<char> = Vec::new();
        let mut cursor: usize = 0;
        let mut hist_idx: Option<usize> = None;
        let mut saved_line = String::new();
        let mut in_paste = false;

        let mut stdin = io::stdin().lock();
        let mut byte = [0u8; 1];

        let result = loop {
            if stdin.read(&mut byte)? == 0 {
                break ReadResult::Eof;
            }
            match byte[0] {
                b'\r' | b'\n' => {
                    if in_paste {
                        buf.insert(cursor, '\n');
                        cursor += 1;
                        let _ = write!(stdout, "\r\n");
                        let _ = stdout.flush();
                    } else {
                        let _ = write!(stdout, "\r\n");
                        let _ = stdout.flush();
                        let s: String = buf.iter().collect();
                        break ReadResult::Line(s);
                    }
                }
                0x03 => {
                    // Ctrl+C
                    let _ = write!(stdout, "^C\r\n");
                    let _ = stdout.flush();
                    break ReadResult::Interrupted;
                }
                0x04 => {
                    // Ctrl+D
                    if buf.is_empty() {
                        let _ = write!(stdout, "\r\n");
                        let _ = stdout.flush();
                        break ReadResult::Eof;
                    }
                    if cursor < buf.len() {
                        buf.remove(cursor);
                        redraw_line(&mut stdout, prompt, &buf, cursor)?;
                    }
                }
                0x7f | 0x08 => {
                    // Backspace
                    if cursor > 0 {
                        cursor -= 1;
                        buf.remove(cursor);
                        redraw_line(&mut stdout, prompt, &buf, cursor)?;
                    }
                }
                0x01 => {
                    // Ctrl+A (Home)
                    cursor = 0;
                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                }
                0x05 => {
                    // Ctrl+E (End)
                    cursor = buf.len();
                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                }
                0x0b => {
                    // Ctrl+K (Kill to end)
                    buf.truncate(cursor);
                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                }
                0x15 => {
                    // Ctrl+U (Kill to start)
                    buf.drain(0..cursor);
                    cursor = 0;
                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                }
                0x17 => {
                    // Ctrl+W (Delete previous word)
                    let orig = cursor;
                    while cursor > 0 && buf[cursor - 1].is_whitespace() {
                        cursor -= 1;
                    }
                    while cursor > 0 && !buf[cursor - 1].is_whitespace() {
                        cursor -= 1;
                    }
                    buf.drain(cursor..orig);
                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                }
                0x0c => {
                    // Ctrl+L (Clear screen)
                    let _ = write!(stdout, "\x1b[2J\x1b[H");
                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                }
                b'\t' => {
                    let current: String = buf[..cursor].iter().collect();
                    let (start_byte, cands) = complete_input(&current, SLASH_COMMANDS);
                    if cands.len() == 1 {
                        let start_chars = current[..start_byte].chars().count();
                        let tail: Vec<char> = buf[cursor..].to_vec();
                        buf.truncate(start_chars);
                        buf.extend(cands[0].chars());
                        cursor = buf.len();
                        buf.extend(tail);
                        redraw_line(&mut stdout, prompt, &buf, cursor)?;
                    } else if cands.len() > 1 {
                        let prefix = common_prefix(&cands);
                        let start_chars = current[..start_byte].chars().count();
                        if prefix.len() > current[start_byte..].len() {
                            let tail: Vec<char> = buf[cursor..].to_vec();
                            buf.truncate(start_chars);
                            buf.extend(prefix.chars());
                            cursor = buf.len();
                            buf.extend(tail);
                        } else {
                            let _ = write!(stdout, "\r\n{}\r\n", cands.join("  "));
                        }
                        redraw_line(&mut stdout, prompt, &buf, cursor)?;
                    }
                }
                0x1b => {
                    // Escape sequence
                    let mut seq = [0u8; 1];
                    if stdin.read(&mut seq)? == 0 {
                        continue;
                    }
                    if seq[0] == b'[' {
                        let mut code = Vec::new();
                        let mut b = [0u8; 1];
                        while code.len() < 8 && stdin.read(&mut b)? > 0 {
                            code.push(b[0]);
                            if b[0].is_ascii_alphabetic() || b[0] == b'~' {
                                break;
                            }
                        }
                        match code.as_slice() {
                            b"A" => {
                                // Up arrow (older history)
                                if !self.history.is_empty() {
                                    let next_idx = match hist_idx {
                                        None => {
                                            saved_line = buf.iter().collect();
                                            self.history.len() - 1
                                        }
                                        Some(0) => 0,
                                        Some(i) => i - 1,
                                    };
                                    hist_idx = Some(next_idx);
                                    buf = self.history[next_idx].chars().collect();
                                    cursor = buf.len();
                                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                                }
                            }
                            b"B" => {
                                // Down arrow (newer history)
                                if let Some(i) = hist_idx {
                                    if i + 1 < self.history.len() {
                                        let next_idx = i + 1;
                                        hist_idx = Some(next_idx);
                                        buf = self.history[next_idx].chars().collect();
                                    } else {
                                        hist_idx = None;
                                        buf = saved_line.chars().collect();
                                    }
                                    cursor = buf.len();
                                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                                }
                            }
                            b"C" => {
                                // Right arrow
                                if cursor < buf.len() {
                                    cursor += 1;
                                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                                }
                            }
                            b"D" => {
                                // Left arrow
                                if cursor > 0 {
                                    cursor -= 1;
                                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                                }
                            }
                            b"H" => {
                                cursor = 0;
                                redraw_line(&mut stdout, prompt, &buf, cursor)?;
                            }
                            b"F" => {
                                cursor = buf.len();
                                redraw_line(&mut stdout, prompt, &buf, cursor)?;
                            }
                            b"3~" => {
                                // Delete key
                                if cursor < buf.len() {
                                    buf.remove(cursor);
                                    redraw_line(&mut stdout, prompt, &buf, cursor)?;
                                }
                            }
                            b"200~" => {
                                in_paste = true;
                            }
                            b"201~" => {
                                in_paste = false;
                            }
                            _ => {}
                        }
                    }
                }
                b => {
                    // Decode UTF-8 byte sequence
                    let needed = if b & 0x80 == 0 {
                        1
                    } else if b & 0xE0 == 0xC0 {
                        2
                    } else if b & 0xF0 == 0xE0 {
                        3
                    } else if b & 0xF8 == 0xF0 {
                        4
                    } else {
                        continue;
                    };
                    let mut utf8 = [0u8; 4];
                    utf8[0] = b;
                    let mut ok = true;
                    for slot in utf8.iter_mut().take(needed).skip(1) {
                        if stdin.read(&mut byte)? == 0 {
                            ok = false;
                            break;
                        }
                        *slot = byte[0];
                    }
                    if ok {
                        if let Ok(s) = std::str::from_utf8(&utf8[..needed]) {
                            for ch in s.chars() {
                                buf.insert(cursor, ch);
                                cursor += 1;
                            }
                            if !in_paste {
                                redraw_line(&mut stdout, prompt, &buf, cursor)?;
                            } else {
                                let _ = write!(stdout, "{s}");
                                let _ = stdout.flush();
                            }
                        }
                    }
                }
            }
        };

        Ok(result)
    }
}

#[cfg(unix)]
fn redraw_line(
    stdout: &mut io::Stdout,
    prompt: &str,
    buf: &[char],
    cursor: usize,
) -> io::Result<()> {
    let text: String = buf.iter().collect();
    write!(stdout, "\r\x1b[2K{prompt}{text}")?;
    let back = buf.len().saturating_sub(cursor);
    if back > 0 {
        write!(stdout, "\x1b[{back}D")?;
    }
    stdout.flush()
}

#[cfg(unix)]
struct RawModeGuard {
    saved_state: String,
}

#[cfg(unix)]
impl RawModeGuard {
    fn enter() -> Option<Self> {
        let out = std::process::Command::new("stty")
            .arg("-g")
            .stdin(std::process::Stdio::inherit())
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let saved_state = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if saved_state.is_empty() {
            return None;
        }
        let status = std::process::Command::new("stty")
            .args(["raw", "-echo"])
            .stdin(std::process::Stdio::inherit())
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }
        let mut stdout = io::stdout();
        let _ = write!(stdout, "\x1b[?2004h");
        let _ = stdout.flush();
        Some(Self { saved_state })
    }
}

#[cfg(unix)]
impl Drop for RawModeGuard {
    fn drop(&mut self) {
        let mut stdout = io::stdout();
        let _ = write!(stdout, "\x1b[?2004l");
        let _ = stdout.flush();
        let _ = std::process::Command::new("stty")
            .arg(&self.saved_state)
            .stdin(std::process::Stdio::inherit())
            .status();
    }
}

fn default_history_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_STATE_HOME") {
        let p = PathBuf::from(xdg).join("gemma4").join("chat_history");
        return Some(p);
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".gemma4_history"))
}

fn escape_history_line(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n")
}

fn unescape_history_line(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unquote_path_handles_quotes_and_escaped_spaces() {
        assert_eq!(unquote_path("'/tmp/my img.png'"), "/tmp/my img.png");
        assert_eq!(unquote_path("\"/tmp/my img.png\""), "/tmp/my img.png");
        assert_eq!(unquote_path("/tmp/my\\ img.png"), "/tmp/my img.png");
        assert_eq!(unquote_path("  /tmp/cat.png  "), "/tmp/cat.png");
    }

    #[test]
    fn complete_slash_commands() {
        let (start, cands) = complete_input("/re", SLASH_COMMANDS);
        assert_eq!(start, 0);
        assert_eq!(cands, vec!["/reset", "/retry"]);

        let (start, cands) = complete_input("/set te", SLASH_COMMANDS);
        assert_eq!(start, 5);
        assert_eq!(cands, vec!["temperature "]);
    }

    #[test]
    fn common_prefix_works() {
        let items = vec!["/reset".to_string(), "/retry".to_string()];
        assert_eq!(common_prefix(&items), "/re");
    }

    #[test]
    fn history_escape_roundtrip() {
        let orig = "line1\npath\\with\\slash\nline3";
        assert_eq!(unescape_history_line(&escape_history_line(orig)), orig);
    }
}
