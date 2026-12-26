//! Lightweight streaming Markdown + reasoning renderer for the interactive chat CLI.

use crate::cli::term::Style;

/// Incremental ANSI Markdown formatter.
///
/// Tracks fenced code blocks (` ``` `), headings (`#`), `**bold**`, and `` `inline code` ``.
/// When `style.enabled` is `false`, text is emitted unmodified.
pub struct StreamMarkdown {
    style: Style,
    in_code_block: bool,
    in_inline_code: bool,
    in_bold: bool,
    line_buf: String,
    at_line_start: bool,
}

impl StreamMarkdown {
    pub fn new(style: Style) -> Self {
        Self {
            style,
            in_code_block: false,
            in_inline_code: false,
            in_bold: false,
            line_buf: String::new(),
            at_line_start: true,
        }
    }

    /// Feed a chunk of assistant content and return the formatted string ready to print.
    pub fn push(&mut self, chunk: &str) -> String {
        if !self.style.enabled {
            return chunk.to_string();
        }
        let mut out = String::new();
        for ch in chunk.chars() {
            if ch == '\n' {
                out.push_str(&self.flush_line(true));
                self.at_line_start = true;
            } else {
                self.line_buf.push(ch);
                // Inside fenced code blocks, wait for newline so closing ``` fences are detected cleanly.
                if self.in_code_block {
                    continue;
                }
                // Flush immediately once we're clearly past any heading/fence prefix so streaming feels live.
                if !self.at_line_start
                    && !self.line_buf.ends_with('*')
                    && !self.line_buf.ends_with('`')
                {
                    out.push_str(&self.flush_inline_segment());
                } else if self.at_line_start
                    && self.line_buf.len() >= 4
                    && !self.line_buf.starts_with("```")
                    && !self.line_buf.starts_with('#')
                {
                    self.at_line_start = false;
                    out.push_str(&self.flush_inline_segment());
                }
            }
        }
        out
    }

    /// Flush any remaining buffered text and reset open ANSI attributes.
    pub fn finish(&mut self) -> String {
        if !self.style.enabled {
            return std::mem::take(&mut self.line_buf);
        }
        let mut out = self.flush_line(false);
        if self.in_code_block || self.in_inline_code || self.in_bold {
            out.push_str("\x1b[0m");
            self.in_code_block = false;
            self.in_inline_code = false;
            self.in_bold = false;
        }
        out
    }

    fn flush_line(&mut self, newline: bool) -> String {
        let line = std::mem::take(&mut self.line_buf);
        let mut out = String::new();

        if self.at_line_start && line.trim_start().starts_with("```") {
            self.in_code_block = !self.in_code_block;
            out.push_str(&self.style.dim(&line));
            if newline {
                out.push('\n');
            }
            return out;
        }

        if self.in_code_block {
            out.push_str(&self.style.cyan(&line));
            if newline {
                out.push('\n');
            }
            return out;
        }

        if self.at_line_start && line.starts_with('#') {
            let trimmed = line.trim_start_matches('#');
            if trimmed.starts_with(' ') || trimmed.is_empty() {
                out.push_str(&self.style.bold(&self.style.cyan(&line)));
                if newline {
                    out.push('\n');
                }
                return out;
            }
        }

        out.push_str(&self.format_inline(&line));
        if newline {
            out.push('\n');
        }
        out
    }

    fn flush_inline_segment(&mut self) -> String {
        let seg = std::mem::take(&mut self.line_buf);
        if self.in_code_block {
            return self.style.cyan(&seg);
        }
        self.format_inline(&seg)
    }

    fn format_inline(&mut self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] == '`' {
                self.in_inline_code = !self.in_inline_code;
                if self.in_inline_code {
                    out.push_str("\x1b[36m");
                } else {
                    out.push_str("\x1b[0m");
                    if self.in_bold {
                        out.push_str("\x1b[1m");
                    }
                }
                i += 1;
                continue;
            }
            if !self.in_inline_code && i + 1 < chars.len() && chars[i] == '*' && chars[i + 1] == '*'
            {
                self.in_bold = !self.in_bold;
                if self.in_bold {
                    out.push_str("\x1b[1m");
                } else {
                    out.push_str("\x1b[0m");
                }
                i += 2;
                continue;
            }
            out.push(chars[i]);
            i += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_mode_is_passthrough() {
        let mut md = StreamMarkdown::new(Style::new(false));
        let input = "# Title\n**bold** and `code`\n```rs\nfn main() {}\n```\n";
        let out = format!("{}{}", md.push(input), md.finish());
        assert_eq!(out, input);
    }

    #[test]
    fn ansi_mode_styles_heading_bold_and_code() {
        let mut md = StreamMarkdown::new(Style::new(true));
        let input = "# Hi\n**bold** `x`\n```\nlet a = 1;\n```\n";
        let out = format!("{}{}", md.push(input), md.finish());
        assert!(out.contains("\x1b[1m"));
        assert!(out.contains("\x1b[36m"));
        assert!(out.contains("let a = 1;"));
    }
}
