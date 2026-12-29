/// Safe lossless structural SVG minifier.
/// Strips XML comments, `<metadata>...</metadata>` blocks, `<title>`? (kept for a11y),
/// collapses inter-tag whitespace outside `<text>`/`<style>`/`<script>`/`<pre>`,
/// and trims redundant whitespace inside opening tags.
pub fn minify_svg(input: &[u8]) -> Option<Vec<u8>> {
    let text = std::str::from_utf8(input).ok()?;
    if !text.contains("<svg") && !text.contains("<SVG") {
        return None;
    }

    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut preserve_depth = 0usize;

    while i < len {
        // Strip XML comments <!-- ... -->
        if bytes[i..].starts_with(b"<!--") {
            if let Some(end) = text[i + 4..].find("-->") {
                i += 4 + end + 3;
                continue;
            }
        }

        // Preserve CDATA verbatim
        if bytes[i..].starts_with(b"<![CDATA[") {
            if let Some(end) = text[i + 9..].find("]]>") {
                out.push_str(&text[i..i + 9 + end + 3]);
                i += 9 + end + 3;
                continue;
            }
        }

        // Strip <metadata ...>...</metadata> blocks (editor bloat from Inkscape/Illustrator)
        if preserve_depth == 0
            && (bytes[i..].starts_with(b"<metadata") || bytes[i..].starts_with(b"<rdf:RDF"))
        {
            let close_tag = if bytes[i..].starts_with(b"<metadata") {
                "</metadata>"
            } else {
                "</rdf:RDF>"
            };
            if let Some(end) = text[i..].find(close_tag) {
                i += end + close_tag.len();
                continue;
            }
        }

        if bytes[i] == b'<' {
            // Find end of tag respecting quotes
            let mut j = i + 1;
            let mut quote: Option<u8> = None;
            while j < len {
                let c = bytes[j];
                if let Some(q) = quote {
                    if c == q {
                        quote = None;
                    }
                } else if c == b'"' || c == b'\'' {
                    quote = Some(c);
                } else if c == b'>' {
                    j += 1;
                    break;
                }
                j += 1;
            }

            let tag = &text[i..j];
            let lower_prefix: String = tag
                .chars()
                .take(12)
                .collect::<String>()
                .to_ascii_lowercase();
            let is_closing = lower_prefix.starts_with("</");
            let is_self_closing = tag.ends_with("/>");

            if !is_closing
                && !is_self_closing
                && (lower_prefix.starts_with("<text")
                    || lower_prefix.starts_with("<tspan")
                    || lower_prefix.starts_with("<style")
                    || lower_prefix.starts_with("<script"))
            {
                preserve_depth += 1;
            } else if is_closing
                && (lower_prefix.starts_with("</text")
                    || lower_prefix.starts_with("</tspan")
                    || lower_prefix.starts_with("</style")
                    || lower_prefix.starts_with("</script"))
            {
                preserve_depth = preserve_depth.saturating_sub(1);
            }

            // Compact internal tag whitespace outside quotes
            let compacted = compact_tag(tag);
            out.push_str(&compacted);
            i = j;
        } else {
            // Text node between tags
            let start = i;
            while i < len && bytes[i] != b'<' {
                i += 1;
            }
            let chunk = &text[start..i];
            if preserve_depth > 0 {
                out.push_str(chunk);
            } else if !chunk.trim().is_empty() {
                out.push_str(chunk.trim());
            }
        }
    }

    let out_bytes = out.into_bytes();
    if out_bytes.len() < input.len() {
        Some(out_bytes)
    } else {
        None
    }
}

fn compact_tag(tag: &str) -> String {
    let mut res = String::with_capacity(tag.len());
    let mut quote: Option<char> = None;
    let mut prev_ws = false;

    for ch in tag.chars() {
        if let Some(q) = quote {
            res.push(ch);
            if ch == q {
                quote = None;
            }
            prev_ws = false;
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
            res.push(ch);
            prev_ws = false;
        } else if ch.is_ascii_whitespace() {
            if !prev_ws && !res.ends_with('<') && !res.ends_with('=') {
                res.push(' ');
                prev_ws = true;
            }
        } else {
            if (ch == '>' || ch == '/' || ch == '=') && res.ends_with(' ') {
                res.pop();
            }
            res.push(ch);
            prev_ws = false;
        }
    }
    res
}
