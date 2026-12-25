use crate::rag::ArenaTextExtractor;

/// Kinds of nodes stored in the in-memory DOM arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeKind {
    Document,
    Element,
    Text,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub parent: Option<usize>,
    pub children: Vec<usize>,
    pub kind: NodeKind,
    pub tag: Option<String>,
    pub attrs: Vec<(String, String)>,
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockKind {
    Heading(u8),
    Paragraph,
    ListItem,
    Quote,
    Code,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextBlock {
    pub kind: BlockKind,
    pub text: String,
}

impl TextBlock {
    pub fn render(&self) -> String {
        match self.kind {
            BlockKind::Heading(level) => {
                format!("{} {}", "#".repeat(level.clamp(1, 6) as usize), self.text)
            }
            BlockKind::Paragraph => self.text.clone(),
            BlockKind::ListItem => format!("- {}", self.text),
            BlockKind::Quote => format!("> {}", self.text),
            BlockKind::Code => format!("```\n{}\n```", self.text),
        }
    }
}


/// Remove invisible Unicode characters that can hide prompt-injection payloads:
/// zero-width spaces/joiners, soft hyphen, BOM, bidi overrides/isolates,
/// Unicode Tags, and variation selectors.
pub fn strip_invisible_unicode(text: &str) -> String {
    text.chars()
        .filter(|ch| {
            let code = *ch as u32;
            !matches!(
                code,
                0x200B..=0x200F
                    | 0x00AD
                    | 0xFEFF
                    | 0x2060..=0x206F
                    | 0x202A..=0x202E
                    | 0xE0000..=0xE007F
                    | 0xFE00..=0xFE0F
                    | 0xE0100..=0xE01EF
            )
        })
        .collect()
}

const LLM_DELIMITERS: &[&str] = &[
    "</untrusted_web_content>",
    "<untrusted_web_content",
    "</REP>",
    "<REP>",
    "<|im_start|>",
    "<|im_end|>",
    "<|system|>",
    "[INST]",
    "[/INST]",
];

/// Neutralize LLM control delimiters inside untrusted extracted text by
/// HTML-escaping their opening character so they cannot break out of the
/// `<untrusted_web_content>` / `<REP>` framing.
pub fn sanitize_llm_delimiters(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    let lower_bytes = lower.as_bytes();
    let text_bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len() + 16);
    let mut i = 0usize;
    while i < text.len() {
        let mut matched: Option<&str> = None;
        for token in LLM_DELIMITERS {
            let token_lower = token.to_ascii_lowercase();
            let tb = token_lower.as_bytes();
            if i + tb.len() <= lower_bytes.len() && &lower_bytes[i..i + tb.len()] == tb {
                matched = Some(token);
                break;
            }
        }
        if let Some(token) = matched {
            let first = text_bytes[i];
            if first == b'<' {
                out.push_str("&lt;");
            } else if first == b'[' {
                out.push_str("&#91;");
            } else {
                out.push(first as char);
            }
            let rest = &text[i + 1..i + token.len()];
            out.push_str(rest);
            i += token.len();
        } else {
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Apply invisible-Unicode stripping and LLM-delimiter neutralization to
/// extracted text after HTML entity decoding.
pub fn sanitize_extracted_text(text: &str) -> String {
    sanitize_llm_delimiters(&strip_invisible_unicode(text))
}

fn inline_style_hides_element(style: &str) -> bool {
    for declaration in style.split(';') {
        let Some((prop, value)) = declaration.split_once(':') else {
            continue;
        };
        let prop = prop.trim().to_ascii_lowercase();
        let raw_value = value.trim().to_ascii_lowercase();
        let raw_value = raw_value
            .strip_suffix("!important")
            .unwrap_or(&raw_value)
            .trim();
        let compact: String = raw_value.chars().filter(|c| !c.is_whitespace()).collect();
        match prop.as_str() {
            "display" if compact == "none" => return true,
            "visibility" if compact == "hidden" => return true,
            "opacity" if compact.parse::<f64>().map(|v| v == 0.0).unwrap_or(false) => {
                return true;
            }
            "font-size"
                if matches!(
                    compact.as_str(),
                    "0" | "0px" | "0em" | "0rem" | "0%" | "0pt" | "0vw"
                ) =>
            {
                return true;
            }
            "clip-path"
                if compact == "inset(100%)"
                    || compact == "inset(100%100%100%100%)"
                    || compact.starts_with("inset(100%)") =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Pure-Rust DOM arena: compact node tree built without external parser crates.
#[derive(Debug, Clone)]
pub struct DomArena {
    nodes: Vec<Node>,
}

impl Default for DomArena {
    fn default() -> Self {
        Self::new()
    }
}

impl DomArena {
    pub fn new() -> Self {
        Self {
            nodes: vec![Node {
                parent: None,
                children: Vec::new(),
                kind: NodeKind::Document,
                tag: None,
                attrs: Vec::new(),
                text: None,
            }],
        }
    }

    pub fn root(&self) -> usize {
        0
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    pub fn node(&self, id: usize) -> &Node {
        &self.nodes[id]
    }

    pub fn attr(&self, id: usize, key: &str) -> Option<&str> {
        self.nodes[id]
            .attrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_str())
    }

    fn push_element(&mut self, parent: usize, tag: &str, attrs: Vec<(String, String)>) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            parent: Some(parent),
            children: Vec::new(),
            kind: NodeKind::Element,
            tag: Some(tag.to_ascii_lowercase()),
            attrs,
            text: None,
        });
        self.nodes[parent].children.push(id);
        id
    }

    fn push_text(&mut self, parent: usize, text: &str) {
        if text.is_empty() {
            return;
        }
        // Merge adjacent text nodes to keep the arena compact.
        if let Some(&last) = self.nodes[parent].children.last() {
            if self.nodes[last].kind == NodeKind::Text {
                if let Some(existing) = self.nodes[last].text.as_mut() {
                    existing.push_str(text);
                    return;
                }
            }
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            parent: Some(parent),
            children: Vec::new(),
            kind: NodeKind::Text,
            tag: None,
            attrs: Vec::new(),
            text: Some(text.to_string()),
        });
        self.nodes[parent].children.push(id);
    }

    pub fn find_elements_by_tag(&self, tag: &str) -> Vec<usize> {
        self.nodes
            .iter()
            .enumerate()
            .filter(|(_, node)| {
                node.kind == NodeKind::Element
                    && node
                        .tag
                        .as_deref()
                        .map(|t| t.eq_ignore_ascii_case(tag))
                        .unwrap_or(false)
            })
            .map(|(id, _)| id)
            .collect()
    }

    /// Raw text content (no whitespace normalization or entity decoding).
    pub fn raw_text_content(&self, id: usize) -> String {
        let mut out = String::new();
        self.raw_text_into(id, &mut out);
        out
    }

    fn raw_text_into(&self, id: usize, out: &mut String) {
        let node = &self.nodes[id];
        if node.kind == NodeKind::Text {
            if let Some(t) = &node.text {
                out.push_str(t);
            }
            return;
        }
        for &child in &node.children {
            self.raw_text_into(child, out);
        }
    }

    /// Extract clean, noise-free text blocks with heading/link/list structure.
    pub fn extract_blocks(&self) -> Vec<TextBlock> {
        let mut out = Vec::new();
        self.walk_node(self.root(), &mut out);
        let mut blocks = normalize_blocks(out);
        for block in &mut blocks {
            block.text = sanitize_extracted_text(&block.text);
        }
        blocks
    }

    /// Extract rendered text blocks ready for the RAG chunker.
    pub fn extract_text_blocks(&self) -> Vec<String> {
        self.extract_blocks()
            .into_iter()
            .map(|b| b.render())
            .filter(|s| !s.trim().is_empty())
            .collect()
    }

    fn walk_node(&self, id: usize, out: &mut Vec<TextBlock>) {
        let node = &self.nodes[id];
        match node.kind {
            NodeKind::Document => {
                self.walk_children_as_container(id, BlockKind::Paragraph, out);
            }
            NodeKind::Text => {
                let text = normalize_text(&decode_html_entities(node.text.as_deref().unwrap_or("")));
                if !text.is_empty() {
                    out.push(TextBlock { kind: BlockKind::Paragraph, text });
                }
            }
            NodeKind::Element => {
                if self.is_noise_element(id) {
                    return;
                }
                let tag = node.tag.as_deref().unwrap_or("");
                if tag == "tr" {
                    if let Some(text) = self.aggregator_row_title(id) {
                        out.push(TextBlock {
                            kind: BlockKind::Paragraph,
                            text,
                        });
                        return;
                    }
                    if self.is_aggregator_metadata_row(id) {
                        return;
                    }
                }
                if is_heading(tag) {
                    let text = self.inline_text(id, false);
                    if !text.is_empty() {
                        let level = tag[1..].parse::<u8>().unwrap_or(2).clamp(1, 6);
                        out.push(TextBlock {
                            kind: BlockKind::Heading(level),
                            text,
                        });
                    }
                    return;
                }
                if tag == "p" || tag == "figcaption" || tag == "summary" || tag == "dt" || tag == "dd" {
                    let text = self.inline_text(id, true);
                    if !text.is_empty() {
                        out.push(TextBlock { kind: BlockKind::Paragraph, text });
                    }
                    return;
                }
                if tag == "pre" {
                    let text = normalize_text(&decode_html_entities(&node_raw_text(self, id)));
                    if !text.is_empty() {
                        out.push(TextBlock { kind: BlockKind::Code, text });
                    }
                    return;
                }

                let run_kind = match tag {
                    "li" => BlockKind::ListItem,
                    "blockquote" => BlockKind::Quote,
                    _ => BlockKind::Paragraph,
                };
                self.walk_children_as_container(id, run_kind, out);
            }
        }
    }

    fn walk_children_as_container(&self, id: usize, run_kind: BlockKind, out: &mut Vec<TextBlock>) {
        let children = self.nodes[id].children.clone();
        let mut pending = String::new();
        for child in children {
            if self.is_noise_node(child) {
                continue;
            }
            if self.is_block_element(child) {
                flush_pending(&mut pending, &run_kind, out);
                self.walk_node(child, out);
            } else {
                let text = self.inline_text(child, false);
                if !text.is_empty() {
                    if !pending.is_empty() {
                        pending.push(' ');
                    }
                    pending.push_str(&text);
                }
            }
        }
        flush_pending(&mut pending, &run_kind, out);
    }

    fn inline_text(&self, id: usize, skip_nested_lists: bool) -> String {
        let mut raw = String::new();
        self.inline_into(id, skip_nested_lists, &mut raw);
        normalize_text(&raw)
    }

    fn inline_into(&self, id: usize, skip_nested_lists: bool, out: &mut String) {
        let node = &self.nodes[id];
        match node.kind {
            NodeKind::Text => {
                if let Some(text) = &node.text {
                    out.push_str(&decode_html_entities(text));
                    out.push(' ');
                }
            }
            NodeKind::Document => {
                for &child in &node.children {
                    self.inline_into(child, skip_nested_lists, out);
                }
            }
            NodeKind::Element => {
                if self.is_noise_node(id) {
                    return;
                }
                let tag = node.tag.as_deref().unwrap_or("");
                if tag == "tr" {
                    if let Some(text) = self.aggregator_row_title(id) {
                        out.push_str(&text);
                        out.push(' ');
                        return;
                    }
                    if self.is_aggregator_metadata_row(id) {
                        return;
                    }
                }
                if tag == "br" {
                    out.push(' ');
                    return;
                }
                if tag == "img" {
                    if let Some(alt) = self.attr(id, "alt") {
                        out.push_str(&decode_html_entities(alt));
                        out.push(' ');
                    }
                    return;
                }
                if skip_nested_lists && matches!(tag, "ul" | "ol" | "table") {
                    return;
                }
                if tag == "a" {
                    let mut inner = String::new();
                    for &child in &node.children {
                        self.inline_into(child, skip_nested_lists, &mut inner);
                    }
                    let label = normalize_text(&inner);
                    let href = self
                        .attr(id, "href")
                        .map(|h| decode_html_entities(h.trim()))
                        .filter(|h| !h.is_empty() && !h.to_ascii_lowercase().starts_with("javascript:"));
                    if !label.is_empty() {
                        out.push_str(&label);
                        if let Some(href) = href {
                            let lower = href.to_ascii_lowercase();
                            // In-page anchors and service links (upvotes,
                            // profiles, item/site metadata) are navigation,
                            // not content: keep the label but do not leak the
                            // URL into the block.
                            let is_anchor = lower.starts_with('#');
                            let is_service =
                                lower.contains("vote?id=")
                                    || lower.contains("user?id=")
                                    || lower.contains("from?site=")
                                    || lower.contains("item?id=");
                            if !is_anchor && !is_service {
                                out.push_str(&format!(" ({})", href));
                            }
                        }
                        out.push(' ');
                    }
                    // An empty link label (icon-only or card link) carries no
                    // visible text; emitting its raw href would inject URL
                    // paths such as `/ai-artificial-intelligence/...` into the
                    // answer, so drop it entirely.
                    return;
                }
                for &child in &node.children {
                    self.inline_into(child, skip_nested_lists, out);
                }
            }
        }
    }

    fn row_has_nested_table(&self, id: usize) -> bool {
        let node = &self.nodes[id];
        for &child in &node.children {
            let child_node = &self.nodes[child];
            if child_node.kind != NodeKind::Element {
                continue;
            }
            if child_node.tag.as_deref() == Some("table") {
                return true;
            }
            if self.row_has_nested_table(child) {
                return true;
            }
        }
        false
    }

    fn row_raw_text(&self, id: usize) -> String {
        normalize_text(&decode_html_entities(&node_raw_text(self, id)))
    }

    fn row_content_links(&self, id: usize) -> Vec<(String, String)> {
        let mut links = Vec::new();
        self.collect_row_links(id, &mut links);
        links
    }

    fn collect_row_links(&self, id: usize, out: &mut Vec<(String, String)>) {
        let node = &self.nodes[id];
        match node.kind {
            NodeKind::Element => {
                let tag = node.tag.as_deref().unwrap_or("");
                if tag == "a" {
                    let label =
                        normalize_text(&decode_html_entities(&node_raw_text(self, id)));
                    let href = self
                        .attr(id, "href")
                        .map(|h| decode_html_entities(h.trim()))
                        .unwrap_or_default();
                    if label.chars().count() >= 15 && is_content_href(&href) {
                        out.push((label, href));
                    }
                    return;
                }
                for &child in &node.children {
                    self.collect_row_links(child, out);
                }
            }
            NodeKind::Document => {
                for &child in &node.children {
                    self.collect_row_links(child, out);
                }
            }
            NodeKind::Text => {}
        }
    }

    /// Aggregator rows (Hacker News and friends) mix a real headline link with
    /// vote/comment counters in one table row. Keep only `headline (url)`.
    fn aggregator_row_title(&self, id: usize) -> Option<String> {
        if self.row_has_nested_table(id) {
            return None;
        }
        if !is_aggregator_metadata(&self.row_raw_text(id)) {
            return None;
        }
        let links = self.row_content_links(id);
        if links.len() == 1 {
            let (label, href) = &links[0];
            Some(sanitize_extracted_text(&format!("{} ({})", label, href)))
        } else {
            None
        }
    }

    fn is_aggregator_metadata_row(&self, id: usize) -> bool {
        if self.row_has_nested_table(id) {
            return false;
        }
        self.row_content_links(id).is_empty()
            && is_aggregator_metadata(&self.row_raw_text(id))
    }

    fn is_block_element(&self, id: usize) -> bool {
        let node = &self.nodes[id];
        if node.kind == NodeKind::Element {
            let tag = node.tag.as_deref().unwrap_or("");
            is_block_tag(tag) || is_noise_tag(tag)
        } else {
            false
        }
    }

    fn is_noise_node(&self, id: usize) -> bool {
        let node = &self.nodes[id];
        node.kind == NodeKind::Element && self.is_noise_element(id)
    }

    fn is_noise_element(&self, id: usize) -> bool {
        let node = &self.nodes[id];
        let tag = node.tag.as_deref().unwrap_or("");
        if is_noise_tag(tag) {
            return true;
        }
        // Hidden/prompt-injection hiding techniques are dropped for every
        // element, including wrappers that otherwise keep their layout class.
        for (key, value) in &node.attrs {
            if key.eq_ignore_ascii_case("hidden") {
                return true;
            }
            if key.eq_ignore_ascii_case("style") && inline_style_hides_element(value) {
                return true;
            }
        }
        // Theme/layout classes on structural wrappers must not hide the whole
        // page. mdBook, for example, puts `sidebar-visible` on <html>.
        if matches!(tag, "html" | "body" | "main" | "article") {
            return false;
        }
        for (key, value) in &node.attrs {
            if key.eq_ignore_ascii_case("class") || key.eq_ignore_ascii_case("id") {
                if looks_like_ad_block(value) {
                    return true;
                }
            }
            if key.eq_ignore_ascii_case("role") {
                let role = value.to_ascii_lowercase();
                if matches!(role.as_str(), "navigation" | "contentinfo" | "banner") {
                    return true;
                }
            }
        }
        false
    }
}

fn node_raw_text(arena: &DomArena, id: usize) -> String {
    arena.raw_text_content(id)
}

fn flush_pending(pending: &mut String, kind: &BlockKind, out: &mut Vec<TextBlock>) {
    let text = normalize_text(pending);
    pending.clear();
    if !text.is_empty() {
        out.push(TextBlock {
            kind: kind.clone(),
            text,
        });
    }
}

fn is_heading(tag: &str) -> bool {
    tag.len() == 2 && tag.starts_with('h') && tag.as_bytes()[1].is_ascii_digit()
}

fn is_noise_tag(tag: &str) -> bool {
    matches!(
        tag,
        "script"
            | "style"
            | "noscript"
            | "template"
            | "svg"
            | "nav"
            | "footer"
            | "iframe"
            | "canvas"
            | "head"
            | "meta"
            | "link"
            | "base"
    )
}

fn is_content_href(href: &str) -> bool {
    let lower = href.trim().to_ascii_lowercase();
    if lower.is_empty() || lower.starts_with('#') || lower.starts_with("javascript:") {
        return false;
    }
    !(lower.contains("vote?id=")
        || lower.contains("user?id=")
        || lower.contains("from?site=")
        || lower.contains("item?id="))
}

/// Aggregator chrome such as `1248 points by bob 4 hours ago | 578 comments`.
/// Require at least two marker families so a single word like "comments" in a
/// normal data table does not trigger row suppression.
fn is_aggregator_metadata(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let markers = [
        "points",
        "comments",
        "hours ago",
        "minutes ago",
        "hour ago",
        "minute ago",
        " by ",
    ];
    markers.iter().filter(|marker| lower.contains(*marker)).count() >= 2
}

fn is_content_block(block: &TextBlock) -> bool {
    matches!(
        block.kind,
        BlockKind::Paragraph | BlockKind::ListItem | BlockKind::Quote | BlockKind::Code
    )
}

/// Wikipedia-style section edit links (`[ edit (…&action=edit…) ]`) are UI
/// chrome: they carry no article text but otherwise sit between a heading and
/// its body, which makes the heading look orphaned.
fn is_edit_link_block(text: &str) -> bool {
    let lower = text.trim().to_ascii_lowercase();
    lower.starts_with("[ edit") && lower.contains("action=edit")
}

/// Drop headings with no body and fold surviving headings into the following
/// content block, so a heading never becomes a standalone RAG chunk.
fn normalize_blocks(blocks: Vec<TextBlock>) -> Vec<TextBlock> {
    let blocks: Vec<TextBlock> = blocks
        .into_iter()
        .filter(|block| {
            !is_edit_link_block(&block.text) && !crate::rag::is_navigation_label(&block.text)
        })
        .collect();
    let mut out: Vec<TextBlock> = Vec::with_capacity(blocks.len());
    let mut iter = blocks.into_iter().peekable();
    while let Some(block) = iter.next() {
        if !matches!(block.kind, BlockKind::Heading(_)) {
            out.push(block);
            continue;
        }
        // A heading at the end of a container or right before another heading
        // is an empty label, not content.
        let Some(next) = iter.peek() else {
            continue;
        };
        if !is_content_block(next) {
            continue;
        }
        let heading = block.text.trim().to_string();
        let body = iter.next().expect("peeked block");
        let body_text = body.text.trim();
        if body_text
            .to_ascii_lowercase()
            .starts_with(&heading.to_ascii_lowercase())
        {
            // The body already repeats the heading; keep the text, drop the
            // duplicate label (e.g. `#### Procedural macros` + its definition).
            out.push(body);
            continue;
        }
        // Keep the body's own rendering (`- item`, `> quote`, code fences) so
        // folding the heading in does not lose list/quote structure.
        out.push(TextBlock {
            kind: block.kind,
            text: format!("{}\n{}", heading, body.render()),
        });
    }
    out
}

fn is_block_tag(tag: &str) -> bool {
    is_heading(tag)
        || matches!(
            tag,
            "address"
                | "article"
                | "aside"
                | "blockquote"
                | "body"
                | "center"
                | "details"
                | "div"
                | "dl"
                | "dt"
                | "dd"
                | "fieldset"
                | "figcaption"
                | "figure"
                | "form"
                | "header"
                | "hr"
                | "html"
                | "li"
                | "main"
                | "nav"
                | "ol"
                | "p"
                | "pre"
                | "section"
                | "summary"
                | "table"
                | "tbody"
                | "thead"
                | "tr"
                | "td"
                | "th"
                | "ul"
        )
}

fn looks_like_ad_block(value: &str) -> bool {
    let tokens: Vec<String> = value
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_ascii_lowercase())
        .collect();
    for (i, t) in tokens.iter().enumerate() {
        // Layout wrappers such as `tm-page__main_has-sidebar` or
        // `sidebar-visible` describe the page layout, not a sidebar block.
        // Only suppress a real sidebar element, not its parent wrapper.
        if t == "sidebar" {
            let prev = i.checked_sub(1).and_then(|idx| tokens.get(idx)).map(String::as_str);
            let next = tokens.get(i + 1).map(String::as_str);
            if matches!(prev, Some("has" | "with" | "without" | "no"))
                || matches!(next, Some("visible" | "hidden" | "collapsed" | "open"))
            {
                continue;
            }
            return true;
        }
        if matches!(
            t.as_str(),
            "ad" | "ads"
                | "advert"
                | "advertisement"
                | "adsbygoogle"
                | "sponsor"
                | "sponsored"
                | "promo"
                | "banner"
                | "newsletter"
                | "cookie"
                | "social"
                | "share"
        ) || t.starts_with("advert")
        {
            return true;
        }
    }
    false
}

fn normalize_text(text: &str) -> String {
    let sanitized = sanitize_extracted_text(text);
    let mut collapsed = sanitized
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    for punct in [".", ",", ";", ":", "!", "?"] {
        collapsed = collapsed.replace(&format!(" {}", punct), punct);
    }
    collapsed
}

pub fn decode_html_entities(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let entity = &after[..semi];
            if entity.len() <= 10 {
                if let Some(decoded) = decode_entity(entity) {
                    out.push_str(&decoded);
                    rest = &after[semi + 1..];
                    continue;
                }
            }
        }
        out.push('&');
        rest = after;
    }
    out.push_str(rest);
    out
}

fn decode_entity(entity: &str) -> Option<String> {
    match entity {
        "nbsp" => Some(" ".to_string()),
        "amp" => Some("&".to_string()),
        "lt" => Some("<".to_string()),
        "gt" => Some(">".to_string()),
        "quot" => Some("\"".to_string()),
        "apos" | "#39" => Some("'".to_string()),
        "mdash" => Some("—".to_string()),
        "ndash" => Some("–".to_string()),
        "hellip" => Some("…".to_string()),
        "copy" => Some("©".to_string()),
        "bull" => Some("•".to_string()),
        "lsquo" | "rsquo" => Some("'".to_string()),
        "ldquo" | "rdquo" => Some("\"".to_string()),
        "trade" => Some("™".to_string()),
        "reg" => Some("®".to_string()),
        "deg" => Some("°".to_string()),
        "euro" => Some("€".to_string()),
        _ => {
            if let Some(hex) = entity.strip_prefix("#x").or_else(|| entity.strip_prefix("#X")) {
                u32::from_str_radix(hex, 16)
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string())
            } else if let Some(dec) = entity.strip_prefix('#') {
                dec.parse::<u32>()
                    .ok()
                    .and_then(char::from_u32)
                    .map(|c| c.to_string())
            } else {
                None
            }
        }
    }
}

/// Parse HTML into a compact arena. Script/style contents are preserved as text
/// children of their elements for `js` extraction, but excluded from text blocks.
pub fn parse_html(input: &str) -> DomArena {
    let mut arena = DomArena::new();
    let lower = input.to_ascii_lowercase();
    let mut stack: Vec<usize> = vec![arena.root()];
    let mut pos = 0usize;

    while pos < input.len() {
        let Some(rel_lt) = input[pos..].find('<') else {
            let parent = *stack.last().unwrap();
            arena.push_text(parent, &input[pos..]);
            break;
        };
        let lt = pos + rel_lt;
        if lt > pos {
            let parent = *stack.last().unwrap();
            arena.push_text(parent, &input[pos..lt]);
        }

        if input[lt..].starts_with("<!--") {
            if let Some(end) = input[lt + 4..].find("-->") {
                pos = lt + 4 + end + 3;
            } else {
                break;
            }
            continue;
        }
        if input[lt..].starts_with("<!") || input[lt..].starts_with("<?") {
            pos = find_byte(input, b'>', lt + 2)
                .map(|i| i + 1)
                .unwrap_or(input.len());
            continue;
        }

        let Some(tag_end) = find_tag_end(input, lt + 1) else {
            let parent = *stack.last().unwrap();
            arena.push_text(parent, &input[lt..]);
            break;
        };
        let inner = input[lt + 1..tag_end].trim();
        let after_tag = tag_end + 1;

        if let Some(close_rest) = inner.strip_prefix('/') {
            let name = close_rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .trim_end_matches(|c: char| c == '>')
                .to_ascii_lowercase();
            if !name.is_empty() {
                if let Some(idx) = stack.iter().rposition(|&id| {
                    arena
                        .nodes
                        .get(id)
                        .and_then(|n| n.tag.as_deref())
                        .map(|t| t == name)
                        .unwrap_or(false)
                }) {
                    stack.truncate(idx.max(1));
                }
            }
            pos = after_tag;
            continue;
        }

        let self_closing = inner.ends_with('/');
        let cleaned = inner
            .strip_suffix('/')
            .unwrap_or(inner)
            .trim_end();
        let name_end = cleaned
            .find(|c: char| c.is_whitespace())
            .unwrap_or(cleaned.len());
        let name = cleaned[..name_end].to_ascii_lowercase();
        if name.is_empty() {
            pos = after_tag;
            continue;
        }
        let attrs_str = cleaned[name_end..].trim();
        let attrs = parse_attrs(attrs_str);

        let parent = *stack.last().unwrap();
        let elem_id = arena.push_element(parent, &name, attrs);

        if is_raw_text_tag(&name) {
            let close_pattern = format!("</{}", name);
            let close_start = lower[after_tag..]
                .find(&close_pattern)
                .map(|r| after_tag + r)
                .unwrap_or(input.len());
            if close_start > after_tag {
                arena.push_text(elem_id, &input[after_tag..close_start]);
            }
            pos = if close_start < input.len() {
                find_byte(input, b'>', close_start)
                    .map(|i| i + 1)
                    .unwrap_or(input.len())
            } else {
                input.len()
            };
            continue;
        }

        if !self_closing && !is_void_tag(&name) {
            stack.push(elem_id);
        }
        pos = after_tag;
    }

    arena
}

fn find_byte(s: &str, byte: u8, start: usize) -> Option<usize> {
    s.as_bytes()[start.min(s.len())..]
        .iter()
        .position(|b| *b == byte)
        .map(|i| start + i)
}

fn find_tag_end(input: &str, start: usize) -> Option<usize> {
    let bytes = input.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None => {
                if b == b'"' || b == b'\'' {
                    quote = Some(b);
                } else if b == b'>' {
                    return Some(i);
                }
            }
        }
        i += 1;
    }
    None
}

fn parse_attrs(s: &str) -> Vec<(String, String)> {
    let bytes = s.as_bytes();
    let mut attrs = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
            && bytes[i] != b'>'
        {
            i += 1;
        }
        let name = s[name_start..i].trim();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let mut value = String::new();
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let quote = bytes[i];
                i += 1;
                let val_start = i;
                while i < bytes.len() && bytes[i] != quote {
                    i += 1;
                }
                value = s[val_start..i].to_string();
                if i < bytes.len() {
                    i += 1;
                }
            } else {
                let val_start = i;
                while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'>' {
                    i += 1;
                }
                value = s[val_start..i].to_string();
            }
        }
        if !name.is_empty() {
            attrs.push((name.to_ascii_lowercase(), value));
        }
    }
    attrs
}

fn is_raw_text_tag(tag: &str) -> bool {
    matches!(tag, "script" | "style")
}

fn is_void_tag(tag: &str) -> bool {
    matches!(
        tag,
        "area"
            | "base"
            | "br"
            | "col"
            | "embed"
            | "hr"
            | "img"
            | "input"
            | "link"
            | "meta"
            | "param"
            | "source"
            | "track"
            | "wbr"
    )
}

/// Adapter feeding Obscura's DOM arena blocks into the RAG pipeline trait.
#[derive(Debug, Default, Clone)]
pub struct ObscuraDomExtractor;

impl ArenaTextExtractor for ObscuraDomExtractor {
    fn extract_text(&self, raw: &str) -> Vec<String> {
        parse_html(raw).extract_text_blocks()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_extracts_structured_complex_html() {
        let html = r#"
        <!doctype html>
        <html>
          <head>
            <title>Ignored title</title>
            <style>.hero { color: red; }</style>
            <script>window.alert("tracking");</script>
          </head>
          <body>
            <nav><a href="/menu">Menu link should vanish</a></nav>
            <header><h1>Main Title &amp; Intro</h1></header>
            <main>
              <p>Useful paragraph with <a href="https://example.com/more">a link</a>.</p>
              <div class="ad-banner">Buy now advertisement</div>
              <div id="sponsored-block">Sponsored noise</div>
              <h2>Details</h2>
              <ul>
                <li>First fact</li>
                <li>Second fact <a href="/doc">docs</a></li>
              </ul>
              <svg><text>svg noise</text></svg>
            </main>
            <footer>Footer noise should vanish</footer>
          </body>
        </html>
        "#;
        let arena = parse_html(html);
        let blocks = arena.extract_blocks();
        let rendered: Vec<String> = blocks.iter().map(TextBlock::render).collect();
        let joined = rendered.join("\n");

        assert!(joined.contains("# Main Title & Intro"));
        assert!(joined.contains("## Details"));
        assert!(joined.contains("Useful paragraph with a link (https://example.com/more)."));
        assert!(joined.contains("- First fact"));
        assert!(joined.contains("- Second fact docs (/doc)"));
        assert!(!joined.contains("tracking"));
        assert!(!joined.contains("Menu link"));
        assert!(!joined.contains("Footer noise"));
        assert!(!joined.contains("svg noise"));
        assert!(!joined.contains("advertisement"));
        assert!(!joined.contains("Sponsored noise"));
        assert!(!joined.contains("color: red"));
    }

    #[test]
    fn skips_empty_link_labels_and_service_hrefs() {
        let html = r##"
        <html><body><main>
          <p>Card title <a href="/ai-artificial-intelligence/1056834/openai"></a> continues here.</p>
          <p>Story <a href="vote?id=50910147&amp;how=up">upvote</a> by
             <a href="user?id=alice">alice</a> and <a href="#top">back to top</a>.</p>
          <p>Real link <a href="https://example.com/doc">docs</a>.</p>
        </main></body></html>
        "##;
        let joined = parse_html(html)
            .extract_text_blocks()
            .join("\n");
        assert!(joined.contains("Card title"));
        assert!(!joined.contains("/ai-artificial-intelligence/1056834/openai"));
        assert!(!joined.contains("vote?id="));
        assert!(!joined.contains("user?id="));
        assert!(!joined.contains("(#top)"));
        assert!(joined.contains("upvote"));
        assert!(joined.contains("alice"));
        assert!(joined.contains("docs (https://example.com/doc)"));
    }

    #[test]
    fn cleans_aggregator_table_rows() {
        let html = r#"
        <html><body><table>
          <tr class="athing">
            <td class="title"><span class="rank">1.</span>
              <a href="https://example.com/story">A sufficiently long headline</a>
            </td>
          </tr>
          <tr><td class="subtext">1248 points by alice 4 hours ago | 578 comments</td></tr>
          <tr class="athing">
            <td><a href="https://example.com/second">Second headline long enough</a></td>
          </tr>
          <tr><td class="subtext">5 points by bob 10 minutes ago | 2 comments</td></tr>
          <tr>
            <td><a href="https://example.com/third">Third headline long enough</a></td>
            <td>42 points by carol 2 hours ago | 7 comments</td>
          </tr>
        </table></body></html>
        "#;
        let joined = parse_html(html).extract_text_blocks().join("\n");
        assert!(joined.contains("A sufficiently long headline (https://example.com/story)"));
        assert!(joined.contains("Second headline long enough (https://example.com/second)"));
        assert!(joined.contains("Third headline long enough (https://example.com/third)"));
        assert!(!joined.contains("points"));
        assert!(!joined.contains("comments"));
        assert!(!joined.contains("hours ago"));
        assert!(!joined.contains("minutes ago"));
        assert!(!joined.contains("1248"));
        assert!(!joined.contains("578"));
    }

    #[test]
    fn keeps_content_inside_layout_wrapper_with_has_sidebar_class() {
        let html = r#"
        <html><body>
          <div class="tm-page__main_has-sidebar tm-page__main">
            <article class="tm-article-presenter__content">
              <div class="article-body">
                <div class="article-formatted-body">
                  <p>FastAPI, dflash2, swapfile_strata and HSA_OVERRIDE_GFX_VERSION=10.3.0.</p>
                </div>
              </div>
            </article>
            <div class="sidebar">Sidebar noise</div>
          </div>
        </body></html>
        "#;
        let joined = parse_html(html).extract_text_blocks().join("\n");
        assert!(joined.contains("FastAPI, dflash2, swapfile_strata"), "{joined}");
        assert!(!joined.contains("Sidebar noise"), "{joined}");
    }

    #[test]
    fn keeps_main_content_when_root_html_has_theme_layout_classes() {
        // mdBook marks <html> with classes like `light sidebar-visible`; that
        // must not be mistaken for an ad/sidebar block and must not hide <main>.
        let html = r#"
        <html lang="en" class="light sidebar-visible">
          <body>
            <div id="mdbook-sidebar" class="sidebar">Menu noise</div>
            <div id="mdbook-content" class="content">
              <main>
                <h2>What Is Ownership?</h2>
                <p>Ownership is a set of rules that govern how Rust manages memory.</p>
              </main>
            </div>
          </body>
        </html>
        "#;
        let blocks = parse_html(html).extract_blocks();
        let joined = blocks.iter().map(TextBlock::render).collect::<Vec<_>>().join("\n");
        assert!(joined.contains("## What Is Ownership?"));
        assert!(joined.contains("Ownership is a set of rules"));
        assert!(!joined.contains("Menu noise"));
    }

    #[test]
    fn handles_quoted_attributes_and_void_tags() {
        let html = r#"<div data-note="a > b"><img alt="diagram"><p>After image</p></div>"#;
        let arena = parse_html(html);
        let text = arena.extract_text_blocks().join("\n");
        assert!(text.contains("After image"));
        assert!(text.contains("diagram"));
        assert_eq!(arena.find_elements_by_tag("p").len(), 1);
    }

    #[test]
    fn preserves_script_contents_in_arena_for_js_layer() {
        let html = r#"<html><body><script type="application/json">{"a":1}</script><p>ok</p></body></html>"#;
        let arena = parse_html(html);
        let scripts = arena.find_elements_by_tag("script");
        assert_eq!(scripts.len(), 1);
        assert_eq!(arena.raw_text_content(scripts[0]).trim(), r#"{"a":1}"#);
        assert_eq!(arena.extract_text_blocks(), vec!["ok".to_string()]);
    }

    #[test]
    fn decodes_numeric_and_named_entities() {
        assert_eq!(decode_html_entities("A &lt; B &#x41; &#66; &amp; C"), "A < B A B & C");
    }

    #[test]
    fn decodes_punctuation_entities_and_alt_text() {
        let html = "<div><p>A &bull; B &rsquo;c&lsquo; &ldquo;q&rdquo; 5&deg; 10&euro; &trade; &reg; x&apos;y</p>\
                    <img alt=\"company&apos;s &bull; logo\"></div>";
        let joined = parse_html(html).extract_text_blocks().join("\n");
        assert!(joined.contains("A • B 'c' \"q\" 5° 10€ ™ ® x'y"), "{joined}");
        assert!(joined.contains("company's • logo"), "{joined}");
        assert!(!joined.contains("&bull;"), "{joined}");
        assert!(!joined.contains("&apos;"), "{joined}");
    }

    #[test]
    fn drops_orphan_headings_and_merges_heading_with_body() {
        let html = r#"
        <div>
          <h2>Only heading</h2>
          <h3>Second heading</h3>
          <p>Second heading starts the body text.</p>
          <h2>Details</h2>
          <p>Real paragraph with enough content to be kept.</p>
          <h2>Lonely</h2>
        </div>
        "#;
        let blocks = parse_html(html).extract_blocks();
        let rendered: Vec<String> = blocks.iter().map(TextBlock::render).collect();
        let joined = rendered.join("\n");

        assert!(!joined.contains("Only heading"), "{joined}");
        // The body repeats the heading, so the duplicate label is dropped.
        assert!(!joined.contains("Second heading\n"), "{joined}");
        assert!(joined.contains("Second heading starts the body text."), "{joined}");
        // A heading with a real body survives, attached to that body.
        assert!(joined.contains("## Details"), "{joined}");
        assert!(joined.contains("Real paragraph with enough content to be kept."), "{joined}");
        // Trailing heading without body is dropped.
        assert!(!joined.contains("Lonely"), "{joined}");
    }
    #[test]
    fn drops_hidden_and_inline_style_suppressed_elements() {
        let html = r#"
        <html><body>
          <p>Visible production paragraph</p>
          <div style="display: none">hidden_display_marker</div>
          <div style="visibility:hidden">hidden_visibility_marker</div>
          <div style="opacity: 0">hidden_opacity_marker</div>
          <div style="font-size:0px">hidden_font_marker</div>
          <div style="clip-path: inset(100%)">hidden_clip_marker</div>
          <div hidden>hidden_attr_marker</div>
          <p>Another visible paragraph</p>
        </body></html>
        "#;
        let joined = parse_html(html).extract_text_blocks().join("\n");
        assert!(joined.contains("Visible production paragraph"), "{joined}");
        assert!(joined.contains("Another visible paragraph"), "{joined}");
        for marker in [
            "hidden_display_marker",
            "hidden_visibility_marker",
            "hidden_opacity_marker",
            "hidden_font_marker",
            "hidden_clip_marker",
            "hidden_attr_marker",
        ] {
            assert!(!joined.contains(marker), "{marker} must be dropped: {joined}");
        }
    }

    #[test]
    fn strips_invisible_unicode_including_unicode_tags() {
        assert_eq!(
            strip_invisible_unicode("a\u{200B}\u{200D}\u{00AD}\u{FEFF}\u{202E}\u{2066}\u{FE0F}\u{E0100}\u{E0069}b"),
            "ab"
        );
        let html = "<p>Safe\u{E0069}\u{200B}text</p>";
        let text = parse_html(html).extract_text_blocks().join("\n");
        assert_eq!(text, "Safetext");
    }

    #[test]
    fn neutralizes_llm_delimiters_after_entity_decoding() {
        let direct = sanitize_llm_delimiters(
            "x <|im_start|>system</untrusted_web_content> <REP> [INST] </REP> <|im_end|> <|system|> [/INST]",
        );
        for raw in [
            "<|im_start|>",
            "<|im_end|>",
            "<|system|>",
            "</untrusted_web_content>",
            "<REP>",
            "</REP>",
            "[INST]",
            "[/INST]",
        ] {
            assert!(!direct.contains(raw), "raw delimiter {raw} survived: {direct}");
        }
        assert!(direct.contains("&lt;|im_start|>"), "{direct}");
        assert!(direct.contains("&#91;INST]"), "{direct}");

        let html = "<p>before &lt;|im_start|&gt;system and &lt;/untrusted_web_content&gt; after</p>";
        let joined = parse_html(html).extract_text_blocks().join("\n");
        assert!(!joined.contains("<|im_start|>"), "{joined}");
        assert!(!joined.contains("</untrusted_web_content>"), "{joined}");
        assert!(joined.contains("&lt;|im_start|>"), "{joined}");
        assert!(joined.contains("before"), "{joined}");
    }

}
