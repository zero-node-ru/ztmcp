/// Text chunking configuration for in-memory RAG.
#[derive(Debug, Clone)]
pub struct ChunkConfig {
    pub max_chars: usize,
    pub overlap_chars: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_chars: 800,
            overlap_chars: 120,
        }
    }
}

/// Pure-Rust character-bounded chunker with word-boundary awareness and overlap.
/// Works on UTF-8 text without external tokenizer dependencies.
pub fn chunk_text(text: &str, cfg: &ChunkConfig) -> Vec<String> {
    let max_chars = cfg.max_chars.max(1);
    let overlap = cfg.overlap_chars.min(max_chars.saturating_sub(1));

    let normalized = collapse_whitespace(text);
    if normalized.is_empty() {
        return Vec::new();
    }

    let chars: Vec<char> = normalized.chars().collect();
    if chars.len() <= max_chars {
        return vec![normalized];
    }

    let mut chunks = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let hard_end = (start + max_chars).min(chars.len());
        let mut end = hard_end;

        // Prefer a whitespace boundary if it doesn't cut off too much content.
        if end < chars.len() {
            let min_end = start + (max_chars * 3 / 4);
            if let Some(ws) = chars[start..end]
                .iter()
                .rposition(|c| c.is_whitespace())
                .map(|i| start + i)
            {
                if ws >= min_end {
                    end = ws;
                }
            }
        }

        let chunk: String = chars[start..end].iter().collect();
        let trimmed = chunk.trim();
        if !trimmed.is_empty() {
            chunks.push(trimmed.to_string());
        }

        if end >= chars.len() {
            break;
        }
        let next_start = end.saturating_sub(overlap);
        start = if next_start <= start { end } else { next_start };
    }
    chunks
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_text_is_single_chunk() {
        let cfg = ChunkConfig { max_chars: 100, overlap_chars: 10 };
        assert_eq!(chunk_text("  hello   world ", &cfg), vec!["hello world"]);
    }

    #[test]
    fn long_text_splits_with_overlap_and_preserves_words() {
        let text = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu";
        let cfg = ChunkConfig { max_chars: 28, overlap_chars: 8 };
        let chunks = chunk_text(text, &cfg);
        assert!(chunks.len() > 1);
        for chunk in &chunks {
            assert!(chunk.chars().count() <= cfg.max_chars);
        }
        assert!(chunks[0].starts_with("alpha beta"));
        assert!(chunks.last().unwrap().contains("mu"));
    }

    #[test]
    fn empty_text_yields_no_chunks() {
        let cfg = ChunkConfig::default();
        assert!(chunk_text(" \n\t ", &cfg).is_empty());
    }
}
