//! Rust reader for Nemotron's `<x_…><y_…>…<class_…>` serialization.

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Block {
    pub class: String,
    pub bbox: [f32; 4],
    pub bbox_pixels: [u32; 4],
    pub text: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Document {
    pub image_size: [u32; 2],
    pub markdown: String,
    pub blocks: Vec<Block>,
    pub warnings: Vec<String>,
}

pub fn parse_raw(raw: &str, image_size: [u32; 2]) -> Document {
    static BLOCK: OnceLock<Regex> = OnceLock::new();
    let pattern = BLOCK.get_or_init(|| {
        Regex::new(r"(?s)<x_([-+0-9.eE]+)><y_([-+0-9.eE]+)>(.*?)<x_([-+0-9.eE]+)><y_([-+0-9.eE]+)><class_([A-Za-z][A-Za-z0-9_-]*)>")
            .expect("constant Nemotron output regex is valid")
    });
    let mut blocks = Vec::new();
    let mut warnings = Vec::new();
    for captures in pattern.captures_iter(raw) {
        let coords = (|| {
            Some([
                captures.get(1)?.as_str().parse::<f32>().ok()?,
                captures.get(2)?.as_str().parse::<f32>().ok()?,
                captures.get(4)?.as_str().parse::<f32>().ok()?,
                captures.get(5)?.as_str().parse::<f32>().ok()?,
            ])
        })();
        let Some(bbox) = coords else {
            warnings.push("ignored a block with an invalid coordinate".into());
            continue;
        };
        if !bbox.iter().all(|value| value.is_finite()) {
            warnings.push("ignored a block with a non-finite coordinate".into());
            continue;
        }
        let text = captures
            .get(3)
            .map(|value| value.as_str())
            .unwrap_or("")
            .trim()
            .to_owned();
        let class = captures
            .get(6)
            .map(|value| value.as_str())
            .unwrap_or("")
            .to_owned();
        let bbox_pixels = [
            scale(bbox[0], image_size[0]),
            scale(bbox[1], image_size[1]),
            scale(bbox[2], image_size[0]),
            scale(bbox[3], image_size[1]),
        ];
        blocks.push(Block {
            class,
            bbox,
            bbox_pixels,
            text,
        });
    }
    if blocks.is_empty() && !raw.trim().is_empty() {
        warnings.push("no coordinate/class blocks were recognized; raw output is preserved".into());
    }
    let markdown = blocks
        .iter()
        .filter(|block| !block.text.is_empty())
        .map(|block| block.text.as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    Document {
        image_size,
        markdown,
        blocks,
        warnings,
    }
}

fn scale(value: f32, extent: u32) -> u32 {
    (value.clamp(0.0, 1.0) * extent as f32).round() as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_coordinate_blocks_and_preserves_text() {
        let fixture = include_str!("parser/fixtures/parse-output.txt");
        let document = parse_raw(fixture, [1000, 500]);
        assert_eq!(document.blocks.len(), 2);
        assert_eq!(document.blocks[0].class, "Title");
        assert_eq!(document.blocks[0].bbox_pixels, [50, 25, 400, 100]);
        assert_eq!(document.blocks[0].text, "Quarterly report");
        assert!(document.markdown.contains("Q1 | 120"));
        assert!(document.warnings.is_empty());
    }

    #[test]
    fn keeps_unrecognized_raw_output_visible() {
        let document = parse_raw("plain text from a malformed result", [20, 10]);
        assert!(document.blocks.is_empty());
        assert_eq!(document.warnings.len(), 1);
    }
}
