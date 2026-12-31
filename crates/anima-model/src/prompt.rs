use anyhow::{Result, ensure};
use std::io::Read;
use tokenizers::Tokenizer;

pub struct Tokenizers {
    qwen: Tokenizer,
    t5: Tokenizer,
}
#[derive(Debug)]
pub struct Tokens {
    pub qwen: Vec<u32>,
    pub t5: Vec<u32>,
    pub weights: Vec<f32>,
}

fn segments(s: &str, weight: f32, depth: usize, out: &mut Vec<(String, f32)>) -> Result<()> {
    ensure!(
        depth < 128 && weight.is_finite(),
        "invalid prompt weight or nesting depth"
    );
    let mut level = 0;
    let mut start = 0;
    let plain = |s: &str| (s.replace('\u{1}', "(").replace('\u{2}', ")"), weight);
    for (i, c) in s.char_indices() {
        if c == '(' {
            if level == 0 {
                if i > start {
                    out.push(plain(&s[start..i]));
                }
                start = i;
            }
            level += 1;
        } else if c == ')' && level > 0 {
            level -= 1;
            if level == 0 {
                let inner = &s[start + 1..i];
                let (body, value) = inner
                    .rsplit_once(':')
                    .and_then(|(h, t)| Some((h, t.trim().parse::<f32>().ok()?)))
                    .unwrap_or((inner, weight * 1.1));
                segments(body, value, depth + 1, out)?;
                start = i + 1;
            }
        }
    }
    if start < s.len() {
        out.push(plain(&s[start..]));
    }
    Ok(())
}

impl Tokenizers {
    pub fn new() -> Result<Self> {
        fn unpack(data: &[u8]) -> Result<Tokenizer> {
            let mut json = Vec::new();
            flate2::read::GzDecoder::new(data).read_to_end(&mut json)?;
            Tokenizer::from_bytes(json).map_err(anyhow::Error::from_boxed)
        }
        Ok(Self {
            qwen: unpack(include_bytes!("../assets/qwen.json.gz"))?,
            t5: unpack(include_bytes!("../assets/t5.json.gz"))?,
        })
    }
    pub fn encode(&self, prompt: &str) -> Result<Tokens> {
        let mut parts = vec![];
        segments(
            &prompt.replace("\\(", "\u{1}").replace("\\)", "\u{2}"),
            1.,
            0,
            &mut parts,
        )?;
        let (mut qwen, mut t5, mut weights) = (vec![], vec![], vec![]);
        for (part, w) in parts {
            for (tok, ids) in [(&self.qwen, &mut qwen), (&self.t5, &mut t5)] {
                let enc = tok
                    .encode(part.as_str(), false)
                    .map_err(anyhow::Error::from_boxed)?;
                ids.extend_from_slice(enc.get_ids());
            }
            weights.resize(t5.len(), w);
        }
        if qwen.is_empty() {
            qwen.push(151643);
        }
        t5.push(1);
        weights.push(1.);
        Ok(Tokens { qwen, t5, weights })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn emphasis() -> Result<()> {
        let tok = Tokenizers::new()?;
        let v = tok.encode("")?;
        assert_eq!(v.qwen, [151643]);
        assert_eq!(v.t5, [1]);
        let v = tok.encode("(lake:1.3)")?;
        assert_eq!(v.weights[0], 1.3);
        assert_eq!(v.weights.last(), Some(&1.));
        let v = tok.encode("low quality, blurry, worst quality")?;
        assert_eq!((v.qwen.len(), v.t5.len()), (7, 9));
        Ok(())
    }
}
