//! Independent reference arithmetic switches for replaying legacy FP32
//! activation traces. The CLI reads them only for explicit --vulkan-fast.
use anyhow::{Result, bail};
use std::str::FromStr;

/// Opt-in changes to the legacy fast path, independent of Auto and Precise.
/// Square and rectangular refer to query/key lengths, not attention roles.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LegacyAlignment {
    pub text_gemm: bool,
    pub qwen: bool,
    pub adapter: bool,
    pub dit_gemm: bool,
    pub square: bool,
    pub rect: bool,
}

impl FromStr for LegacyAlignment {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        let mut plan = Self::default();
        if matches!(value.trim(), "" | "0" | "off") {
            return Ok(plan);
        }
        for item in value.split(',').map(str::trim) {
            match item {
                "text-gemm" => plan.text_gemm = true,
                "qwen" => plan.qwen = true,
                "adapter" => plan.adapter = true,
                "dit" => plan.dit_gemm = true,
                "square" => plan.square = true,
                "rect" => plan.rect = true,
                "text" | "all" => {
                    plan.text_gemm = true;
                    plan.qwen = true;
                    plan.adapter = true;
                    if item == "all" {
                        plan.dit_gemm = true;
                        plan.square = true;
                        plan.rect = true;
                    }
                }
                _ => bail!(
                    "invalid ANIMA_VK_LEGACY_ALIGN entry {item:?}: use 0, all or a comma-separated subset of text (text-gemm,qwen,adapter), dit, square, rect"
                ),
            }
        }
        Ok(plan)
    }
}

impl LegacyAlignment {
    pub(crate) fn sdpa128(self, q: usize, k: usize) -> bool {
        if q == k { self.square } else { self.rect }
    }

    pub(crate) fn attention_label(self) -> Option<&'static str> {
        match (self.square, self.rect) {
            (true, true) => Some("compensated sdpa128 for all DiT attention"),
            (true, false) => Some("compensated sdpa128 for Q=K, FP32 online for Q!=K"),
            (false, true) => Some("compensated sdpa128 for Q!=K, FP32 online for Q=K"),
            (false, false) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_alignment_is_explicit_and_composable() -> Result<()> {
        let parse = str::parse::<LegacyAlignment>;
        let off = LegacyAlignment::default();
        assert_eq!(parse("0")?, off);
        assert_eq!(parse("text")?, parse("text-gemm, qwen, adapter")?);
        assert_eq!(parse("all")?, parse("text,dit,square,rect")?);
        assert!(parse("text,diit").is_err());
        assert!(parse("0,rect").is_err());
        assert!(parse("square,").is_err());
        for (args, square, rect) in [
            ("off", false, false),
            ("text,dit", false, false),
            ("square", true, false),
            ("text,rect", false, true),
            ("all", true, true),
        ] {
            let plan = parse(args)?;
            assert_eq!(plan.sdpa128(768, 768), square);
            assert_eq!(plan.sdpa128(768, 781), rect);
            assert_eq!(plan.sdpa128(768, 512), rect);
            assert_eq!(plan.attention_label().is_some(), square || rect);
        }
        Ok(())
    }
}
