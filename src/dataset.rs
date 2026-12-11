use anyhow::Result;

use super::{Args, SplitPair, load_pairs, split_pairs};

/// Loads, validates, aligns, splits, and normalizes all training pairs.
///
/// The low-level WAV and version-specific routines stay private to the
/// trainer while this module owns the dataset pipeline boundary used by main.
pub(crate) fn load_and_split(args: &Args) -> Result<Vec<SplitPair>> {
    let pairs = load_pairs(args)?;
    split_pairs(pairs, args)
}
