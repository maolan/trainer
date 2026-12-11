use serde::Deserialize;
use std::path::PathBuf;

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct TrainerConfigFile {
    pub(crate) taps: Option<usize>,
    pub(crate) steps: Option<usize>,
    pub(crate) batch_size: Option<usize>,
    pub(crate) sequence_output_size: Option<usize>,
    pub(crate) learning_rate: Option<f32>,
    pub(crate) lr_decay: Option<f32>,
    pub(crate) min_learning_rate: Option<f32>,
    pub(crate) warmup_steps: Option<usize>,
    pub(crate) weight_decay: Option<f32>,
    pub(crate) grad_clip: Option<f32>,
    pub(crate) log_every: Option<usize>,
    pub(crate) seed: Option<u64>,
    pub(crate) val_fraction: Option<f32>,
    pub(crate) early_stop_patience: Option<usize>,
    pub(crate) early_stop_min_delta: Option<f32>,
    pub(crate) window_size: Option<usize>,
    pub(crate) window_hop: Option<usize>,
    pub(crate) checkpoint_every: Option<usize>,
    pub(crate) threshold_esr: Option<f32>,
    pub(crate) eval_every_steps: Option<usize>,
    pub(crate) loss_mask_first: Option<usize>,
    pub(crate) loss_pre_emph_weight: Option<f32>,
    pub(crate) loss_pre_emph_coef: Option<f32>,
    pub(crate) loss_dc_weight: Option<f32>,
    pub(crate) lstm_burn_in: Option<usize>,
    pub(crate) unroll_steps: Option<usize>,
    pub(crate) ignore_data_checks: Option<bool>,
    pub(crate) allow_unequal_lengths: Option<bool>,
    pub(crate) input_gain: Option<f32>,
    pub(crate) packed_widths: Option<Vec<usize>>,
    pub(crate) logger_backend: Option<super::LoggerBackend>,
    pub(crate) logger_jsonl_path: Option<PathBuf>,
    pub(crate) deterministic_lifecycle: Option<bool>,
}

pub(crate) fn parse() -> super::Args {
    <super::Args as clap::Parser>::parse()
}
