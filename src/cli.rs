use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum Device {
    Vulkan,
    Cpu,
}
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum Architecture {
    Linear,
    ConvNet,
    Lstm,
    Wavenet,
}
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum LossKind {
    Mse,
    Esr,
}
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum LrSchedule {
    Constant,
    Cosine,
    Exponential,
}
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum OptimizerKind {
    Sgd,
    Adam,
}
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum CalibrationMode {
    None,
    Rms,
    RmsDcBlock,
}
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(crate) enum A2Architecture {
    Standard,
    Lite,
    Feather,
    Nano,
}
#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum, Serialize, Deserialize)]
pub(crate) enum LoggerBackend {
    Console,
    Jsonl,
    Both,
}

#[derive(Parser, Debug)]
#[command(name = "trainer", about = "Rust NAM trainer from WAV pair(s) to .nam")]
pub(crate) struct Args {
    #[arg(long)]
    pub(crate) input_wav: Option<PathBuf>,
    #[arg(long)]
    pub(crate) output_wav: Option<PathBuf>,
    #[arg(long)]
    pub(crate) pairs_manifest: Option<PathBuf>,
    #[arg(long)]
    pub(crate) trainer_config: Option<PathBuf>,
    #[arg(long)]
    pub(crate) output_nam: PathBuf,
    #[arg(long, value_enum, default_value_t = Architecture::Linear)]
    pub(crate) architecture: Architecture,
    #[arg(long, value_enum, default_value_t = Device::Vulkan)]
    pub(crate) device: Device,
    #[arg(long, value_enum, default_value_t = LossKind::Mse)]
    pub(crate) loss: LossKind,
    #[arg(long, value_enum, default_value_t = LrSchedule::Constant)]
    pub(crate) lr_schedule: LrSchedule,
    #[arg(long, value_enum, default_value_t = OptimizerKind::Sgd)]
    pub(crate) optimizer: OptimizerKind,
    #[arg(long, default_value_t = 256)]
    pub(crate) taps: usize,
    #[arg(long, default_value_t = 100_000)]
    pub(crate) steps: usize,
    #[arg(long, default_value_t = 256)]
    pub(crate) batch_size: usize,
    #[arg(long, default_value_t = 1)]
    pub(crate) sequence_output_size: usize,
    #[arg(long, default_value_t = 0.0005)]
    pub(crate) learning_rate: f32,
    #[arg(long, default_value_t = 0.0)]
    pub(crate) min_learning_rate: f32,
    #[arg(long, default_value_t = 0.007)]
    pub(crate) lr_decay: f32,
    #[arg(long, default_value_t = 0)]
    pub(crate) warmup_steps: usize,
    #[arg(long, default_value_t = 0.0)]
    pub(crate) weight_decay: f32,
    #[arg(long, default_value_t = 0.0)]
    pub(crate) momentum: f32,
    #[arg(long, default_value_t = 0.0)]
    pub(crate) grad_clip: f32,
    #[arg(long, default_value_t = 10_000)]
    pub(crate) log_every: usize,
    #[arg(long, default_value_t = 42)]
    pub(crate) seed: u64,
    #[arg(long, default_value_t = 0.1)]
    pub(crate) val_fraction: f32,
    #[arg(long, default_value_t = 0)]
    pub(crate) window_size: usize,
    #[arg(long, default_value_t = 0)]
    pub(crate) window_hop: usize,
    #[arg(long, default_value_t = 8)]
    pub(crate) early_stop_patience: usize,
    #[arg(long, default_value_t = 1.0e-6)]
    pub(crate) early_stop_min_delta: f32,
    #[arg(long)]
    pub(crate) threshold_esr: Option<f32>,
    #[arg(long, default_value_t = 0)]
    pub(crate) eval_every_steps: usize,
    #[arg(long)]
    pub(crate) epoch: Option<usize>,
    #[arg(long, default_value_t = 1)]
    pub(crate) convnet_blocks: usize,
    #[arg(long, default_value_t = 1)]
    pub(crate) convnet_channels: usize,
    #[arg(long, default_value_t = 1)]
    pub(crate) convnet_groups: usize,
    #[arg(long, default_value_t = false)]
    pub(crate) convnet_batchnorm: bool,
    #[arg(long, default_value_t = false)]
    pub(crate) convnet_tanh: bool,
    #[arg(long, default_value_t = 16)]
    pub(crate) lstm_hidden: usize,
    #[arg(long, default_value_t = 1)]
    pub(crate) lstm_layers: usize,
    #[arg(long, default_value_t = 16)]
    pub(crate) unroll_steps: usize,
    #[arg(long, default_value_t = 0)]
    pub(crate) lstm_burn_in: usize,
    #[arg(long)]
    pub(crate) checkpoint_path: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    pub(crate) checkpoint_every: usize,
    #[arg(long, default_value_t = false)]
    pub(crate) resume_checkpoint: bool,
    #[arg(long)]
    pub(crate) input_level_dbu: Option<f32>,
    #[arg(long)]
    pub(crate) output_level_dbu: Option<f32>,
    #[arg(long)]
    pub(crate) loudness: Option<f32>,
    #[arg(long, default_value_t = 0.0)]
    pub(crate) input_gain: f32,
    #[arg(long, default_value_t = false)]
    pub(crate) run_calibration: bool,
    #[arg(long, value_enum, default_value_t = CalibrationMode::RmsDcBlock)]
    pub(crate) calibration_mode: CalibrationMode,
    #[arg(long, default_value_t = 0.15)]
    pub(crate) calibration_target_rms: f32,
    #[arg(long, default_value_t = false)]
    pub(crate) detect_input_version: bool,
    #[arg(long, default_value_t = false)]
    pub(crate) a2_mode: bool,
    #[arg(long, value_enum, default_value_t = A2Architecture::Standard)]
    pub(crate) a2_architecture: A2Architecture,
    #[arg(long, default_value_t = false)]
    pub(crate) a2_strict: bool,
    #[arg(long)]
    pub(crate) user_latency: Option<usize>,
    #[arg(long, default_value_t = 18.0)]
    pub(crate) a2_min_snr_db: f32,
    #[arg(long, default_value_t = 0.02)]
    pub(crate) a2_max_dc_offset: f32,
    #[arg(long, default_value_t = false)]
    pub(crate) ignore_data_checks: bool,
    #[arg(long, default_value_t = true)]
    pub(crate) allow_unequal_lengths: bool,
    #[arg(long, default_value_t = 0)]
    pub(crate) loss_mask_first: usize,
    #[arg(long, default_value_t = 0.0)]
    pub(crate) loss_pre_emph_weight: f32,
    #[arg(long, default_value_t = 0.85)]
    pub(crate) loss_pre_emph_coef: f32,
    #[arg(long, default_value_t = false)]
    pub(crate) fit_mrstft: bool,
    #[arg(long, value_enum, default_value_t = LoggerBackend::Console)]
    pub(crate) logger_backend: LoggerBackend,
    #[arg(long)]
    pub(crate) logger_jsonl_path: Option<PathBuf>,
    #[arg(long, default_value_t = true)]
    pub(crate) deterministic_lifecycle: bool,
}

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
