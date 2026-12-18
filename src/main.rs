use anyhow::{Context, Result, bail};
use bytemuck::{Pod, Zeroable, cast_slice};
use clap::{Args as ClapArgs, Parser, ValueEnum};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use wgpu::util::DeviceExt;

mod audio;
mod capture;
mod checkpoint;
mod cli;
mod dataset;
mod losses;
mod models;
pub mod nam_format;
mod optimizers;
mod packed;
pub mod tensor;
mod training;
mod vulkan_wavenet;

use audio::read_wav_mono;
use checkpoint::{
    maybe_load as maybe_load_checkpoint, maybe_save as maybe_save_checkpoint,
    require_architecture as require_checkpoint_architecture,
};
use cli::TrainerConfigFile;
use models::{
    ConvBlock, LinearFirModel, LstmTraceStep, SimpleConvNetModel, SimpleLstmModel,
    SimpleWaveNetModel, WaveNetBlock, WaveNetLayerArray, WaveNetStack,
};
use nam_format::NamFile;
use optimizers::{ADAM_CONFIG, adam_update_scalar, clip, sgd_momentum_update};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum Device {
    Vulkan,
    Cpu,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum Architecture {
    Linear,
    ConvNet,
    Lstm,
    Wavenet,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum LossKind {
    Mse,
    Esr,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum LrSchedule {
    Constant,
    Cosine,
    Exponential,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum OptimizerKind {
    Sgd,
    Adam,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum CalibrationMode {
    None,
    Rms,
    RmsDcBlock,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum A2Architecture {
    Standard,
    Lite,
    Feather,
    Nano,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum, Serialize, Deserialize)]
enum LoggerBackend {
    Console,
    Jsonl,
    Both,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct A2Warnings {
    not_detected: bool,
    disagreement_too_high: bool,
    matches_lookahead: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct A2LatencyCalibration {
    algorithm_version: Option<u32>,
    delays: Vec<isize>,
    safety_factor: Option<usize>,
    recommended: Option<usize>,
    manual: Option<usize>,
    warnings: A2Warnings,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct A2DataChecks {
    version: Option<u32>,
    clipped_input: bool,
    clipped_output: bool,
    dc_offset_input: f32,
    dc_offset_output: f32,
    snr_db: f32,
    replicate_esr: Option<f32>,
    blip_start_esr: Option<f32>,
    blip_end_esr: Option<f32>,
    blip_cross_1_esr: Option<f32>,
    blip_cross_2_esr: Option<f32>,
    passed: bool,
}

#[derive(Parser, Debug)]
#[command(name = "trainer", about = "Rust NAM trainer from WAV pair(s) to .nam")]
struct Args {
    #[command(flatten)]
    capture: capture::Capture,
    #[command(flatten)]
    training: TrainingArgs,
}

impl std::ops::Deref for Args {
    type Target = TrainingArgs;

    fn deref(&self) -> &Self::Target {
        &self.training
    }
}

impl std::ops::DerefMut for Args {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.training
    }
}

#[derive(ClapArgs, Debug)]
struct TrainingArgs {
    #[arg(long)]
    input_wav: Option<PathBuf>,
    #[arg(long)]
    output_wav: Option<PathBuf>,
    #[arg(long)]
    pairs_manifest: Option<PathBuf>,
    #[arg(long)]
    trainer_config: Option<PathBuf>,
    #[arg(long)]
    output_nam: PathBuf,
    #[arg(long, value_enum, default_value_t = Architecture::Linear)]
    architecture: Architecture,
    #[arg(long, value_enum, default_value_t = Device::Vulkan)]
    device: Device,
    #[arg(long, value_enum, default_value_t = LossKind::Mse)]
    loss: LossKind,
    #[arg(long, value_enum, default_value_t = LrSchedule::Constant)]
    lr_schedule: LrSchedule,
    #[arg(long, value_enum, default_value_t = OptimizerKind::Sgd)]
    optimizer: OptimizerKind,

    #[arg(long, default_value_t = 256)]
    taps: usize,
    #[arg(long, default_value_t = 100_000)]
    steps: usize,
    #[arg(long, default_value_t = 256)]
    batch_size: usize,
    #[arg(long, default_value_t = 1)]
    sequence_output_size: usize,
    #[arg(long, default_value_t = 0.0005)]
    learning_rate: f32,
    #[arg(long, default_value_t = 0.0)]
    min_learning_rate: f32,
    #[arg(long, default_value_t = 0.007)]
    lr_decay: f32,
    #[arg(long, default_value_t = 0)]
    warmup_steps: usize,
    #[arg(long, default_value_t = 0.0)]
    weight_decay: f32,
    #[arg(long, default_value_t = 0.0)]
    momentum: f32,
    #[arg(long, default_value_t = 0.0)]
    grad_clip: f32,
    #[arg(long, default_value_t = 10_000)]
    log_every: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long, default_value_t = 0.1)]
    val_fraction: f32,
    #[arg(long, default_value_t = 0)]
    window_size: usize,
    #[arg(long, default_value_t = 0)]
    window_hop: usize,
    #[arg(long, default_value_t = 8)]
    early_stop_patience: usize,
    #[arg(long, default_value_t = 1.0e-6)]
    early_stop_min_delta: f32,
    #[arg(long)]
    threshold_esr: Option<f32>,
    #[arg(long, default_value_t = 0)]
    eval_every_steps: usize,
    #[arg(long)]
    final_eval_only: bool,
    #[arg(long)]
    quiet_batch_log: bool,
    #[command(flatten)]
    advanced: AdvancedArgs,
}

impl std::ops::Deref for TrainingArgs {
    type Target = AdvancedArgs;

    fn deref(&self) -> &Self::Target {
        &self.advanced
    }
}

impl std::ops::DerefMut for TrainingArgs {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.advanced
    }
}

#[derive(ClapArgs, Debug)]
struct AdvancedArgs {
    #[arg(long)]
    epoch: Option<usize>,

    #[arg(long, default_value_t = 1)]
    convnet_blocks: usize,
    #[arg(long, default_value_t = 1)]
    convnet_channels: usize,
    #[arg(long, value_delimiter = ',')]
    packed_widths: Vec<usize>,
    #[arg(long, default_value_t = 1)]
    convnet_groups: usize,
    #[arg(long, default_value_t = false)]
    convnet_batchnorm: bool,
    #[arg(long, default_value_t = false)]
    convnet_tanh: bool,
    #[arg(long, default_value_t = 16)]
    lstm_hidden: usize,
    #[arg(long, default_value_t = 1)]
    lstm_layers: usize,
    #[arg(long, default_value_t = 16)]
    unroll_steps: usize,
    #[arg(long, default_value_t = 0)]
    lstm_burn_in: usize,

    #[arg(long)]
    checkpoint_path: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    checkpoint_every: usize,
    #[arg(long, default_value_t = false)]
    resume_checkpoint: bool,

    #[arg(long)]
    input_level_dbu: Option<f32>,
    #[arg(long)]
    output_level_dbu: Option<f32>,
    #[arg(long)]
    loudness: Option<f32>,
    #[arg(long, default_value_t = 0.0)]
    input_gain: f32,
    #[arg(long, default_value_t = false)]
    run_calibration: bool,
    #[arg(long, value_enum, default_value_t = CalibrationMode::RmsDcBlock)]
    calibration_mode: CalibrationMode,
    #[arg(long, default_value_t = 0.15)]
    calibration_target_rms: f32,
    #[arg(long, default_value_t = false)]
    detect_input_version: bool,
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    a2_mode: bool,
    #[arg(long, value_enum, default_value_t = A2Architecture::Standard)]
    a2_architecture: A2Architecture,
    #[arg(long, default_value_t = false)]
    a2_strict: bool,
    #[arg(long)]
    user_latency: Option<usize>,
    #[arg(long, default_value_t = 18.0)]
    a2_min_snr_db: f32,
    #[arg(long, default_value_t = 0.02)]
    a2_max_dc_offset: f32,
    #[arg(long, default_value_t = false)]
    ignore_data_checks: bool,
    #[arg(long, default_value_t = true)]
    allow_unequal_lengths: bool,
    #[arg(long, default_value_t = 0)]
    loss_mask_first: usize,
    #[arg(long, default_value_t = 0.0)]
    loss_pre_emph_weight: f32,
    #[arg(long, default_value_t = 0.85)]
    loss_pre_emph_coef: f32,
    #[arg(long, default_value_t = 0.0)]
    loss_dc_weight: f32,
    #[arg(long, default_value_t = false)]
    fit_mrstft: bool,
    #[arg(long, value_enum, default_value_t = LoggerBackend::Console)]
    logger_backend: LoggerBackend,
    #[arg(long)]
    logger_jsonl_path: Option<PathBuf>,
    #[arg(long, default_value_t = true)]
    deterministic_lifecycle: bool,
}

#[derive(Debug, Clone)]
pub struct AudioPair {
    x: Vec<f32>,
    y: Vec<f32>,
    sample_rate: f32,
    detected_input_version: Option<String>,
    calibration_gain: Option<f32>,
    a2_latency: Option<A2LatencyCalibration>,
    training_latency: Option<usize>,
    a2_checks: Option<A2DataChecks>,
    output_scale: f32,
}

#[derive(Debug, Clone)]
struct SplitPair {
    pair: AudioPair,
    train_start: usize,
    train_end: usize,
    val_start: usize,
    val_end: usize,
}

#[derive(Debug, Clone, Copy)]
struct DataInfo {
    major: u32,
    rate: usize,
    t_validate: usize,
    train_start: usize,
    validation_start_from_end: usize,
}

#[derive(Debug, Clone, Copy)]
struct SplitSpec {
    start_samples: usize,
    stop_samples: usize,
}

#[derive(Debug, Clone, Copy)]
struct DatasetConfig {
    train: SplitSpec,
    validation: SplitSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrainingCheckpoint {
    architecture: String,
    step: usize,
    #[serde(default)]
    rng_seed: u64,
    #[serde(default)]
    linear: Option<LinearFirModel>,
    #[serde(default)]
    convnet: Option<SimpleConvNetModel>,
    #[serde(default)]
    lstm: Option<SimpleLstmModel>,
    #[serde(default)]
    wavenet: Option<SimpleWaveNetModel>,
    #[serde(default)]
    packed_wavenet: Option<packed::PackedWaveNetCheckpoint>,
    #[serde(default)]
    linear_opt: Option<LinearOptState>,
    #[serde(default)]
    convnet_opt: Option<ConvNetOptState>,
    #[serde(default)]
    lstm_opt: Option<LstmOptState>,
    #[serde(default)]
    wavenet_opt: Option<WaveNetOptState>,
    #[serde(default)]
    best_linear: Option<LinearFirModel>,
    #[serde(default)]
    best_convnet: Option<SimpleConvNetModel>,
    #[serde(default)]
    best_lstm: Option<SimpleLstmModel>,
    #[serde(default)]
    best_wavenet: Option<SimpleWaveNetModel>,
    #[serde(default)]
    best_esr: Option<f32>,
    #[serde(default)]
    stale_evals: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct TrainerLifecycleState {
    global_step: usize,
    epoch: usize,
    best_val_esr: Option<f32>,
    last_val_esr: Option<f32>,
    interrupted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct LinearOptState {
    vw: Vec<f32>,
    vb: f32,
    #[serde(default)]
    adam_mw: Vec<f32>,
    #[serde(default)]
    adam_vw: Vec<f32>,
    #[serde(default)]
    adam_mb: f32,
    #[serde(default)]
    adam_vb: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct ConvNetOptState {
    v_w_delay: Vec<f32>,
    v_w_now: Vec<f32>,
    v_b: Vec<f32>,
    v_head_w: f32,
    v_head_b: f32,
    #[serde(default)]
    v_head_w_all: Vec<f32>,
    #[serde(default)]
    adam_m_w: Vec<f32>,
    #[serde(default)]
    adam_v_w: Vec<f32>,
    #[serde(default)]
    adam_m_b: Vec<f32>,
    #[serde(default)]
    adam_v_b: Vec<f32>,
    #[serde(default)]
    adam_m_head_w: f32,
    #[serde(default)]
    adam_v_head_w: f32,
    #[serde(default)]
    adam_m_head_w_all: Vec<f32>,
    #[serde(default)]
    adam_v_head_w_all: Vec<f32>,
    #[serde(default)]
    adam_m_head_b: f32,
    #[serde(default)]
    adam_v_head_b: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct LstmOptState {
    v_w_ih: Vec<f32>,
    v_w_hh: Vec<f32>,
    v_b_ih: Vec<f32>,
    v_b_hh: Vec<f32>,
    v_head_w: Vec<f32>,
    v_head_b: f32,
    #[serde(default)]
    v_initial_hidden: Vec<f32>,
    #[serde(default)]
    v_initial_cell: Vec<f32>,
    #[serde(default)]
    adam_m_w_ih: Vec<f32>,
    #[serde(default)]
    adam_v_w_ih: Vec<f32>,
    #[serde(default)]
    adam_m_w_hh: Vec<f32>,
    #[serde(default)]
    adam_v_w_hh: Vec<f32>,
    #[serde(default)]
    adam_m_b_ih: Vec<f32>,
    #[serde(default)]
    adam_v_b_ih: Vec<f32>,
    #[serde(default)]
    adam_m_b_hh: Vec<f32>,
    #[serde(default)]
    adam_v_b_hh: Vec<f32>,
    #[serde(default)]
    adam_m_head_w: Vec<f32>,
    #[serde(default)]
    adam_v_head_w: Vec<f32>,
    #[serde(default)]
    adam_m_head_b: f32,
    #[serde(default)]
    adam_v_head_b: f32,
    #[serde(default)]
    adam_m_initial_hidden: Vec<f32>,
    #[serde(default)]
    adam_v_initial_hidden: Vec<f32>,
    #[serde(default)]
    adam_m_initial_cell: Vec<f32>,
    #[serde(default)]
    adam_v_initial_cell: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct WaveNetOptState {
    v_filter_w: Vec<f32>,
    #[serde(default)]
    v_filter_now_w: Vec<f32>,
    v_gate_w: Vec<f32>,
    #[serde(default)]
    v_gate_now_w: Vec<f32>,
    v_res_w: Vec<f32>,
    v_skip_w: Vec<f32>,
    v_head_w: f32,
    v_head_b: f32,
    #[serde(default)]
    adam_m_filter_w: Vec<f32>,
    #[serde(default)]
    adam_v_filter_w: Vec<f32>,
    #[serde(default)]
    adam_m_filter_now_w: Vec<f32>,
    #[serde(default)]
    adam_v_filter_now_w: Vec<f32>,
    #[serde(default)]
    adam_m_gate_w: Vec<f32>,
    #[serde(default)]
    adam_v_gate_w: Vec<f32>,
    #[serde(default)]
    adam_m_gate_now_w: Vec<f32>,
    #[serde(default)]
    adam_v_gate_now_w: Vec<f32>,
    #[serde(default)]
    adam_m_res_w: Vec<f32>,
    #[serde(default)]
    adam_v_res_w: Vec<f32>,
    #[serde(default)]
    adam_m_skip_w: Vec<f32>,
    #[serde(default)]
    adam_v_skip_w: Vec<f32>,
    #[serde(default)]
    adam_m_head_w: f32,
    #[serde(default)]
    adam_v_head_w: f32,
    #[serde(default)]
    adam_m_head_b: f32,
    #[serde(default)]
    adam_v_head_b: f32,
}

#[derive(Deserialize)]
struct PairsManifest {
    pairs: Vec<ManifestPair>,
}

#[derive(Deserialize)]
struct ManifestPair {
    input_wav: PathBuf,
    output_wav: PathBuf,
}

fn fill_uniform(rng: &mut StdRng, values: &mut [f32], bound: f32) {
    for value in values {
        *value = rng.random_range(-bound..bound);
    }
}

fn convnet_block_conv_weight_len(model: &SimpleConvNetModel, layer: usize) -> usize {
    let input_channels = if layer == 0 { 1 } else { model.channels };
    let groups = if layer == 0 { 1 } else { model.groups };
    model.channels * (input_channels / groups) * 2
}

fn convnet_block_storage_len(model: &SimpleConvNetModel, layer: usize) -> usize {
    let convolution = convnet_block_conv_weight_len(model, layer);
    if model.batchnorm {
        convolution + model.channels * 3 + 1
    } else {
        convolution
    }
}

fn convnet_batchnorm_offsets(
    model: &SimpleConvNetModel,
    layer: usize,
) -> Option<(usize, usize, usize, usize)> {
    if !model.batchnorm {
        return None;
    }
    let convolution = convnet_block_conv_weight_len(model, layer);
    Some((
        convolution,
        convolution + model.channels,
        convolution + 2 * model.channels,
        convolution + 3 * model.channels,
    ))
}

fn initialize_linear_model(weights: &mut [f32], bias: &mut f32, rng: &mut StdRng) {
    let bound = (1.0 / (weights.len().max(1) as f32)).sqrt();
    fill_uniform(rng, weights, bound);
    *bias = rng.random_range(-bound..bound);
}

fn initialize_convnet_model(model: &mut SimpleConvNetModel, rng: &mut StdRng) {
    for (layer, block) in model.blocks.iter_mut().enumerate() {
        let input_channels = if layer == 0 {
            1.0
        } else {
            (model.channels / model.groups) as f32
        };
        let convolution_len = model.channels * input_channels as usize * 2;
        let bound = (1.0 / (input_channels * 2.0)).sqrt();
        fill_uniform(rng, &mut block.w[..convolution_len], bound);
        fill_uniform(rng, &mut block.b, bound);
        if model.batchnorm {
            let mean_start = convolution_len;
            let variance_start = mean_start + model.channels;
            let gamma_start = variance_start + model.channels;
            block.w[mean_start..variance_start].fill(0.0);
            block.w[variance_start..gamma_start].fill(1.0);
            block.w[gamma_start..gamma_start + model.channels].fill(1.0);
            block.w[gamma_start + model.channels] = 1.0e-5;
            block.b.fill(0.0);
        }
    }
    let bound = (1.0 / (model.channels.max(1) as f32)).sqrt();
    fill_uniform(rng, &mut model.head_w, bound);
    model.head_b = rng.random_range(-bound..bound);
}

fn initialize_lstm_model(model: &mut SimpleLstmModel, rng: &mut StdRng) {
    let hidden = model.head_w.len().max(1);
    let layers = lstm_num_layers(model);
    let mut input_size = 1;
    let mut w_ih_offset = 0;
    let mut w_hh_offset = 0;
    for _ in 0..layers {
        let input_len = 4 * hidden * input_size;
        let recurrent_len = 4 * hidden * hidden;
        let bound = (1.0 / (input_size + hidden) as f32).sqrt();
        fill_uniform(
            rng,
            &mut model.w_ih[w_ih_offset..w_ih_offset + input_len],
            bound,
        );
        w_ih_offset += input_len;
        fill_uniform(
            rng,
            &mut model.w_hh[w_hh_offset..w_hh_offset + recurrent_len],
            bound,
        );
        w_hh_offset += recurrent_len;
        input_size = hidden;
    }
    model.b_ih.fill(0.0);
    model.b_hh.fill(0.0);

    // Match NAM's recurrent initialization: balance the cell's input gate
    // with -2 and keep the forget gate open with +2 in both bias vectors.
    for layer in 0..layers {
        let bias_offset = layer * 4 * hidden;
        for i in 0..hidden {
            model.b_ih[bias_offset + i] = -2.0;
            model.b_hh[bias_offset + i] = -2.0;
            model.b_ih[bias_offset + hidden + i] = 2.0;
            model.b_hh[bias_offset + hidden + i] = 2.0;
        }
    }

    let head_bound = (1.0 / hidden as f32).sqrt();
    fill_uniform(rng, &mut model.head_w, head_bound);
    model.head_b = rng.random_range(-head_bound..head_bound);
}

fn lstm_num_layers(model: &SimpleLstmModel) -> usize {
    let hidden = model.head_w.len().max(1);
    (model.initial_hidden.len() / hidden).max(1)
}

fn lstm_layer_offsets(model: &SimpleLstmModel, layer: usize) -> (usize, usize, usize, usize) {
    let hidden = model.head_w.len();
    let layers = lstm_num_layers(model);
    let input_size = if layer == 0 { 1 } else { hidden };
    let w_ih = if layer == 0 {
        0
    } else {
        4 * hidden + (layer - 1) * 4 * hidden * hidden
    };
    let w_hh = layer * 4 * hidden * hidden;
    let b_ih = layer * 4 * hidden;
    let b_hh = layer * 4 * hidden;
    debug_assert!(layer < layers);
    debug_assert!(w_ih + 4 * hidden * input_size <= model.w_ih.len());
    (w_ih, w_hh, b_ih, b_hh)
}

fn initialize_wavenet_model(model: &mut SimpleWaveNetModel, rng: &mut StdRng) {
    let kernel_bound = (1.0_f32 / 2.0).sqrt();
    let pointwise_bound = 1.0_f32;
    fill_uniform(rng, &mut model.filter_w, kernel_bound);
    fill_uniform(rng, &mut model.filter_now_w, kernel_bound);
    fill_uniform(rng, &mut model.gate_w, kernel_bound);
    fill_uniform(rng, &mut model.gate_now_w, kernel_bound);
    fill_uniform(rng, &mut model.res_w, pointwise_bound);
    fill_uniform(rng, &mut model.skip_w, pointwise_bound);
    model.head_w = rng.random_range(-pointwise_bound..pointwise_bound);
    model.head_b = rng.random_range(-pointwise_bound..pointwise_bound);
}

fn convnet_dilations(m: &SimpleConvNetModel) -> Vec<usize> {
    if m.dilations.len() == m.blocks.len() {
        m.dilations.clone()
    } else {
        (0..m.blocks.len())
            .map(|index| 1usize << index.min(10))
            .collect()
    }
}

fn main() -> Result<()> {
    let mut args = cli::parse();
    apply_a2_defaults(&mut args);
    apply_trainer_config(&mut args)?;
    apply_epoch_override(&mut args)?;
    validate_args(&args)?;

    callback_on_train_start(&args);

    let capture = args.capture.run(&args)?;
    if capture.is_some() {
        args.detect_input_version = true;
    }
    let split = dataset::load_and_split(&args)?;

    let (mut nam, _msg) = training::train_and_export(&split, &args)?;

    if let Some(info) = &capture
        && let Some(metadata) = &mut nam.metadata
    {
        metadata["capture"] = info.clone();
    }
    nam_format::write(&args.output_nam, &nam)?;
    write_diagnostics_report(&args.output_nam, &split[0].pair, &args, capture)?;
    Ok(())
}

fn write_diagnostics_report(
    output_nam: &Path,
    pair: &AudioPair,
    args: &Args,
    capture: Option<serde_json::Value>,
) -> Result<()> {
    let report = serde_json::json!({
        "sample_rate": pair.sample_rate,
        "detected_input_version": pair.detected_input_version,
        "training_latency": pair.training_latency,
        "latency_analysis": pair.a2_latency,
        "capture":capture,
        "data_checks": pair.a2_checks,
        "settings": {
            "architecture": format!("{:?}", args.architecture),
            "optimizer": format!("{:?}", args.optimizer),
            "loss": format!("{:?}", args.loss),
            "lr_schedule": format!("{:?}", args.lr_schedule),
            "fit_mrstft": args.fit_mrstft
        }
    });
    let mut p = output_nam.to_path_buf();
    let stem = output_nam
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    p.set_file_name(format!("{stem}.diagnostics.json"));
    fs::write(&p, serde_json::to_string_pretty(&report)?)
        .with_context(|| format!("failed to write diagnostics {}", p.display()))?;
    Ok(())
}

fn apply_a2_defaults(args: &mut Args) {
    if !args.a2_mode {
        return;
    }
    args.detect_input_version = true;
    let (steps, batch, lr, blocks, channels, lstm_hidden, unroll) = match args.a2_architecture {
        A2Architecture::Standard => (180_000, 384, 0.0003, 6, 16, 24, 512),
        A2Architecture::Lite => (140_000, 384, 0.00035, 5, 12, 16, 512),
        A2Architecture::Feather => (120_000, 512, 0.0004, 4, 8, 16, 512),
        A2Architecture::Nano => (90_000, 512, 0.00045, 3, 4, 12, 512),
    };
    if args.learning_rate == 0.0005 {
        args.learning_rate = lr;
    }
    if args.steps == 100_000 {
        args.steps = steps;
    }
    if args.batch_size == 256 {
        args.batch_size = batch;
    }
    if args.convnet_blocks == 1 {
        args.convnet_blocks = blocks;
    }
    if args.convnet_channels == 1 {
        args.convnet_channels = channels;
    }
    if args.lstm_hidden == 16 {
        args.lstm_hidden = lstm_hidden;
    }
    if args.unroll_steps == 16 {
        args.unroll_steps = unroll;
    }
    if args.val_fraction == 0.1 {
        args.val_fraction = 0.15;
    }
    if args.window_size == 0 {
        args.window_size = 8192;
    }
    if args.window_hop == 0 {
        args.window_hop = 2048;
    }
    if args.architecture == Architecture::Lstm {
        args.loss = LossKind::Mse;
        if args.loss_mask_first == 0 {
            args.loss_mask_first = 4096;
        }
        if args.loss_pre_emph_weight == 0.0 {
            args.loss_pre_emph_weight = 1.0;
        }
    } else if args.architecture == Architecture::Wavenet {
        args.loss = LossKind::Esr;
    }
    if args.eval_every_steps == 0 {
        args.eval_every_steps = 5_000;
    }
    if args.threshold_esr.is_none() {
        args.threshold_esr = Some(0.01);
    }

    match args.a2_architecture {
        A2Architecture::Standard => {
            if args.architecture == Architecture::Wavenet && args.convnet_blocks == 1 {
                args.convnet_blocks = 10;
            }
            if args.architecture == Architecture::Lstm && args.lstm_hidden == 16 {
                args.lstm_hidden = 24;
            }
        }
        A2Architecture::Lite => {
            if args.architecture == Architecture::Lstm && args.lstm_hidden == 16 {
                args.lstm_hidden = 8;
                args.lstm_layers = 2;
            }
        }
        A2Architecture::Feather => {}
        A2Architecture::Nano => {}
    }
}

fn validate_args(args: &Args) -> Result<()> {
    if args.taps < 2 {
        bail!("--taps must be >= 2");
    }
    if args.batch_size < 1 {
        bail!("--batch-size must be >= 1");
    }
    if args.sequence_output_size < 1 {
        bail!("--sequence-output-size must be >= 1");
    }
    if args.steps < 1 {
        bail!("--steps must be >= 1");
    }
    if args.unroll_steps < 1 {
        bail!("--unroll-steps must be >= 1");
    }
    if args.log_every < 1 {
        bail!("--log-every must be >= 1");
    }
    if !args.learning_rate.is_finite() || args.learning_rate <= 0.0 {
        bail!("--learning-rate must be finite and > 0");
    }
    if !args.min_learning_rate.is_finite() || args.min_learning_rate < 0.0 {
        bail!("--min-learning-rate must be finite and >= 0");
    }
    if args.min_learning_rate > args.learning_rate {
        bail!("--min-learning-rate must not exceed --learning-rate");
    }
    if !args.lr_decay.is_finite() || !(0.0..1.0).contains(&args.lr_decay) {
        bail!("--lr-decay must be finite and in [0, 1)");
    }
    if !args.weight_decay.is_finite() || args.weight_decay < 0.0 {
        bail!("--weight-decay must be finite and >= 0");
    }
    if !args.momentum.is_finite() || !(0.0..1.0).contains(&args.momentum) {
        bail!("--momentum must be finite and in [0, 1)");
    }
    if !args.grad_clip.is_finite() || args.grad_clip < 0.0 {
        bail!("--grad-clip must be finite and >= 0");
    }
    if !args.loss_pre_emph_weight.is_finite() || args.loss_pre_emph_weight < 0.0 {
        bail!("--loss-pre-emph-weight must be finite and >= 0");
    }
    if !args.loss_pre_emph_coef.is_finite() {
        bail!("--loss-pre-emph-coef must be finite");
    }
    if !args.loss_dc_weight.is_finite() || args.loss_dc_weight < 0.0 {
        bail!("--loss-dc-weight must be finite and >= 0");
    }
    if !args.early_stop_min_delta.is_finite() || args.early_stop_min_delta < 0.0 {
        bail!("--early-stop-min-delta must be finite and >= 0");
    }
    if let Some(threshold) = args.threshold_esr
        && (!threshold.is_finite() || threshold < 0.0)
    {
        bail!("--threshold-esr must be finite and >= 0");
    }
    if args.early_stop_patience == 0 {
        bail!("--early-stop-patience must be >= 1");
    }
    if !(0.0..0.5).contains(&args.val_fraction) {
        bail!("--val-fraction must be in [0.0, 0.5)");
    }
    let explicit_pair = args.input_wav.is_some() || args.output_wav.is_some();
    if args.pairs_manifest.is_none() && (!args.input_wav.is_some() || !args.output_wav.is_some()) {
        bail!("provide either --pairs-manifest or both --input-wav and --output-wav");
    }
    if args.pairs_manifest.is_some() && explicit_pair {
        bail!("use either --pairs-manifest or explicit --input-wav/--output-wav, not both");
    }
    if args.fit_mrstft {
        bail!(
            "--fit-mrstft is not supported by the scalar trainer until output-spectrum gradients are implemented"
        );
    }
    if args.sequence_output_size > 1 && args.architecture == Architecture::Lstm {
        bail!(
            "--sequence-output-size > 1 is unsupported for LSTM until recurrent sequence gradients are implemented"
        );
    }
    if args.window_hop > 0 && args.window_size == 0 {
        bail!("--window-hop requires --window-size");
    }
    if args.convnet_channels == 0 {
        bail!("--convnet-channels must be >= 1");
    }
    if !args.input_gain.is_finite() {
        bail!("--input-gain must be finite");
    }
    if args.convnet_groups == 0 || !args.convnet_channels.is_multiple_of(args.convnet_groups) {
        bail!("--convnet-groups must divide --convnet-channels");
    }
    if !args.packed_widths.is_empty() {
        if args.architecture != Architecture::Wavenet {
            bail!("--packed-widths requires --architecture wavenet");
        }
        if args.packed_widths.windows(2).any(|pair| pair[0] >= pair[1])
            || args
                .packed_widths
                .iter()
                .any(|width| *width == 0 || *width > args.convnet_channels)
            || args.packed_widths.last().copied() != Some(args.convnet_channels)
        {
            bail!(
                "--packed-widths must be strictly increasing, positive, and end at --convnet-channels"
            );
        }
    }
    if args.architecture == Architecture::Wavenet {
        if args.convnet_groups != 1 {
            bail!(
                "grouped WaveNet training is unsupported in the scalar trainer; use --convnet-groups 1"
            );
        }
        if args.convnet_batchnorm {
            bail!(
                "WaveNet batch normalization is unsupported in the scalar trainer; disable --convnet-batchnorm"
            );
        }
        if args.convnet_tanh {
            bail!("WaveNet uses its fixed gated activation; --convnet-tanh is unsupported");
        }
    }
    if args.epoch.is_some_and(|v| v == 0) {
        bail!("--epoch must be >= 1");
    }
    Ok(())
}

fn apply_epoch_override(args: &mut Args) -> Result<()> {
    let Some(epoch) = args.epoch else {
        return Ok(());
    };
    if epoch == 0 {
        bail!("--epoch must be >= 1");
    }
    let epoch_len = args.eval_every_steps.max(1);
    args.steps = epoch.saturating_mul(epoch_len);
    Ok(())
}

fn apply_trainer_config(args: &mut Args) -> Result<()> {
    let Some(path) = &args.trainer_config else {
        return Ok(());
    };
    let cfg: TrainerConfigFile = serde_json::from_str(&fs::read_to_string(path)?)
        .with_context(|| format!("invalid trainer config {}", path.display()))?;
    if let Some(v) = cfg.taps {
        args.taps = v;
    }
    if let Some(v) = cfg.steps {
        args.steps = v;
    }
    if let Some(v) = cfg.batch_size {
        args.batch_size = v;
    }
    if let Some(v) = cfg.sequence_output_size {
        args.sequence_output_size = v;
    }
    if let Some(v) = cfg.learning_rate {
        args.learning_rate = v;
    }
    if let Some(v) = cfg.lr_decay {
        args.lr_decay = v;
    }
    if let Some(v) = cfg.min_learning_rate {
        args.min_learning_rate = v;
    }
    if let Some(v) = cfg.warmup_steps {
        args.warmup_steps = v;
    }
    if let Some(v) = cfg.weight_decay {
        args.weight_decay = v;
    }
    if let Some(v) = cfg.grad_clip {
        args.grad_clip = v;
    }
    if let Some(v) = cfg.log_every {
        args.log_every = v;
    }
    if let Some(v) = cfg.seed {
        args.seed = v;
    }
    if let Some(v) = cfg.val_fraction {
        args.val_fraction = v;
    }
    if let Some(v) = cfg.early_stop_patience {
        args.early_stop_patience = v;
    }
    if let Some(v) = cfg.early_stop_min_delta {
        args.early_stop_min_delta = v;
    }
    if let Some(v) = cfg.window_size {
        args.window_size = v;
    }
    if let Some(v) = cfg.window_hop {
        args.window_hop = v;
    }
    if let Some(v) = cfg.checkpoint_every {
        args.checkpoint_every = v;
    }
    if let Some(v) = cfg.threshold_esr {
        args.threshold_esr = Some(v);
    }
    if let Some(v) = cfg.eval_every_steps {
        args.eval_every_steps = v;
    }
    if let Some(v) = cfg.loss_mask_first {
        args.loss_mask_first = v;
    }
    if let Some(v) = cfg.loss_pre_emph_weight {
        args.loss_pre_emph_weight = v;
    }
    if let Some(v) = cfg.loss_pre_emph_coef {
        args.loss_pre_emph_coef = v;
    }
    if let Some(v) = cfg.loss_dc_weight {
        args.loss_dc_weight = v;
    }
    if let Some(v) = cfg.lstm_burn_in {
        args.lstm_burn_in = v;
    }
    if let Some(v) = cfg.unroll_steps {
        args.unroll_steps = v;
    }
    if let Some(v) = cfg.ignore_data_checks {
        args.ignore_data_checks = v;
    }
    if let Some(v) = cfg.allow_unequal_lengths {
        args.allow_unequal_lengths = v;
    }
    if let Some(v) = cfg.input_gain {
        args.input_gain = v;
    }
    if let Some(v) = &cfg.packed_widths {
        args.packed_widths = v.clone();
    }
    if let Some(v) = cfg.logger_backend {
        args.logger_backend = v;
    }
    if let Some(v) = cfg.logger_jsonl_path {
        args.logger_jsonl_path = Some(v);
    }
    if let Some(v) = cfg.deterministic_lifecycle {
        args.deterministic_lifecycle = v;
    }
    Ok(())
}

#[derive(Default)]
struct CallbackState {
    best_val_esr: f32,
    best_step: usize,
    epoch: usize,
}

fn callback_on_train_start(_args: &Args) {}

fn callback_on_epoch_start(_epoch: usize) {}

fn callback_on_batch_end(_step: usize, _batch_loss: f32) {}

fn callback_on_validation_end(cb: &mut CallbackState, step: usize, val_esr: f32) {
    if cb.best_val_esr == 0.0 || val_esr < cb.best_val_esr {
        cb.best_val_esr = val_esr;
        cb.best_step = step;
    }
}

fn callback_on_train_end(_cb: &CallbackState) {}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Phase {
    Train,
    Validation,
    Test,
    Predict,
}

#[derive(Clone, Copy, Debug, Default)]
struct StepMetrics {
    step: usize,
    epoch: usize,
    loss: f32,
    train_esr: Option<f32>,
    val_esr: Option<f32>,
    test_esr: Option<f32>,
    predict_mse: Option<f32>,
}

trait Callback {
    fn priority(&self) -> i32 {
        0
    }
    fn on_train_start(&mut self, _args: &Args) {}
    fn on_phase_start(&mut self, _phase: Phase, _epoch: usize) {}
    fn on_phase_end(&mut self, _phase: Phase, _epoch: usize) {}
    fn on_batch_end(&mut self, _phase: Phase, _metrics: &StepMetrics) {}
    fn on_validation_end(&mut self, _metrics: &StepMetrics) {}
    fn on_test_end(&mut self, _metrics: &StepMetrics) {}
    fn on_predict_end(&mut self, _metrics: &StepMetrics) {}
    fn on_interrupt(&mut self, _step: usize) {}
    fn on_resume(&mut self, _step: usize) {}
    fn on_train_end(&mut self) {}
}

struct CallbackBus {
    callbacks: Vec<Box<dyn Callback>>,
}

impl CallbackBus {
    fn new(mut callbacks: Vec<Box<dyn Callback>>) -> Self {
        callbacks.sort_by_key(|c| c.priority());
        Self { callbacks }
    }
    fn on_train_start(&mut self, args: &Args) {
        for c in &mut self.callbacks {
            c.on_train_start(args);
        }
    }
    fn on_phase_start(&mut self, phase: Phase, epoch: usize) {
        for c in &mut self.callbacks {
            c.on_phase_start(phase, epoch);
        }
    }
    fn on_phase_end(&mut self, phase: Phase, epoch: usize) {
        for c in &mut self.callbacks {
            c.on_phase_end(phase, epoch);
        }
    }
    fn on_batch_end(&mut self, phase: Phase, metrics: &StepMetrics) {
        for c in &mut self.callbacks {
            c.on_batch_end(phase, metrics);
        }
    }
    fn on_validation_end(&mut self, metrics: &StepMetrics) {
        for c in &mut self.callbacks {
            c.on_validation_end(metrics);
        }
    }
    fn on_test_end(&mut self, metrics: &StepMetrics) {
        for c in &mut self.callbacks {
            c.on_test_end(metrics);
        }
    }
    fn on_predict_end(&mut self, metrics: &StepMetrics) {
        for c in &mut self.callbacks {
            c.on_predict_end(metrics);
        }
    }
    fn on_interrupt(&mut self, step: usize) {
        for c in &mut self.callbacks {
            c.on_interrupt(step);
        }
    }
    fn on_resume(&mut self, step: usize) {
        for c in &mut self.callbacks {
            c.on_resume(step);
        }
    }
    fn on_train_end(&mut self) {
        for c in &mut self.callbacks {
            c.on_train_end();
        }
    }
}

struct LoggerCallback {
    quiet_batch_log: bool,
    buf: Vec<String>,
    flush_every: usize,
    backend: LoggerBackend,
    jsonl_path: Option<PathBuf>,
}

impl Default for LoggerCallback {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            flush_every: 0,
            quiet_batch_log: false,
            backend: LoggerBackend::Console,
            jsonl_path: None,
        }
    }
}

impl Callback for LoggerCallback {
    fn priority(&self) -> i32 {
        10
    }
    fn on_train_start(&mut self, args: &Args) {
        if self.flush_every == 0 {
            self.flush_every = 256;
        }
        self.backend = args.logger_backend;
        self.jsonl_path = args.logger_jsonl_path.clone();
        self.emit("callback[logger]: train_start");
    }
    fn on_phase_start(&mut self, phase: Phase, epoch: usize) {
        self.emit(&format!(
            "callback[logger]: phase_start={phase:?} epoch={epoch}"
        ));
    }
    fn on_phase_end(&mut self, phase: Phase, epoch: usize) {
        self.emit(&format!(
            "callback[logger]: phase_end={phase:?} epoch={epoch}"
        ));
    }
    fn on_batch_end(&mut self, phase: Phase, metrics: &StepMetrics) {
        if self.quiet_batch_log {
            return;
        }
        self.buf.push(format!(
            "callback[logger]: phase={:?} step={} epoch={} loss={:.8}",
            phase, metrics.step, metrics.epoch, metrics.loss
        ));
        if self.buf.len() >= self.flush_every {
            self.flush();
        }
    }
    fn on_validation_end(&mut self, metrics: &StepMetrics) {
        self.emit(&format!(
            "callback[logger]: validation_end step={} train_esr={:.8} val_esr={:.8}",
            metrics.step,
            metrics.train_esr.unwrap_or(f32::NAN),
            metrics.val_esr.unwrap_or(f32::NAN)
        ));
    }
    fn on_interrupt(&mut self, step: usize) {
        self.emit(&format!("callback[logger]: interrupt step={step}"));
    }
    fn on_resume(&mut self, step: usize) {
        self.emit(&format!("callback[logger]: resume step={step}"));
    }
    fn on_train_end(&mut self) {
        self.flush();
        self.emit("callback[logger]: train_end");
    }
    fn on_test_end(&mut self, metrics: &StepMetrics) {
        self.emit(&format!(
            "callback[logger]: test_end step={} test_esr={:.8}",
            metrics.step,
            metrics.test_esr.unwrap_or(f32::NAN)
        ));
    }
    fn on_predict_end(&mut self, metrics: &StepMetrics) {
        self.emit(&format!(
            "callback[logger]: predict_end step={} predict_mse={:.8}",
            metrics.step,
            metrics.predict_mse.unwrap_or(f32::NAN)
        ));
    }
}

impl LoggerCallback {
    fn emit(&self, line: &str) {
        match self.backend {
            LoggerBackend::Console => (),
            LoggerBackend::Jsonl => {
                let _ = self.write_jsonl(line);
            }
            LoggerBackend::Both => {
                let _ = self.write_jsonl(line);
            }
        }
    }

    fn flush(&mut self) {
        let drained: Vec<String> = std::mem::take(&mut self.buf);
        for l in drained {
            self.emit(&l);
        }
    }

    fn write_jsonl(&self, line: &str) -> Result<()> {
        let Some(path) = &self.jsonl_path else {
            return Ok(());
        };
        let obj = serde_json::json!({
            "msg": line,
        });
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("failed opening logger jsonl {}", path.display()))?;
        writeln!(f, "{}", serde_json::to_string(&obj)?)
            .with_context(|| format!("failed writing logger jsonl {}", path.display()))?;
        Ok(())
    }
}

#[derive(Default)]
struct CheckpointLifecycleCallback {
    best_val_esr: f32,
    best_step: usize,
    last_step: usize,
}

impl Callback for CheckpointLifecycleCallback {
    fn priority(&self) -> i32 {
        20
    }
    fn on_validation_end(&mut self, metrics: &StepMetrics) {
        self.last_step = metrics.step;
        if let Some(v) = metrics.val_esr
            && (self.best_val_esr == 0.0 || v < self.best_val_esr)
        {
            self.best_val_esr = v;
            self.best_step = metrics.step;
        }
    }
    fn on_train_end(&mut self) {}
}

#[derive(Default)]
struct LifecycleStateCallback {
    interrupted_at: Option<usize>,
}

impl Callback for LifecycleStateCallback {
    fn priority(&self) -> i32 {
        5
    }
    fn on_interrupt(&mut self, step: usize) {
        self.interrupted_at = Some(step);
    }
    fn on_resume(&mut self, _step: usize) {
        self.interrupted_at.take();
    }
}

fn default_callback_bus(args: &Args) -> CallbackBus {
    let logger = LoggerCallback {
        quiet_batch_log: args.quiet_batch_log,
        backend: args.logger_backend,
        jsonl_path: args.logger_jsonl_path.clone(),
        ..Default::default()
    };
    let mut cbs: Vec<Box<dyn Callback>> = vec![
        Box::<LifecycleStateCallback>::default(),
        Box::new(logger),
        Box::<CheckpointLifecycleCallback>::default(),
    ];
    if !args.deterministic_lifecycle {
        cbs.reverse();
    }
    CallbackBus::new(cbs)
}

#[derive(Default, Clone, Copy)]
struct Kahan {
    sum: f64,
    c: f64,
}

impl Kahan {
    fn add(&mut self, x: f64) {
        let y = x - self.c;
        let t = self.sum + y;
        self.c = (t - self.sum) - y;
        self.sum = t;
    }
}

enum Backend {
    Cpu,
    Vulkan(VulkanBackend),
}

fn init_backend(device: Device) -> Result<Backend> {
    match device {
        Device::Cpu => Ok(Backend::Cpu),
        Device::Vulkan => Ok(Backend::Vulkan(pollster::block_on(init_vulkan())?)),
    }
}

struct VulkanBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

async fn init_vulkan() -> Result<VulkanBackend> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = instance
        .request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: None,
        })
        .await
        .context("no Vulkan adapter found. Install Vulkan drivers or use --device cpu")?;
    let _info = adapter.get_info();
    let adapter_limits = adapter.limits();

    let (device, queue) = adapter
        .request_device(
            &wgpu::DeviceDescriptor {
                label: Some("trainer-vulkan-device"),
                required_features: wgpu::Features::empty(),
                required_limits: adapter_limits,
            },
            None,
        )
        .await
        .context("failed to create Vulkan device; use --device cpu")?;
    Ok(VulkanBackend { device, queue })
}

fn load_pairs(args: &Args) -> Result<Vec<AudioPair>> {
    let mut pairs = Vec::new();
    if let Some(manifest_path) = &args.pairs_manifest {
        let manifest: PairsManifest = serde_json::from_str(&fs::read_to_string(manifest_path)?)
            .with_context(|| format!("invalid manifest {}", manifest_path.display()))?;
        for p in manifest.pairs {
            pairs.push(load_audio_pair(&p.input_wav, &p.output_wav, args)?);
        }
    } else {
        pairs.push(load_audio_pair(
            args.input_wav.as_ref().unwrap(),
            args.output_wav.as_ref().unwrap(),
            args,
        )?);
    }
    if pairs.is_empty() {
        bail!("no training pairs provided");
    }
    validate_pair_sample_rates(&pairs)?;
    Ok(pairs)
}

fn validate_pair_sample_rates(pairs: &[AudioPair]) -> Result<()> {
    let Some(first) = pairs.first() else {
        bail!("no training pairs provided");
    };
    for (i, pair) in pairs.iter().enumerate() {
        if (pair.sample_rate - first.sample_rate).abs() > f32::EPSILON {
            bail!("sample rate mismatch in pair index {i}");
        }
    }
    Ok(())
}

fn validate_simplified_sample_rate(sample_rate: f32, a2_mode: bool) -> Result<()> {
    if !a2_mode && (sample_rate - 48_000.0).abs() > f32::EPSILON {
        bail!(
            "simplified trainer requires 48000 Hz input; got {} Hz",
            sample_rate
        );
    }
    Ok(())
}

fn split_pairs(pairs: Vec<AudioPair>, args: &Args) -> Result<Vec<SplitPair>> {
    let mut out = Vec::new();
    let receptive_field = model_receptive_field(args);
    for p in pairs {
        if p.x.len() <= receptive_field {
            bail!(
                "audio too short for {}-sample model receptive field",
                receptive_field
            );
        }
        let (train_start, train_end, val_start, val_end) = split_ranges_for_pair(&p, args)?;
        out.push(SplitPair {
            pair: p,
            train_start,
            train_end,
            val_start,
            val_end,
        });
    }
    normalize_training_outputs(&mut out)?;
    Ok(out)
}

fn model_receptive_field(args: &Args) -> usize {
    match args.architecture {
        Architecture::Linear => args.taps,
        Architecture::Lstm => args.unroll_steps.max(1),
        Architecture::ConvNet | Architecture::Wavenet => {
            let depth = args.convnet_blocks.max(1);
            let shift = depth.min(usize::BITS as usize - 1) as u32;
            1usize << shift
        }
    }
}

fn normalize_training_outputs(split: &mut [SplitPair]) -> Result<()> {
    let mut sum_squares = 0.0_f64;
    let mut count = 0usize;
    for pair in split.iter() {
        for sample in &pair.pair.y[pair.train_start..pair.train_end] {
            sum_squares += f64::from(*sample) * f64::from(*sample);
            count += 1;
        }
    }
    if count == 0 || sum_squares == 0.0 {
        bail!("training output is empty or all zeroes; cannot normalize");
    }
    let train_rms = (sum_squares / count as f64).sqrt() as f32;
    let target_rms = 10.0_f32.powf(-18.0 / 20.0);
    let scale = target_rms / train_rms;
    if !scale.is_finite() || scale == 0.0 {
        bail!("training output normalization produced an invalid scale");
    }
    for pair in split {
        for sample in &mut pair.pair.y {
            *sample *= scale;
        }
        pair.pair.output_scale = scale;
    }
    Ok(())
}

fn split_ranges_for_pair(p: &AudioPair, args: &Args) -> Result<(usize, usize, usize, usize)> {
    let ranges = split_ranges_for_pair_unchecked(p, args)?;
    let requires_silence = !args.ignore_data_checks
        && !p
            .detected_input_version
            .as_deref()
            .is_some_and(|version| version.contains("proteus"));
    if requires_silence
        && (!has_preceding_silence(p.x.as_slice(), ranges.0, p.sample_rate)
            || !has_preceding_silence(p.x.as_slice(), ranges.2, p.sample_rate))
    {
        bail!("input must be silent for 0.4 seconds before each dataset split");
    }
    Ok(ranges)
}

fn split_ranges_for_pair_unchecked(
    p: &AudioPair,
    args: &Args,
) -> Result<(usize, usize, usize, usize)> {
    let taps = model_receptive_field(args);
    let len = p.x.len();

    let fallback_cfg = || -> DatasetConfig {
        let total_trainable = len - taps;
        let val_count = ((total_trainable as f32) * args.val_fraction) as usize;
        let train_end = len.saturating_sub(val_count);
        DatasetConfig {
            train: SplitSpec {
                start_samples: taps,
                stop_samples: train_end,
            },
            validation: SplitSpec {
                start_samples: train_end,
                stop_samples: train_end + val_count,
            },
        }
    };

    let Some(v) = &p.detected_input_version else {
        return split_ranges_from_cfg(&fallback_cfg(), taps, len);
    };
    let sec = p.sample_rate.round() as usize;
    if sec == 0 {
        return split_ranges_from_cfg(&fallback_cfg(), taps, len);
    }

    let data_info_for = |ver: &str, sec: usize| -> Option<DataInfo> {
        if ver.contains("v1.0.0") || ver.contains("v1.1.1") {
            Some(DataInfo {
                major: 1,
                rate: sec,
                t_validate: 9 * sec,
                train_start: 0,
                validation_start_from_end: 9 * sec,
            })
        } else if ver.contains("v2.0.0") {
            Some(DataInfo {
                major: 2,
                rate: sec,
                t_validate: 9 * sec,
                train_start: 0,
                validation_start_from_end: 2 * 9 * sec + 2 * sec,
            })
        } else if ver.contains("v3.0.0") {
            Some(DataInfo {
                major: 3,
                rate: sec,
                t_validate: 9 * sec,
                train_start: 10 * sec,
                validation_start_from_end: 9 * sec,
            })
        } else if ver.contains("proteus") {
            Some(DataInfo {
                major: 4,
                rate: sec,
                t_validate: 10 * sec,
                train_start: sec,
                validation_start_from_end: 10 * sec,
            })
        } else {
            None
        }
    };
    if let Some(di) = data_info_for(v, sec) {
        if di.rate != sec {
            return split_ranges_from_cfg(&fallback_cfg(), taps, len);
        }
        let validation_start = len.saturating_sub(di.validation_start_from_end);
        let train_start = di.train_start.max(taps);
        if validation_start > train_start && validation_start < len {
            let validation_stop = if di.major == 2 {
                (validation_start + di.t_validate).min(len)
            } else {
                len
            };
            let cfg = DatasetConfig {
                train: SplitSpec {
                    start_samples: train_start,
                    stop_samples: validation_start,
                },
                validation: SplitSpec {
                    start_samples: validation_start,
                    stop_samples: validation_stop,
                },
            };
            return split_ranges_from_cfg(&cfg, taps, len);
        }
    }

    if v.contains("v2.0.0") {
        let t_validate = 9 * sec;
        let t_blips = 2 * sec;
        let validation_start = len.saturating_sub(t_blips + 2 * t_validate);
        let validation_stop = validation_start + t_validate;
        if validation_start <= taps || validation_stop > len {
            return split_ranges_from_cfg(&fallback_cfg(), taps, len);
        }
        let cfg = DatasetConfig {
            train: SplitSpec {
                start_samples: taps,
                stop_samples: validation_start,
            },
            validation: SplitSpec {
                start_samples: validation_start,
                stop_samples: validation_stop,
            },
        };
        return split_ranges_from_cfg(&cfg, taps, len);
    }
    if v.contains("v1.0.0") || v.contains("v1.1.1") {
        let t_validate = 9 * sec;
        let validation_start = len.saturating_sub(t_validate);
        if validation_start <= taps || validation_start >= len {
            return split_ranges_from_cfg(&fallback_cfg(), taps, len);
        }
        let cfg = DatasetConfig {
            train: SplitSpec {
                start_samples: taps,
                stop_samples: validation_start,
            },
            validation: SplitSpec {
                start_samples: validation_start,
                stop_samples: len,
            },
        };
        return split_ranges_from_cfg(&cfg, taps, len);
    }
    if v.contains("v3.0.0") {
        let t_validate = 9 * sec;
        let validation_start = len.saturating_sub(t_validate);
        let train_start = 10 * sec;
        if train_start <= taps || validation_start <= train_start || validation_start >= len {
            return split_ranges_from_cfg(&fallback_cfg(), taps, len);
        }
        let cfg = DatasetConfig {
            train: SplitSpec {
                start_samples: train_start,
                stop_samples: validation_start,
            },
            validation: SplitSpec {
                start_samples: validation_start,
                stop_samples: len,
            },
        };
        return split_ranges_from_cfg(&cfg, taps, len);
    }
    if v.contains("proteus") {
        let t_validate = 10 * sec;
        let train_start = sec;
        let validation_start = len.saturating_sub(t_validate);
        if train_start <= taps || validation_start <= train_start || validation_start >= len {
            return split_ranges_from_cfg(&fallback_cfg(), taps, len);
        }
        let cfg = DatasetConfig {
            train: SplitSpec {
                start_samples: train_start,
                stop_samples: validation_start,
            },
            validation: SplitSpec {
                start_samples: validation_start,
                stop_samples: len,
            },
        };
        return split_ranges_from_cfg(&cfg, taps, len);
    }

    split_ranges_from_cfg(&fallback_cfg(), taps, len)
}

fn split_ranges_from_cfg(
    cfg: &DatasetConfig,
    taps: usize,
    len: usize,
) -> Result<(usize, usize, usize, usize)> {
    let ts = cfg.train.start_samples.max(taps).min(len);
    let te = cfg.train.stop_samples.max(ts).min(len);
    let vs = cfg.validation.start_samples.max(te.min(len)).min(len);
    let ve = cfg.validation.stop_samples.max(vs).min(len);
    if te <= ts {
        bail!("not enough samples after validation split");
    }
    Ok((ts, te, vs, ve))
}

fn load_audio_pair(input: &Path, output: &Path, args: &Args) -> Result<AudioPair> {
    let (mut x, input_sr) = read_wav_mono(input)?;
    let (mut y, output_sr) = read_wav_mono(output)?;

    if (input_sr - output_sr).abs() > f32::EPSILON {
        bail!("sample-rate mismatch: input={input_sr}, output={output_sr}");
    }
    validate_simplified_sample_rate(input_sr, args.a2_mode)?;
    if x.len() != y.len() {
        if args.allow_unequal_lengths {
            let n = x.len().min(y.len());
            x.truncate(n);
            y.truncate(n);
        } else {
            bail!(
                "length mismatch: input has {}, output has {}",
                x.len(),
                y.len()
            );
        }
    }
    apply_input_gain(&mut x, args.input_gain)?;
    let mut detected_input_version = None;
    if args.detect_input_version {
        let version = detect_known_input_version(input)?;
        detected_input_version = Some(version);
    }
    let mut calibration_gain = None;
    if args.run_calibration && args.calibration_mode != CalibrationMode::None {
        if args.calibration_mode == CalibrationMode::RmsDcBlock {
            dc_block_in_place(&mut x);
        }
        let target = args.calibration_target_rms.max(1.0e-6);
        let gain = {
            let r = rms(&x);
            if r > 1.0e-9 { target / r } else { 1.0 }
        };
        calibration_gain = Some(gain);
        for s in &mut x {
            *s = (*s * gain).clamp(-0.999, 0.999);
        }
    }
    if args.a2_mode && args.a2_strict {
        run_a2_checks(
            input,
            input_sr,
            output,
            output_sr,
            &x,
            &y,
            &detected_input_version,
        )?;
    }
    if !detected_input_version
        .as_deref()
        .is_some_and(|v| v.contains("proteus") || v.contains("v3.0.0"))
        && !args.ignore_data_checks
        && !has_required_pre_silence(&x, input_sr)
    {
        bail!("input must begin with at least 0.4 seconds of silence");
    }
    let a2_latency = if args.a2_mode {
        Some(analyze_a2_latency(
            &x,
            &y,
            args.user_latency,
            detected_input_version.as_deref(),
        ))
    } else {
        None
    };
    let training_latency = if let Some(latency) = &a2_latency {
        Some(choose_final_latency(latency)?)
    } else {
        args.user_latency
    };
    let a2_checks = if args.a2_mode {
        let c = run_a2_data_checks(
            &x,
            &y,
            args,
            detected_input_version.as_deref(),
            training_latency.unwrap_or(0),
        );
        if args.a2_strict && !c.passed && !args.ignore_data_checks {
            bail!("A2 strict: data checks failed (see a2_checks log)");
        }
        Some(c)
    } else {
        None
    };
    if let Some(delay) = training_latency {
        apply_signed_delay(&mut x, &mut y, delay as isize)?;
    }
    Ok(AudioPair {
        x,
        y,
        sample_rate: input_sr,
        detected_input_version,
        calibration_gain,
        a2_latency,
        training_latency,
        a2_checks,
        output_scale: 1.0,
    })
}

fn apply_input_gain(samples: &mut [f32], gain_db: f32) -> Result<()> {
    if !gain_db.is_finite() {
        bail!("input gain must be finite");
    }
    let gain = 10.0_f32.powf(gain_db / 20.0);
    if !gain.is_finite() || gain == 0.0 {
        bail!("input gain produces an invalid linear scale");
    }
    for sample in samples {
        *sample *= gain;
    }
    Ok(())
}

fn apply_signed_delay(x: &mut Vec<f32>, y: &mut Vec<f32>, delay: isize) -> Result<()> {
    if delay > 0 {
        let amount = delay as usize;
        if amount >= x.len() || amount >= y.len() {
            bail!(
                "latency {} is too large for pair length input={} output={}",
                delay,
                x.len(),
                y.len()
            );
        }
        x.truncate(x.len() - amount);
        y.drain(0..amount);
    } else if delay < 0 {
        let amount = delay.unsigned_abs();
        if amount >= x.len() || amount >= y.len() {
            bail!(
                "latency {} is too large for pair length input={} output={}",
                delay,
                x.len(),
                y.len()
            );
        }
        x.drain(0..amount);
        y.truncate(y.len() - amount);
    }
    Ok(())
}

fn has_required_pre_silence(x: &[f32], sr: f32) -> bool {
    has_preceding_silence(x, ((0.4_f32 * sr).round() as usize).min(x.len()), sr)
}

fn has_preceding_silence(x: &[f32], start: usize, sr: f32) -> bool {
    let silent_samples = (0.4_f32 * sr).round() as usize;
    let check_start = start.saturating_sub(silent_samples).min(x.len());
    let check_end = start.min(x.len());
    x[check_start..check_end]
        .iter()
        .all(|sample| *sample == 0.0)
}

fn choose_final_latency(latency: &A2LatencyCalibration) -> Result<usize> {
    let user = latency.manual;
    let analyzed = latency.recommended;
    if let Some(u) = user {
        if let Some(a) = analyzed
            && u == a
        {}
        return Ok(u);
    }
    if let Some(a) = analyzed {
        return Ok(a);
    }
    bail!("no latency available: provide --user-latency or enable detectable A2 input")
}

fn run_a2_checks(
    input_path: &Path,
    input_sr: f32,
    output_path: &Path,
    output_sr: f32,
    x: &[f32],
    y: &[f32],
    detected: &Option<String>,
) -> Result<()> {
    let is_proteus = detected.as_ref().is_some_and(|d| d.contains("proteus"));
    let expected_sr = if is_proteus { 44_100.0 } else { 48_000.0 };
    let min_input_secs = if is_proteus { 20 } else { 30 };
    let min_output_secs = 11;
    if (input_sr - expected_sr).abs() > f32::EPSILON {
        bail!(
            "A2 strict: input must be {}Hz, got {}",
            expected_sr,
            input_sr
        );
    }
    if (output_sr - expected_sr).abs() > f32::EPSILON {
        bail!(
            "A2 strict: output must be {}Hz, got {}",
            expected_sr,
            output_sr
        );
    }
    if x.len() < min_input_secs * (expected_sr as usize) {
        bail!("A2 strict: input too short (need >= {}s)", min_input_secs);
    }

    if y.len() < min_output_secs * (expected_sr as usize) {
        bail!(
            "A2 strict: output too short for latency+validation requirements ({})",
            output_path.display()
        );
    }
    if let Some(d) = detected
        && !d.contains("proteus")
    {
        bail!(
            "A2 strict: input does not match Proteus/A2 known pattern: {} ({})",
            d,
            input_path.display()
        );
    }
    Ok(())
}

fn analyze_a2_latency(
    x: &[f32],
    y: &[f32],
    user_latency: Option<usize>,
    detected_version: Option<&str>,
) -> A2LatencyCalibration {
    if let Some(d) = detected_version
        && let Some(version_delays) = estimate_latency_from_known_blips(y, d)
    {
        let recommended_raw = median_isize(&version_delays) - 1;
        let recommended = recommended_raw.max(0) as usize;
        let mut warn = A2Warnings {
            not_detected: false,
            matches_lookahead: version_delays.contains(&-1000),
            ..Default::default()
        };
        let min_d = *version_delays
            .iter()
            .min()
            .unwrap_or(&(recommended as isize));
        let max_d = *version_delays
            .iter()
            .max()
            .unwrap_or(&(recommended as isize));
        warn.disagreement_too_high = (max_d - min_d).unsigned_abs() >= 20;
        if let Some(m) = user_latency {
            warn.disagreement_too_high |= recommended.abs_diff(m) > 512;
        }
        return A2LatencyCalibration {
            algorithm_version: Some(1),
            delays: version_delays,
            safety_factor: Some(1),
            recommended: Some(recommended),
            manual: user_latency,
            warnings: warn,
        };
    }

    let win = 2048usize.min(x.len()).min(y.len());
    if win < 256 {
        return A2LatencyCalibration {
            algorithm_version: None,
            delays: Vec::new(),
            safety_factor: None,
            recommended: None,
            manual: user_latency,
            warnings: A2Warnings {
                not_detected: true,
                disagreement_too_high: false,
                matches_lookahead: false,
            },
        };
    }
    let max_lag = 8192usize.min(y.len().saturating_sub(win + 1));
    let mut best_lag = 0usize;
    let mut best = f64::NEG_INFINITY;
    for lag in 0..=max_lag {
        let mut c = 0.0_f64;
        for i in 0..win {
            c += (x[i] as f64) * (y[i + lag] as f64);
        }
        if c > best {
            best = c;
            best_lag = lag;
        }
    }
    let mut warn = A2Warnings {
        not_detected: best <= 0.0,
        matches_lookahead: best_lag <= 8,
        ..Default::default()
    };
    if let Some(m) = user_latency {
        let diff = best_lag.abs_diff(m);
        warn.disagreement_too_high = diff > 512;
    }
    A2LatencyCalibration {
        algorithm_version: None,
        delays: vec![best_lag as isize],
        safety_factor: None,
        recommended: if warn.not_detected {
            None
        } else {
            Some(best_lag)
        },
        manual: user_latency,
        warnings: warn,
    }
}

fn run_a2_data_checks(
    x: &[f32],
    y: &[f32],
    args: &Args,
    detected_version: Option<&str>,
    latency: usize,
) -> A2DataChecks {
    let max_abs = |v: &[f32]| v.iter().fold(0.0_f32, |m, &s| m.max(s.abs()));
    let mean = |v: &[f32]| -> f32 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().copied().sum::<f32>() / (v.len() as f32)
        }
    };
    let rms_v = |v: &[f32]| rms(v);
    let clipped_input = max_abs(x) >= 0.999;
    let clipped_output = max_abs(y) >= 0.999;
    let dc_in = mean(x);
    let dc_out = mean(y);
    let n = x.len().min(y.len().saturating_sub(latency));
    let signal = if n > 0 {
        rms_v(&y[latency..latency + n]).max(1.0e-9)
    } else {
        1.0e-9
    };
    let mut err_sq = 0.0_f64;
    for i in 0..n {
        let e = (y[i + latency] - x[i]) as f64;
        err_sq += e * e;
    }
    let noise = ((err_sq / (n.max(1) as f64)).sqrt() as f32).max(1.0e-9);
    let snr_db = 20.0 * (signal / noise).log10();
    let mut passed = !clipped_input
        && !clipped_output
        && dc_in.abs() <= args.a2_max_dc_offset
        && dc_out.abs() <= args.a2_max_dc_offset
        && snr_db >= args.a2_min_snr_db;

    let sr = 48_000usize;
    let t_blips = 2 * sr;
    let t_validate = 9 * sr;
    let mut replicate_esr = None;
    let mut blip_start_esr = None;
    let mut blip_end_esr = None;
    let mut blip_cross_1_esr = None;
    let mut blip_cross_2_esr = None;
    let mut version = None;
    if detected_version.is_some_and(|v| v.contains("v1.0.0") || v.contains("v1.1.1")) {
        version = Some(1);

        passed = true;
    }
    if detected_version.is_some_and(|v| v.contains("v2.0.0")) && y.len() > t_blips + 2 * t_validate
    {
        version = Some(2);
        let s1 = y.len() - (t_blips + 2 * t_validate);
        let e1 = y.len() - (t_blips + t_validate);
        let s2 = y.len() - (t_blips + t_validate);
        let e2 = y.len() - t_blips;
        let rep_esr = esr(&y[s1..e1], &y[s2..e2]);
        replicate_esr = Some(rep_esr);
        if rep_esr > 1.0e-2 {
            passed = false;
        }
    }
    if detected_version.is_some_and(|v| v.contains("v2.0.0")) {
        version = Some(2);

        let d = latency as isize;
        let i0 = resolve_blip_anchor(y.len(), 24_000, d);
        let i1 = resolve_blip_anchor(y.len(), 72_000, d);
        let j0 = resolve_blip_anchor(y.len(), -72_000, d);
        let j1 = resolve_blip_anchor(y.len(), -24_000, d);
        if let (Some(i0), Some(i1), Some(j0), Some(j1)) = (i0, i1, j0, j1) {
            let (ok0, a0, a1) = blip_window_pair(y, i0, i1);
            let (ok1, b0, b1) = blip_window_pair(y, j0, j1);
            if !(ok0 && ok1) {
            } else {
                let e_start = esr(&a0, &a1);
                let e_end = esr(&b0, &b1);
                let e_cross_1 = esr(&a0, &b0);
                let e_cross_2 = esr(&a1, &b1);
                blip_start_esr = Some(e_start);
                blip_end_esr = Some(e_end);
                blip_cross_1_esr = Some(e_cross_1);
                blip_cross_2_esr = Some(e_cross_2);
                if e_start >= 1.0e-2
                    || e_end >= 1.0e-2
                    || e_cross_1 >= 1.0e-2
                    || e_cross_2 >= 1.0e-2
                {
                    passed = false;
                }
            }
        }
    }
    if detected_version.is_some_and(|v| v.contains("v3.0.0")) && y.len() >= t_validate {
        version = Some(3);

        let n_in = x.len();
        if n_in >= t_validate && y.len() >= n_in {
            let y_val_1 = &y[..t_validate];
            let y_val_2 = &y[n_in - t_validate..n_in];
            let rep_esr = esr(y_val_1, y_val_2);
            replicate_esr = Some(rep_esr);
            if rep_esr > 1.0e-2 {
                passed = false;
            }
        }
    }
    if detected_version.is_some_and(|v| v.contains("proteus")) {
        version = Some(4);
        let required_length = ((1.0 + 10.0) * 44_100.0) as usize;
        if y.len() < required_length {
            passed = false;
        }
    }
    if let Some(v) = version
        && v != 3
        && !args.ignore_data_checks
    {
        passed = false;
    }
    A2DataChecks {
        version,
        clipped_input,
        clipped_output,
        dc_offset_input: dc_in,
        dc_offset_output: dc_out,
        snr_db,
        replicate_esr,
        blip_start_esr,
        blip_end_esr,
        blip_cross_1_esr,
        blip_cross_2_esr,
        passed,
    }
}

fn blip_window_pair(y: &[f32], p0: isize, p1: isize) -> (bool, Vec<f32>, Vec<f32>) {
    let start = -10isize;
    let end = 1000isize;
    let w0s = p0 + start;
    let w0e = p0 + end;
    let w1s = p1 + start;
    let w1e = p1 + end;
    if w0s < 0 || w1s < 0 || w0e > y.len() as isize || w1e > y.len() as isize {
        return (false, Vec::new(), Vec::new());
    }
    let a = y[w0s as usize..w0e as usize].to_vec();
    let b = y[w1s as usize..w1e as usize].to_vec();
    (true, a, b)
}

fn resolve_blip_anchor(len: usize, anchor: isize, delay: isize) -> Option<isize> {
    let base = if anchor >= 0 {
        anchor
    } else {
        len as isize + anchor
    };
    let p = base + delay;
    if p < 0 || p >= len as isize {
        None
    } else {
        Some(p)
    }
}

fn esr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return f32::INFINITY;
    }
    let mut num = Kahan::default();
    let mut den = Kahan::default();
    for i in 0..n {
        let e = (a[i] - b[i]) as f64;
        num.add(e * e);
        den.add((b[i] as f64) * (b[i] as f64));
    }
    if den.sum <= 1.0e-18 {
        f32::INFINITY
    } else {
        (num.sum / den.sum) as f32
    }
}

fn estimate_latency_from_known_blips(y: &[f32], detected_version: &str) -> Option<Vec<isize>> {
    let (rate, first_blips_start, t_blips, blips, noise_interval): (
        usize,
        usize,
        usize,
        Vec<isize>,
        (usize, usize),
    ) = if detected_version.contains("v2.0.0") {
        (48_000, 0, 96_000, vec![24_000, 72_000], (12_000, 18_000))
    } else if detected_version.contains("v3.0.0") {
        (
            48_000,
            480_000,
            96_000,
            vec![504_000, 552_000],
            (492_000, 498_000),
        )
    } else if detected_version.contains("proteus") {
        (44_100, 1, 44_099, vec![22_050], (6_000, 12_000))
    } else {
        return None;
    };
    if y.len() < first_blips_start + t_blips || rate == 0 {
        return None;
    }
    let seg = &y[first_blips_start..first_blips_start + t_blips];
    let n0 = noise_interval
        .0
        .saturating_sub(first_blips_start)
        .min(seg.len());
    let n1 = noise_interval
        .1
        .saturating_sub(first_blips_start)
        .min(seg.len());
    if n1 <= n0 + 1 {
        return None;
    }
    let background_level = seg[n0..n1].iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
    let abs_threshold = 0.0003_f32;
    let rel_threshold = 0.001_f32;
    let trigger_threshold =
        (background_level + abs_threshold).max((1.0 + rel_threshold) * background_level);
    let lookback = 10_000isize;
    let lookahead = 1_000isize;
    let mut delays: Vec<isize> = Vec::new();
    let mut scans: Vec<Vec<f32>> = Vec::new();
    for &b in &blips {
        let i_rel = b - first_blips_start as isize;
        let start_looking = i_rel - lookahead;
        let stop_looking = i_rel + lookback;
        if start_looking < 0 || stop_looking <= start_looking || stop_looking as usize > seg.len() {
            continue;
        }
        scans.push(seg[start_looking as usize..stop_looking as usize].to_vec());
    }
    if scans.is_empty() {
        return None;
    }
    let scan_len = scans[0].len();
    let mut avg = vec![0.0_f32; scan_len];
    for s in &scans {
        if s.len() != scan_len {
            return None;
        }
        for i in 0..scan_len {
            avg[i] += s[i];
        }
    }
    for v in &mut avg {
        *v /= scans.len() as f32;
    }
    for s in &scans {
        let mut hit = None;
        for (i, v) in s.iter().enumerate() {
            if v.abs() > trigger_threshold {
                hit = Some(i);
                break;
            }
        }
        if let Some(h) = hit {
            delays.push(h as isize - lookahead);
        }
    }
    if delays.is_empty() {
        let mut trigger_idx = None;
        for (i, v) in avg.iter().enumerate() {
            if v.abs() > trigger_threshold {
                trigger_idx = Some(i);
                break;
            }
        }
        let triggered = trigger_idx?;
        delays.push(triggered as isize - lookahead);
    }
    if delays.is_empty() {
        None
    } else {
        Some(delays)
    }
}

fn median_isize(v: &[isize]) -> isize {
    let mut w = v.to_vec();
    w.sort_unstable();
    w[w.len() / 2]
}

fn rms(x: &[f32]) -> f32 {
    let mut sum = Kahan::default();
    for v in x {
        sum.add((*v as f64) * (*v as f64));
    }
    ((sum.sum / (x.len().max(1) as f64)).sqrt()) as f32
}

fn dc_block_in_place(x: &mut [f32]) {
    let r = 0.995_f32;
    let mut x_prev = 0.0_f32;
    let mut y_prev = 0.0_f32;
    for s in x.iter_mut() {
        let y = *s - x_prev + r * y_prev;
        x_prev = *s;
        y_prev = y;
        *s = y;
    }
}

fn detect_known_input_version(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
    let strong = format!("{:x}", md5::compute(&bytes));
    let strong_version = match strong.as_str() {
        "4d54a958861bf720ec4637f43d44a7ef" => "v1.0.0",
        "7c3b6119c74465f79d96c761a0e27370" => "v1.1.1",
        "ede3b9d82135ce10c7ace3bb27469422" => "v2.0.0",
        "36cd1af62985c2fac3e654333e36431e" => "v3.0.0",
        "80e224bd5622fd6153ff1fd9f34cb3bd" => "proteus",
        _ => "",
    };
    if !strong_version.is_empty() {
        return Ok(format!("strong:{strong_version}:{strong}"));
    }

    let (x, sr) = read_wav_mono(path)?;
    let sec = sr.round() as usize;
    if sec == 0 {
        return Ok(format!("unknown:sr={sr}:{strong}"));
    }
    let hash_segment = |start: usize, len: usize| -> String {
        let s = start.min(x.len());
        let e = (s + len).min(x.len());
        let mut buf = Vec::with_capacity((e - s) * 4);
        for v in &x[s..e] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        format!("{:x}", md5::compute(buf))
    };

    let weak = if sec == 48_000 {
        let v1_start = hash_segment(0, 7 * sec);
        let v1_end = hash_segment(x.len().saturating_sub(9 * sec), 9 * sec);

        let v2_start = v1_start.clone();
        let v2_end = hash_segment(x.len().saturating_sub(19 * sec), 19 * sec);

        let v3_start = hash_segment(0, 17 * sec);
        let v3_end = hash_segment(x.len().saturating_sub(9 * sec), 9 * sec);
        if (v3_start.as_str(), v3_end.as_str())
            == (
                "dadb5d62f6c3973a59bf01439799809b",
                "8458126969a3f9d8e19a53554eb1fd52",
            )
        {
            "v3.0.0"
        } else if (v2_start.as_str(), v2_end.as_str())
            == (
                "1c4d94fbcb47e4d820bef611c1d4ae65",
                "28694e7bf9ab3f8ae6ef86e9545d4663",
            )
        {
            "v2.0.0"
        } else if (v1_start.as_str(), v1_end.as_str())
            == (
                "bb4e140c9299bae67560d280917eb52b",
                "9b2468fcb6e9460a399fc5f64389d353",
            )
        {
            "v1.0.0"
        } else if (v1_start.as_str(), v1_end.as_str())
            == (
                "9f20c6b5f7fef68dd88307625a573a14",
                "8458126969a3f9d8e19a53554eb1fd52",
            )
        {
            "v1.1.1"
        } else {
            "unknown"
        }
    } else if sec == 44_100 {
        let v4_head = hash_segment(0, sec);
        if v4_head == "46151c8030798081acc00a725325a07d" {
            "proteus"
        } else {
            "unknown"
        }
    } else {
        "unknown"
    };
    Ok(format!("weak:{weak}:{strong}"))
}

fn lr_at(args: &Args, step: usize) -> f32 {
    let mut lr = match args.lr_schedule {
        LrSchedule::Constant => args.learning_rate,
        LrSchedule::Cosine => {
            let t = (step as f32) / (args.steps.max(1) as f32);
            let c = (std::f32::consts::PI * t).cos();
            args.learning_rate * 0.5 * (1.0 + c)
        }
        LrSchedule::Exponential => {
            let gamma = (1.0 - args.lr_decay).clamp(0.0, 0.999999);
            args.learning_rate * gamma.powf(step as f32)
        }
    };
    if args.warmup_steps > 0 && step <= args.warmup_steps {
        lr *= (step as f32) / (args.warmup_steps as f32);
    }
    lr.max(args.min_learning_rate)
}

fn loss_value_and_grad(
    args: &Args,
    y: f32,
    yhat: f32,
    y_prev: f32,
    yhat_prev: f32,
    n: usize,
) -> (f32, f32) {
    losses::loss_value_and_grad(
        losses::LossConfig {
            kind: args.loss,
            mask_first: args.loss_mask_first,
            pre_emph_weight: args.loss_pre_emph_weight,
            pre_emph_coef: args.loss_pre_emph_coef,
            dc_weight: args.loss_dc_weight,
            fit_mrstft: args.fit_mrstft,
        },
        y,
        yhat,
        y_prev,
        yhat_prev,
        n,
    )
}

fn mrstft_frame_loss(x: &[f32], y: &[f32], n: usize) -> f32 {
    losses::mrstft_frame_loss(x, y, n)
}

fn validate_linear_checkpoint(model: &LinearFirModel, args: &Args) -> Result<()> {
    if model.weights.len() != args.taps {
        bail!(
            "Linear checkpoint has {} taps, but the current configuration requires {}",
            model.weights.len(),
            args.taps
        );
    }
    Ok(())
}

fn validate_convnet_checkpoint(model: &SimpleConvNetModel, args: &Args) -> Result<()> {
    let expected_blocks = args.convnet_blocks.max(1);
    if model.blocks.len() != expected_blocks
        || model.channels != args.convnet_channels
        || model.groups != args.convnet_groups
        || model.tanh != args.convnet_tanh
        || model.batchnorm != args.convnet_batchnorm
    {
        bail!("ConvNet checkpoint dimensions or configuration do not match the current trainer");
    }
    if model.head_w.len() != model.channels
        || model.blocks.iter().enumerate().any(|(layer, block)| {
            block.b.len() != model.channels
                || block.w.len() != convnet_block_storage_len(model, layer)
        })
    {
        bail!("ConvNet checkpoint has invalid parameter dimensions");
    }
    Ok(())
}

fn validate_lstm_checkpoint(model: &SimpleLstmModel, args: &Args) -> Result<()> {
    let hidden = args.lstm_hidden.max(1);
    let layers = args.lstm_layers.max(1);
    let input_weights = 4 * hidden;
    let recurrent_weights = 4 * hidden * hidden;
    let expected_w_ih = input_weights * (1 + layers.saturating_sub(1) * hidden);
    let expected_w_hh = recurrent_weights * layers;
    let expected_bias = 4 * hidden * layers;
    if model.w_ih.len() != expected_w_ih
        || model.w_hh.len() != expected_w_hh
        || model.b_ih.len() != expected_bias
        || model.b_hh.len() != expected_bias
        || model.initial_hidden.len() != layers * hidden
        || model.initial_cell.len() != layers * hidden
        || model.head_w.len() != hidden
    {
        bail!("LSTM checkpoint dimensions do not match the current trainer");
    }
    Ok(())
}

fn validate_wavenet_checkpoint(model: &SimpleWaveNetModel, args: &Args) -> Result<()> {
    let expected_depth = args.convnet_blocks.max(1);
    if model.dilations.len() != expected_depth
        || model.filter_w.len() != expected_depth
        || (!model.filter_now_w.is_empty() && model.filter_now_w.len() != expected_depth)
        || model.gate_w.len() != expected_depth
        || (!model.gate_now_w.is_empty() && model.gate_now_w.len() != expected_depth)
        || model.res_w.len() != expected_depth
        || model.skip_w.len() != expected_depth
    {
        bail!("WaveNet checkpoint dimensions do not match the current trainer");
    }
    Ok(())
}

fn train_linear(split: &[SplitPair], args: &Args, backend: Backend) -> Result<LinearFirModel> {
    let mut cb = CallbackState::default();
    let mut bus = default_callback_bus(args);
    bus.on_train_start(args);
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut w = vec![0.0_f32; args.taps];
    let mut b = 0.0_f32;
    initialize_linear_model(&mut w, &mut b, &mut rng);
    let inv_bs = 1.0 / ((args.batch_size * args.sequence_output_size) as f32);
    let mut start_step = 1usize;
    let mut resume_best_esr: Option<f32> = None;
    let mut resume_stale: Option<usize> = None;
    let mut resume_best: Option<LinearFirModel> = None;
    let mut opt = LinearOptState {
        vw: vec![0.0; args.taps],
        vb: 0.0,
        adam_mw: vec![0.0; args.taps],
        adam_vw: vec![0.0; args.taps],
        adam_mb: 0.0,
        adam_vb: 0.0,
    };
    if let Some(ckpt) = maybe_load_checkpoint(args)? {
        require_checkpoint_architecture(&ckpt, "Linear")?;
        let Some(m) = ckpt.linear else {
            bail!("Linear checkpoint is missing its model payload");
        };
        validate_linear_checkpoint(&m, args)?;
        {
            w = m.weights;
            b = m.bias;
            resume_best = ckpt.best_linear;
            start_step = ckpt.step.saturating_add(1);
            resume_best_esr = ckpt.best_esr;
            resume_stale = ckpt.stale_evals;
            if let Some(o) = ckpt.linear_opt {
                opt = o;
                if opt.vw.len() != w.len() {
                    opt.vw = vec![0.0; w.len()];
                }
                if opt.adam_mw.len() != w.len() {
                    opt.adam_mw = vec![0.0; w.len()];
                    opt.adam_vw = vec![0.0; w.len()];
                }
            }
        }
    }
    let use_vulkan = matches!(backend, Backend::Vulkan(_))
        && matches!(args.loss, LossKind::Mse)
        && split.len() == 1
        && matches!(args.lr_schedule, LrSchedule::Constant)
        && args.warmup_steps == 0
        && args.min_learning_rate <= 0.0
        && args.weight_decay == 0.0
        && args.grad_clip == 0.0
        && args.sequence_output_size == 1
        && !args.resume_checkpoint;

    let mut vk = match (backend, use_vulkan) {
        (Backend::Vulkan(vk), true) => Some(VulkanLinearTrainer::new(
            vk,
            VulkanLinearInit {
                taps: args.taps,
                batch_size: args.batch_size,
                x: &split[0].pair.x,
                y: &split[0].pair.y,
                weights: &w,
                bias: b,
                learning_rate: args.learning_rate,
            },
        )?),
        _ => None,
    };

    if !use_vulkan {
        matches!(args.device, Device::Vulkan);
    }

    let (mut best_w, mut best_b, mut best_esr, mut stale) = (
        resume_best
            .as_ref()
            .map_or_else(|| w.clone(), |m| m.weights.clone()),
        resume_best.as_ref().map_or(b, |m| m.bias),
        resume_best_esr.unwrap_or(f32::INFINITY),
        resume_stale.unwrap_or(0usize),
    );
    if start_step > 1 {
        bus.on_resume(start_step);
    }

    for step in start_step..=args.steps {
        let epoch_len = args.eval_every_steps.max(1);
        let epoch = ((step - 1) / epoch_len) + 1;
        if epoch != cb.epoch {
            cb.epoch = epoch;
            callback_on_epoch_start(epoch);
            bus.on_phase_start(Phase::Train, epoch);
        }
        let mut batch_loss = 0.0_f32;

        if let Some(vk_t) = &mut vk {
            let idx = sample_indices(split, args.batch_size, &mut rng, true)?;
            batch_loss = vk_t.train_step(&idx)?;
            let (wk, bk) = vk_t.current_params()?;
            w = wk;
            b = bk;
        } else {
            let lr = lr_at(args, step);
            let mut grad_w = vec![0.0_f32; args.taps];
            let mut grad_b = 0.0_f32;
            for _ in 0..args.batch_size {
                let (p, output_start) = if args.sequence_output_size == 1 {
                    sample_one_cfg(split, &mut rng, true, args)?
                } else {
                    sample_sequence_one(
                        split,
                        &mut rng,
                        true,
                        args.taps,
                        args.sequence_output_size,
                        args.batch_size,
                    )?
                };
                for offset in 0..args.sequence_output_size {
                    let n = output_start + offset;
                    let yhat = linear_predict_sample(&w, b, &p.x, n)?;
                    let y_prev = if n > 0 { p.y[n - 1] } else { p.y[n] };
                    let x_prev = if n > 0 { p.x[n - 1] } else { p.x[n] };
                    let (e_loss, g) = loss_value_and_grad(args, p.y[n], yhat, y_prev, x_prev, n);
                    batch_loss += e_loss * e_loss;
                    if args.fit_mrstft {
                        batch_loss += mrstft_frame_loss(&p.x, &p.y, n);
                    }
                    for (k, gw) in grad_w.iter_mut().enumerate() {
                        *gw += g * p.x[n - k];
                    }
                    grad_b += g;
                }
            }
            for i in 0..w.len() {
                let mut g = grad_w[i] * inv_bs;
                if args.weight_decay > 0.0 {
                    g += args.weight_decay * w[i];
                }
                g = clip(g, args.grad_clip);
                match args.optimizer {
                    OptimizerKind::Sgd => {
                        sgd_momentum_update(&mut w[i], &mut opt.vw[i], g, lr, args.momentum);
                    }
                    OptimizerKind::Adam => {
                        adam_update_scalar(
                            &mut w[i],
                            g,
                            &mut opt.adam_mw[i],
                            &mut opt.adam_vw[i],
                            lr,
                            step,
                            ADAM_CONFIG,
                        );
                    }
                }
            }
            let gb = clip(grad_b * inv_bs + args.weight_decay * b, args.grad_clip);
            match args.optimizer {
                OptimizerKind::Sgd => {
                    sgd_momentum_update(&mut b, &mut opt.vb, gb, lr, args.momentum);
                }
                OptimizerKind::Adam => {
                    adam_update_scalar(
                        &mut b,
                        gb,
                        &mut opt.adam_mb,
                        &mut opt.adam_vb,
                        lr,
                        step,
                        ADAM_CONFIG,
                    );
                }
            }
        }
        callback_on_batch_end(step, batch_loss * inv_bs);
        bus.on_batch_end(
            Phase::Train,
            &StepMetrics {
                step,
                epoch,
                loss: batch_loss * inv_bs,
                train_esr: None,
                val_esr: None,
                test_esr: None,
                predict_mse: None,
            },
        );

        if should_run_eval(args, step) {
            let train_esr = eval_esr_linear(split, &w, b, args.taps, true);
            let val_esr = eval_esr_linear(split, &w, b, args.taps, false);
            if val_esr + args.early_stop_min_delta < best_esr {
                best_esr = val_esr;
                best_w.clone_from(&w);
                best_b = b;
                stale = 0;
            } else {
                stale += 1;
            }
            callback_on_validation_end(&mut cb, step, val_esr);
            bus.on_phase_start(Phase::Validation, epoch);
            bus.on_validation_end(&StepMetrics {
                step,
                epoch,
                loss: batch_loss * inv_bs,
                train_esr: Some(train_esr),
                val_esr: Some(val_esr),
                test_esr: None,
                predict_mse: None,
            });
            if stale >= args.early_stop_patience {
                bus.on_interrupt(step);
                break;
            }
            if args.threshold_esr.is_some_and(|t| val_esr <= t) {
                bus.on_interrupt(step);
                break;
            }
        }
        maybe_save_checkpoint(
            args,
            &TrainingCheckpoint {
                architecture: "Linear".to_string(),
                step,
                rng_seed: args.seed,
                linear: Some(LinearFirModel {
                    weights: w.clone(),
                    bias: b,
                }),
                convnet: None,
                lstm: None,
                wavenet: None,
                packed_wavenet: None,
                linear_opt: Some(opt.clone()),
                convnet_opt: None,
                lstm_opt: None,
                wavenet_opt: None,
                best_linear: Some(LinearFirModel {
                    weights: best_w.clone(),
                    bias: best_b,
                }),
                best_convnet: None,
                best_lstm: None,
                best_wavenet: None,
                best_esr: Some(best_esr),
                stale_evals: Some(stale),
            },
            step,
        )?;
    }
    callback_on_train_end(&cb);
    bus.on_phase_start(Phase::Test, cb.epoch.max(1));
    let test_esr = eval_esr_linear(split, &best_w, best_b, args.taps, false);
    bus.on_test_end(&StepMetrics {
        step: args.steps,
        epoch: cb.epoch.max(1),
        loss: 0.0,
        train_esr: None,
        val_esr: None,
        test_esr: Some(test_esr),
        predict_mse: None,
    });
    bus.on_phase_end(Phase::Test, cb.epoch.max(1));
    bus.on_phase_start(Phase::Predict, cb.epoch.max(1));
    let pmse = predict_mse_linear(split, &best_w, best_b, args.taps);
    bus.on_predict_end(&StepMetrics {
        step: args.steps,
        epoch: cb.epoch.max(1),
        loss: 0.0,
        train_esr: None,
        val_esr: None,
        test_esr: None,
        predict_mse: Some(pmse),
    });
    bus.on_phase_end(Phase::Predict, cb.epoch.max(1));
    bus.on_train_end();

    Ok(LinearFirModel {
        weights: best_w,
        bias: best_b,
    })
}

fn train_simple_convnet(
    split: &[SplitPair],
    args: &Args,
    backend: Backend,
) -> Result<SimpleConvNetModel> {
    let mut cb = CallbackState::default();
    let mut bus = default_callback_bus(args);
    bus.on_train_start(args);
    let mut rng = StdRng::seed_from_u64(args.seed);
    let c = args.convnet_channels;
    let g = args.convnet_groups;
    let mut model = SimpleConvNetModel {
        blocks: (0..args.convnet_blocks.max(1))
            .map(|layer| ConvBlock {
                w: vec![
                    0.0;
                    c * if layer == 0 { 1 } else { c / g } * 2
                        + if args.convnet_batchnorm { 3 * c + 1 } else { 0 }
                ],
                b: vec![0.0; c],
            })
            .collect(),
        dilations: (0..args.convnet_blocks.max(1))
            .map(|index| 1usize << index.min(10))
            .collect(),
        head_w: vec![0.0; c],
        head_b: 0.0,
        tanh: args.convnet_tanh,
        channels: c,
        groups: g,
        batchnorm: args.convnet_batchnorm,
    };
    initialize_convnet_model(&mut model, &mut rng);
    let mut start_step = 1usize;
    let mut resume_best_esr: Option<f32> = None;
    let mut resume_stale: Option<usize> = None;
    let mut resume_best: Option<SimpleConvNetModel> = None;
    let mut opt = ConvNetOptState {
        v_w_delay: vec![0.0; model.blocks.iter().map(|b| b.w.len()).sum()],
        v_w_now: vec![],
        v_b: vec![0.0; model.blocks.iter().map(|b| b.b.len()).sum()],
        v_head_w: 0.0,
        v_head_b: 0.0,
        v_head_w_all: vec![0.0; model.head_w.len()],
        adam_m_w: vec![0.0; model.blocks.iter().map(|b| b.w.len()).sum()],
        adam_v_w: vec![0.0; model.blocks.iter().map(|b| b.w.len()).sum()],
        adam_m_b: vec![0.0; model.blocks.iter().map(|b| b.b.len()).sum()],
        adam_v_b: vec![0.0; model.blocks.iter().map(|b| b.b.len()).sum()],
        adam_m_head_w: 0.0,
        adam_v_head_w: 0.0,
        adam_m_head_w_all: vec![0.0; model.head_w.len()],
        adam_v_head_w_all: vec![0.0; model.head_w.len()],
        adam_m_head_b: 0.0,
        adam_v_head_b: 0.0,
    };
    if let Some(ckpt) = maybe_load_checkpoint(args)? {
        require_checkpoint_architecture(&ckpt, "ConvNet")?;
        let Some(m) = ckpt.convnet else {
            bail!("ConvNet checkpoint is missing its model payload");
        };
        validate_convnet_checkpoint(&m, args)?;
        {
            model = m;
            resume_best = ckpt.best_convnet;
            start_step = ckpt.step.saturating_add(1);
            resume_best_esr = ckpt.best_esr;
            resume_stale = ckpt.stale_evals;
            if let Some(o) = ckpt.convnet_opt {
                opt = o;
            }
        }
    }
    if opt.v_head_w_all.len() != model.head_w.len() {
        opt.v_head_w_all = vec![0.0; model.head_w.len()];
    }
    let block_w_len = model.blocks.iter().map(|block| block.w.len()).sum();
    let block_b_len = model.blocks.iter().map(|block| block.b.len()).sum();
    opt.v_w_delay.resize(block_w_len, 0.0);
    opt.v_b.resize(block_b_len, 0.0);
    opt.adam_m_w.resize(block_w_len, 0.0);
    opt.adam_v_w.resize(block_w_len, 0.0);
    opt.adam_m_b.resize(block_b_len, 0.0);
    opt.adam_v_b.resize(block_b_len, 0.0);
    if opt.adam_m_head_w_all.len() != model.head_w.len() {
        opt.adam_m_head_w_all = vec![0.0; model.head_w.len()];
    }
    if opt.adam_v_head_w_all.len() != model.head_w.len() {
        opt.adam_v_head_w_all = vec![0.0; model.head_w.len()];
    }

    let inv_bs = 1.0 / ((args.batch_size * args.sequence_output_size) as f32);
    let (mut best, mut best_esr, mut stale) = (
        resume_best.unwrap_or_else(|| model.clone()),
        resume_best_esr.unwrap_or(f32::INFINITY),
        resume_stale.unwrap_or(0usize),
    );
    if start_step > 1 {
        bus.on_resume(start_step);
    }
    let use_vulkan = matches!(backend, Backend::Vulkan(_))
        && split.len() == 1
        && model.blocks.len() == 1
        && !model.tanh
        && model.channels == 1
        && model.groups == 1
        && matches!(args.loss, LossKind::Mse)
        && matches!(args.lr_schedule, LrSchedule::Constant)
        && args.warmup_steps == 0
        && args.min_learning_rate <= 0.0
        && args.weight_decay == 0.0
        && args.grad_clip == 0.0;
    let mut vk_linear = match (backend, use_vulkan) {
        (Backend::Vulkan(vk), true) => Some(VulkanLinearTrainer::new(
            vk,
            VulkanLinearInit {
                taps: 2,
                batch_size: args.batch_size,
                x: &split[0].pair.x,
                y: &split[0].pair.y,
                weights: &[0.0, 0.0],
                bias: 0.0,
                learning_rate: args.learning_rate,
            },
        )?),
        _ => None,
    };

    for step in start_step..=args.steps {
        let epoch_len = args.eval_every_steps.max(1);
        let epoch = ((step - 1) / epoch_len) + 1;
        if epoch != cb.epoch {
            cb.epoch = epoch;
            callback_on_epoch_start(epoch);
            bus.on_phase_start(Phase::Train, epoch);
        }
        let lr = lr_at(args, step);
        let mut g_head_w = vec![0.0_f32; model.head_w.len()];
        let mut g_head_b = 0.0_f32;
        let mut batch_loss = 0.0_f32;

        if let Some(vk_t) = &mut vk_linear {
            let idx = sample_indices(split, args.batch_size, &mut rng, true)?;
            batch_loss = vk_t.train_step(&idx)?;
            let (wk, bk) = vk_t.current_params()?;
            model.blocks[0].w[0] = wk[0];
            model.blocks[0].w[1] = wk[1];
            model.blocks[0].b[0] = bk;
            model.head_w[0] = 1.0;
            model.head_b = 0.0;
        } else {
            let mut g_blocks: Vec<ConvBlock> = model
                .blocks
                .iter()
                .map(|block| ConvBlock {
                    w: vec![0.0; block.w.len()],
                    b: vec![0.0; block.b.len()],
                })
                .collect();
            for _ in 0..args.batch_size {
                let (p, output_start) = if args.sequence_output_size == 1 {
                    sample_one_cfg(split, &mut rng, true, args)?
                } else {
                    sample_sequence_one(
                        split,
                        &mut rng,
                        true,
                        model_receptive_field(args),
                        args.sequence_output_size,
                        args.batch_size,
                    )?
                };
                for offset in 0..args.sequence_output_size {
                    let n = output_start + offset;
                    update_convnet_batchnorm_statistics(&mut model, &p.x, n);
                    let mut cache = HashMap::new();
                    let a_now = convnet_layer_at(
                        &model,
                        &p.x,
                        model.blocks.len() - 1,
                        n as isize,
                        &mut cache,
                    );
                    let yhat = model
                        .head_w
                        .iter()
                        .zip(a_now.iter())
                        .map(|(w, a)| w * a)
                        .sum::<f32>()
                        + model.head_b;
                    let y_prev = if n > 0 { p.y[n - 1] } else { p.y[n] };
                    let x_prev = if n > 0 { p.x[n - 1] } else { p.x[n] };
                    let (e_loss, dldy) = loss_value_and_grad(args, p.y[n], yhat, y_prev, x_prev, n);
                    batch_loss += e_loss * e_loss;
                    if args.fit_mrstft {
                        batch_loss += mrstft_frame_loss(&p.x, &p.y, n);
                    }
                    g_head_b += dldy;

                    let (sample_blocks, sample_head, _) =
                        convnet_sample_grad(&model, &p.x, n, dldy)?;
                    for (batch_block, sample_block) in g_blocks.iter_mut().zip(sample_blocks) {
                        for (gradient, sample_gradient) in
                            batch_block.w.iter_mut().zip(sample_block.w)
                        {
                            *gradient += sample_gradient;
                        }
                        for (gradient, sample_gradient) in
                            batch_block.b.iter_mut().zip(sample_block.b)
                        {
                            *gradient += sample_gradient;
                        }
                    }
                    for (gradient, sample_gradient) in g_head_w.iter_mut().zip(sample_head) {
                        *gradient += sample_gradient;
                    }
                }
            }
            let mut weight_offset = 0;
            let mut bias_offset = 0;
            let channels = model.channels;
            let groups = model.groups;
            let batchnorm = model.batchnorm;
            for (layer, (block, gradients)) in model.blocks.iter_mut().zip(g_blocks).enumerate() {
                for (index, gradient) in gradients.w.iter().enumerate() {
                    if batchnorm {
                        let input_channels = if layer == 0 { 1 } else { channels };
                        let block_groups = if layer == 0 { 1 } else { groups };
                        let convolution = channels * (input_channels / block_groups) * 2;
                        let mean = convolution;
                        let gamma = mean + 2 * channels;
                        let epsilon = gamma + channels;
                        if (mean..gamma).contains(&index) || index == epsilon {
                            continue;
                        }
                    }
                    let gradient = clip(
                        *gradient * inv_bs + args.weight_decay * block.w[index],
                        args.grad_clip,
                    );
                    match args.optimizer {
                        OptimizerKind::Sgd => {
                            opt.v_w_delay[weight_offset + index] =
                                args.momentum * opt.v_w_delay[weight_offset + index] + gradient;
                            block.w[index] -= lr * opt.v_w_delay[weight_offset + index];
                        }
                        OptimizerKind::Adam => adam_update_scalar(
                            &mut block.w[index],
                            gradient,
                            &mut opt.adam_m_w[weight_offset + index],
                            &mut opt.adam_v_w[weight_offset + index],
                            lr,
                            step,
                            ADAM_CONFIG,
                        ),
                    }
                }
                for (index, gradient) in gradients.b.iter().enumerate() {
                    let gradient = clip(*gradient * inv_bs, args.grad_clip);
                    match args.optimizer {
                        OptimizerKind::Sgd => {
                            opt.v_b[bias_offset + index] =
                                args.momentum * opt.v_b[bias_offset + index] + gradient;
                            block.b[index] -= lr * opt.v_b[bias_offset + index];
                        }
                        OptimizerKind::Adam => adam_update_scalar(
                            &mut block.b[index],
                            gradient,
                            &mut opt.adam_m_b[bias_offset + index],
                            &mut opt.adam_v_b[bias_offset + index],
                            lr,
                            step,
                            ADAM_CONFIG,
                        ),
                    }
                }
                weight_offset += block.w.len();
                bias_offset += block.b.len();
            }
        }

        if vk_linear.is_none() {
            let ghb = clip(
                g_head_b * inv_bs + args.weight_decay * model.head_b,
                args.grad_clip,
            );
            for (index, gradient) in g_head_w.iter().enumerate() {
                let ghw = clip(
                    *gradient * inv_bs + args.weight_decay * model.head_w[index],
                    args.grad_clip,
                );
                match args.optimizer {
                    OptimizerKind::Sgd => {
                        opt.v_head_w_all[index] = args.momentum * opt.v_head_w_all[index] + ghw;
                        model.head_w[index] -= lr * opt.v_head_w_all[index];
                    }
                    OptimizerKind::Adam => {
                        adam_update_scalar(
                            &mut model.head_w[index],
                            ghw,
                            &mut opt.adam_m_head_w_all[index],
                            &mut opt.adam_v_head_w_all[index],
                            lr,
                            step,
                            ADAM_CONFIG,
                        );
                    }
                }
            }
            match args.optimizer {
                OptimizerKind::Sgd => {
                    opt.v_head_b = args.momentum * opt.v_head_b + ghb;
                    model.head_b -= lr * opt.v_head_b;
                }
                OptimizerKind::Adam => adam_update_scalar(
                    &mut model.head_b,
                    ghb,
                    &mut opt.adam_m_head_b,
                    &mut opt.adam_v_head_b,
                    lr,
                    step,
                    ADAM_CONFIG,
                ),
            }
        }
        callback_on_batch_end(step, batch_loss * inv_bs);
        bus.on_batch_end(
            Phase::Train,
            &StepMetrics {
                step,
                epoch,
                loss: batch_loss * inv_bs,
                train_esr: None,
                val_esr: None,
                test_esr: None,
                predict_mse: None,
            },
        );

        if should_run_eval(args, step) {
            let train_esr = eval_esr_convnet(split, &model, true)?;
            let val_esr = eval_esr_convnet(split, &model, false)?;
            if val_esr + args.early_stop_min_delta < best_esr {
                best_esr = val_esr;
                best = model.clone();
                stale = 0;
            } else {
                stale += 1;
            }
            callback_on_validation_end(&mut cb, step, val_esr);
            bus.on_phase_start(Phase::Validation, epoch);
            bus.on_validation_end(&StepMetrics {
                step,
                epoch,
                loss: batch_loss * inv_bs,
                train_esr: Some(train_esr),
                val_esr: Some(val_esr),
                test_esr: None,
                predict_mse: None,
            });
            if stale >= args.early_stop_patience {
                bus.on_interrupt(step);
                break;
            }
            if args.threshold_esr.is_some_and(|t| val_esr <= t) {
                bus.on_interrupt(step);
                break;
            }
        }
        maybe_save_checkpoint(
            args,
            &TrainingCheckpoint {
                architecture: "ConvNet".to_string(),
                step,
                rng_seed: args.seed,
                linear: None,
                convnet: Some(model.clone()),
                lstm: None,
                wavenet: None,
                packed_wavenet: None,
                linear_opt: None,
                convnet_opt: Some(opt.clone()),
                lstm_opt: None,
                wavenet_opt: None,
                best_linear: None,
                best_convnet: Some(best.clone()),
                best_lstm: None,
                best_wavenet: None,
                best_esr: Some(best_esr),
                stale_evals: Some(stale),
            },
            step,
        )?;
    }
    callback_on_train_end(&cb);
    bus.on_phase_start(Phase::Test, cb.epoch.max(1));
    let test_esr = eval_esr_convnet(split, &best, false)?;
    bus.on_test_end(&StepMetrics {
        step: args.steps,
        epoch: cb.epoch.max(1),
        loss: 0.0,
        train_esr: None,
        val_esr: None,
        test_esr: Some(test_esr),
        predict_mse: None,
    });
    bus.on_phase_end(Phase::Test, cb.epoch.max(1));
    bus.on_phase_start(Phase::Predict, cb.epoch.max(1));
    let pmse = predict_mse_convnet(split, &best)?;
    bus.on_predict_end(&StepMetrics {
        step: args.steps,
        epoch: cb.epoch.max(1),
        loss: 0.0,
        train_esr: None,
        val_esr: None,
        test_esr: None,
        predict_mse: Some(pmse),
    });
    bus.on_phase_end(Phase::Predict, cb.epoch.max(1));
    bus.on_train_end();

    Ok(best)
}

type LstmGradient = (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    f32,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
);

fn lstm_sample_grad_with_burn_in(
    model: &SimpleLstmModel,
    input: &[f32],
    start: usize,
    backprop_start: usize,
    end: usize,
    dldy: f32,
) -> Result<LstmGradient> {
    let h = model.head_w.len();
    if h == 0 || start > backprop_start || backprop_start > end || end >= input.len() {
        bail!("invalid LSTM gradient range");
    }
    let layers = lstm_num_layers(model);
    let mut h_prev = (0..layers)
        .map(|layer| model.initial_hidden[layer * h..(layer + 1) * h].to_vec())
        .collect::<Vec<_>>();
    let mut c_prev = (0..layers)
        .map(|layer| model.initial_cell[layer * h..(layer + 1) * h].to_vec())
        .collect::<Vec<_>>();
    let mut trace = (0..layers)
        .map(|_| Vec::with_capacity(end - start + 1))
        .collect::<Vec<_>>();
    for &x_t in &input[start..=end] {
        let mut layer_input = vec![x_t];
        for layer in 0..layers {
            let (w_ih, w_hh, b_ih, b_hh) = lstm_layer_offsets(model, layer);
            let input_size = layer_input.len();
            let mut i = vec![0.0; h];
            let mut f = vec![0.0; h];
            let mut g = vec![0.0; h];
            let mut o = vec![0.0; h];
            let mut c = vec![0.0; h];
            let mut h_now = vec![0.0; h];
            for unit in 0..h {
                let rows = [unit, h + unit, 2 * h + unit, 3 * h + unit];
                let mut z = [0.0; 4];
                for (gate, row) in rows.into_iter().enumerate() {
                    z[gate] = model.b_ih[b_ih + row]
                        + model.b_hh[b_hh + row]
                        + (0..input_size)
                            .map(|j| model.w_ih[w_ih + row * input_size + j] * layer_input[j])
                            .sum::<f32>()
                        + (0..h)
                            .map(|j| model.w_hh[w_hh + row * h + j] * h_prev[layer][j])
                            .sum::<f32>();
                }
                i[unit] = 1.0 / (1.0 + (-z[0]).exp());
                f[unit] = 1.0 / (1.0 + (-z[1]).exp());
                g[unit] = z[2].tanh();
                o[unit] = 1.0 / (1.0 + (-z[3]).exp());
                c[unit] = f[unit] * c_prev[layer][unit] + i[unit] * g[unit];
                h_now[unit] = o[unit] * c[unit].tanh();
            }
            trace[layer].push(LstmTraceStep {
                x: layer_input,
                h_prev: h_prev[layer].clone(),
                c_prev: c_prev[layer].clone(),
                i,
                f,
                g,
                o,
                c: c.clone(),
                h: h_now.clone(),
            });
            h_prev[layer] = h_now.clone();
            c_prev[layer] = c;
            layer_input = h_now;
        }
    }

    let mut g_ih = vec![0.0; model.w_ih.len()];
    let mut g_hh = vec![0.0; model.w_hh.len()];
    let mut gb_ih = vec![0.0; model.b_ih.len()];
    let mut gb_hh = vec![0.0; model.b_hh.len()];
    let ghw = trace[layers - 1]
        .last()
        .unwrap()
        .h
        .iter()
        .map(|v| dldy * *v)
        .collect();
    let mut dh_next = vec![vec![0.0; h]; layers];
    let mut dc_next = vec![vec![0.0; h]; layers];
    let mut initial_hidden_grad = vec![0.0; layers * h];
    let mut initial_cell_grad = vec![0.0; layers * h];
    for step_index in (0..=end - start).rev() {
        if step_index + start < backprop_start {
            break;
        }
        let mut dh_from_upper = vec![vec![0.0; h]; layers];
        for layer in (0..layers).rev() {
            let step = &trace[layer][step_index];
            let (w_ih, w_hh, b_ih, b_hh) = lstm_layer_offsets(model, layer);
            let input_size = step.x.len();
            let mut dh = dh_next[layer].clone();
            for (dst, src) in dh.iter_mut().zip(&dh_from_upper[layer]) {
                *dst += *src;
            }
            if layer == layers - 1 && step_index + start == end {
                for (unit, dh_value) in dh.iter_mut().enumerate() {
                    *dh_value += dldy * model.head_w[unit];
                }
            }
            let mut dh_prev = vec![0.0; h];
            let mut dc_prev = vec![0.0; h];
            for unit in 0..h {
                let tanh_c = step.c[unit].tanh();
                let dc = dh[unit] * step.o[unit] * (1.0 - tanh_c * tanh_c) + dc_next[layer][unit];
                let gates = [
                    dc * step.g[unit] * step.i[unit] * (1.0 - step.i[unit]),
                    dc * step.c_prev[unit] * step.f[unit] * (1.0 - step.f[unit]),
                    dc * step.i[unit] * (1.0 - step.g[unit] * step.g[unit]),
                    dh[unit] * tanh_c * step.o[unit] * (1.0 - step.o[unit]),
                ];
                for (gate, gradient) in gates.into_iter().enumerate() {
                    let row = gate * h + unit;
                    gb_ih[b_ih + row] += gradient;
                    gb_hh[b_hh + row] += gradient;
                    for j in 0..input_size {
                        g_ih[w_ih + row * input_size + j] += gradient * step.x[j];
                        if layer > 0 {
                            dh_from_upper[layer - 1][j] +=
                                model.w_ih[w_ih + row * input_size + j] * gradient;
                        }
                    }
                    for hidden in 0..h {
                        g_hh[w_hh + row * h + hidden] += gradient * step.h_prev[hidden];
                        dh_prev[hidden] += model.w_hh[w_hh + row * h + hidden] * gradient;
                    }
                }
                dc_prev[unit] = dc * step.f[unit];
            }
            dh_next[layer] = dh_prev;
            dc_next[layer] = dc_prev;
        }
    }
    if start == backprop_start {
        for layer in 0..layers {
            initial_hidden_grad[layer * h..(layer + 1) * h].copy_from_slice(&dh_next[layer]);
            initial_cell_grad[layer * h..(layer + 1) * h].copy_from_slice(&dc_next[layer]);
        }
    }
    let final_h = trace[layers - 1].last().unwrap().h.clone();
    Ok((
        g_ih,
        g_hh,
        gb_ih,
        gb_hh,
        ghw,
        dldy,
        final_h,
        initial_hidden_grad,
        initial_cell_grad,
    ))
}

pub fn lstm_sample_grad(
    model: &SimpleLstmModel,
    input: &[f32],
    start: usize,
    end: usize,
    dldy: f32,
) -> Result<LstmGradient> {
    lstm_sample_grad_with_burn_in(model, input, start, start, end, dldy)
}

fn train_simple_lstm(split: &[SplitPair], args: &Args) -> Result<SimpleLstmModel> {
    let mut cb = CallbackState::default();
    let mut bus = default_callback_bus(args);
    bus.on_train_start(args);
    let mut rng = StdRng::seed_from_u64(args.seed);
    let h = args.lstm_hidden.max(1);
    let layers = args.lstm_layers.max(1);
    let mut model = SimpleLstmModel {
        w_ih: vec![0.0; 4 * h * (1 + layers.saturating_sub(1) * h)],
        w_hh: vec![0.0; 4 * h * h * layers],
        b_ih: vec![0.0; 4 * h * layers],
        b_hh: vec![0.0; 4 * h * layers],
        initial_hidden: vec![0.0; h * layers],
        initial_cell: vec![0.0; h * layers],
        head_w: vec![0.0; h],
        head_b: 0.0,
    };
    initialize_lstm_model(&mut model, &mut rng);
    let mut start_step = 1usize;
    let mut resume_best_esr: Option<f32> = None;
    let mut resume_stale: Option<usize> = None;
    let mut resume_best: Option<SimpleLstmModel> = None;
    let mut opt = LstmOptState {
        v_w_ih: vec![0.0; model.w_ih.len()],
        v_w_hh: vec![0.0; model.w_hh.len()],
        v_b_ih: vec![0.0; model.b_ih.len()],
        v_b_hh: vec![0.0; model.b_hh.len()],
        v_head_w: vec![0.0; model.head_w.len()],
        v_head_b: 0.0,
        v_initial_hidden: vec![0.0; model.initial_hidden.len()],
        v_initial_cell: vec![0.0; model.initial_cell.len()],
        adam_m_w_ih: vec![0.0; model.w_ih.len()],
        adam_v_w_ih: vec![0.0; model.w_ih.len()],
        adam_m_w_hh: vec![0.0; model.w_hh.len()],
        adam_v_w_hh: vec![0.0; model.w_hh.len()],
        adam_m_b_ih: vec![0.0; model.b_ih.len()],
        adam_v_b_ih: vec![0.0; model.b_ih.len()],
        adam_m_b_hh: vec![0.0; model.b_hh.len()],
        adam_v_b_hh: vec![0.0; model.b_hh.len()],
        adam_m_head_w: vec![0.0; model.head_w.len()],
        adam_v_head_w: vec![0.0; model.head_w.len()],
        adam_m_head_b: 0.0,
        adam_v_head_b: 0.0,
        adam_m_initial_hidden: vec![0.0; model.initial_hidden.len()],
        adam_v_initial_hidden: vec![0.0; model.initial_hidden.len()],
        adam_m_initial_cell: vec![0.0; model.initial_cell.len()],
        adam_v_initial_cell: vec![0.0; model.initial_cell.len()],
    };
    if let Some(ckpt) = maybe_load_checkpoint(args)? {
        require_checkpoint_architecture(&ckpt, "LSTM")?;
        let Some(m) = ckpt.lstm else {
            bail!("LSTM checkpoint is missing its model payload");
        };
        validate_lstm_checkpoint(&m, args)?;
        {
            model = m;
            resume_best = ckpt.best_lstm;
            start_step = ckpt.step.saturating_add(1);
            resume_best_esr = ckpt.best_esr;
            resume_stale = ckpt.stale_evals;
            if let Some(o) = ckpt.lstm_opt {
                opt = o;
            }
        }
    }
    if opt.v_initial_hidden.len() != model.initial_hidden.len() {
        opt.v_initial_hidden.resize(model.initial_hidden.len(), 0.0);
    }
    if opt.v_initial_cell.len() != model.initial_cell.len() {
        opt.v_initial_cell.resize(model.initial_cell.len(), 0.0);
    }
    opt.v_w_ih.resize(model.w_ih.len(), 0.0);
    opt.v_w_hh.resize(model.w_hh.len(), 0.0);
    opt.v_b_ih.resize(model.b_ih.len(), 0.0);
    opt.v_b_hh.resize(model.b_hh.len(), 0.0);
    opt.v_head_w.resize(model.head_w.len(), 0.0);
    opt.adam_m_w_ih.resize(model.w_ih.len(), 0.0);
    opt.adam_v_w_ih.resize(model.w_ih.len(), 0.0);
    opt.adam_m_w_hh.resize(model.w_hh.len(), 0.0);
    opt.adam_v_w_hh.resize(model.w_hh.len(), 0.0);
    opt.adam_m_b_ih.resize(model.b_ih.len(), 0.0);
    opt.adam_v_b_ih.resize(model.b_ih.len(), 0.0);
    opt.adam_m_b_hh.resize(model.b_hh.len(), 0.0);
    opt.adam_v_b_hh.resize(model.b_hh.len(), 0.0);
    opt.adam_m_head_w.resize(model.head_w.len(), 0.0);
    opt.adam_v_head_w.resize(model.head_w.len(), 0.0);
    if opt.adam_m_initial_hidden.len() != model.initial_hidden.len() {
        opt.adam_m_initial_hidden
            .resize(model.initial_hidden.len(), 0.0);
        opt.adam_v_initial_hidden
            .resize(model.initial_hidden.len(), 0.0);
        opt.adam_m_initial_cell
            .resize(model.initial_cell.len(), 0.0);
        opt.adam_v_initial_cell
            .resize(model.initial_cell.len(), 0.0);
    }
    let inv_bs = 1.0 / (args.batch_size as f32);
    let (mut best, mut best_esr, mut stale) = (
        resume_best.unwrap_or_else(|| model.clone()),
        resume_best_esr.unwrap_or(f32::INFINITY),
        resume_stale.unwrap_or(0usize),
    );
    if start_step > 1 {
        bus.on_resume(start_step);
    }

    for step in start_step..=args.steps {
        let epoch_len = args.eval_every_steps.max(1);
        let epoch = ((step - 1) / epoch_len) + 1;
        if epoch != cb.epoch {
            cb.epoch = epoch;
            callback_on_epoch_start(epoch);
            bus.on_phase_start(Phase::Train, epoch);
        }
        let lr = lr_at(args, step);
        let mut g_ih = vec![0.0_f32; model.w_ih.len()];
        let mut g_hh = vec![0.0_f32; model.w_hh.len()];
        let mut gb_ih = vec![0.0_f32; model.b_ih.len()];
        let mut gb_hh = vec![0.0_f32; model.b_hh.len()];
        let mut ghw = vec![0.0_f32; h];
        let mut ghb = 0.0_f32;
        let mut gih0 = vec![0.0_f32; model.initial_hidden.len()];
        let mut gic0 = vec![0.0_f32; model.initial_cell.len()];
        let mut batch_loss = 0.0_f32;
        for _ in 0..args.batch_size {
            let (p, n) = sample_one_cfg(split, &mut rng, true, args)?;
            let t0 = n.saturating_sub(args.unroll_steps.saturating_sub(1)).max(1);
            let burn_start = t0.saturating_sub(args.lstm_burn_in);
            let (sg_ih, sg_hh, sgb_ih, sgb_hh, sghw, _, final_h, sgih0, sgic0) =
                lstm_sample_grad_with_burn_in(&model, &p.x, burn_start, t0, n, 1.0)?;
            let yhat = model.head_b
                + model
                    .head_w
                    .iter()
                    .zip(final_h.iter())
                    .map(|(weight, hidden)| weight * hidden)
                    .sum::<f32>();
            let y_prev = if n > 0 { p.y[n - 1] } else { p.y[n] };
            let x_prev = if n > 0 { p.x[n - 1] } else { p.x[n] };
            let (e_loss, dldy) = loss_value_and_grad(args, p.y[n], yhat, y_prev, x_prev, n);
            batch_loss += e_loss * e_loss;
            if args.fit_mrstft {
                batch_loss += mrstft_frame_loss(&p.x, &p.y, n);
            }
            for (dst, src) in g_ih.iter_mut().zip(sg_ih) {
                *dst += dldy * src;
            }
            for (dst, src) in g_hh.iter_mut().zip(sg_hh) {
                *dst += dldy * src;
            }
            for (dst, src) in gb_ih.iter_mut().zip(sgb_ih) {
                *dst += dldy * src;
            }
            for (dst, src) in gb_hh.iter_mut().zip(sgb_hh) {
                *dst += dldy * src;
            }
            for (dst, src) in ghw.iter_mut().zip(sghw) {
                *dst += dldy * src;
            }
            for (dst, src) in gih0.iter_mut().zip(sgih0) {
                *dst += dldy * src;
            }
            for (dst, src) in gic0.iter_mut().zip(sgic0) {
                *dst += dldy * src;
            }
            ghb += dldy;
        }
        for (i, gradient) in ghw.iter().enumerate() {
            let gh = clip(
                *gradient * inv_bs + args.weight_decay * model.head_w[i],
                args.grad_clip,
            );
            match args.optimizer {
                OptimizerKind::Sgd => {
                    opt.v_head_w[i] = args.momentum * opt.v_head_w[i] + gh;
                    model.head_w[i] -= lr * opt.v_head_w[i];
                }
                OptimizerKind::Adam => {
                    adam_update_scalar(
                        &mut model.head_w[i],
                        gh,
                        &mut opt.adam_m_head_w[i],
                        &mut opt.adam_v_head_w[i],
                        lr,
                        step,
                        ADAM_CONFIG,
                    );
                }
            }
        }
        for i in 0..model.b_ih.len() {
            let g2 = clip(
                gb_ih[i] * inv_bs + args.weight_decay * model.b_ih[i],
                args.grad_clip,
            );
            let g3 = clip(
                gb_hh[i] * inv_bs + args.weight_decay * model.b_hh[i],
                args.grad_clip,
            );
            match args.optimizer {
                OptimizerKind::Sgd => {
                    opt.v_b_ih[i] = args.momentum * opt.v_b_ih[i] + g2;
                    opt.v_b_hh[i] = args.momentum * opt.v_b_hh[i] + g3;
                    model.b_ih[i] -= lr * opt.v_b_ih[i];
                    model.b_hh[i] -= lr * opt.v_b_hh[i];
                }
                OptimizerKind::Adam => {
                    adam_update_scalar(
                        &mut model.b_ih[i],
                        g2,
                        &mut opt.adam_m_b_ih[i],
                        &mut opt.adam_v_b_ih[i],
                        lr,
                        step,
                        ADAM_CONFIG,
                    );
                    adam_update_scalar(
                        &mut model.b_hh[i],
                        g3,
                        &mut opt.adam_m_b_hh[i],
                        &mut opt.adam_v_b_hh[i],
                        lr,
                        step,
                        ADAM_CONFIG,
                    );
                }
            }
        }
        for (idx, gradient_value) in g_ih.iter().enumerate() {
            let gradient = clip(
                gradient_value * inv_bs + args.weight_decay * model.w_ih[idx],
                args.grad_clip,
            );
            match args.optimizer {
                OptimizerKind::Sgd => {
                    opt.v_w_ih[idx] = args.momentum * opt.v_w_ih[idx] + gradient;
                    model.w_ih[idx] -= lr * opt.v_w_ih[idx];
                }
                OptimizerKind::Adam => adam_update_scalar(
                    &mut model.w_ih[idx],
                    gradient,
                    &mut opt.adam_m_w_ih[idx],
                    &mut opt.adam_v_w_ih[idx],
                    lr,
                    step,
                    ADAM_CONFIG,
                ),
            }
        }
        for (idx, gradient_value) in g_hh.iter().enumerate() {
            let gradient = clip(
                gradient_value * inv_bs + args.weight_decay * model.w_hh[idx],
                args.grad_clip,
            );
            match args.optimizer {
                OptimizerKind::Sgd => {
                    opt.v_w_hh[idx] = args.momentum * opt.v_w_hh[idx] + gradient;
                    model.w_hh[idx] -= lr * opt.v_w_hh[idx];
                }
                OptimizerKind::Adam => adam_update_scalar(
                    &mut model.w_hh[idx],
                    gradient,
                    &mut opt.adam_m_w_hh[idx],
                    &mut opt.adam_v_w_hh[idx],
                    lr,
                    step,
                    ADAM_CONFIG,
                ),
            }
        }
        for i in 0..model.initial_hidden.len() {
            let gh = clip(
                gih0[i] * inv_bs + args.weight_decay * model.initial_hidden[i],
                args.grad_clip,
            );
            let gc = clip(
                gic0[i] * inv_bs + args.weight_decay * model.initial_cell[i],
                args.grad_clip,
            );
            match args.optimizer {
                OptimizerKind::Sgd => {
                    opt.v_initial_hidden[i] = args.momentum * opt.v_initial_hidden[i] + gh;
                    opt.v_initial_cell[i] = args.momentum * opt.v_initial_cell[i] + gc;
                    model.initial_hidden[i] -= lr * opt.v_initial_hidden[i];
                    model.initial_cell[i] -= lr * opt.v_initial_cell[i];
                }
                OptimizerKind::Adam => {
                    adam_update_scalar(
                        &mut model.initial_hidden[i],
                        gh,
                        &mut opt.adam_m_initial_hidden[i],
                        &mut opt.adam_v_initial_hidden[i],
                        lr,
                        step,
                        ADAM_CONFIG,
                    );
                    adam_update_scalar(
                        &mut model.initial_cell[i],
                        gc,
                        &mut opt.adam_m_initial_cell[i],
                        &mut opt.adam_v_initial_cell[i],
                        lr,
                        step,
                        ADAM_CONFIG,
                    );
                }
            }
        }
        let ghb_c = clip(
            ghb * inv_bs + args.weight_decay * model.head_b,
            args.grad_clip,
        );
        match args.optimizer {
            OptimizerKind::Sgd => {
                opt.v_head_b = args.momentum * opt.v_head_b + ghb_c;
                model.head_b -= lr * opt.v_head_b;
            }
            OptimizerKind::Adam => {
                adam_update_scalar(
                    &mut model.head_b,
                    ghb_c,
                    &mut opt.adam_m_head_b,
                    &mut opt.adam_v_head_b,
                    lr,
                    step,
                    ADAM_CONFIG,
                );
            }
        }
        callback_on_batch_end(step, batch_loss * inv_bs);
        bus.on_batch_end(
            Phase::Train,
            &StepMetrics {
                step,
                epoch,
                loss: batch_loss * inv_bs,
                train_esr: None,
                val_esr: None,
                test_esr: None,
                predict_mse: None,
            },
        );

        if should_run_eval(args, step) {
            let train_esr = eval_esr_lstm(split, &model, true)?;
            let val_esr = eval_esr_lstm(split, &model, false)?;
            if val_esr + args.early_stop_min_delta < best_esr {
                best_esr = val_esr;
                best = model.clone();
                stale = 0;
            } else {
                stale += 1;
            }
            callback_on_validation_end(&mut cb, step, val_esr);
            bus.on_phase_start(Phase::Validation, epoch);
            bus.on_validation_end(&StepMetrics {
                step,
                epoch,
                loss: batch_loss * inv_bs,
                train_esr: Some(train_esr),
                val_esr: Some(val_esr),
                test_esr: None,
                predict_mse: None,
            });
            if stale >= args.early_stop_patience {
                bus.on_interrupt(step);
                break;
            }
            if args.threshold_esr.is_some_and(|t| val_esr <= t) {
                bus.on_interrupt(step);
                break;
            }
        }
        maybe_save_checkpoint(
            args,
            &TrainingCheckpoint {
                architecture: "LSTM".to_string(),
                step,
                rng_seed: args.seed,
                linear: None,
                convnet: None,
                lstm: Some(model.clone()),
                wavenet: None,
                packed_wavenet: None,
                linear_opt: None,
                convnet_opt: None,
                lstm_opt: Some(opt.clone()),
                wavenet_opt: None,
                best_linear: None,
                best_convnet: None,
                best_lstm: Some(best.clone()),
                best_wavenet: None,
                best_esr: Some(best_esr),
                stale_evals: Some(stale),
            },
            step,
        )?;
    }
    callback_on_train_end(&cb);
    bus.on_phase_start(Phase::Test, cb.epoch.max(1));
    let test_esr = eval_esr_lstm(split, &best, false)?;
    bus.on_test_end(&StepMetrics {
        step: args.steps,
        epoch: cb.epoch.max(1),
        loss: 0.0,
        train_esr: None,
        val_esr: None,
        test_esr: Some(test_esr),
        predict_mse: None,
    });
    bus.on_phase_end(Phase::Test, cb.epoch.max(1));
    bus.on_phase_start(Phase::Predict, cb.epoch.max(1));
    let pmse = predict_mse_lstm(split, &best)?;
    bus.on_predict_end(&StepMetrics {
        step: args.steps,
        epoch: cb.epoch.max(1),
        loss: 0.0,
        train_esr: None,
        val_esr: None,
        test_esr: None,
        predict_mse: Some(pmse),
    });
    bus.on_phase_end(Phase::Predict, cb.epoch.max(1));
    bus.on_train_end();
    Ok(best)
}

fn should_run_eval(args: &Args, step: usize) -> bool {
    step == args.steps
        || (!args.final_eval_only
            && (step == 1
                || (args.log_every > 0 && step.is_multiple_of(args.log_every))
                || (args.eval_every_steps > 0 && step.is_multiple_of(args.eval_every_steps))))
}

fn train_simple_wavenet(split: &[SplitPair], args: &Args) -> Result<SimpleWaveNetModel> {
    let mut cb = CallbackState::default();
    let mut bus = default_callback_bus(args);
    bus.on_train_start(args);
    let mut rng = StdRng::seed_from_u64(args.seed);
    let depth = args.convnet_blocks.max(1);
    let dilations: Vec<usize> = (0..depth).map(|i| 1usize << i.min(10)).collect();
    let mut model = SimpleWaveNetModel {
        dilations: dilations.clone(),
        filter_w: vec![0.0; depth],
        filter_now_w: vec![0.0; depth],
        gate_w: vec![0.0; depth],
        gate_now_w: vec![0.0; depth],
        res_w: vec![0.0; depth],
        skip_w: vec![0.0; depth],
        head_scale: 1.0,
        head_w: 0.0,
        head_b: 0.0,
        channelized: None,
    };
    initialize_wavenet_model(&mut model, &mut rng);
    let mut start_step = 1usize;
    let mut resume_best_esr: Option<f32> = None;
    let mut resume_stale: Option<usize> = None;
    let mut resume_best: Option<SimpleWaveNetModel> = None;
    let mut opt = WaveNetOptState {
        v_filter_w: vec![0.0; model.filter_w.len()],
        v_filter_now_w: vec![0.0; model.filter_now_w.len()],
        v_gate_w: vec![0.0; model.gate_w.len()],
        v_gate_now_w: vec![0.0; model.gate_now_w.len()],
        v_res_w: vec![0.0; model.res_w.len()],
        v_skip_w: vec![0.0; model.skip_w.len()],
        v_head_w: 0.0,
        v_head_b: 0.0,
        adam_m_filter_w: vec![0.0; model.filter_w.len()],
        adam_v_filter_w: vec![0.0; model.filter_w.len()],
        adam_m_filter_now_w: vec![0.0; model.filter_now_w.len()],
        adam_v_filter_now_w: vec![0.0; model.filter_now_w.len()],
        adam_m_gate_w: vec![0.0; model.gate_w.len()],
        adam_v_gate_w: vec![0.0; model.gate_w.len()],
        adam_m_gate_now_w: vec![0.0; model.gate_now_w.len()],
        adam_v_gate_now_w: vec![0.0; model.gate_now_w.len()],
        adam_m_res_w: vec![0.0; model.res_w.len()],
        adam_v_res_w: vec![0.0; model.res_w.len()],
        adam_m_skip_w: vec![0.0; model.skip_w.len()],
        adam_v_skip_w: vec![0.0; model.skip_w.len()],
        adam_m_head_w: 0.0,
        adam_v_head_w: 0.0,
        adam_m_head_b: 0.0,
        adam_v_head_b: 0.0,
    };
    if let Some(ckpt) = maybe_load_checkpoint(args)? {
        require_checkpoint_architecture(&ckpt, "WaveNet")?;
        let Some(m) = ckpt.wavenet else {
            bail!("WaveNet checkpoint is missing its model payload");
        };
        validate_wavenet_checkpoint(&m, args)?;
        {
            model = m;
            resume_best = ckpt.best_wavenet;
            start_step = ckpt.step.saturating_add(1);
            resume_best_esr = ckpt.best_esr;
            resume_stale = ckpt.stale_evals;
            if let Some(o) = ckpt.wavenet_opt {
                opt = o;
            }
        }
    }
    if model.filter_now_w.is_empty() {
        model.filter_now_w.resize(depth, 0.0);
    }
    if model.gate_now_w.is_empty() {
        model.gate_now_w.resize(depth, 0.0);
    }
    opt.v_filter_w.resize(depth, 0.0);
    opt.v_gate_w.resize(depth, 0.0);
    opt.v_res_w.resize(depth, 0.0);
    opt.v_skip_w.resize(depth, 0.0);
    opt.adam_m_filter_w.resize(depth, 0.0);
    opt.adam_v_filter_w.resize(depth, 0.0);
    opt.adam_m_gate_w.resize(depth, 0.0);
    opt.adam_v_gate_w.resize(depth, 0.0);
    opt.adam_m_res_w.resize(depth, 0.0);
    opt.adam_v_res_w.resize(depth, 0.0);
    opt.adam_m_skip_w.resize(depth, 0.0);
    opt.adam_v_skip_w.resize(depth, 0.0);
    opt.v_filter_now_w.resize(depth, 0.0);
    opt.v_gate_now_w.resize(depth, 0.0);
    opt.adam_m_filter_now_w.resize(depth, 0.0);
    opt.adam_v_filter_now_w.resize(depth, 0.0);
    opt.adam_m_gate_now_w.resize(depth, 0.0);
    opt.adam_v_gate_now_w.resize(depth, 0.0);
    let batch = args
        .batch_size
        .checked_mul(args.sequence_output_size)
        .context("batch size overflow")?;
    let inv_bs = 1.0 / batch as f32;
    let mut packed = Vec::new();
    for l in 0..depth {
        packed.push([
            model.filter_w[l],
            opt.v_filter_w[l],
            opt.adam_m_filter_w[l],
            opt.adam_v_filter_w[l],
        ]);
        packed.push([
            model.filter_now_w[l],
            opt.v_filter_now_w[l],
            opt.adam_m_filter_now_w[l],
            opt.adam_v_filter_now_w[l],
        ]);
        packed.push([
            model.gate_w[l],
            opt.v_gate_w[l],
            opt.adam_m_gate_w[l],
            opt.adam_v_gate_w[l],
        ]);
        packed.push([
            model.gate_now_w[l],
            opt.v_gate_now_w[l],
            opt.adam_m_gate_now_w[l],
            opt.adam_v_gate_now_w[l],
        ]);
        packed.push([
            model.res_w[l],
            opt.v_res_w[l],
            opt.adam_m_res_w[l],
            opt.adam_v_res_w[l],
        ]);
        packed.push([
            model.skip_w[l],
            opt.v_skip_w[l],
            opt.adam_m_skip_w[l],
            opt.adam_v_skip_w[l],
        ]);
    }
    packed.push([
        model.head_w,
        opt.v_head_w,
        opt.adam_m_head_w,
        opt.adam_v_head_w,
    ]);
    packed.push([
        model.head_b,
        opt.v_head_b,
        opt.adam_m_head_b,
        opt.adam_v_head_b,
    ]);
    packed.push([0.; 4]);
    let gpu = vulkan_wavenet::VulkanWaveNetTrainer::new(
        &split[0].pair,
        batch,
        &model.dilations,
        &packed,
    )?;
    let (mut best, mut best_esr, mut stale) = (
        resume_best.unwrap_or_else(|| model.clone()),
        resume_best_esr.unwrap_or(f32::INFINITY),
        resume_stale.unwrap_or(0usize),
    );
    if start_step > 1 {
        bus.on_resume(start_step);
    }
    for step in start_step..=args.steps {
        let epoch_len = args.eval_every_steps.max(1);
        let epoch = ((step - 1) / epoch_len) + 1;
        if epoch != cb.epoch {
            cb.epoch = epoch;
            callback_on_epoch_start(epoch);
            bus.on_phase_start(Phase::Train, epoch);
        }
        let lr = lr_at(args, step);
        // Derive the batch from the global step so a resumed run samples identically.
        let mut rng = StdRng::seed_from_u64(args.seed.wrapping_add(step as u64));
        let mut indices = Vec::with_capacity(batch);
        for _ in 0..args.batch_size {
            let (_, output_start) = if args.sequence_output_size == 1 {
                sample_one_cfg(split, &mut rng, true, args)?
            } else {
                sample_sequence_one(
                    split,
                    &mut rng,
                    true,
                    model_receptive_field(args),
                    args.sequence_output_size,
                    args.batch_size,
                )?
            };
            indices
                .extend((output_start..output_start + args.sequence_output_size).map(|n| n as u32));
        }
        let batch_loss = gpu.step(
            &indices,
            [
                lr,
                step as f32,
                args.momentum,
                args.weight_decay,
                args.grad_clip,
                (args.optimizer == OptimizerKind::Adam) as u8 as f32,
                args.loss_mask_first as f32,
                model.head_scale,
            ],
        )?;
        if should_run_eval(args, step)
            || (args.checkpoint_path.is_some()
                && args.checkpoint_every > 0
                && step.is_multiple_of(args.checkpoint_every))
        {
            let snapshot = gpu.snapshot()?;
            let mut rows = snapshot.as_chunks::<4>().0.iter().copied();
            for l in 0..depth {
                [
                    model.filter_w[l],
                    opt.v_filter_w[l],
                    opt.adam_m_filter_w[l],
                    opt.adam_v_filter_w[l],
                ] = rows.next().unwrap();
                [
                    model.filter_now_w[l],
                    opt.v_filter_now_w[l],
                    opt.adam_m_filter_now_w[l],
                    opt.adam_v_filter_now_w[l],
                ] = rows.next().unwrap();
                [
                    model.gate_w[l],
                    opt.v_gate_w[l],
                    opt.adam_m_gate_w[l],
                    opt.adam_v_gate_w[l],
                ] = rows.next().unwrap();
                [
                    model.gate_now_w[l],
                    opt.v_gate_now_w[l],
                    opt.adam_m_gate_now_w[l],
                    opt.adam_v_gate_now_w[l],
                ] = rows.next().unwrap();
                [
                    model.res_w[l],
                    opt.v_res_w[l],
                    opt.adam_m_res_w[l],
                    opt.adam_v_res_w[l],
                ] = rows.next().unwrap();
                [
                    model.skip_w[l],
                    opt.v_skip_w[l],
                    opt.adam_m_skip_w[l],
                    opt.adam_v_skip_w[l],
                ] = rows.next().unwrap();
            }
            [
                model.head_w,
                opt.v_head_w,
                opt.adam_m_head_w,
                opt.adam_v_head_w,
            ] = rows.next().unwrap();
            [
                model.head_b,
                opt.v_head_b,
                opt.adam_m_head_b,
                opt.adam_v_head_b,
            ] = rows.next().unwrap();
        }
        callback_on_batch_end(step, batch_loss * inv_bs);
        bus.on_batch_end(
            Phase::Train,
            &StepMetrics {
                step,
                epoch,
                loss: batch_loss * inv_bs,
                train_esr: None,
                val_esr: None,
                test_esr: None,
                predict_mse: None,
            },
        );

        if should_run_eval(args, step) {
            let train_esr = eval_esr_wavenet(split, &model, true)?;
            let val_esr = eval_esr_wavenet(split, &model, false)?;
            if val_esr + args.early_stop_min_delta < best_esr {
                best_esr = val_esr;
                best = model.clone();
                stale = 0;
            } else {
                stale += 1;
            }
            callback_on_validation_end(&mut cb, step, val_esr);
            bus.on_phase_start(Phase::Validation, epoch);
            bus.on_validation_end(&StepMetrics {
                step,
                epoch,
                loss: batch_loss * inv_bs,
                train_esr: Some(train_esr),
                val_esr: Some(val_esr),
                test_esr: None,
                predict_mse: None,
            });
            if stale >= args.early_stop_patience {
                bus.on_interrupt(step);
                break;
            }
            if args.threshold_esr.is_some_and(|t| val_esr <= t) {
                bus.on_interrupt(step);
                break;
            }
        }
        maybe_save_checkpoint(
            args,
            &TrainingCheckpoint {
                architecture: "WaveNet".to_string(),
                step,
                rng_seed: args.seed,
                linear: None,
                convnet: None,
                lstm: None,
                wavenet: Some(model.clone()),
                packed_wavenet: None,
                linear_opt: None,
                convnet_opt: None,
                lstm_opt: None,
                wavenet_opt: Some(opt.clone()),
                best_linear: None,
                best_convnet: None,
                best_lstm: None,
                best_wavenet: Some(best.clone()),
                best_esr: Some(best_esr),
                stale_evals: Some(stale),
            },
            step,
        )?;
    }
    callback_on_train_end(&cb);
    bus.on_phase_start(Phase::Test, cb.epoch.max(1));
    let test_esr = eval_esr_wavenet(split, &best, false)?;
    bus.on_test_end(&StepMetrics {
        step: args.steps,
        epoch: cb.epoch.max(1),
        loss: 0.0,
        train_esr: None,
        val_esr: None,
        test_esr: Some(test_esr),
        predict_mse: None,
    });
    bus.on_phase_end(Phase::Test, cb.epoch.max(1));
    bus.on_phase_start(Phase::Predict, cb.epoch.max(1));
    let pmse = predict_mse_wavenet(split, &best);
    bus.on_predict_end(&StepMetrics {
        step: args.steps,
        epoch: cb.epoch.max(1),
        loss: 0.0,
        train_esr: None,
        val_esr: None,
        test_esr: None,
        predict_mse: Some(pmse),
    });
    bus.on_phase_end(Phase::Predict, cb.epoch.max(1));
    bus.on_train_end();
    Ok(best)
}

fn sample_indices(
    split: &[SplitPair],
    batch_size: usize,
    rng: &mut StdRng,
    train: bool,
) -> Result<Vec<u32>> {
    if split.len() != 1 {
        bail!("vulkan path supports a single pair only");
    }
    let s = &split[0];
    let (start, end) = if train {
        (s.train_start, s.train_end)
    } else {
        (s.val_start, s.val_end)
    };
    if start >= end {
        bail!("empty sample range");
    }
    let mut out = vec![0_u32; batch_size];
    for v in &mut out {
        *v = rng.random_range(start..end) as u32;
    }
    Ok(out)
}

fn linear_predict_sample(weights: &[f32], bias: f32, input: &[f32], n: usize) -> Result<f32> {
    if weights.is_empty() {
        bail!("linear model must have at least one weight");
    }
    if n >= input.len() || weights.len() > n + 1 {
        bail!(
            "linear model requires {} input samples ending at index {}, input length is {}",
            weights.len(),
            n,
            input.len()
        );
    }
    Ok(bias
        + weights
            .iter()
            .enumerate()
            .map(|(k, weight)| weight * input[n - k])
            .sum::<f32>())
}

pub fn import_linear_nam(model: &NamFile) -> Result<LinearFirModel> {
    if model.architecture != "Linear" {
        bail!("expected Linear NAM model, found {}", model.architecture);
    }
    let config = model
        .config
        .as_object()
        .context("Linear NAM config must be an object")?;
    let receptive_field = config
        .get("receptive_field")
        .and_then(serde_json::Value::as_u64)
        .context("Linear NAM config is missing receptive_field")?
        as usize;
    if receptive_field == 0 {
        bail!("Linear NAM receptive_field must be positive");
    }
    let has_bias = config
        .get("bias")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let expected_weights = receptive_field + usize::from(has_bias);
    if model.weights.len() != expected_weights {
        bail!(
            "Linear NAM has {} weights, expected {}",
            model.weights.len(),
            expected_weights
        );
    }
    Ok(LinearFirModel {
        weights: model.weights[..receptive_field].to_vec(),
        bias: if has_bias {
            model.weights[receptive_field]
        } else {
            0.0
        },
    })
}

#[derive(Debug, Clone)]
pub enum ImportedNamModel {
    Linear(LinearFirModel),
    ConvNet(SimpleConvNetModel),
    Lstm(SimpleLstmModel),
    WaveNet(SimpleWaveNetModel),
    SlimmableContainer(Vec<(f32, Box<ImportedNamModel>)>),
}

impl ImportedNamModel {
    pub fn architecture(&self) -> &'static str {
        match self {
            Self::Linear(model) => {
                let _ = model;
                "Linear"
            }
            Self::ConvNet(model) => {
                let _ = model;
                "ConvNet"
            }
            Self::Lstm(model) => {
                let _ = model;
                "LSTM"
            }
            Self::WaveNet(model) => {
                let _ = model;
                "WaveNet"
            }
            Self::SlimmableContainer(models) => {
                let _ = models;
                "SlimmableContainer"
            }
        }
    }
}

pub fn import_nam_model(model: &NamFile) -> Result<ImportedNamModel> {
    model.validate()?;
    if model.architecture == "SlimmableContainer" {
        return import_slimmable_container(model);
    }
    if model.architecture == "PackedWaveNet" {
        packed::PackedConfig::parse(&model.config)?;
        bail!(
            "PackedWaveNet training configurations are not exportable NAM models; export a SlimmableContainer"
        );
    }
    reject_packed_or_slimmable_config(model)?;
    match model.architecture.as_str() {
        "Linear" => Ok(ImportedNamModel::Linear(import_linear_nam(model)?)),
        "ConvNet" => Ok(ImportedNamModel::ConvNet(import_convnet_nam(model)?)),
        "LSTM" => Ok(ImportedNamModel::Lstm(import_lstm_nam(model)?)),
        "WaveNet" => Ok(ImportedNamModel::WaveNet(import_wavenet_nam(model)?)),
        architecture => bail!("unsupported NAM architecture: {architecture}"),
    }
}

fn import_slimmable_container(model: &NamFile) -> Result<ImportedNamModel> {
    let submodels = model
        .config
        .get("submodels")
        .and_then(serde_json::Value::as_array)
        .context("SlimmableContainer config is missing submodels")?;
    if submodels.is_empty() {
        bail!("SlimmableContainer requires at least one submodel");
    }
    let mut imported = Vec::with_capacity(submodels.len());
    let mut nested_models = Vec::with_capacity(submodels.len());
    let mut previous_max = 0.0_f32;
    for (index, submodel) in submodels.iter().enumerate() {
        let max_value = submodel
            .get("max_value")
            .and_then(serde_json::Value::as_f64)
            .map(|value| value as f32)
            .context("SlimmableContainer submodel is missing max_value")?;
        if !(0.0..=1.0).contains(&max_value) || max_value <= previous_max {
            bail!("SlimmableContainer max_value entries must be increasing in [0, 1]");
        }
        let nested = submodel
            .get("model")
            .context("SlimmableContainer submodel is missing model")?;
        let nested_model: NamFile = serde_json::from_value(nested.clone())
            .with_context(|| format!("invalid SlimmableContainer submodel {index}"))?;
        if nested_model.architecture == "SlimmableContainer" {
            bail!("nested SlimmableContainer models are unsupported");
        }
        nested_models.push((max_value, nested_model.clone()));
        imported.push((max_value, Box::new(import_nam_model(&nested_model)?)));
        previous_max = max_value;
    }
    packed::export_slimmable_container(&nested_models, model.sample_rate, model.metadata.clone())?;
    let wave_models = imported
        .iter()
        .filter_map(|(_, nested)| match nested.as_ref() {
            ImportedNamModel::WaveNet(model) => Some(model.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if wave_models.len() == imported.len() {
        let checkpoint = packed::PackedWaveNetCheckpoint::new(
            wave_models,
            imported.iter().map(|(max_value, _)| *max_value).collect(),
            Vec::new(),
        )?;
        let _ = checkpoint.extract_submodel(0)?;
    }
    Ok(ImportedNamModel::SlimmableContainer(imported))
}

fn reject_packed_or_slimmable_config(model: &NamFile) -> Result<()> {
    let Some(config) = model.config.as_object() else {
        return Ok(());
    };
    for key in ["packed", "slimmable", "width_mult", "width_multipliers"] {
        if config.contains_key(key) {
            bail!(
                "unsupported packed/slimmable NAM configuration field `{key}`; export a fixed-width model before importing"
            );
        }
    }
    Ok(())
}

pub fn import_lstm_nam(model: &NamFile) -> Result<SimpleLstmModel> {
    if model.architecture != "LSTM" {
        bail!("expected LSTM NAM model, found {}", model.architecture);
    }
    let config = model
        .config
        .as_object()
        .context("LSTM NAM config must be an object")?;
    let hidden = config
        .get("hidden_size")
        .and_then(serde_json::Value::as_u64)
        .context("LSTM NAM config is missing hidden_size")? as usize;
    let input_size = config
        .get("input_size")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1) as usize;
    let layers = config
        .get("num_layers")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1) as usize;
    if hidden == 0 || input_size != 1 || layers == 0 {
        bail!("LSTM NAM requires a positive layer count and single input");
    }
    let rows = 4 * hidden;
    let mut offset = 0;
    let mut w_ih = Vec::new();
    let mut w_hh = Vec::new();
    let mut b_ih = Vec::new();
    let mut initial_hidden = Vec::new();
    let mut initial_cell = Vec::new();
    for layer in 0..layers {
        let layer_input = if layer == 0 { input_size } else { hidden };
        let matrix_len = rows * (layer_input + hidden);
        let matrix_end = offset + matrix_len;
        if matrix_end > model.weights.len() {
            bail!("LSTM NAM is truncated in layer {layer} weights");
        }
        let matrix = &model.weights[offset..matrix_end];
        for row in 0..rows {
            w_ih.extend_from_slice(
                &matrix[row * (layer_input + hidden)..row * (layer_input + hidden) + layer_input],
            );
            w_hh.extend_from_slice(
                &matrix[row * (layer_input + hidden) + layer_input
                    ..(row + 1) * (layer_input + hidden)],
            );
        }
        offset = matrix_end;
        if offset + rows + 2 * hidden > model.weights.len() {
            bail!("LSTM NAM is truncated in layer {layer} state");
        }
        b_ih.extend_from_slice(&model.weights[offset..offset + rows]);
        offset += rows;
        initial_hidden.extend_from_slice(&model.weights[offset..offset + hidden]);
        offset += hidden;
        initial_cell.extend_from_slice(&model.weights[offset..offset + hidden]);
        offset += hidden;
    }
    let head_start = offset;
    if model.weights.len() != head_start + hidden + 1 {
        bail!(
            "LSTM NAM has {} weights, expected {}",
            model.weights.len(),
            head_start + hidden + 1
        );
    }
    Ok(SimpleLstmModel {
        w_ih,
        w_hh,
        b_ih,
        b_hh: vec![0.0; rows * layers],
        initial_hidden,
        initial_cell,
        head_w: model.weights[head_start..head_start + hidden].to_vec(),
        head_b: model.weights[head_start + hidden],
    })
}

fn import_channelized_wavenet_nam(
    model: &NamFile,
    config: &serde_json::Map<String, serde_json::Value>,
    layer_values: &[serde_json::Value],
) -> Result<SimpleWaveNetModel> {
    let mut offset = 0usize;
    let mut arrays = Vec::with_capacity(layer_values.len());
    let mut previous_output_channels = 1usize;
    let take = |offset: &mut usize, count: usize| -> Result<Vec<f32>> {
        let end = offset
            .checked_add(count)
            .context("WaveNet weight overflow")?;
        if end > model.weights.len() {
            bail!("WaveNet weight blob is truncated");
        }
        let values = model.weights[*offset..end].to_vec();
        *offset = end;
        Ok(values)
    };
    for value in layer_values {
        let layer = value
            .as_object()
            .context("WaveNet layer config must be an object")?;
        let input_channels = layer
            .get("input_size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(previous_output_channels as u64) as usize;
        let condition_channels = layer
            .get("condition_size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0) as usize;
        let channels = layer
            .get("channels")
            .and_then(serde_json::Value::as_u64)
            .context("WaveNet layer config is missing channels")? as usize;
        let dilations = layer
            .get("dilations")
            .and_then(serde_json::Value::as_array)
            .context("WaveNet layer config is missing dilations")?;
        if input_channels == 0 || channels == 0 || dilations.is_empty() {
            bail!("WaveNet layer dimensions and dilations must be positive");
        }
        let kernel_sizes = if let Some(values) = layer
            .get("kernel_sizes")
            .and_then(serde_json::Value::as_array)
        {
            values
                .iter()
                .map(|value| value.as_u64().unwrap_or(0) as usize)
                .collect::<Vec<_>>()
        } else {
            let size = layer
                .get("kernel_size")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1) as usize;
            vec![size; dilations.len()]
        };
        if kernel_sizes.len() != dilations.len() || kernel_sizes.contains(&0) {
            bail!("WaveNet kernel sizes must match positive dilations");
        }
        let activation = layer
            .get("activation")
            .and_then(serde_json::Value::as_str)
            .unwrap_or("Tanh")
            .to_string();
        let gated = layer
            .get("gated")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let bottleneck = layer
            .get("bottleneck")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(channels as u64) as usize;
        let layer_1x1_active = layer
            .get("layer_1x1_config")
            .and_then(serde_json::Value::as_object)
            .and_then(|value| value.get("active"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(true);
        let head_1x1 = layer
            .get("head_1x1_config")
            .and_then(serde_json::Value::as_object);
        let head_1x1_active = head_1x1
            .and_then(|value| value.get("active"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let head_1x1_channels = head_1x1
            .and_then(|value| value.get("out_channels"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1) as usize;
        let head = layer
            .get("head")
            .and_then(serde_json::Value::as_object)
            .context("channelized WaveNet layer is missing head")?;
        let head_output_channels =
            head.get("out_channels")
                .and_then(serde_json::Value::as_u64)
                .context("WaveNet layer head is missing out_channels")? as usize;
        let head_kernel_size = head
            .get("kernel_size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1) as usize;
        let head_bias = head
            .get("bias")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let rechannel_w = take(&mut offset, input_channels * channels)?;
        let mut blocks = Vec::with_capacity(dilations.len());
        for (index, dilation_value) in dilations.iter().enumerate() {
            let dilation = dilation_value
                .as_u64()
                .context("WaveNet dilations must be positive integers")?
                as usize;
            if dilation == 0 {
                bail!("WaveNet dilations must be positive integers");
            }
            let kernel_size = kernel_sizes[index];
            let mid_channels = if gated { 2 * bottleneck } else { bottleneck };
            let conv_w = take(&mut offset, mid_channels * channels * kernel_size)?;
            let conv_b = take(&mut offset, mid_channels)?;
            let mixer_w = take(&mut offset, mid_channels * condition_channels)?;
            let layer_w = if layer_1x1_active {
                take(&mut offset, channels * bottleneck)?
            } else {
                (0..channels * bottleneck)
                    .map(|index| {
                        if index / bottleneck == index % bottleneck {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect()
            };
            let layer_b = if layer_1x1_active {
                take(&mut offset, channels)?
            } else {
                vec![0.0; channels]
            };
            let head_w = if head_1x1_active {
                take(&mut offset, head_1x1_channels * bottleneck)?
            } else {
                (0..bottleneck * bottleneck)
                    .map(|index| {
                        if index / bottleneck == index % bottleneck {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect()
            };
            let head_b = if head_1x1_active {
                take(&mut offset, head_1x1_channels)?
            } else {
                vec![0.0; bottleneck]
            };
            blocks.push(WaveNetBlock {
                kernel_size,
                dilation,
                gated,
                activation: activation.clone(),
                conv_w,
                conv_b,
                mixer_w,
                layer_w,
                layer_b,
                head_w,
                head_b,
            });
        }
        let head_input_channels = if head_1x1_active {
            head_1x1_channels
        } else {
            bottleneck
        };
        let head_w = take(
            &mut offset,
            head_output_channels * head_input_channels * head_kernel_size,
        )?;
        let head_b = if head_bias {
            take(&mut offset, head_output_channels)?
        } else {
            Vec::new()
        };
        arrays.push(WaveNetLayerArray {
            input_channels,
            condition_channels,
            channels,
            blocks,
            rechannel_w,
            head_w,
            head_b,
            head_kernel_size,
            head_dilation: 1,
        });
        previous_output_channels = head_output_channels;
    }
    let top_head = config.get("head").and_then(serde_json::Value::as_object);
    let (head_w, head_b) = if let Some(head) = top_head {
        let input_channels = previous_output_channels;
        let output_channels = head
            .get("out_channels")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1) as usize;
        let kernel_size = head
            .get("kernel_size")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(1) as usize;
        let bias = head
            .get("bias")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let weights = take(&mut offset, output_channels * input_channels * kernel_size)?;
        let biases = if bias {
            take(&mut offset, output_channels)?
        } else {
            Vec::new()
        };
        (weights, biases)
    } else {
        (vec![1.0; previous_output_channels], vec![0.0])
    };
    let head_scale = config
        .get("head_scale")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1.0) as f32;
    let stored_scale = *model
        .weights
        .get(offset)
        .context("WaveNet weight blob is missing head_scale")?;
    if (stored_scale - head_scale).abs() > 1.0e-5 {
        bail!("WaveNet head_scale disagrees between config and weights");
    }
    offset += 1;
    if offset != model.weights.len() {
        bail!("WaveNet weight blob contains trailing values");
    }
    Ok(SimpleWaveNetModel {
        dilations: Vec::new(),
        filter_w: Vec::new(),
        filter_now_w: Vec::new(),
        gate_w: Vec::new(),
        gate_now_w: Vec::new(),
        res_w: Vec::new(),
        skip_w: Vec::new(),
        head_scale: 1.0,
        head_w: 0.0,
        head_b: 0.0,
        channelized: Some(WaveNetStack {
            arrays,
            head_scale,
            head_w,
            head_b,
        }),
    })
}

pub fn import_convnet_nam(model: &NamFile) -> Result<SimpleConvNetModel> {
    if model.architecture != "ConvNet" {
        bail!("expected ConvNet NAM model, found {}", model.architecture);
    }
    let config = model
        .config
        .as_object()
        .context("ConvNet NAM config must be an object")?;
    let channels = config
        .get("channels")
        .and_then(serde_json::Value::as_u64)
        .context("ConvNet NAM config is missing channels")? as usize;
    let batchnorm = config
        .get("batchnorm")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let groups = config
        .get("groups")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1) as usize;
    if channels == 0 || groups == 0 || !channels.is_multiple_of(groups) {
        bail!("ConvNet channels must be positive and divisible by groups");
    }
    let activation = config
        .get("activation")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("Tanh");
    let tanh = match activation {
        "Tanh" => true,
        "Identity" | "Linear" => false,
        other => bail!("unsupported ConvNet activation {other}"),
    };
    let dilations = config
        .get("dilations")
        .and_then(serde_json::Value::as_array)
        .context("ConvNet NAM config is missing dilations")?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .map(|dilation| dilation as usize)
                .context("ConvNet dilation must be an integer")
        })
        .collect::<Result<Vec<_>>>()?;
    if dilations.is_empty() || dilations.contains(&0) {
        bail!("ConvNet dilations must be non-empty and positive");
    }
    let mut offset = 0;
    let mut blocks = Vec::with_capacity(dilations.len());
    for (layer, _) in dilations.iter().enumerate() {
        let input_channels = if layer == 0 { 1 } else { channels };
        let block_groups = if layer == 0 { 1 } else { groups };
        let convolution_len = channels * (input_channels / block_groups) * 2;
        let storage_len = convolution_len + if batchnorm { 3 * channels + 1 } else { 0 };
        let block_end = offset + storage_len + channels;
        if block_end > model.weights.len() {
            bail!("ConvNet NAM weight array is truncated");
        }
        let mut block_weights = model.weights[offset..offset + convolution_len].to_vec();
        let block_bias = if batchnorm {
            let stats_start = offset + convolution_len;
            let variance_start = stats_start + channels;
            let gamma_start = variance_start + channels;
            let beta_start = gamma_start + channels;
            let epsilon = model.weights[beta_start + channels];
            block_weights.extend_from_slice(&model.weights[stats_start..gamma_start + channels]);
            block_weights.push(epsilon);
            model.weights[beta_start..beta_start + channels].to_vec()
        } else {
            model.weights[offset + convolution_len..block_end].to_vec()
        };
        blocks.push(ConvBlock {
            w: block_weights,
            b: block_bias,
        });
        offset = block_end;
    }
    let head_end = offset + channels + 1;
    if model.weights.len() != head_end {
        bail!(
            "ConvNet NAM has {} weights, expected {}",
            model.weights.len(),
            head_end
        );
    }
    Ok(SimpleConvNetModel {
        blocks,
        dilations,
        head_w: model.weights[offset..offset + channels].to_vec(),
        head_b: model.weights[offset + channels],
        tanh,
        channels,
        groups,
        batchnorm,
    })
}

pub fn import_wavenet_nam(model: &NamFile) -> Result<SimpleWaveNetModel> {
    if model.architecture != "WaveNet" {
        bail!("expected WaveNet NAM model, found {}", model.architecture);
    }
    let config = model
        .config
        .as_object()
        .context("WaveNet NAM config must be an object")?;
    let layers = config
        .get("layers")
        .and_then(serde_json::Value::as_array)
        .context("WaveNet NAM config is missing layers")?;
    for layer in layers {
        if let Some(slimmable) = layer.get("slimmable") {
            let spec = packed::SlimmableSpec::from_value(slimmable)?;
            let _selected_channels = spec.channels_at(1.0);
        }
    }
    // Decode the scalar projected-head format before the general layer-array importer.
    if let [layer] = layers.as_slice()
        && layer["head1x1"]["active"] == true
        && layer["channels"] == 1
        && layer["gated"] == true
    {
        let ds = layer["dilations"]
            .as_array()
            .context("missing scalar WaveNet dilations")?;
        let depth = ds.len();
        anyhow::ensure!(
            depth > 0 && model.weights.len() == 1 + 12 * depth + 3 && model.weights[0] == 1.,
            "invalid scalar WaveNet weight layout"
        );
        let uniform = |key: &str, value: &str| {
            layer[key]
                .as_array()
                .is_some_and(|list| list.len() == depth && list.iter().all(|entry| entry == value))
        };
        anyhow::ensure!(
            layer["input_size"] == 1
                && layer["condition_size"] == 1
                && layer["kernel_size"] == 2
                && layer["head"]["kernel_size"] == 1
                && layer["head"]["out_channels"] == 1
                && layer["head"]["bias"] == true
                && layer["head1x1"]["out_channels"] == 1
                && (layer["activation"] == "Tanh" || uniform("activation", "Tanh")),
            "unsupported scalar projected WaveNet configuration"
        );
        let mut result = SimpleWaveNetModel {
            dilations: ds
                .iter()
                .map(|v| {
                    v.as_u64()
                        .filter(|v| *v > 0)
                        .map(|v| v as usize)
                        .context("invalid dilation")
                })
                .collect::<Result<_>>()?,
            filter_w: vec![],
            filter_now_w: vec![],
            gate_w: vec![],
            gate_now_w: vec![],
            res_w: vec![],
            skip_w: vec![],
            head_scale: model.weights[12 * depth + 3],
            head_w: model.weights[12 * depth + 1],
            head_b: model.weights[12 * depth + 2] * model.weights[12 * depth + 3],
            channelized: None,
        };
        for block in model.weights[1..1 + 12 * depth].as_chunks::<12>().0 {
            anyhow::ensure!(
                block[4..8] == [0.; 4] && block[9] == 0. && block[11] == 0.,
                "unsupported scalar WaveNet mixer or projection bias"
            );
            result.filter_w.push(block[0]);
            result.filter_now_w.push(block[1]);
            result.gate_w.push(block[2]);
            result.gate_now_w.push(block[3]);
            result.res_w.push(block[8]);
            result.skip_w.push(block[10]);
        }
        return Ok(result);
    }
    if layers.len() != 1
        || layers[0]
            .as_object()
            .is_some_and(|layer| layer.contains_key("head"))
    {
        return import_channelized_wavenet_nam(model, config, layers);
    }
    let layer = layers[0]
        .as_object()
        .context("WaveNet layer config must be an object")?;
    let scalar = |name: &str, default: u64| {
        layer
            .get(name)
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(default)
    };
    if scalar("input_size", 0) != 1
        || scalar("condition_size", 0) != 0
        || scalar("channels", 0) != 1
        || scalar("kernel_size", 0) != 2
        || scalar("head_size", 0) != 1
        || layer.get("activation").and_then(serde_json::Value::as_str) != Some("Tanh")
        || layer.get("gated").and_then(serde_json::Value::as_bool) != Some(true)
        || layer.get("head_bias").and_then(serde_json::Value::as_bool) != Some(true)
    {
        bail!("only the exported scalar gated WaveNet configuration is supported");
    }
    let dilations = layer
        .get("dilations")
        .and_then(serde_json::Value::as_array)
        .context("WaveNet layer config is missing dilations")?
        .iter()
        .map(|value| {
            value
                .as_u64()
                .map(|dilation| dilation as usize)
                .filter(|dilation| *dilation > 0)
                .context("WaveNet dilations must be positive integers")
        })
        .collect::<Result<Vec<_>>>()?;
    if dilations.is_empty() {
        bail!("WaveNet must contain at least one dilation");
    }
    let depth = dilations.len();
    let head_scale = config
        .get("head_scale")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(1.0) as f32;
    if !head_scale.is_finite() {
        bail!("WaveNet head_scale must be finite");
    }
    let expected = 1 + depth * 8 + 4;
    if model.weights.len() != expected {
        bail!(
            "WaveNet NAM has {} weights, expected {}",
            model.weights.len(),
            expected
        );
    }
    let mut offset = 1;
    let mut filter_w = Vec::with_capacity(depth);
    let mut filter_now_w = Vec::with_capacity(depth);
    let mut gate_w = Vec::with_capacity(depth);
    let mut gate_now_w = Vec::with_capacity(depth);
    let mut res_w = Vec::with_capacity(depth);
    let mut skip_w = Vec::with_capacity(depth);
    for _ in &dilations {
        filter_w.push(model.weights[offset]);
        filter_now_w.push(model.weights[offset + 1]);
        gate_w.push(model.weights[offset + 2]);
        gate_now_w.push(model.weights[offset + 3]);
        if model.weights[offset + 5] != 0.0 {
            bail!("WaveNet scalar import found unsupported extra weights");
        }
        res_w.push(model.weights[offset + 6]);
        skip_w.push(model.weights[offset + 7]);
        offset += 8;
    }
    let legacy_skip = model.weights[offset];
    if skip_w.iter().all(|weight| *weight == 0.0) && legacy_skip != 0.0 {
        skip_w.fill(legacy_skip);
    }
    let head_b = model.weights[offset + 1];
    let head_w = model.weights[offset + 2];
    let stored_scale = model.weights[offset + 3];
    if (stored_scale - head_scale).abs() > f32::EPSILON {
        bail!("WaveNet head_scale disagrees between config and weights");
    }
    Ok(SimpleWaveNetModel {
        dilations,
        filter_w,
        filter_now_w,
        gate_w,
        gate_now_w,
        res_w,
        skip_w,
        head_scale,
        head_w,
        head_b,
        channelized: None,
    })
}

pub fn lstm_forward_sample(
    model: &SimpleLstmModel,
    input: &[f32],
    start: usize,
    end: usize,
) -> Result<Vec<f32>> {
    let h = model.head_w.len();
    if h == 0 || start > end || end >= input.len() {
        bail!("invalid LSTM forward range");
    }
    let layers = lstm_num_layers(model);
    let mut h_prev = (0..layers)
        .map(|layer| model.initial_hidden[layer * h..(layer + 1) * h].to_vec())
        .collect::<Vec<_>>();
    let mut c_prev = (0..layers)
        .map(|layer| model.initial_cell[layer * h..(layer + 1) * h].to_vec())
        .collect::<Vec<_>>();
    for &x_t in &input[start..=end] {
        let mut layer_input = vec![x_t];
        for layer in 0..layers {
            let (w_ih, w_hh, b_ih, b_hh) = lstm_layer_offsets(model, layer);
            let input_size = layer_input.len();
            let mut c_now = vec![0.0; h];
            let mut h_now = vec![0.0; h];
            for unit in 0..h {
                let rows = [unit, h + unit, 2 * h + unit, 3 * h + unit];
                let mut z = [0.0; 4];
                for (gate, row) in rows.into_iter().enumerate() {
                    z[gate] = model.b_ih[b_ih + row]
                        + model.b_hh[b_hh + row]
                        + (0..input_size)
                            .map(|j| model.w_ih[w_ih + row * input_size + j] * layer_input[j])
                            .sum::<f32>()
                        + (0..h)
                            .map(|j| model.w_hh[w_hh + row * h + j] * h_prev[layer][j])
                            .sum::<f32>();
                }
                let i = 1.0 / (1.0 + (-z[0]).exp());
                let f = 1.0 / (1.0 + (-z[1]).exp());
                let g = z[2].tanh();
                let o = 1.0 / (1.0 + (-z[3]).exp());
                c_now[unit] = f * c_prev[layer][unit] + i * g;
                h_now[unit] = o * c_now[unit].tanh();
            }
            h_prev[layer] = h_now.clone();
            c_prev[layer] = c_now;
            layer_input = h_now;
        }
    }
    Ok(h_prev[layers - 1].clone())
}

fn sample_one<'a>(
    split: &'a [SplitPair],
    rng: &mut StdRng,
    train: bool,
) -> Result<(&'a AudioPair, usize)> {
    let pi = rng.random_range(0..split.len());
    let s = &split[pi];
    let (start, end) = if train {
        (s.train_start, s.train_end)
    } else {
        (s.val_start, s.val_end)
    };
    if start >= end {
        bail!("empty sample range")
    }
    Ok((&s.pair, rng.random_range(start..end)))
}

fn sample_one_cfg<'a>(
    split: &'a [SplitPair],
    rng: &mut StdRng,
    train: bool,
    args: &Args,
) -> Result<(&'a AudioPair, usize)> {
    let (p, mut n) = sample_one(split, rng, train)?;
    if args.window_size > 0 {
        let ws = args.window_size;
        let hop = if args.window_hop > 0 {
            args.window_hop
        } else {
            ws
        };
        let start = n.saturating_sub(ws.saturating_sub(1));
        let end = (start + ws).min(p.x.len());
        let quantized = start + (((n - start) / hop).saturating_mul(hop));
        n = quantized.min(end.saturating_sub(1)).max(1);
    }
    Ok((p, n))
}

fn sample_sequence_one<'a>(
    split: &'a [SplitPair],
    rng: &mut StdRng,
    train: bool,
    nx: usize,
    ny: usize,
    batch_size: usize,
) -> Result<(&'a AudioPair, usize)> {
    let pi = rng.random_range(0..split.len());
    let pair = &split[pi];
    let (start, end) = if train {
        (pair.train_start, pair.train_end)
    } else {
        (pair.val_start, pair.val_end)
    };
    let starts = sequence_batch_output_starts(start, end, nx, ny, batch_size, rng)?;
    Ok((&pair.pair, starts[0]))
}

#[derive(Debug, Clone, Copy)]
pub struct SequenceWindow<'a> {
    pub input: &'a [f32],
    pub target: &'a [f32],
    pub input_start: usize,
    pub output_start: usize,
    pub nx: usize,
    pub ny: usize,
}

pub fn sequence_window<'a>(
    pair: &'a AudioPair,
    output_start: usize,
    nx: usize,
    ny: usize,
) -> Result<SequenceWindow<'a>> {
    if nx == 0 || ny == 0 {
        bail!("sequence window nx and ny must be positive");
    }
    let input_start = output_start
        .checked_sub(nx - 1)
        .context("sequence output starts before its receptive field")?;
    let input_end = output_start
        .checked_add(ny - 1)
        .and_then(|end| end.checked_add(1))
        .context("sequence input window length overflow")?;
    let target_end = output_start
        .checked_add(ny)
        .context("sequence target window length overflow")?;
    if input_end > pair.x.len() || target_end > pair.y.len() {
        bail!("sequence window exceeds audio pair bounds");
    }
    Ok(SequenceWindow {
        input: &pair.x[input_start..input_end],
        target: &pair.y[output_start..target_end],
        input_start,
        output_start,
        nx,
        ny,
    })
}

pub fn sequence_batch_output_starts(
    range_start: usize,
    range_end: usize,
    nx: usize,
    ny: usize,
    batch_size: usize,
    rng: &mut StdRng,
) -> Result<Vec<usize>> {
    if nx == 0 || ny == 0 || batch_size == 0 {
        bail!("sequence nx, ny, and batch_size must be positive");
    }
    let first = range_start
        .checked_add(nx - 1)
        .context("sequence range start overflow")?;
    if first >= range_end || range_end - first < ny {
        bail!("sequence range cannot contain a complete output window");
    }
    let count = (range_end - first) / ny;
    if count < batch_size {
        bail!(
            "dropping incomplete batch: {} windows available for batch size {}",
            count,
            batch_size
        );
    }
    let mut starts = Vec::with_capacity(batch_size);
    let mut candidates: Vec<usize> = (0..count).map(|index| first + index * ny).collect();
    for _ in 0..batch_size {
        let index = rng.random_range(0..candidates.len());
        starts.push(candidates.swap_remove(index));
    }
    Ok(starts)
}

fn eval_esr_linear(split: &[SplitPair], w: &[f32], b: f32, taps: usize, train: bool) -> f32 {
    let mut num = Kahan::default();
    let mut den = Kahan::default();
    for s in split {
        let (start, end) = if train {
            (s.train_start, s.train_end)
        } else {
            (s.val_start, s.val_end)
        };
        for n in start.max(taps)..end {
            let yhat = linear_predict_sample(w, b, &s.pair.x, n)
                .expect("linear evaluation indices must have sufficient history");
            let e = (yhat - s.pair.y[n]) as f64;
            num.add(e * e);
            den.add((s.pair.y[n] as f64) * (s.pair.y[n] as f64));
        }
    }
    if den.sum <= 1e-18 {
        f32::INFINITY
    } else {
        (num.sum / den.sum) as f32
    }
}

fn eval_esr_convnet(split: &[SplitPair], m: &SimpleConvNetModel, train: bool) -> Result<f32> {
    let mut num = Kahan::default();
    let mut den = Kahan::default();
    for s in split {
        let (start, end) = if train {
            (s.train_start, s.train_end)
        } else {
            (s.val_start, s.val_end)
        };
        for n in start..end {
            let yhat = convnet_predict_sample(m, &s.pair.x, n)?;
            let e = (yhat - s.pair.y[n]) as f64;
            num.add(e * e);
            den.add((s.pair.y[n] as f64) * (s.pair.y[n] as f64));
        }
    }
    if den.sum <= 1e-18 {
        Ok(f32::INFINITY)
    } else {
        Ok((num.sum / den.sum) as f32)
    }
}

fn eval_esr_lstm(split: &[SplitPair], m: &SimpleLstmModel, train: bool) -> Result<f32> {
    let mut num = Kahan::default();
    let mut den = Kahan::default();
    for s in split {
        let (start, end) = if train {
            (s.train_start, s.train_end)
        } else {
            (s.val_start, s.val_end)
        };
        let h = m.head_w.len();
        let mut h_prev = if m.initial_hidden.len() == h {
            m.initial_hidden.clone()
        } else {
            vec![0.0; h]
        };
        let mut c_prev = if m.initial_cell.len() == h {
            m.initial_cell.clone()
        } else {
            vec![0.0; h]
        };
        for n in start.max(1)..end {
            let x_t = s.pair.x[n];
            let mut h_now = vec![0.0_f32; h];
            let mut c_now = vec![0.0_f32; h];
            for (i, (h_value, c_value)) in h_now.iter_mut().zip(c_now.iter_mut()).enumerate() {
                let ii = i;
                let ff = h + i;
                let gg = 2 * h + i;
                let oo = 3 * h + i;
                let mut zi = m.w_ih[ii] * x_t + m.b_ih[ii] + m.b_hh[ii];
                let mut zf = m.w_ih[ff] * x_t + m.b_ih[ff] + m.b_hh[ff];
                let mut zg = m.w_ih[gg] * x_t + m.b_ih[gg] + m.b_hh[gg];
                let mut zo = m.w_ih[oo] * x_t + m.b_ih[oo] + m.b_hh[oo];
                for (j, previous_hidden) in h_prev.iter().enumerate() {
                    zi += m.w_hh[ii * h + j] * previous_hidden;
                    zf += m.w_hh[ff * h + j] * previous_hidden;
                    zg += m.w_hh[gg * h + j] * previous_hidden;
                    zo += m.w_hh[oo * h + j] * previous_hidden;
                }
                let i_t = 1.0 / (1.0 + (-zi).exp());
                let f_t = 1.0 / (1.0 + (-zf).exp());
                let g_t = zg.tanh();
                let o_t = 1.0 / (1.0 + (-zo).exp());
                *c_value = f_t * c_prev[i] + i_t * g_t;
                *h_value = o_t * c_value.tanh();
            }
            let mut yhat = m.head_b;
            for (i, h_value) in h_now.iter().enumerate() {
                yhat += m.head_w[i] * h_value;
            }
            let e = (yhat - s.pair.y[n]) as f64;
            num.add(e * e);
            den.add((s.pair.y[n] as f64) * (s.pair.y[n] as f64));
            h_prev = h_now;
            c_prev = c_now;
        }
    }
    if den.sum <= 1e-18 {
        Ok(f32::INFINITY)
    } else {
        Ok((num.sum / den.sum) as f32)
    }
}

fn eval_esr_wavenet(split: &[SplitPair], m: &SimpleWaveNetModel, train: bool) -> Result<f32> {
    let mut num = Kahan::default();
    let mut den = Kahan::default();
    for s in split {
        let (start, end) = if train {
            (s.train_start, s.train_end)
        } else {
            (s.val_start, s.val_end)
        };
        if m.channelized.is_none() {
            let warm = start.saturating_sub(m.dilations.iter().sum());
            let mut current = s.pair.x[warm..end].to_vec();
            let mut skips = vec![0.; current.len()];
            for (layer, &delay) in m.dilations.iter().enumerate() {
                // Descending order preserves the previous layer's delayed samples.
                for t in (0..current.len()).rev() {
                    let lag = t.checked_sub(delay).map_or(0., |i| current[i]);
                    let now = current[t];
                    let f = (m.filter_w[layer] * lag
                        + m.filter_now_w.get(layer).copied().unwrap_or(0.) * now)
                        .tanh();
                    let g = 1.
                        / (1.
                            + (-(m.gate_w[layer] * lag
                                + m.gate_now_w.get(layer).copied().unwrap_or(0.) * now))
                                .exp());
                    current[t] += m.res_w[layer] * (f * g);
                    skips[t] += m.skip_w[layer] * (f * g);
                }
            }
            for n in start..end {
                let y = s.pair.y[n];
                let pred = m.head_w * (m.head_scale * skips[n - warm]) + m.head_b;
                num.add(f64::from(pred - y).powi(2));
                den.add(f64::from(y).powi(2));
            }
            continue;
        }
        for n in start..end {
            let yhat = wavenet_predict_sample(m, &s.pair.x, n);
            let e = (yhat - s.pair.y[n]) as f64;
            num.add(e * e);
            den.add((s.pair.y[n] as f64) * (s.pair.y[n] as f64));
        }
    }
    if den.sum <= 1e-18 {
        Ok(f32::INFINITY)
    } else {
        Ok((num.sum / den.sum) as f32)
    }
}

fn predict_mse_linear(split: &[SplitPair], w: &[f32], b: f32, taps: usize) -> f32 {
    let mut sum = Kahan::default();
    let mut ncnt = 0usize;
    for s in split {
        let n0 = s.val_start.max(taps);
        let n1 = (n0 + 2048).min(s.val_end);
        for n in n0..n1 {
            let yhat = linear_predict_sample(w, b, &s.pair.x, n)
                .expect("linear prediction indices must have sufficient history");
            let e = (yhat - s.pair.y[n]) as f64;
            sum.add(e * e);
            ncnt += 1;
        }
    }
    if ncnt == 0 {
        f32::INFINITY
    } else {
        (sum.sum / ncnt as f64) as f32
    }
}

fn predict_mse_convnet(split: &[SplitPair], m: &SimpleConvNetModel) -> Result<f32> {
    let mut sum = Kahan::default();
    let mut ncnt = 0usize;
    for s in split {
        let n0 = s.val_start.max(1);
        let n1 = (n0 + 2048).min(s.val_end);
        for n in n0..n1 {
            let yhat = convnet_predict_sample(m, &s.pair.x, n)?;
            let e = (yhat - s.pair.y[n]) as f64;
            sum.add(e * e);
            ncnt += 1;
        }
    }
    Ok(if ncnt == 0 {
        f32::INFINITY
    } else {
        (sum.sum / ncnt as f64) as f32
    })
}

fn predict_mse_lstm(split: &[SplitPair], m: &SimpleLstmModel) -> Result<f32> {
    let mut sum = Kahan::default();
    let mut ncnt = 0usize;
    for s in split {
        let h = m.head_w.len();
        let mut h_prev = if m.initial_hidden.len() == h {
            m.initial_hidden.clone()
        } else {
            vec![0.0; h]
        };
        let mut c_prev = if m.initial_cell.len() == h {
            m.initial_cell.clone()
        } else {
            vec![0.0; h]
        };
        let n0 = s.val_start.max(1);
        let n1 = (n0 + 2048).min(s.val_end);
        for n in n0..n1 {
            let x_t = s.pair.x[n];
            let mut h_now = vec![0.0_f32; h];
            let mut c_now = vec![0.0_f32; h];
            for (i, (h_value, c_value)) in h_now.iter_mut().zip(c_now.iter_mut()).enumerate() {
                let ii = i;
                let ff = h + i;
                let gg = 2 * h + i;
                let oo = 3 * h + i;
                let mut zi = m.w_ih[ii] * x_t + m.b_ih[ii] + m.b_hh[ii];
                let mut zf = m.w_ih[ff] * x_t + m.b_ih[ff] + m.b_hh[ff];
                let mut zg = m.w_ih[gg] * x_t + m.b_ih[gg] + m.b_hh[gg];
                let mut zo = m.w_ih[oo] * x_t + m.b_ih[oo] + m.b_hh[oo];
                for (j, previous_hidden) in h_prev.iter().enumerate() {
                    zi += m.w_hh[ii * h + j] * previous_hidden;
                    zf += m.w_hh[ff * h + j] * previous_hidden;
                    zg += m.w_hh[gg * h + j] * previous_hidden;
                    zo += m.w_hh[oo * h + j] * previous_hidden;
                }
                let i_t = 1.0 / (1.0 + (-zi).exp());
                let f_t = 1.0 / (1.0 + (-zf).exp());
                let g_t = zg.tanh();
                let o_t = 1.0 / (1.0 + (-zo).exp());
                *c_value = f_t * c_prev[i] + i_t * g_t;
                *h_value = o_t * c_value.tanh();
            }
            let mut yhat = m.head_b;
            for (i, h_value) in h_now.iter().enumerate() {
                yhat += m.head_w[i] * h_value;
            }
            let e = (yhat - s.pair.y[n]) as f64;
            sum.add(e * e);
            ncnt += 1;
            h_prev = h_now;
            c_prev = c_now;
        }
    }
    Ok(if ncnt == 0 {
        f32::INFINITY
    } else {
        (sum.sum / ncnt as f64) as f32
    })
}

fn predict_mse_wavenet(split: &[SplitPair], m: &SimpleWaveNetModel) -> f32 {
    let mut sum = Kahan::default();
    let mut ncnt = 0usize;
    for s in split {
        let n0 = s.val_start.max(1);
        let n1 = (n0 + 2048).min(s.val_end);
        for n in n0..n1 {
            let yhat = wavenet_predict_sample(m, &s.pair.x, n);
            let e = (yhat - s.pair.y[n]) as f64;
            sum.add(e * e);
            ncnt += 1;
        }
    }
    if ncnt == 0 {
        f32::INFINITY
    } else {
        (sum.sum / ncnt as f64) as f32
    }
}

fn wavenet_predict_sample(m: &SimpleWaveNetModel, x: &[f32], n: usize) -> f32 {
    if let Some(stack) = &m.channelized {
        return channelized_wavenet_predict(stack, x, n);
    }
    let mut cache = HashMap::new();
    let skip_sum = (0..m.dilations.len())
        .map(|layer| wavenet_layer_at(m, x, layer, n as isize, &mut cache).1)
        .sum::<f32>();
    m.head_w * (m.head_scale * skip_sum) + m.head_b
}

fn wavenet_layer_at(
    m: &SimpleWaveNetModel,
    x: &[f32],
    layer: usize,
    time: isize,
    cache: &mut HashMap<(usize, isize), (f32, f32)>,
) -> (f32, f32) {
    if time < 0 {
        return (0.0, 0.0);
    }
    if let Some(value) = cache.get(&(layer, time)) {
        return *value;
    }
    let dilation = m.dilations[layer] as isize;
    let (current, delayed) = if layer == 0 {
        (
            x.get(time as usize).copied().unwrap_or(0.0),
            if time >= dilation {
                x.get((time - dilation) as usize).copied().unwrap_or(0.0)
            } else {
                0.0
            },
        )
    } else {
        (
            wavenet_layer_at(m, x, layer - 1, time, cache).0,
            wavenet_layer_at(m, x, layer - 1, time - dilation, cache).0,
        )
    };
    let filter_now = m.filter_now_w.get(layer).copied().unwrap_or(0.0);
    let gate_now = m.gate_now_w.get(layer).copied().unwrap_or(0.0);
    let f = (m.filter_w[layer] * delayed + filter_now * current).tanh();
    let g = 1.0 / (1.0 + (-(m.gate_w[layer] * delayed + gate_now * current)).exp());
    let activation = f * g;
    let residual = current + m.res_w[layer] * activation;
    let skip = m.skip_w[layer] * activation;
    let value = (residual, skip);
    cache.insert((layer, time), value);
    value
}

fn wavenet_activation(name: &str, value: f32) -> f32 {
    match name {
        "ReLU" | "Relu" | "relu" => value.max(0.0),
        "Tanh" | "tanh" => value.tanh(),
        "Sigmoid" | "sigmoid" => 1.0 / (1.0 + (-value).exp()),
        _ => value,
    }
}

fn channelized_input_at(
    stack: &WaveNetStack,
    array: usize,
    time: isize,
    input: &[f32],
    cache: &mut HashMap<(usize, usize, isize), Vec<f32>>,
) -> Vec<f32> {
    if time < 0 {
        return vec![0.0; stack.arrays[array].input_channels];
    }
    if array == 0 {
        let value = input.get(time as usize).copied().unwrap_or(0.0);
        let layer = &stack.arrays[array];
        return (0..layer.channels)
            .map(|out| layer.rechannel_w[out] * value)
            .collect();
    }
    channelized_array_at(stack, array - 1, time, input, cache)
}

fn channelized_block_at(
    stack: &WaveNetStack,
    array: usize,
    block_index: usize,
    time: isize,
    input: &[f32],
    cache: &mut HashMap<(usize, usize, isize), Vec<f32>>,
) -> Vec<f32> {
    if time < 0 {
        return vec![0.0; stack.arrays[array].channels];
    }
    let key = (array, block_index, time);
    if let Some(value) = cache.get(&key) {
        return value.clone();
    }
    let layer = &stack.arrays[array];
    let block = &layer.blocks[block_index];
    let channels = layer.channels;
    let mid = if block.gated {
        block.conv_b.len() / 2
    } else {
        block.conv_b.len()
    };
    let input_at = |at: isize, cache: &mut HashMap<(usize, usize, isize), Vec<f32>>| {
        if block_index == 0 {
            channelized_input_at(stack, array, at, input, cache)
        } else {
            channelized_block_at(stack, array, block_index - 1, at, input, cache)
        }
    };
    let mut pre = vec![0.0; mid];
    for (out, pre_value) in pre.iter_mut().enumerate() {
        let mut value = block.conv_b[out];
        for input_channel in 0..channels {
            for tap in 0..block.kernel_size {
                let at = time - tap as isize * block.dilation as isize;
                let source = input_at(at, cache);
                let weight = (out * channels + input_channel) * block.kernel_size + tap;
                value += block.conv_w[weight] * source[input_channel];
            }
        }
        let condition = input.get(time as usize).copied().unwrap_or(0.0);
        for condition_channel in 0..layer.condition_channels {
            for channel in 0..mid {
                if channel == out {
                    value += block.mixer_w[out * layer.condition_channels + condition_channel]
                        * condition;
                }
            }
        }
        *pre_value = value;
    }
    let activated = if block.gated {
        (0..mid)
            .map(|out| {
                wavenet_activation(&block.activation, pre[out])
                    * (1.0 / (1.0 + (-pre[out + mid]).exp()))
            })
            .collect::<Vec<_>>()
    } else {
        pre.iter()
            .map(|value| wavenet_activation(&block.activation, *value))
            .collect::<Vec<_>>()
    };
    let activation_key = (array, usize::MAX - block_index, time);
    cache.insert(activation_key, activated.clone());
    let mut state = vec![0.0; channels];
    for (out, state_value) in state.iter_mut().enumerate() {
        let mut value = block.layer_b[out];
        for (channel, activation) in activated.iter().enumerate() {
            value += block.layer_w[out * mid + channel] * activation;
        }
        let residual = if block_index == 0 {
            input_at(time, cache).get(out).copied().unwrap_or(0.0)
        } else {
            input_at(time, cache)[out]
        };
        *state_value = residual + value;
    }
    cache.insert(key, state.clone());
    state
}

fn channelized_array_at(
    stack: &WaveNetStack,
    array: usize,
    time: isize,
    input: &[f32],
    cache: &mut HashMap<(usize, usize, isize), Vec<f32>>,
) -> Vec<f32> {
    let layer = &stack.arrays[array];
    let head_channels = layer
        .blocks
        .first()
        .map(|block| block.head_b.len())
        .unwrap_or(0);
    let mut output = vec![0.0; head_channels];
    for block_index in 0..layer.blocks.len() {
        let block = &layer.blocks[block_index];
        let _state = channelized_block_at(stack, array, block_index, time, input, cache);
        let activation = cache[&(array, usize::MAX - block_index, time)].clone();
        for (out, output_value) in output.iter_mut().enumerate().take(head_channels) {
            *output_value += block.head_b[out]
                + activation
                    .iter()
                    .enumerate()
                    .map(|(channel, value)| block.head_w[out * activation.len() + channel] * value)
                    .sum::<f32>();
        }
    }
    let mut result = vec![0.0; layer.head_b.len()];
    for (out, result_value) in result.iter_mut().enumerate() {
        *result_value = layer.head_b[out]
            + output
                .iter()
                .enumerate()
                .map(|(channel, value)| layer.head_w[out * output.len() + channel] * value)
                .sum::<f32>();
    }
    result
}

fn channelized_wavenet_predict(stack: &WaveNetStack, input: &[f32], time: usize) -> f32 {
    let mut cache = HashMap::new();
    let output = channelized_array_at(
        stack,
        stack.arrays.len() - 1,
        time as isize,
        input,
        &mut cache,
    );
    stack.head_b.first().copied().unwrap_or(0.0)
        + stack
            .head_w
            .iter()
            .zip(output.iter())
            .map(|(weight, value)| weight * value)
            .sum::<f32>()
            * stack.head_scale
}

#[derive(Debug, Clone)]
struct ChannelizedBlockGradient {
    conv_w: Vec<f32>,
    conv_b: Vec<f32>,
    mixer_w: Vec<f32>,
    layer_w: Vec<f32>,
    layer_b: Vec<f32>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct ChannelizedArrayGradient {
    rechannel_w: Vec<f32>,
    blocks: Vec<ChannelizedBlockGradient>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct ChannelizedWaveNetGradient {
    arrays: Vec<ChannelizedArrayGradient>,
    head_w: Vec<f32>,
    head_b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct ChannelizedTraceNode {
    pre: Vec<f32>,
    activation: Vec<f32>,
    state: Vec<f32>,
}

type ChannelizedTraceNodes = Vec<Vec<Vec<Option<ChannelizedTraceNode>>>>;
type ChannelizedOutputs = Vec<Vec<Vec<f32>>>;

fn zero_channelized_gradient(stack: &WaveNetStack) -> ChannelizedWaveNetGradient {
    ChannelizedWaveNetGradient {
        arrays: stack
            .arrays
            .iter()
            .map(|array| ChannelizedArrayGradient {
                rechannel_w: vec![0.0; array.rechannel_w.len()],
                blocks: array
                    .blocks
                    .iter()
                    .map(|block| ChannelizedBlockGradient {
                        conv_w: vec![0.0; block.conv_w.len()],
                        conv_b: vec![0.0; block.conv_b.len()],
                        mixer_w: vec![0.0; block.mixer_w.len()],
                        layer_w: vec![0.0; block.layer_w.len()],
                        layer_b: vec![0.0; block.layer_b.len()],
                        head_w: vec![0.0; block.head_w.len()],
                        head_b: vec![0.0; block.head_b.len()],
                    })
                    .collect(),
                head_w: vec![0.0; array.head_w.len()],
                head_b: vec![0.0; array.head_b.len()],
            })
            .collect(),
        head_w: vec![0.0; stack.head_w.len()],
        head_b: vec![0.0; stack.head_b.len()],
    }
}

fn channelized_trace(
    stack: &WaveNetStack,
    input: &[f32],
    target_time: usize,
) -> (ChannelizedTraceNodes, ChannelizedOutputs) {
    let mut nodes = stack
        .arrays
        .iter()
        .map(|array| {
            array
                .blocks
                .iter()
                .map(|_| {
                    (0..=target_time)
                        .map(|_| None::<ChannelizedTraceNode>)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut outputs = stack
        .arrays
        .iter()
        .map(|array| vec![vec![0.0; array.head_b.len()]; target_time + 1])
        .collect::<Vec<_>>();

    for array_index in 0..stack.arrays.len() {
        let array = &stack.arrays[array_index];
        for time in 0..=target_time {
            for block_index in 0..array.blocks.len() {
                let block = &array.blocks[block_index];
                let channels = array.channels;
                let input_at = |at: isize| -> Vec<f32> {
                    if at < 0 {
                        return vec![0.0; channels];
                    }
                    if block_index == 0 {
                        if array_index == 0 {
                            let value = input.get(at as usize).copied().unwrap_or(0.0);
                            (0..channels)
                                .map(|channel| array.rechannel_w[channel] * value)
                                .collect()
                        } else {
                            outputs[array_index - 1][at as usize].clone()
                        }
                    } else {
                        nodes[array_index][block_index - 1][at as usize]
                            .as_ref()
                            .map(|node| node.state.clone())
                            .unwrap_or_else(|| vec![0.0; channels])
                    }
                };
                let mut pre = vec![0.0; block.conv_b.len()];
                for (out, value) in pre.iter_mut().enumerate() {
                    *value = block.conv_b[out];
                    for channel in 0..channels {
                        for tap in 0..block.kernel_size {
                            let source =
                                input_at(time as isize - tap as isize * block.dilation as isize);
                            let weight = (out * channels + channel) * block.kernel_size + tap;
                            *value += block.conv_w[weight] * source[channel];
                        }
                    }
                    let condition = input.get(time).copied().unwrap_or(0.0);
                    for condition_channel in 0..array.condition_channels {
                        *value += block.mixer_w[out * array.condition_channels + condition_channel]
                            * condition;
                    }
                }
                let activated = if block.gated {
                    let mid = pre.len() / 2;
                    (0..mid)
                        .map(|channel| wavenet_activation(&block.activation, pre[channel]))
                        .chain((0..mid).map(|channel| 1.0 / (1.0 + (-pre[mid + channel]).exp())))
                        .collect::<Vec<_>>()
                } else {
                    pre.iter()
                        .map(|value| wavenet_activation(&block.activation, *value))
                        .collect::<Vec<_>>()
                };
                let residual = input_at(time as isize);
                let mut state = vec![0.0; channels];
                for (out, value) in state.iter_mut().enumerate() {
                    *value = block.layer_b[out]
                        + residual[out]
                        + block.layer_w[out * activated.len()..(out + 1) * activated.len()]
                            .iter()
                            .zip(&activated)
                            .map(|(weight, value)| weight * value)
                            .sum::<f32>();
                }
                nodes[array_index][block_index][time] = Some(ChannelizedTraceNode {
                    pre,
                    activation: activated,
                    state,
                });
            }
            let mut output = vec![0.0; array.head_b.len()];
            for (block_index, block) in array.blocks.iter().enumerate() {
                let activation = nodes[array_index][block_index][time]
                    .as_ref()
                    .map(|node| node.activation.clone())
                    .unwrap_or_default();
                for (out, output_value) in output.iter_mut().enumerate() {
                    *output_value += block.head_b[out]
                        + block.head_w[out * activation.len()..(out + 1) * activation.len()]
                            .iter()
                            .zip(&activation)
                            .map(|(weight, value)| weight * value)
                            .sum::<f32>();
                }
            }
            outputs[array_index][time] = array
                .head_b
                .iter()
                .enumerate()
                .map(|(out, bias)| {
                    *bias
                        + array.head_w[out * output.len()..(out + 1) * output.len()]
                            .iter()
                            .zip(&output)
                            .map(|(weight, value)| weight * value)
                            .sum::<f32>()
                })
                .collect();
        }
    }
    (nodes, outputs)
}

fn channelized_activation_derivative(name: &str, value: f32, activated: f32) -> f32 {
    match name {
        "ReLU" | "Relu" | "relu" => f32::from(value > 0.0),
        "Tanh" | "tanh" => 1.0 - activated * activated,
        "Sigmoid" | "sigmoid" => activated * (1.0 - activated),
        _ => 1.0,
    }
}

fn add_channelized_vector(destination: &mut [f32], source: &[f32]) {
    for (destination, source) in destination.iter_mut().zip(source) {
        *destination += source;
    }
}

fn channelized_wavenet_sample_gradient(
    stack: &WaveNetStack,
    input: &[f32],
    time: usize,
    dldy: f32,
) -> ChannelizedWaveNetGradient {
    let (nodes, outputs) = channelized_trace(stack, input, time);
    let mut gradient = zero_channelized_gradient(stack);
    let mut output_adjoints = stack
        .arrays
        .iter()
        .map(|array| vec![vec![0.0; array.head_b.len()]; time + 1])
        .collect::<Vec<_>>();
    let mut input_adjoints = stack
        .arrays
        .iter()
        .map(|array| {
            let width = if array.input_channels == 1 {
                array.channels
            } else {
                array.input_channels
            };
            vec![vec![0.0; width]; time + 1]
        })
        .collect::<Vec<_>>();
    let mut state_adjoints = stack
        .arrays
        .iter()
        .map(|array| {
            array
                .blocks
                .iter()
                .map(|_| vec![vec![0.0; array.channels]; time + 1])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut activation_adjoints = stack
        .arrays
        .iter()
        .map(|array| {
            array
                .blocks
                .iter()
                .map(|block| {
                    let mid = if block.gated {
                        block.conv_b.len() / 2
                    } else {
                        block.conv_b.len()
                    };
                    vec![vec![0.0; if block.gated { mid * 2 } else { mid }]; time + 1]
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let last_array = stack.arrays.len() - 1;
    let final_output = &outputs[last_array][time];
    gradient.head_b[0] += dldy;
    for (channel, head_weight) in stack.head_w.iter().enumerate() {
        gradient.head_w[channel] += dldy * stack.head_scale * final_output[channel];
        output_adjoints[last_array][time][channel] += dldy * stack.head_scale * *head_weight;
    }

    for array_index in (0..stack.arrays.len()).rev() {
        let array = &stack.arrays[array_index];
        for current_time in (0..=time).rev() {
            let result_adjoint = output_adjoints[array_index][current_time].clone();
            let collector_width = array
                .blocks
                .first()
                .map(|block| block.head_b.len())
                .unwrap_or(0);
            let mut collector = vec![0.0; collector_width];
            for (block_index, block) in array.blocks.iter().enumerate() {
                let activation = &nodes[array_index][block_index][current_time]
                    .as_ref()
                    .expect("channelized trace node must exist")
                    .activation;
                for (out, collector_value) in collector.iter_mut().enumerate() {
                    *collector_value += block.head_b[out]
                        + block.head_w[out * activation.len()..(out + 1) * activation.len()]
                            .iter()
                            .zip(activation)
                            .map(|(weight, value)| weight * value)
                            .sum::<f32>();
                }
            }
            let array_gradient = &mut gradient.arrays[array_index];
            let mut collector_adjoint = vec![0.0; collector_width];
            for (out, &result_adjoint_value) in result_adjoint.iter().enumerate() {
                array_gradient.head_b[out] += result_adjoint_value;
                for channel in 0..collector.len() {
                    array_gradient.head_w[out * collector.len() + channel] +=
                        result_adjoint_value * collector[channel];
                    collector_adjoint[channel] +=
                        result_adjoint_value * array.head_w[out * collector.len() + channel];
                }
            }
            for (block_index, block) in array.blocks.iter().enumerate() {
                let activation = &nodes[array_index][block_index][current_time]
                    .as_ref()
                    .expect("channelized trace node must exist")
                    .activation;
                let block_gradient = &mut gradient.arrays[array_index].blocks[block_index];
                for (out, &collector_adjoint_value) in collector_adjoint.iter().enumerate() {
                    block_gradient.head_b[out] += collector_adjoint_value;
                    for channel in 0..activation.len() {
                        block_gradient.head_w[out * activation.len() + channel] +=
                            collector_adjoint_value * activation[channel];
                        activation_adjoints[array_index][block_index][current_time][channel] +=
                            collector_adjoint_value
                                * block.head_w[out * activation.len() + channel];
                    }
                }
            }

            for block_index in (0..array.blocks.len()).rev() {
                let block = &array.blocks[block_index];
                let node = nodes[array_index][block_index][current_time]
                    .as_ref()
                    .expect("channelized trace node must exist");
                let state_adjoint = state_adjoints[array_index][block_index][current_time].clone();
                let block_gradient = &mut gradient.arrays[array_index].blocks[block_index];
                let channels = array.channels;
                for (out, &state_adjoint_value) in state_adjoint.iter().enumerate().take(channels) {
                    block_gradient.layer_b[out] += state_adjoint_value;
                    let activation_adjoint =
                        activation_adjoints[array_index][block_index][current_time].clone();
                    for (channel, _) in activation_adjoint
                        .iter()
                        .enumerate()
                        .take(node.activation.len())
                    {
                        block_gradient.layer_w[out * node.activation.len() + channel] +=
                            state_adjoint_value * node.activation[channel];
                        activation_adjoints[array_index][block_index][current_time][channel] +=
                            state_adjoint_value
                                * block.layer_w[out * node.activation.len() + channel];
                    }
                }
                let mut pre_adjoint = vec![0.0; node.pre.len()];
                if block.gated {
                    let mid = node.pre.len() / 2;
                    for channel in 0..mid {
                        pre_adjoint[channel] += activation_adjoints[array_index][block_index]
                            [current_time][channel]
                            * channelized_activation_derivative(
                                &block.activation,
                                node.pre[channel],
                                node.activation[channel],
                            );
                        pre_adjoint[mid + channel] += activation_adjoints[array_index][block_index]
                            [current_time][mid + channel]
                            * channelized_activation_derivative(
                                "Sigmoid",
                                node.pre[mid + channel],
                                node.activation[mid + channel],
                            );
                    }
                } else {
                    for channel in 0..node.pre.len() {
                        pre_adjoint[channel] = activation_adjoints[array_index][block_index]
                            [current_time][channel]
                            * channelized_activation_derivative(
                                &block.activation,
                                node.pre[channel],
                                node.activation[channel],
                            );
                    }
                }
                let condition = input.get(current_time).copied().unwrap_or(0.0);
                for (out, &pre_adjoint_value) in pre_adjoint.iter().enumerate() {
                    block_gradient.conv_b[out] += pre_adjoint_value;
                    for condition_channel in 0..array.condition_channels {
                        block_gradient.mixer_w
                            [out * array.condition_channels + condition_channel] +=
                            pre_adjoint_value * condition;
                    }
                    for channel in 0..channels {
                        for tap in 0..block.kernel_size {
                            let source_time =
                                current_time as isize - tap as isize * block.dilation as isize;
                            if source_time < 0 {
                                continue;
                            }
                            let source_time = source_time as usize;
                            let source = if block_index == 0 {
                                if array_index == 0 {
                                    let value = input.get(source_time).copied().unwrap_or(0.0);
                                    array.rechannel_w[channel] * value
                                } else {
                                    outputs[array_index - 1][source_time][channel]
                                }
                            } else {
                                nodes[array_index][block_index - 1][source_time]
                                    .as_ref()
                                    .expect("channelized trace node must exist")
                                    .state[channel]
                            };
                            let weight = (out * channels + channel) * block.kernel_size + tap;
                            block_gradient.conv_w[weight] += pre_adjoint_value * source;
                            let source_adjoint = pre_adjoint_value * block.conv_w[weight];
                            if block_index == 0 {
                                input_adjoints[array_index][source_time][channel] += source_adjoint;
                            } else {
                                state_adjoints[array_index][block_index - 1][source_time]
                                    [channel] += source_adjoint;
                            }
                        }
                    }
                }
                let residual_adjoint = state_adjoint;
                if block_index == 0 {
                    add_channelized_vector(
                        &mut input_adjoints[array_index][current_time],
                        &residual_adjoint,
                    );
                } else {
                    add_channelized_vector(
                        &mut state_adjoints[array_index][block_index - 1][current_time],
                        &residual_adjoint,
                    );
                }
            }
            if array_index > 0 {
                add_channelized_vector(
                    &mut output_adjoints[array_index - 1][current_time],
                    &input_adjoints[array_index][current_time],
                );
            } else {
                let value = input.get(current_time).copied().unwrap_or(0.0);
                for (channel, &input_adjoint) in input_adjoints[array_index][current_time]
                    .iter()
                    .enumerate()
                    .take(array.rechannel_w.len())
                {
                    gradient.arrays[array_index].rechannel_w[channel] += input_adjoint * value;
                }
            }
        }
    }
    gradient
}

fn channelized_stack_for_width(stack: &WaveNetStack, width: usize) -> WaveNetStack {
    let mut selected = stack.clone();
    for array in &mut selected.arrays {
        let active = width.min(array.channels);
        for value in array.rechannel_w.iter_mut().skip(active) {
            *value = 0.0;
        }
        for block in &mut array.blocks {
            let active_mid = if block.gated { active * 2 } else { active };
            for (index, value) in block.conv_w.iter_mut().enumerate() {
                let output = index / (array.channels * block.kernel_size);
                let input_channel = (index / block.kernel_size) % array.channels;
                if output >= active_mid || input_channel >= active {
                    *value = 0.0;
                }
            }
            for value in block.conv_b.iter_mut().skip(active_mid) {
                *value = 0.0;
            }
            for (index, value) in block.mixer_w.iter_mut().enumerate() {
                if index / array.condition_channels >= active_mid {
                    *value = 0.0;
                }
            }
            let layer_width = block.layer_w.len();
            for (index, value) in block.layer_w.iter_mut().enumerate() {
                let output = index / layer_width.max(1).div_ceil(array.channels);
                let input_channel = index % (layer_width.max(1) / array.channels.max(1));
                if output >= active || input_channel >= active_mid {
                    *value = 0.0;
                }
            }
            for value in block.layer_b.iter_mut().skip(active) {
                *value = 0.0;
            }
            let head_width = (block.head_w.len() / block.head_b.len().max(1)).max(1);
            for (index, value) in block.head_w.iter_mut().enumerate() {
                if index % head_width >= active_mid {
                    *value = 0.0;
                }
            }
        }
    }
    selected
}

fn mask_channelized_gradient(
    gradient: &mut ChannelizedWaveNetGradient,
    stack: &WaveNetStack,
    width: usize,
) {
    for (array_gradient, array) in gradient.arrays.iter_mut().zip(&stack.arrays) {
        let active = width.min(array.channels);
        for value in array_gradient.rechannel_w.iter_mut().skip(active) {
            *value = 0.0;
        }
        for (block_gradient, block) in array_gradient.blocks.iter_mut().zip(&array.blocks) {
            let active_mid = if block.gated { active * 2 } else { active };
            for (index, value) in block_gradient.conv_w.iter_mut().enumerate() {
                let output = index / (array.channels * block.kernel_size);
                let input_channel = (index / block.kernel_size) % array.channels;
                if output >= active_mid || input_channel >= active {
                    *value = 0.0;
                }
            }
            for value in block_gradient.conv_b.iter_mut().skip(active_mid) {
                *value = 0.0;
            }
            for (index, value) in block_gradient.mixer_w.iter_mut().enumerate() {
                if index / array.condition_channels >= active_mid {
                    *value = 0.0;
                }
            }
            let mid = block.layer_w.len() / array.channels.max(1);
            for (index, value) in block_gradient.layer_w.iter_mut().enumerate() {
                if index / mid >= active || index % mid >= active_mid {
                    *value = 0.0;
                }
            }
            for value in block_gradient.layer_b.iter_mut().skip(active) {
                *value = 0.0;
            }
            for (index, value) in block_gradient.head_w.iter_mut().enumerate() {
                if index % (block.head_w.len() / block.head_b.len().max(1)).max(1) >= active_mid {
                    *value = 0.0;
                }
            }
        }
    }
}

fn add_channelized_gradient(
    destination: &mut ChannelizedWaveNetGradient,
    source: &ChannelizedWaveNetGradient,
) {
    for (destination_array, source_array) in destination.arrays.iter_mut().zip(&source.arrays) {
        for (destination_value, source_value) in destination_array
            .rechannel_w
            .iter_mut()
            .zip(&source_array.rechannel_w)
        {
            *destination_value += source_value;
        }
        for (destination_block, source_block) in destination_array
            .blocks
            .iter_mut()
            .zip(&source_array.blocks)
        {
            for (destination_value, source_value) in destination_block
                .conv_w
                .iter_mut()
                .zip(&source_block.conv_w)
            {
                *destination_value += source_value;
            }
            for (destination_value, source_value) in destination_block
                .conv_b
                .iter_mut()
                .zip(&source_block.conv_b)
            {
                *destination_value += source_value;
            }
            for (destination_value, source_value) in destination_block
                .mixer_w
                .iter_mut()
                .zip(&source_block.mixer_w)
            {
                *destination_value += source_value;
            }
            for (destination_value, source_value) in destination_block
                .layer_w
                .iter_mut()
                .zip(&source_block.layer_w)
            {
                *destination_value += source_value;
            }
            for (destination_value, source_value) in destination_block
                .layer_b
                .iter_mut()
                .zip(&source_block.layer_b)
            {
                *destination_value += source_value;
            }
            for (destination_value, source_value) in destination_block
                .head_w
                .iter_mut()
                .zip(&source_block.head_w)
            {
                *destination_value += source_value;
            }
            for (destination_value, source_value) in destination_block
                .head_b
                .iter_mut()
                .zip(&source_block.head_b)
            {
                *destination_value += source_value;
            }
        }
        for (destination_value, source_value) in destination_array
            .head_w
            .iter_mut()
            .zip(&source_array.head_w)
        {
            *destination_value += source_value;
        }
        for (destination_value, source_value) in destination_array
            .head_b
            .iter_mut()
            .zip(&source_array.head_b)
        {
            *destination_value += source_value;
        }
    }
    for (destination_value, source_value) in destination.head_w.iter_mut().zip(&source.head_w) {
        *destination_value += source_value;
    }
    for (destination_value, source_value) in destination.head_b.iter_mut().zip(&source.head_b) {
        *destination_value += source_value;
    }
}

fn initialize_channelized_wavenet_stack(
    channels: usize,
    depth: usize,
    rng: &mut StdRng,
) -> WaveNetStack {
    let dilations = (0..depth)
        .map(|index| 1usize << index.min(10))
        .collect::<Vec<_>>();
    let blocks = dilations
        .iter()
        .map(|&dilation| {
            let mut block = WaveNetBlock {
                kernel_size: 1,
                dilation,
                gated: false,
                activation: "Tanh".to_string(),
                conv_w: vec![0.0; channels * channels],
                conv_b: vec![0.0; channels],
                mixer_w: Vec::new(),
                layer_w: vec![0.0; channels * channels],
                layer_b: vec![0.0; channels],
                head_w: vec![0.0; channels],
                head_b: vec![0.0],
            };
            for value in block
                .conv_w
                .iter_mut()
                .chain(block.layer_w.iter_mut())
                .chain(block.head_w.iter_mut())
            {
                *value = rng.random_range(-0.1..0.1);
            }
            for value in block
                .conv_b
                .iter_mut()
                .chain(block.layer_b.iter_mut())
                .chain(block.head_b.iter_mut())
            {
                *value = rng.random_range(-0.01..0.01);
            }
            block
        })
        .collect::<Vec<_>>();
    WaveNetStack {
        arrays: vec![WaveNetLayerArray {
            input_channels: 1,
            condition_channels: 0,
            channels,
            blocks,
            rechannel_w: (0..channels).map(|_| rng.random_range(-0.1..0.1)).collect(),
            head_w: (0..1).map(|_| rng.random_range(-0.1..0.1)).collect(),
            head_b: vec![0.0],
            head_kernel_size: 1,
            head_dilation: 1,
        }],
        head_scale: 1.0,
        head_w: vec![1.0],
        head_b: vec![0.0],
    }
}

fn packed_checkpoint_from_stack(
    stack: &WaveNetStack,
    widths: &[usize],
) -> Result<packed::PackedWaveNetCheckpoint> {
    let max_channels = stack
        .arrays
        .first()
        .map(|array| array.channels)
        .context("channelized WaveNet stack has no layer arrays")?;
    let mut submodels = Vec::with_capacity(widths.len());
    let mut max_values = Vec::with_capacity(widths.len());
    for &width in widths {
        if width == 0 || width > max_channels {
            bail!("packed checkpoint width {width} exceeds the channelized model");
        }
        submodels.push(SimpleWaveNetModel {
            dilations: Vec::new(),
            filter_w: Vec::new(),
            filter_now_w: Vec::new(),
            gate_w: Vec::new(),
            gate_now_w: Vec::new(),
            res_w: Vec::new(),
            skip_w: Vec::new(),
            head_scale: stack.head_scale,
            head_w: 0.0,
            head_b: 0.0,
            channelized: Some(channelized_stack_for_width(stack, width)),
        });
        max_values.push(width as f32 / max_channels as f32);
    }
    packed::PackedWaveNetCheckpoint::new(submodels, max_values, Vec::new())
}

fn regularize_channelized_gradient(
    gradient: &mut ChannelizedWaveNetGradient,
    stack: &WaveNetStack,
    weight_decay: f32,
    grad_clip: f32,
) {
    for (array_gradient, array) in gradient.arrays.iter_mut().zip(&stack.arrays) {
        for (value, parameter) in array_gradient
            .rechannel_w
            .iter_mut()
            .zip(&array.rechannel_w)
        {
            *value = clip(*value + weight_decay * parameter, grad_clip);
        }
        for (block_gradient, block) in array_gradient.blocks.iter_mut().zip(&array.blocks) {
            for (value, parameter) in block_gradient.conv_w.iter_mut().zip(&block.conv_w) {
                *value = clip(*value + weight_decay * parameter, grad_clip);
            }
            for (value, parameter) in block_gradient.conv_b.iter_mut().zip(&block.conv_b) {
                *value = clip(*value + weight_decay * parameter, grad_clip);
            }
            for (value, parameter) in block_gradient.layer_w.iter_mut().zip(&block.layer_w) {
                *value = clip(*value + weight_decay * parameter, grad_clip);
            }
            for (value, parameter) in block_gradient.layer_b.iter_mut().zip(&block.layer_b) {
                *value = clip(*value + weight_decay * parameter, grad_clip);
            }
            for (value, parameter) in block_gradient.head_w.iter_mut().zip(&block.head_w) {
                *value = clip(*value + weight_decay * parameter, grad_clip);
            }
            for (value, parameter) in block_gradient.head_b.iter_mut().zip(&block.head_b) {
                *value = clip(*value + weight_decay * parameter, grad_clip);
            }
        }
        for (value, parameter) in array_gradient.head_w.iter_mut().zip(&array.head_w) {
            *value = clip(*value + weight_decay * parameter, grad_clip);
        }
        for (value, parameter) in array_gradient.head_b.iter_mut().zip(&array.head_b) {
            *value = clip(*value + weight_decay * parameter, grad_clip);
        }
    }
    for (value, parameter) in gradient.head_w.iter_mut().zip(&stack.head_w) {
        *value = clip(*value + weight_decay * parameter, grad_clip);
    }
    for (value, parameter) in gradient.head_b.iter_mut().zip(&stack.head_b) {
        *value = clip(*value + weight_decay * parameter, grad_clip);
    }
}

fn update_channelized_stack(
    stack: &mut WaveNetStack,
    velocity: &mut ChannelizedWaveNetGradient,
    gradient: &ChannelizedWaveNetGradient,
    learning_rate: f32,
    momentum: f32,
) {
    for ((array, velocity_array), gradient_array) in stack
        .arrays
        .iter_mut()
        .zip(&mut velocity.arrays)
        .zip(&gradient.arrays)
    {
        for ((parameter, velocity), gradient) in array
            .rechannel_w
            .iter_mut()
            .zip(&mut velocity_array.rechannel_w)
            .zip(&gradient_array.rechannel_w)
        {
            sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
        }
        for ((block, velocity_block), gradient_block) in array
            .blocks
            .iter_mut()
            .zip(&mut velocity_array.blocks)
            .zip(&gradient_array.blocks)
        {
            for ((parameter, velocity), gradient) in block
                .conv_w
                .iter_mut()
                .zip(&mut velocity_block.conv_w)
                .zip(&gradient_block.conv_w)
            {
                sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
            }
            for ((parameter, velocity), gradient) in block
                .conv_b
                .iter_mut()
                .zip(&mut velocity_block.conv_b)
                .zip(&gradient_block.conv_b)
            {
                sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
            }
            for ((parameter, velocity), gradient) in block
                .layer_w
                .iter_mut()
                .zip(&mut velocity_block.layer_w)
                .zip(&gradient_block.layer_w)
            {
                sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
            }
            for ((parameter, velocity), gradient) in block
                .layer_b
                .iter_mut()
                .zip(&mut velocity_block.layer_b)
                .zip(&gradient_block.layer_b)
            {
                sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
            }
            for ((parameter, velocity), gradient) in block
                .head_w
                .iter_mut()
                .zip(&mut velocity_block.head_w)
                .zip(&gradient_block.head_w)
            {
                sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
            }
            for ((parameter, velocity), gradient) in block
                .head_b
                .iter_mut()
                .zip(&mut velocity_block.head_b)
                .zip(&gradient_block.head_b)
            {
                sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
            }
        }
        for ((parameter, velocity), gradient) in array
            .head_w
            .iter_mut()
            .zip(&mut velocity_array.head_w)
            .zip(&gradient_array.head_w)
        {
            sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
        }
        for ((parameter, velocity), gradient) in array
            .head_b
            .iter_mut()
            .zip(&mut velocity_array.head_b)
            .zip(&gradient_array.head_b)
        {
            sgd_momentum_update(parameter, velocity, *gradient, learning_rate, momentum);
        }
    }
}

fn train_channelized_wavenet(split: &[SplitPair], args: &Args) -> Result<SimpleWaveNetModel> {
    if args.optimizer != OptimizerKind::Sgd {
        bail!("channelized WaveNet training currently supports only SGD");
    }
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut stack = initialize_channelized_wavenet_stack(
        args.convnet_channels,
        args.convnet_blocks.max(1),
        &mut rng,
    );
    let mut velocity = zero_channelized_gradient(&stack);
    let widths = if args.packed_widths.is_empty() {
        vec![args.convnet_channels]
    } else {
        args.packed_widths.clone()
    };
    let mut start_step = 1usize;
    let mut best_esr = f32::INFINITY;
    let mut stale = 0usize;
    let mut best = None;
    if let Some(checkpoint) = maybe_load_checkpoint(args)? {
        require_checkpoint_architecture(&checkpoint, "WaveNet")?;
        if let Some(packed) = checkpoint.packed_wavenet {
            let model = packed.extract_submodel(packed.submodels.len() - 1)?;
            stack = model
                .channelized
                .context("packed WaveNet checkpoint is missing its channelized stack")?;
        } else if let Some(model) = checkpoint.wavenet {
            stack = model
                .channelized
                .context("channelized WaveNet checkpoint is missing its stack")?;
        } else {
            bail!("channelized WaveNet checkpoint is missing its model payload");
        }
        start_step = checkpoint.step.saturating_add(1);
        best_esr = checkpoint.best_esr.unwrap_or(f32::INFINITY);
        stale = checkpoint.stale_evals.unwrap_or(0);
        best = checkpoint.best_wavenet;
    }
    let inv_batch = 1.0 / args.batch_size.max(1) as f32;
    for step in start_step..=args.steps {
        let mut batch_gradient = zero_channelized_gradient(&stack);
        for _ in 0..args.batch_size {
            let (pair, sample) = sample_one_cfg(split, &mut rng, true, args)?;
            let width = widths[rng.random_range(0..widths.len())];
            let selected = channelized_stack_for_width(&stack, width);
            let yhat = channelized_wavenet_predict(&selected, &pair.x, sample);
            let y_prev = if sample > 0 {
                pair.y[sample - 1]
            } else {
                pair.y[sample]
            };
            let x_prev = if sample > 0 {
                pair.x[sample - 1]
            } else {
                pair.x[sample]
            };
            let (error, dldy) =
                loss_value_and_grad(args, pair.y[sample], yhat, y_prev, x_prev, sample);
            let mut gradient =
                channelized_wavenet_sample_gradient(&selected, &pair.x, sample, dldy);
            mask_channelized_gradient(&mut gradient, &stack, width);
            add_channelized_gradient(&mut batch_gradient, &gradient);
            let _ = error;
        }
        for array in &mut batch_gradient.arrays {
            for value in array
                .rechannel_w
                .iter_mut()
                .chain(array.head_w.iter_mut())
                .chain(array.head_b.iter_mut())
            {
                *value *= inv_batch;
            }
            for block in &mut array.blocks {
                for value in block
                    .conv_w
                    .iter_mut()
                    .chain(block.conv_b.iter_mut())
                    .chain(block.layer_w.iter_mut())
                    .chain(block.layer_b.iter_mut())
                    .chain(block.head_w.iter_mut())
                    .chain(block.head_b.iter_mut())
                {
                    *value *= inv_batch;
                }
            }
        }
        for value in batch_gradient
            .head_w
            .iter_mut()
            .chain(batch_gradient.head_b.iter_mut())
        {
            *value *= inv_batch;
        }
        regularize_channelized_gradient(
            &mut batch_gradient,
            &stack,
            args.weight_decay,
            args.grad_clip,
        );
        update_channelized_stack(
            &mut stack,
            &mut velocity,
            &batch_gradient,
            lr_at(args, step),
            args.momentum,
        );

        let model = SimpleWaveNetModel {
            dilations: Vec::new(),
            filter_w: Vec::new(),
            filter_now_w: Vec::new(),
            gate_w: Vec::new(),
            gate_now_w: Vec::new(),
            res_w: Vec::new(),
            skip_w: Vec::new(),
            head_scale: stack.head_scale,
            head_w: 0.0,
            head_b: 0.0,
            channelized: Some(stack.clone()),
        };
        if args.eval_every_steps > 0 && step.is_multiple_of(args.eval_every_steps) {
            let val_esr = eval_esr_wavenet(split, &model, false)?;
            if val_esr + args.early_stop_min_delta < best_esr {
                best_esr = val_esr;
                best = Some(model.clone());
                stale = 0;
            } else {
                stale += 1;
            }
        }
        let packed = packed_checkpoint_from_stack(&stack, &widths)?;
        maybe_save_checkpoint(
            args,
            &TrainingCheckpoint {
                architecture: "WaveNet".to_string(),
                step,
                rng_seed: args.seed,
                linear: None,
                convnet: None,
                lstm: None,
                wavenet: Some(model.clone()),
                packed_wavenet: Some(packed),
                linear_opt: None,
                convnet_opt: None,
                lstm_opt: None,
                wavenet_opt: None,
                best_linear: None,
                best_convnet: None,
                best_lstm: None,
                best_wavenet: best.clone().or_else(|| Some(model.clone())),
                best_esr: Some(best_esr),
                stale_evals: Some(stale),
            },
            step,
        )?;
    }
    Ok(best.unwrap_or(SimpleWaveNetModel {
        dilations: Vec::new(),
        filter_w: Vec::new(),
        filter_now_w: Vec::new(),
        gate_w: Vec::new(),
        gate_now_w: Vec::new(),
        res_w: Vec::new(),
        skip_w: Vec::new(),
        head_scale: 1.0,
        head_w: 0.0,
        head_b: 0.0,
        channelized: Some(stack),
    }))
}

#[cfg(test)]
type WaveNetGradient = (
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    Vec<f32>,
    f32,
    f32,
);

#[cfg(test)]
fn wavenet_sample_grad(m: &SimpleWaveNetModel, x: &[f32], n: usize, dldy: f32) -> WaveNetGradient {
    if let Some(stack) = &m.channelized {
        let _ = channelized_wavenet_sample_gradient(stack, x, n, dldy);
        return (
            vec![0.0; m.dilations.len()],
            vec![0.0; m.dilations.len()],
            vec![0.0; m.dilations.len()],
            vec![0.0; m.dilations.len()],
            vec![0.0; m.dilations.len()],
            vec![0.0; m.dilations.len()],
            0.0,
            0.0,
        );
    }
    let depth = m.dilations.len();
    let mut cache = HashMap::new();
    for layer in 0..depth {
        for time in 0..=n {
            wavenet_layer_at(m, x, layer, time as isize, &mut cache);
        }
    }
    let mut gf = vec![0.0; depth];
    let mut gf_now = vec![0.0; depth];
    let mut gg = vec![0.0; depth];
    let mut gg_now = vec![0.0; depth];
    let mut gr = vec![0.0; depth];
    let mut gs = vec![0.0; depth];
    let mut state_adjoints = HashMap::<(usize, usize), f32>::new();
    let mut skip_sum = 0.0;
    for layer in 0..depth {
        let (_, skip) = cache[&(layer, n as isize)];
        skip_sum += skip;
    }
    for layer in (0..depth).rev() {
        let dilation = m.dilations[layer];
        for time in (0..=n).rev() {
            let state_adjoint = state_adjoints.remove(&(layer, time)).unwrap_or(0.0);
            let skip_adjoint = if time == n {
                dldy * m.head_w * m.head_scale * m.skip_w[layer]
            } else {
                0.0
            };
            if state_adjoint == 0.0 && skip_adjoint == 0.0 {
                continue;
            }
            let current = if layer == 0 {
                x[time]
            } else {
                cache[&(layer - 1, time as isize)].0
            };
            let delayed = if time >= dilation {
                if layer == 0 {
                    x[time - dilation]
                } else {
                    cache[&(layer - 1, (time - dilation) as isize)].0
                }
            } else {
                0.0
            };
            let zf = m.filter_w[layer] * delayed
                + m.filter_now_w.get(layer).copied().unwrap_or(0.0) * current;
            let zg = m.gate_w[layer] * delayed
                + m.gate_now_w.get(layer).copied().unwrap_or(0.0) * current;
            let f = zf.tanh();
            let g = 1.0 / (1.0 + (-zg).exp());
            let activation = f * g;
            let skip_gradient = if time == n {
                dldy * m.head_w * m.head_scale * activation
            } else {
                0.0
            };
            let da = state_adjoint * m.res_w[layer] + skip_adjoint;
            let dzf = da * g * (1.0 - f * f);
            let dzg = da * f * g * (1.0 - g);
            gf[layer] += dzf * delayed;
            gf_now[layer] += dzf * current;
            gg[layer] += dzg * delayed;
            gg_now[layer] += dzg * current;
            gr[layer] += state_adjoint * activation;
            gs[layer] += skip_gradient;
            if layer > 0 {
                *state_adjoints.entry((layer - 1, time)).or_default() +=
                    state_adjoint + dzf * m.filter_now_w[layer] + dzg * m.gate_now_w[layer];
                if time >= dilation {
                    *state_adjoints
                        .entry((layer - 1, time - dilation))
                        .or_default() += dzf * m.filter_w[layer] + dzg * m.gate_w[layer];
                }
            }
        }
    }
    (
        gf,
        gf_now,
        gg,
        gg_now,
        gr,
        gs,
        dldy * m.head_scale * skip_sum,
        dldy,
    )
}

fn convnet_layer_at(
    m: &SimpleConvNetModel,
    x: &[f32],
    layer: usize,
    time: isize,
    cache: &mut HashMap<(usize, isize), Vec<f32>>,
) -> Vec<f32> {
    if time < 0 {
        return vec![0.0; m.channels];
    }
    if let Some(values) = cache.get(&(layer, time)) {
        return values.clone();
    }

    let dilation = convnet_dilations(m)[layer] as isize;
    let (delayed, current) = if layer == 0 {
        let delayed = if time - dilation >= 0 {
            x.get((time - dilation) as usize).copied().unwrap_or(0.0)
        } else {
            0.0
        };
        let current = x.get(time as usize).copied().unwrap_or(0.0);
        (vec![delayed], vec![current])
    } else {
        (
            convnet_layer_at(m, x, layer - 1, time - dilation, cache),
            convnet_layer_at(m, x, layer - 1, time, cache),
        )
    };
    let block = &m.blocks[layer];
    let in_channels = delayed.len().max(current.len());
    let groups = if layer == 0 { 1 } else { m.groups };
    let input_channels_per_group = in_channels / groups;
    let output_channels_per_group = m.channels / groups;
    let mut output = vec![0.0_f32; m.channels];
    for (out_channel, value) in output.iter_mut().enumerate() {
        let mut sum = if m.batchnorm {
            0.0
        } else {
            block.b[out_channel]
        };
        let group = out_channel / output_channels_per_group;
        for input_offset in 0..input_channels_per_group {
            let input_channel = group * input_channels_per_group + input_offset;
            let weight = (out_channel * input_channels_per_group + input_offset) * 2;
            if weight + 1 >= block.w.len() {
                continue;
            }
            sum += block.w[weight] * delayed.get(input_channel).copied().unwrap_or(0.0)
                + block.w[weight + 1] * current.get(input_channel).copied().unwrap_or(0.0);
        }
        if let Some((mean, variance, gamma, epsilon)) = convnet_batchnorm_offsets(m, layer) {
            let normalized = (sum - block.w[mean + out_channel])
                / (block.w[variance + out_channel] + block.w[epsilon])
                    .max(1.0e-12)
                    .sqrt();
            sum = normalized * block.w[gamma + out_channel] + block.b[out_channel];
        }
        *value = if m.tanh { sum.tanh() } else { sum };
    }
    cache.insert((layer, time), output.clone());
    output
}

fn update_convnet_batchnorm_statistics(model: &mut SimpleConvNetModel, x: &[f32], time: usize) {
    if !model.batchnorm {
        return;
    }
    let mut cache = HashMap::new();
    let momentum = 0.01_f32;
    for layer in 0..model.blocks.len() {
        let dilation = convnet_dilations(model)[layer] as isize;
        let (delayed, current) = if layer == 0 {
            (
                vec![if time as isize >= dilation {
                    x[time - dilation as usize]
                } else {
                    0.0
                }],
                vec![x[time]],
            )
        } else {
            (
                convnet_layer_at(model, x, layer - 1, time as isize - dilation, &mut cache),
                convnet_layer_at(model, x, layer - 1, time as isize, &mut cache),
            )
        };
        let channels = model.channels;
        let groups = if layer == 0 { 1 } else { model.groups };
        let input_per_group = delayed.len() / groups;
        let output_per_group = channels / groups;
        let convolution_len = convnet_block_conv_weight_len(model, layer);
        let (mean, variance, _gamma, _epsilon) = convnet_batchnorm_offsets(model, layer).unwrap();
        let block = &mut model.blocks[layer];
        for output in 0..channels {
            let group = output / output_per_group;
            let mut value = 0.0_f32;
            for input_offset in 0..input_per_group {
                let input = group * input_per_group + input_offset;
                let weight = (output * input_per_group + input_offset) * 2;
                debug_assert!(weight + 1 < convolution_len);
                value += block.w[weight] * delayed[input] + block.w[weight + 1] * current[input];
            }
            let old_mean = block.w[mean + output];
            let new_mean = (1.0 - momentum) * old_mean + momentum * value;
            block.w[mean + output] = new_mean;
            block.w[variance + output] = (1.0 - momentum) * block.w[variance + output]
                + momentum * (value - new_mean).powi(2);
        }
    }
}

fn convnet_predict_sample(m: &SimpleConvNetModel, x: &[f32], n: usize) -> Result<f32> {
    if n == 0 {
        bail!("convnet requires n >= 1")
    }
    if m.blocks.is_empty() {
        bail!("convnet requires at least one block");
    }
    let mut cache = HashMap::new();
    let a_now = convnet_layer_at(m, x, m.blocks.len() - 1, n as isize, &mut cache);
    let y = m
        .head_w
        .iter()
        .zip(a_now.iter())
        .map(|(w, a)| w * a)
        .sum::<f32>()
        + m.head_b;
    Ok(y)
}

fn convnet_sample_grad(
    m: &SimpleConvNetModel,
    x: &[f32],
    n: usize,
    dldy: f32,
) -> Result<(Vec<ConvBlock>, Vec<f32>, f32)> {
    if m.blocks.is_empty() {
        bail!("ConvNet gradients require non-empty blocks");
    }
    let mut values = HashMap::new();
    let final_activations = convnet_layer_at(m, x, m.blocks.len() - 1, n as isize, &mut values);
    let mut grad_blocks: Vec<ConvBlock> = m
        .blocks
        .iter()
        .map(|block| ConvBlock {
            w: vec![0.0; block.w.len()],
            b: vec![0.0; block.b.len()],
        })
        .collect();
    let grad_head = final_activations
        .iter()
        .map(|activation| dldy * activation)
        .collect::<Vec<_>>();
    let mut adjoints: HashMap<(usize, isize), Vec<f32>> = HashMap::new();
    adjoints.insert(
        (m.blocks.len() - 1, n as isize),
        m.head_w.iter().map(|weight| dldy * weight).collect(),
    );
    let dilations = convnet_dilations(m);

    for layer in (0..m.blocks.len()).rev() {
        let layer_adjoints: Vec<((usize, isize), Vec<f32>)> = adjoints
            .iter()
            .filter(|((adjoint_layer, _), _)| *adjoint_layer == layer)
            .map(|(key, value)| (*key, value.clone()))
            .collect();
        let in_channels = if layer == 0 { 1 } else { m.channels };
        let groups = if layer == 0 { 1 } else { m.groups };
        let input_channels_per_group = in_channels / groups;
        let output_channels_per_group = m.channels / groups;
        let dilation = dilations[layer] as isize;
        for ((_, time), adjoint) in layer_adjoints {
            let block = &m.blocks[layer];
            let activation = values
                .get(&(layer, time))
                .cloned()
                .unwrap_or_else(|| vec![0.0; m.channels]);
            let previous = if layer == 0 {
                None
            } else {
                Some((
                    convnet_layer_at(m, x, layer - 1, time - dilation, &mut values),
                    convnet_layer_at(m, x, layer - 1, time, &mut values),
                ))
            };
            for (output_channel, activation_value) in activation.iter().take(m.channels).enumerate()
            {
                let dz = adjoint.get(output_channel).copied().unwrap_or(0.0)
                    * if m.tanh {
                        1.0 - activation_value.powi(2)
                    } else {
                        1.0
                    };
                let mut convolution_gradient = dz;
                if let Some((_mean, variance, gamma, epsilon)) = convnet_batchnorm_offsets(m, layer)
                {
                    let pre_activation = if m.tanh {
                        0.5 * ((1.0 + activation_value) / (1.0 - activation_value).max(1.0e-6)).ln()
                    } else {
                        *activation_value
                    };
                    let normalized = (pre_activation - m.blocks[layer].b[output_channel])
                        / m.blocks[layer].w[gamma + output_channel].max(1.0e-12);
                    grad_blocks[layer].b[output_channel] += dz;
                    grad_blocks[layer].w[gamma + output_channel] += dz * normalized;
                    convolution_gradient = dz * m.blocks[layer].w[gamma + output_channel]
                        / (m.blocks[layer].w[variance + output_channel]
                            + m.blocks[layer].w[epsilon])
                            .max(1.0e-12)
                            .sqrt();
                } else {
                    grad_blocks[layer].b[output_channel] += convolution_gradient;
                }
                let group = output_channel / output_channels_per_group;
                for input_offset in 0..input_channels_per_group {
                    let input_channel = group * input_channels_per_group + input_offset;
                    let (delayed, current) = if let Some((delayed, current)) = &previous {
                        (
                            delayed.get(input_channel).copied().unwrap_or(0.0),
                            current.get(input_channel).copied().unwrap_or(0.0),
                        )
                    } else {
                        (
                            if time - dilation >= 0 {
                                x.get((time - dilation) as usize).copied().unwrap_or(0.0)
                            } else {
                                0.0
                            },
                            x.get(time as usize).copied().unwrap_or(0.0),
                        )
                    };
                    let weight = (output_channel * input_channels_per_group + input_offset) * 2;
                    if weight + 1 < grad_blocks[layer].w.len() {
                        grad_blocks[layer].w[weight] += convolution_gradient * delayed;
                        grad_blocks[layer].w[weight + 1] += convolution_gradient * current;
                    }
                    if layer > 0 {
                        let previous_size = m.channels;
                        let delayed_adj = adjoints
                            .entry((layer - 1, time - dilation))
                            .or_insert_with(|| vec![0.0; previous_size]);
                        delayed_adj[input_channel] += convolution_gradient * block.w[weight];
                        let current_adj = adjoints
                            .entry((layer - 1, time))
                            .or_insert_with(|| vec![0.0; previous_size]);
                        current_adj[input_channel] += convolution_gradient * block.w[weight + 1];
                    }
                }
            }
        }
    }
    Ok((grad_blocks, grad_head, dldy))
}

fn utc_date_json() -> serde_json::Value {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let second = seconds % 60;
    let minutes = seconds / 60;
    let minute = minutes % 60;
    let hours = minutes / 60;
    let hour = hours % 24;
    let days = (hours / 24) as i64;

    // Civil date conversion from days since 1970-01-01 (UTC), using only the
    // standard library so metadata generation stays dependency-free.
    let z = days + 719_468;
    let era = if z >= 0 {
        z / 146_097
    } else {
        (z - 146_096) / 146_097
    };
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let month_prime = (5 * doy + 2) / 153;
    let day = doy - (153 * month_prime + 2) / 5 + 1;
    let month = month_prime + if month_prime < 10 { 3 } else { -9 };
    year += if month <= 2 { 1 } else { 0 };

    serde_json::json!({
        "year": year,
        "month": month,
        "day": day,
        "hour": hour,
        "minute": minute,
        "second": second
    })
}

fn metadata_json(args: &Args, pair: &AudioPair) -> Option<serde_json::Value> {
    Some(serde_json::json!({
        "date": utc_date_json(),
        "loudness": args.loudness,
        "gain": pair.calibration_gain,
        "input_gain_db": args.input_gain,
        "training_output_scale": pair.output_scale,
        "input_level_dbu": args.input_level_dbu,
        "output_level_dbu": args.output_level_dbu,
        "loudness": args.loudness,
        "calibration": {
            "enabled": args.run_calibration,
            "mode": format!("{:?}", args.calibration_mode),
            "target_rms": args.calibration_target_rms,
            "applied_gain": pair.calibration_gain
        },
        "input_version_detection_enabled": args.detect_input_version,
        "detected_input_version": pair.detected_input_version,
        "training_loss": {
            "kind": format!("{:?}", args.loss),
            "mask_first": args.loss_mask_first,
            "pre_emph_weight": args.loss_pre_emph_weight,
            "pre_emph_coef": args.loss_pre_emph_coef,
            "fit_mrstft": args.fit_mrstft
        },
        "training_orchestration": {
            "optimizer": format!("{:?}", args.optimizer),
            "lr_schedule": format!("{:?}", args.lr_schedule),
            "lr_decay": args.lr_decay,
            "unroll_steps": args.unroll_steps,
            "lstm_burn_in": args.lstm_burn_in,
            "sequence_output_size": args.sequence_output_size,
            "eval_every_steps": args.eval_every_steps,
            "threshold_esr": args.threshold_esr,
            "early_stop_patience": args.early_stop_patience,
            "early_stop_min_delta": args.early_stop_min_delta
        },
        "data_policy": {
            "ignore_data_checks": args.ignore_data_checks,
            "allow_unequal_lengths": args.allow_unequal_lengths
        },
        "a2_mode": args.a2_mode,
        "a2_architecture": format!("{:?}", args.a2_architecture),
        "training_latency": pair.training_latency,
        "a2_latency": pair.a2_latency,
        "a2_checks": pair.a2_checks
    }))
}

fn export_linear(m: &LinearFirModel, pair: &AudioPair, args: &Args) -> NamFile {
    let compensation = pair.output_scale.recip();
    let mut weights: Vec<f32> = m
        .weights
        .iter()
        .map(|weight| weight * compensation)
        .collect();
    weights.push(m.bias * compensation);
    NamFile {
        version: nam_format::MODEL_VERSION.to_string(),
        architecture: "Linear".to_string(),
        config: serde_json::json!({
            "receptive_field": m.weights.len(),
            "bias": true,
        }),
        weights,
        sample_rate: pair.sample_rate,
        metadata: metadata_json(args, pair),
    }
}

fn convnet_export_weights(m: &SimpleConvNetModel, compensation: f32) -> Vec<f32> {
    let mut weights = Vec::new();
    for (layer, block) in m.blocks.iter().enumerate() {
        let convolution_len = convnet_block_conv_weight_len(m, layer);
        weights.extend_from_slice(&block.w[..convolution_len]);
        if let Some((mean, _variance, gamma, epsilon)) = convnet_batchnorm_offsets(m, layer) {
            weights.extend_from_slice(&block.w[mean..gamma + m.channels]);
            weights.extend_from_slice(&block.b);
            weights.push(block.w[epsilon]);
        } else {
            weights.extend_from_slice(&block.b);
        }
    }
    weights.extend(m.head_w.iter().map(|weight| weight * compensation));
    weights.push(m.head_b * compensation);
    weights
}

fn export_convnet(m: &SimpleConvNetModel, pair: &AudioPair, args: &Args) -> NamFile {
    let c = m.channels;
    let weights = convnet_export_weights(m, pair.output_scale.recip());
    NamFile {
        version: nam_format::MODEL_VERSION.to_string(),
        architecture: "ConvNet".to_string(),
        config: serde_json::json!({
            "channels": c,
            "groups": m.groups,
            "batchnorm": m.batchnorm,
            "dilations": convnet_dilations(m),
            "activation": if m.tanh { "Tanh" } else { "Identity" },
        }),
        weights,
        sample_rate: pair.sample_rate,
        metadata: metadata_json(args, pair),
    }
}

fn export_lstm(m: &SimpleLstmModel, pair: &AudioPair, args: &Args) -> NamFile {
    let h = m.head_w.len();
    let layers = lstm_num_layers(m);
    let rows = 4 * h;
    let mut weights = Vec::new();
    let mut w_ih_offset = 0;
    let mut w_hh_offset = 0;
    for layer in 0..layers {
        let input_size = if layer == 0 { 1 } else { h };
        for r in 0..rows {
            weights.extend_from_slice(
                &m.w_ih[w_ih_offset + r * input_size..w_ih_offset + (r + 1) * input_size],
            );
            weights.extend_from_slice(&m.w_hh[w_hh_offset + r * h..w_hh_offset + (r + 1) * h]);
        }
        let bias_offset = layer * rows;
        for i in 0..rows {
            weights.push(m.b_ih[bias_offset + i] + m.b_hh[bias_offset + i]);
        }
        weights.extend_from_slice(&m.initial_hidden[layer * h..(layer + 1) * h]);
        weights.extend_from_slice(&m.initial_cell[layer * h..(layer + 1) * h]);
        w_ih_offset += rows * input_size;
        w_hh_offset += rows * h;
    }
    let compensation = pair.output_scale.recip();
    weights.extend(m.head_w.iter().map(|weight| weight * compensation));
    weights.push(m.head_b * compensation);
    NamFile {
        version: nam_format::MODEL_VERSION.to_string(),
        architecture: "LSTM".to_string(),
        config: serde_json::json!({
            "num_layers": layers,
            "input_size": 1,
            "hidden_size": h,
        }),
        weights,
        sample_rate: pair.sample_rate,
        metadata: metadata_json(args, pair),
    }
}

fn export_wavenet(m: &SimpleWaveNetModel, pair: &AudioPair, args: &Args) -> NamFile {
    let mut weights = Vec::new();

    weights.push(1.0_f32);
    for i in 0..m.dilations.len() {
        let f = m.filter_w[i];
        let g = m.gate_w[i];

        weights.push(f);
        weights.push(m.filter_now_w.get(i).copied().unwrap_or(0.0));

        weights.push(g);
        weights.push(m.gate_now_w.get(i).copied().unwrap_or(0.0));

        weights.push(0.0);
        weights.push(0.0);

        weights.extend([0.0, 0.0]); // Condition mixer (mono input, two gates).
        weights.push(m.res_w[i]);
        weights.push(0.0);
        weights.push(m.skip_w[i]);
        weights.push(0.0);
    }

    let compensation = pair.output_scale.recip();
    let head_scale = if m.head_scale == 0. { 1. } else { m.head_scale };
    let head_weight = if m.head_scale == 0. { 0. } else { m.head_w };
    weights.push(head_weight * compensation);
    weights.push(m.head_b * compensation / head_scale);
    weights.push(head_scale);
    NamFile {
        version: nam_format::MODEL_VERSION.to_string(),
        architecture: "WaveNet".to_string(),
        config: serde_json::json!({
            "in_channels": 1,
            "out_channels": 1,
            "layers": [{
                "input_size": 1,
                "condition_size": 1,
                "head": {"out_channels":1,"kernel_size":1,"bias":true},
                "head1x1":{"active":true,"out_channels":1,"groups":1},
                "channels": 1,
                "kernel_size": 2,
                "dilations": m.dilations.clone(),
                "activation": "Tanh",
                "gated": true
            }],
            "head": serde_json::Value::Null,
            "head_scale": head_scale
        }),
        weights,
        sample_rate: pair.sample_rate,
        metadata: metadata_json(args, pair),
    }
}

fn export_channelized_wavenet(
    model: &SimpleWaveNetModel,
    pair: &AudioPair,
    args: &Args,
) -> Result<NamFile> {
    let stack = model
        .channelized
        .as_ref()
        .context("channelized WaveNet model is missing its stack")?;
    let widths = if args.packed_widths.is_empty() {
        vec![stack.arrays[0].channels]
    } else {
        args.packed_widths.clone()
    };
    let mut submodels = Vec::with_capacity(widths.len());
    for width in &widths {
        let selected = channelized_stack_for_width(stack, *width);
        let array = &selected.arrays[0];
        let width = *width;
        let mut weights = array.rechannel_w[..width].to_vec();
        for block in &array.blocks {
            weights.extend_from_slice(&block.conv_w[..width * width]);
            weights.extend_from_slice(&block.conv_b[..width]);
            weights.extend_from_slice(&block.layer_w[..width * width]);
            weights.extend_from_slice(&block.layer_b[..width]);
            weights.extend_from_slice(&block.head_w[..width]);
            weights.extend_from_slice(&block.head_b);
        }
        weights.extend_from_slice(&array.head_w);
        weights.extend_from_slice(&array.head_b);
        weights.push(selected.head_scale);
        let mut metadata = metadata_json(args, pair).unwrap_or_else(|| serde_json::json!({}));
        if let Some(object) = metadata.as_object_mut() {
            object.insert("packed_width".to_string(), serde_json::json!(width));
        }
        submodels.push(NamFile {
            version: nam_format::MODEL_VERSION.to_string(),
            architecture: "WaveNet".to_string(),
            config: serde_json::json!({
                "layers": [{
                    "input_size": 1,
                    "condition_size": 0,
                    "channels": width,
                    "kernel_size": 1,
                    "dilations": array.blocks.iter().map(|block| block.dilation).collect::<Vec<_>>(),
                    "activation": "Tanh",
                    "gated": false,
                    "head_1x1_config": {"active": true, "out_channels": 1},
                    "head": {"out_channels": 1, "kernel_size": 1, "bias": true}
                }],
                "head": serde_json::Value::Null,
                "head_scale": selected.head_scale
            }),
            weights,
            sample_rate: pair.sample_rate,
            metadata: Some(metadata),
        });
    }
    if widths.len() == 1 {
        Ok(submodels.remove(0))
    } else {
        let max_values = widths
            .iter()
            .map(|width| *width as f32 / stack.arrays[0].channels as f32)
            .collect::<Vec<_>>();
        packed::export_slimmable_container(
            &submodels
                .iter()
                .zip(max_values)
                .map(|(model, max_value)| (max_value, model.clone()))
                .collect::<Vec<_>>(),
            pair.sample_rate,
            metadata_json(args, pair),
        )
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct Params {
    taps: u32,
    batch_size: u32,
    x_len: u32,
    _pad0: u32,
    lr: f32,
    inv_bs: f32,
    _pad1: f32,
    _pad2: f32,
}

struct VulkanLinearInit<'a> {
    taps: usize,
    batch_size: usize,
    x: &'a [f32],
    y: &'a [f32],
    weights: &'a [f32],
    bias: f32,
    learning_rate: f32,
}

struct VulkanLinearTrainer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    taps: usize,
    batch_size: usize,
    forward_pipeline: wgpu::ComputePipeline,
    gradw_pipeline: wgpu::ComputePipeline,
    reduce_pipeline: wgpu::ComputePipeline,
    update_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    idx_buf: wgpu::Buffer,
    w_buf: wgpu::Buffer,
    b_buf: wgpu::Buffer,
    loss_buf: wgpu::Buffer,
    w_read: wgpu::Buffer,
    b_read: wgpu::Buffer,
    loss_read: wgpu::Buffer,
}

impl VulkanLinearTrainer {
    fn new(vk: VulkanBackend, init: VulkanLinearInit<'_>) -> Result<Self> {
        let VulkanLinearInit {
            taps,
            batch_size,
            x,
            y,
            weights: w0,
            bias: b0,
            learning_rate: lr,
        } = init;
        let shader = vk
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("linear-train-shader"),
                source: wgpu::ShaderSource::Wgsl(
                    r#"
struct Params {
  taps: u32,
  batch_size: u32,
  x_len: u32,
  _pad0: u32,
  lr: f32,
  inv_bs: f32,
  _pad1: f32,
  _pad2: f32,
}
@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> w: array<f32>;
@group(0) @binding(3) var<storage, read> idx: array<u32>;
@group(0) @binding(4) var<uniform> p: Params;
@group(0) @binding(5) var<storage, read_write> bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> err: array<f32>;
@group(0) @binding(7) var<storage, read_write> grad_w_out: array<f32>;
@group(0) @binding(8) var<storage, read_write> grad_b_out: array<f32>;
@group(0) @binding(9) var<storage, read_write> loss_out: array<f32>;

@compute @workgroup_size(64,1,1)
fn forward_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let bi = gid.x;
  if (bi >= p.batch_size) { return; }
  let n = idx[bi];
  var yhat = bias[0];
  for (var i: u32 = 0u; i < p.taps; i = i + 1u) {
    yhat = yhat + w[i] * x[n - i];
  }
  err[bi] = yhat - y[n];
}

@compute @workgroup_size(64,1,1)
fn gradw_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k >= p.taps) { return; }
  var sum = 0.0;
  for (var bi: u32 = 0u; bi < p.batch_size; bi = bi + 1u) {
    let n = idx[bi];
    sum = sum + 2.0 * err[bi] * x[n - k];
  }
  grad_w_out[k] = sum;
}

@compute @workgroup_size(1,1,1)
fn reduce_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x != 0u) { return; }
  var gb = 0.0;
  var ls = 0.0;
  for (var bi: u32 = 0u; bi < p.batch_size; bi = bi + 1u) {
    let e = err[bi];
    gb = gb + 2.0 * e;
    ls = ls + e * e;
  }
  grad_b_out[0] = gb;
  loss_out[0] = ls;
}

@compute @workgroup_size(64,1,1)
fn update_pass(@builtin(global_invocation_id) gid: vec3<u32>) {
  let k = gid.x;
  if (k < p.taps) {
    w[k] = w[k] - p.lr * grad_w_out[k] * p.inv_bs;
  }
  if (k == 0u) {
    bias[0] = bias[0] - p.lr * grad_b_out[0] * p.inv_bs;
  }
}
"#
                    .into(),
                ),
            });

        let bgl = vk
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("linear-train-bgl"),
                entries: &[
                    bgl_entry(0, ro_storage()),
                    bgl_entry(1, ro_storage()),
                    bgl_entry(2, rw_storage()),
                    bgl_entry(3, ro_storage()),
                    bgl_entry(4, uniform()),
                    bgl_entry(5, rw_storage()),
                    bgl_entry(6, rw_storage()),
                    bgl_entry(7, rw_storage()),
                    bgl_entry(8, rw_storage()),
                    bgl_entry(9, rw_storage()),
                ],
            });
        let pl = vk
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("linear-train-layout"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });

        let forward_pipeline =
            vk.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("forward"),
                    layout: Some(&pl),
                    module: &shader,
                    entry_point: "forward_pass",
                    compilation_options: Default::default(),
                });
        let gradw_pipeline = vk
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gradw"),
                layout: Some(&pl),
                module: &shader,
                entry_point: "gradw_pass",
                compilation_options: Default::default(),
            });
        let reduce_pipeline = vk
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("reduce"),
                layout: Some(&pl),
                module: &shader,
                entry_point: "reduce_pass",
                compilation_options: Default::default(),
            });
        let update_pipeline = vk
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("update"),
                layout: Some(&pl),
                module: &shader,
                entry_point: "update_pass",
                compilation_options: Default::default(),
            });

        let params = Params {
            taps: taps as u32,
            batch_size: batch_size as u32,
            x_len: x.len() as u32,
            _pad0: 0,
            lr,
            inv_bs: 1.0 / (batch_size as f32),
            _pad1: 0.0,
            _pad2: 0.0,
        };

        let x_buf = vk
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("x"),
                contents: cast_slice(x),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let y_buf = vk
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("y"),
                contents: cast_slice(y),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let w_buf = vk
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("w"),
                contents: cast_slice(w0),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let idx_buf = vk.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("idx"),
            size: (batch_size * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_buf = vk
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("params"),
                contents: cast_slice(&[params]),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let b_buf = vk
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("b"),
                contents: cast_slice(&[b0]),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            });
        let err_buf = vk.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("err"),
            size: (batch_size * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grad_w_buf = vk.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gradw"),
            size: (taps * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let grad_b_buf = vk.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gradb"),
            size: std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let loss_buf = vk.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loss"),
            size: std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let w_read = vk.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("w_read"),
            size: (taps * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let b_read = vk.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("b_read"),
            size: std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let loss_read = vk.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("loss_read"),
            size: std::mem::size_of::<f32>() as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = vk.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg"),
            layout: &bgl,
            entries: &[
                bg_entry(0, &x_buf),
                bg_entry(1, &y_buf),
                bg_entry(2, &w_buf),
                bg_entry(3, &idx_buf),
                bg_entry(4, &params_buf),
                bg_entry(5, &b_buf),
                bg_entry(6, &err_buf),
                bg_entry(7, &grad_w_buf),
                bg_entry(8, &grad_b_buf),
                bg_entry(9, &loss_buf),
            ],
        });

        Ok(Self {
            device: vk.device,
            queue: vk.queue,
            taps,
            batch_size,
            forward_pipeline,
            gradw_pipeline,
            reduce_pipeline,
            update_pipeline,
            bind_group,
            idx_buf,
            w_buf,
            b_buf,
            loss_buf,
            w_read,
            b_read,
            loss_read,
        })
    }

    fn train_step(&mut self, indices: &[u32]) -> Result<f32> {
        self.queue
            .write_buffer(&self.idx_buf, 0, cast_slice(indices));

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("enc") });
        {
            let mut c = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("f"),
                timestamp_writes: None,
            });
            c.set_pipeline(&self.forward_pipeline);
            c.set_bind_group(0, &self.bind_group, &[]);
            c.dispatch_workgroups((self.batch_size as u32).div_ceil(64), 1, 1);
        }
        {
            let mut c = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("g"),
                timestamp_writes: None,
            });
            c.set_pipeline(&self.gradw_pipeline);
            c.set_bind_group(0, &self.bind_group, &[]);
            c.dispatch_workgroups((self.taps as u32).div_ceil(64), 1, 1);
        }
        {
            let mut c = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("r"),
                timestamp_writes: None,
            });
            c.set_pipeline(&self.reduce_pipeline);
            c.set_bind_group(0, &self.bind_group, &[]);
            c.dispatch_workgroups(1, 1, 1);
        }
        {
            let mut c = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("u"),
                timestamp_writes: None,
            });
            c.set_pipeline(&self.update_pipeline);
            c.set_bind_group(0, &self.bind_group, &[]);
            c.dispatch_workgroups((self.taps as u32).div_ceil(64), 1, 1);
        }

        encoder.copy_buffer_to_buffer(
            &self.loss_buf,
            0,
            &self.loss_read,
            0,
            std::mem::size_of::<f32>() as u64,
        );
        self.queue.submit(Some(encoder.finish()));
        let loss = read_f32_buffer_blocking(&self.device, &self.loss_read, 1)?;
        Ok(loss[0])
    }

    fn current_params(&self) -> Result<(Vec<f32>, f32)> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("read"),
            });
        encoder.copy_buffer_to_buffer(
            &self.w_buf,
            0,
            &self.w_read,
            0,
            (self.taps * std::mem::size_of::<f32>()) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.b_buf,
            0,
            &self.b_read,
            0,
            std::mem::size_of::<f32>() as u64,
        );
        self.queue.submit(Some(encoder.finish()));
        let w = read_f32_buffer_blocking(&self.device, &self.w_read, self.taps)?;
        let b = read_f32_buffer_blocking(&self.device, &self.b_read, 1)?[0];
        Ok((w, b))
    }
}

fn ro_storage() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: true },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
fn rw_storage() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only: false },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
fn uniform() -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Uniform,
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}
fn bgl_entry(binding: u32, ty: wgpu::BindingType) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    }
}
fn bg_entry<'a>(binding: u32, buffer: &'a wgpu::Buffer) -> wgpu::BindGroupEntry<'a> {
    wgpu::BindGroupEntry {
        binding,
        resource: buffer.as_entire_binding(),
    }
}

fn read_f32_buffer_blocking(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    len: usize,
) -> Result<Vec<f32>> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().context("map_async channel closed")??;
    let view = slice.get_mapped_range();
    let out = cast_slice::<u8, f32>(&view).to_vec();
    drop(view);
    buffer.unmap();
    if out.len() != len {
        bail!("unexpected mapped length: {} != {}", out.len(), len);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use rand::SeedableRng;

    use super::{
        Args, AudioPair, ConvBlock, SimpleConvNetModel, SimpleLstmModel, SimpleWaveNetModel,
        SplitPair, WaveNetBlock, WaveNetLayerArray, WaveNetStack, channelized_wavenet_predict,
        channelized_wavenet_sample_gradient, export_channelized_wavenet, import_wavenet_nam,
        initialize_convnet_model, initialize_lstm_model, initialize_wavenet_model,
        linear_predict_sample,
    };

    #[test]
    fn linear_prediction_uses_causal_export_order() {
        let input = [10.0, 20.0, 30.0];
        let output = linear_predict_sample(&[1.0, 2.0, 3.0], 0.5, &input, 2).unwrap();

        assert_eq!(output, 100.5);
    }

    #[test]
    fn reference_linear_nam_imports_and_infers() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_linear_legacy.nam");
        let nam = super::nam_format::read(path).unwrap();
        let model = super::import_linear_nam(&nam).unwrap();

        assert_eq!(model.weights, vec![1.0]);
        assert_eq!(
            super::linear_predict_sample(&model.weights, model.bias, &[3.0], 0).unwrap(),
            3.0
        );
    }

    #[test]
    fn unified_nam_import_dispatches_channelized_wavenet() {
        let linear_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_linear.nam");
        let linear = super::nam_format::read(linear_path).unwrap();
        let imported = super::import_nam_model(&linear).unwrap();
        assert_eq!(imported.architecture(), "Linear");

        let wavenet_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_wavenet_minimal.nam");
        let wavenet = super::nam_format::read(wavenet_path).unwrap();
        let imported = super::import_nam_model(&wavenet).unwrap();
        assert_eq!(imported.architecture(), "WaveNet");
        if let super::ImportedNamModel::WaveNet(model) = imported {
            assert!((super::wavenet_predict_sample(&model, &[0.0, 1.0], 1) - 1.0).abs() < 1.0e-6);
        }
    }

    #[test]
    fn lstm_nam_import_matches_reference_weight_order() {
        let nam = super::nam_format::NamFile {
            version: super::nam_format::MODEL_VERSION.to_string(),
            architecture: "LSTM".to_string(),
            config: serde_json::json!({
                "num_layers": 1,
                "input_size": 1,
                "hidden_size": 1,
            }),
            weights: vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0,
            ],
            sample_rate: 48_000.0,
            metadata: None,
        };
        let model = super::import_lstm_nam(&nam).unwrap();
        assert_eq!(model.w_ih, vec![1.0, 3.0, 5.0, 7.0]);
        assert_eq!(model.w_hh, vec![2.0, 4.0, 6.0, 8.0]);
        assert_eq!(model.b_ih, vec![9.0, 10.0, 11.0, 12.0]);
        assert_eq!(model.b_hh, vec![0.0; 4]);
        assert_eq!(model.initial_hidden, vec![13.0]);
        assert_eq!(model.initial_cell, vec![14.0]);
        assert_eq!(model.head_w, vec![15.0]);
        assert_eq!(model.head_b, 16.0);

        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        let pair = AudioPair {
            x: vec![0.0],
            y: vec![0.0],
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        args.lstm_hidden = 1;
        let exported = super::export_lstm(&model, &pair, &args);
        let restored = super::import_lstm_nam(&exported).unwrap();
        assert_eq!(restored.w_ih, model.w_ih);
        assert_eq!(restored.w_hh, model.w_hh);
        assert_eq!(restored.b_ih, model.b_ih);
        assert_eq!(restored.initial_hidden, model.initial_hidden);
        assert_eq!(restored.initial_cell, model.initial_cell);
        assert_eq!(restored.head_w, model.head_w);
        assert_eq!(restored.head_b, model.head_b);
    }

    #[test]
    fn multilayer_lstm_import_forward_and_export_roundtrip() {
        let nam = super::NamFile {
            version: super::nam_format::MODEL_VERSION.to_string(),
            architecture: "LSTM".to_string(),
            config: serde_json::json!({
                "num_layers": 2,
                "input_size": 1,
                "hidden_size": 1,
            }),
            weights: (1..=30).map(|value| value as f32).collect(),
            sample_rate: 48_000.0,
            metadata: None,
        };
        let model = super::import_lstm_nam(&nam).unwrap();
        assert_eq!(model.w_ih, vec![1.0, 3.0, 5.0, 7.0, 15.0, 17.0, 19.0, 21.0]);
        assert_eq!(model.w_hh, vec![2.0, 4.0, 6.0, 8.0, 16.0, 18.0, 20.0, 22.0]);
        assert_eq!(
            model.b_ih,
            (9..=12)
                .chain(23..=26)
                .map(|value| value as f32)
                .collect::<Vec<_>>()
        );
        assert_eq!(model.initial_hidden, vec![13.0, 27.0]);
        assert_eq!(model.initial_cell, vec![14.0, 28.0]);
        let hidden = super::lstm_forward_sample(&model, &[0.0, 0.2], 0, 1).unwrap();
        assert_eq!(hidden.len(), 1);
        assert!(hidden[0].is_finite());

        let pair = AudioPair {
            x: vec![0.0],
            y: vec![0.0],
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        let exported = super::export_lstm(&model, &pair, &args);
        assert_eq!(exported.config["num_layers"], 2);
        let restored = super::import_lstm_nam(&exported).unwrap();
        assert_eq!(restored.w_ih, model.w_ih);
        assert_eq!(restored.w_hh, model.w_hh);
        assert_eq!(restored.b_ih, model.b_ih);
        assert_eq!(restored.initial_hidden, model.initial_hidden);
        assert_eq!(restored.initial_cell, model.initial_cell);
        assert_eq!(restored.head_w, model.head_w);
        assert_eq!(restored.head_b, model.head_b);
    }

    #[test]
    fn multilayer_lstm_gradient_matches_finite_difference() {
        let base = SimpleLstmModel {
            w_ih: vec![
                0.2, -0.3, 0.4, 0.1, 0.15, -0.2, 0.25, -0.1, 0.12, -0.18, 0.22, -0.08, 0.11, -0.16,
                0.21, -0.07,
            ],
            w_hh: vec![0.15, -0.2, 0.25, -0.1, 0.13, -0.17, 0.2, -0.09],
            b_ih: vec![-0.4, 0.6, 0.1, -0.2, -0.3, 0.5, 0.2, -0.1],
            b_hh: vec![0.0; 8],
            initial_hidden: vec![0.05, -0.02],
            initial_cell: vec![-0.1, 0.03],
            head_w: vec![0.7],
            head_b: -0.2,
        };
        let input = vec![0.0, 0.3, -0.4, 0.2];
        let (analytic, _, _, _, _, _, _, _, _) =
            super::lstm_sample_grad(&base, &input, 1, 3, 1.0).unwrap();
        for index in [0usize, 4, 8, 12] {
            let epsilon = 1.0e-4;
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus.w_ih[index] += epsilon;
            minus.w_ih[index] -= epsilon;
            let plus_h = super::lstm_forward_sample(&plus, &input, 1, 3).unwrap()[0];
            let minus_h = super::lstm_forward_sample(&minus, &input, 1, 3).unwrap()[0];
            let numeric =
                (plus.head_b + plus.head_w[0] * plus_h - minus.head_b - minus.head_w[0] * minus_h)
                    / (2.0 * epsilon);
            assert!(
                (analytic[index] - numeric).abs() < 2.0e-3,
                "index {index}: analytic {}, numeric {numeric}",
                analytic[index]
            );
        }
    }

    #[test]
    fn lstm_truncated_gradient_matches_finite_difference() {
        let base = SimpleLstmModel {
            w_ih: vec![0.2, -0.3, 0.4, 0.1],
            w_hh: vec![0.15, -0.2, 0.25, -0.1],
            b_ih: vec![-0.4, 0.6, 0.1, -0.2],
            b_hh: vec![0.0; 4],
            initial_hidden: vec![0.05],
            initial_cell: vec![-0.1],
            head_w: vec![0.7],
            head_b: -0.2,
        };
        let input = vec![0.0, 0.3, -0.4, 0.2];
        let (analytic, _, _, _, _, _, _, _, _) =
            super::lstm_sample_grad(&base, &input, 1, 3, 1.0).unwrap();
        for index in [0usize, 1, 2, 3] {
            let epsilon = 1.0e-4;
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus.w_ih[index] += epsilon;
            minus.w_ih[index] -= epsilon;
            let plus_y = super::lstm_sample_grad(&plus, &input, 1, 3, 1.0).unwrap().6;
            let minus_y = super::lstm_sample_grad(&minus, &input, 1, 3, 1.0)
                .unwrap()
                .6;
            let plus_y = plus.head_b + plus.head_w[0] * plus_y[0];
            let minus_y = minus.head_b + minus.head_w[0] * minus_y[0];
            let numeric = (plus_y - minus_y) / (2.0 * epsilon);
            assert!(
                (analytic[index] - numeric).abs() < 2.0e-3,
                "index {index}: analytic {analytic_value}, numeric {numeric}",
                analytic_value = analytic[index]
            );
        }
        let (_, _, _, _, _, _, _, hidden_grad, cell_grad) =
            super::lstm_sample_grad(&base, &input, 1, 3, 1.0).unwrap();
        for (parameter, analytic) in [("hidden", hidden_grad[0]), ("cell", cell_grad[0])] {
            let epsilon = 1.0e-4;
            let mut plus = base.clone();
            let mut minus = base.clone();
            if parameter == "hidden" {
                plus.initial_hidden[0] += epsilon;
                minus.initial_hidden[0] -= epsilon;
            } else {
                plus.initial_cell[0] += epsilon;
                minus.initial_cell[0] -= epsilon;
            }
            let plus_h = super::lstm_forward_sample(&plus, &input, 1, 3).unwrap()[0];
            let minus_h = super::lstm_forward_sample(&minus, &input, 1, 3).unwrap()[0];
            let numeric =
                (plus.head_b + plus.head_w[0] * plus_h - minus.head_b - minus.head_w[0] * minus_h)
                    / (2.0 * epsilon);
            assert!((analytic - numeric).abs() < 2.0e-3, "{parameter} gradient");
        }
    }

    #[test]
    fn lstm_forward_matches_golden_vector() {
        let model = SimpleLstmModel {
            w_ih: vec![0.2, -0.3, 0.4, 0.1],
            w_hh: vec![0.15, -0.2, 0.25, -0.1],
            b_ih: vec![-0.4, 0.6, 0.1, -0.2],
            b_hh: vec![0.0; 4],
            initial_hidden: vec![0.05],
            initial_cell: vec![-0.1],
            head_w: vec![0.7],
            head_b: -0.2,
        };
        let hidden = super::lstm_forward_sample(&model, &[0.0, 0.3, -0.4, 0.2], 1, 3).unwrap();
        let output = model.head_b + model.head_w[0] * hidden[0];
        assert!((hidden[0] - 0.033484416).abs() < 1.0e-6);
        assert!((output - (-0.17656091)).abs() < 1.0e-6);
    }

    #[test]
    fn lstm_burn_in_detaches_initial_state_gradients() {
        let model = SimpleLstmModel {
            w_ih: vec![0.2, -0.3, 0.4, 0.1],
            w_hh: vec![0.15, -0.2, 0.25, -0.1],
            b_ih: vec![-0.4, 0.6, 0.1, -0.2],
            b_hh: vec![0.0; 4],
            initial_hidden: vec![0.05],
            initial_cell: vec![-0.1],
            head_w: vec![0.7],
            head_b: -0.2,
        };
        let (_, _, _, _, _, _, hidden, initial_h, initial_c) =
            super::lstm_sample_grad_with_burn_in(&model, &[0.0, 0.3, -0.4, 0.2], 0, 1, 3, 1.0)
                .unwrap();
        let expected = super::lstm_forward_sample(&model, &[0.0, 0.3, -0.4, 0.2], 0, 3).unwrap();
        assert!((hidden[0] - expected[0]).abs() < 1.0e-7);
        assert_eq!(initial_h, vec![0.0]);
        assert_eq!(initial_c, vec![0.0]);
    }

    #[test]
    fn convnet_dilated_forward_matches_golden_vector() {
        let mut model = SimpleConvNetModel {
            blocks: vec![
                ConvBlock {
                    w: vec![0.5, 1.0, -1.0, 0.25],
                    b: vec![0.1, -0.2],
                },
                ConvBlock {
                    w: vec![0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, -0.8],
                    b: vec![0.5, -0.4],
                },
            ],
            dilations: vec![1, 2],
            head_w: vec![2.0, -1.0],
            head_b: 0.3,
            tanh: false,
            channels: 2,
            groups: 1,
            batchnorm: false,
        };
        let output = super::convnet_predict_sample(&model, &[1.0, 2.0, 3.0, 4.0, 5.0], 4).unwrap();
        assert!((output - 4.735).abs() < 1.0e-6);
        model.tanh = true;
        let activated =
            super::convnet_predict_sample(&model, &[1.0, 2.0, 3.0, 4.0, 5.0], 4).unwrap();
        assert!((activated - 1.7910466).abs() < 1.0e-6);
    }

    #[test]
    fn convnet_nam_export_roundtrips_supported_schema() {
        let model = SimpleConvNetModel {
            blocks: vec![
                ConvBlock {
                    w: vec![1.0, 2.0],
                    b: vec![3.0],
                },
                ConvBlock {
                    w: vec![4.0, 5.0],
                    b: vec![6.0],
                },
            ],
            dilations: vec![1, 2],
            head_w: vec![7.0],
            head_b: 8.0,
            tanh: true,
            channels: 1,
            groups: 1,
            batchnorm: false,
        };
        let args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        let pair = AudioPair {
            x: vec![0.0],
            y: vec![0.0],
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let restored =
            super::import_convnet_nam(&super::export_convnet(&model, &pair, &args)).unwrap();
        assert_eq!(restored.blocks[0].w, model.blocks[0].w);
        assert_eq!(restored.blocks[1].b, model.blocks[1].b);
        assert_eq!(restored.dilations, model.dilations);
        assert_eq!(restored.head_w, model.head_w);
        assert_eq!(restored.head_b, model.head_b);
        assert!(restored.tanh);
    }

    #[test]
    fn convnet_tanh_gradients_match_finite_difference() {
        let base = SimpleConvNetModel {
            blocks: vec![ConvBlock {
                w: vec![0.2, -0.3],
                b: vec![0.1],
            }],
            dilations: vec![1],
            head_w: vec![0.7],
            head_b: -0.05,
            tanh: true,
            channels: 1,
            groups: 1,
            batchnorm: false,
        };
        let input = vec![0.4, -0.2, 0.6];
        let (block_grad, head_grad, head_bias_grad) =
            super::convnet_sample_grad(&base, &input, 2, 1.0).unwrap();
        let epsilon = 1.0e-4;
        let output =
            |model: &SimpleConvNetModel| super::convnet_predict_sample(model, &input, 2).unwrap();
        for index in 0..2 {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus.blocks[0].w[index] += epsilon;
            minus.blocks[0].w[index] -= epsilon;
            let numeric = (output(&plus) - output(&minus)) / (2.0 * epsilon);
            assert!((block_grad[0].w[index] - numeric).abs() < 2.0e-3);
        }
        let mut plus = base.clone();
        let mut minus = base.clone();
        plus.blocks[0].b[0] += epsilon;
        minus.blocks[0].b[0] -= epsilon;
        let numeric = (output(&plus) - output(&minus)) / (2.0 * epsilon);
        assert!((block_grad[0].b[0] - numeric).abs() < 2.0e-3);

        plus = base.clone();
        minus = base.clone();
        plus.head_w[0] += epsilon;
        minus.head_w[0] -= epsilon;
        let numeric = (output(&plus) - output(&minus)) / (2.0 * epsilon);
        assert!((head_grad[0] - numeric).abs() < 2.0e-3);
        plus = base.clone();
        minus = base.clone();
        plus.head_b += epsilon;
        minus.head_b -= epsilon;
        let numeric = (output(&plus) - output(&minus)) / (2.0 * epsilon);
        assert!((head_bias_grad - numeric).abs() < 2.0e-3);
    }

    #[test]
    fn wavenet_gated_forward_matches_golden_vector() {
        let model = SimpleWaveNetModel {
            dilations: vec![1, 2],
            filter_w: vec![0.5, -0.25],
            filter_now_w: vec![0.0; 2],
            gate_w: vec![1.0, 0.5],
            gate_now_w: vec![0.0; 2],
            res_w: vec![0.0, 0.0],
            skip_w: vec![2.0, -1.0],
            head_scale: 1.5,
            head_w: 0.8,
            head_b: -0.1,
            channelized: None,
        };
        let output = super::wavenet_predict_sample(&model, &[0.0, 0.2, -0.4, 0.6], 3);
        assert!((output - (-0.25862944)).abs() < 1.0e-6);
    }

    #[test]
    fn wavenet_scalar_residual_path_changes_later_layers() {
        let mut without_residual = SimpleWaveNetModel {
            dilations: vec![1, 1],
            filter_w: vec![0.0, 1.0],
            filter_now_w: vec![1.0, 1.0],
            gate_w: vec![0.0, 0.0],
            gate_now_w: vec![0.0, 0.0],
            res_w: vec![0.0, 0.0],
            skip_w: vec![0.0, 1.0],
            head_scale: 1.0,
            head_w: 1.0,
            head_b: 0.0,
            channelized: None,
        };
        let without = super::wavenet_predict_sample(&without_residual, &[0.0, 1.0], 1);
        without_residual.res_w[0] = 1.0;
        let with_residual = super::wavenet_predict_sample(&without_residual, &[0.0, 1.0], 1);
        assert_ne!(without, with_residual);
    }

    #[test]
    fn wavenet_scalar_residual_gradient_matches_finite_difference() {
        let base = SimpleWaveNetModel {
            dilations: vec![1, 2],
            filter_w: vec![0.2, -0.25],
            filter_now_w: vec![0.1, 0.15],
            gate_w: vec![0.3, -0.2],
            gate_now_w: vec![-0.1, 0.05],
            res_w: vec![0.4, -0.3],
            skip_w: vec![0.7, 0.6],
            head_scale: 1.2,
            head_w: 0.8,
            head_b: -0.1,
            channelized: None,
        };
        let input = vec![0.0, 0.2, -0.4, 0.6];
        let (analytic, _, _, _, _, _, _, _) = super::wavenet_sample_grad(&base, &input, 3, 1.0);
        for index in [0usize, 1] {
            let epsilon = 1.0e-4;
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus.filter_w[index] += epsilon;
            minus.filter_w[index] -= epsilon;
            let numeric = (super::wavenet_predict_sample(&plus, &input, 3)
                - super::wavenet_predict_sample(&minus, &input, 3))
                / (2.0 * epsilon);
            assert!((analytic[index] - numeric).abs() < 2.0e-3);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn vulkan_wavenet_checkpoint_continues_same_updates() {
        let mut args = Args::parse_from([
            "trainer",
            "--output-nam",
            "test.nam",
            "--architecture",
            "wavenet",
            "--final-eval-only",
            "--optimizer",
            "adam",
            "--convnet-blocks",
            "2",
            "--batch-size",
            "8",
        ]);
        assert!(!super::should_run_eval(&args, 1));
        let x: Vec<_> = (0..512).map(|i| (i as f32 * 0.1).sin()).collect();
        let split = [super::SplitPair {
            pair: AudioPair {
                y: x.iter().map(|s| s * 0.4).collect(),
                x,
                sample_rate: 48000.,
                detected_input_version: None,
                calibration_gain: None,
                a2_latency: None,
                training_latency: None,
                a2_checks: None,
                output_scale: 1.,
            },
            train_start: 0,
            train_end: 400,
            val_start: 400,
            val_end: 512,
        }];
        let dir = std::env::temp_dir().join(format!("trainer-wave-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        args.checkpoint_path = Some(dir.join("checkpoint.json"));
        args.checkpoint_every = 1;
        let run = |args: &Args| {
            let (nam, _) = super::training::train_and_export(&split, args).unwrap();
            super::import_wavenet_nam(&nam).unwrap();
            let bytes = std::fs::read(args.checkpoint_path.as_ref().unwrap()).unwrap();
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()
        };
        args.steps = 8;
        let full = run(&args);
        args.steps = 4;
        run(&args);
        args.steps = 8;
        args.resume_checkpoint = true;
        let resumed = run(&args);
        for key in ["wavenet", "wavenet_opt"] {
            assert_eq!(full[key], resumed[key]);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn wavenet_scalar_export_import_roundtrip() {
        let model = SimpleWaveNetModel {
            dilations: vec![1, 2],
            filter_w: vec![0.5, -0.25],
            filter_now_w: vec![0.0; 2],
            gate_w: vec![1.0, 0.5],
            gate_now_w: vec![0.0; 2],
            res_w: vec![0.1, -0.2],
            skip_w: vec![0.3, 0.3],
            head_scale: 1.5,
            head_w: 0.8,
            head_b: -0.1,
            channelized: None,
        };
        let args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        let pair = AudioPair {
            x: vec![0.0],
            y: vec![0.0],
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let restored =
            super::import_wavenet_nam(&super::export_wavenet(&model, &pair, &args)).unwrap();
        assert_eq!(restored.dilations, model.dilations);
        assert_eq!(restored.filter_w, model.filter_w);
        assert_eq!(restored.filter_now_w, model.filter_now_w);
        assert_eq!(restored.gate_w, model.gate_w);
        assert_eq!(restored.gate_now_w, model.gate_now_w);
        assert_eq!(restored.res_w, model.res_w);
        assert_eq!(restored.skip_w, model.skip_w);
        assert_eq!(restored.head_scale, model.head_scale);
        assert_eq!(restored.head_w, model.head_w);
        assert!((restored.head_b - model.head_b).abs() < 1e-7);
    }

    #[test]
    fn channelized_wavenet_backprop_matches_finite_differences() {
        let stack = WaveNetStack {
            arrays: vec![WaveNetLayerArray {
                input_channels: 1,
                condition_channels: 1,
                channels: 2,
                blocks: vec![WaveNetBlock {
                    kernel_size: 1,
                    dilation: 1,
                    gated: false,
                    activation: "Tanh".to_string(),
                    conv_w: vec![0.2, -0.3, 0.4, 0.1],
                    conv_b: vec![0.1, -0.2],
                    mixer_w: vec![0.05, -0.07],
                    layer_w: vec![0.3, -0.2, 0.1, 0.25],
                    layer_b: vec![0.01, -0.03],
                    head_w: vec![0.4, -0.15],
                    head_b: vec![0.02],
                }],
                rechannel_w: vec![0.6, -0.4],
                head_w: vec![0.5],
                head_b: vec![0.03],
                head_kernel_size: 1,
                head_dilation: 1,
            }],
            head_scale: 0.8,
            head_w: vec![0.7],
            head_b: vec![0.04],
        };
        let input = vec![0.2, -0.1, 0.3];
        let gradient = channelized_wavenet_sample_gradient(&stack, &input, 2, 1.0);
        let epsilon = 1.0e-3;
        let check = |plus: WaveNetStack, minus: WaveNetStack, expected: f32| {
            let plus_value = channelized_wavenet_predict(&plus, &input, 2);
            let minus_value = channelized_wavenet_predict(&minus, &input, 2);
            let numerical = (plus_value - minus_value) / (2.0 * epsilon);
            assert!(
                (numerical - expected).abs() < 2.0e-3,
                "numerical={numerical} expected={expected}"
            );
        };
        let mut plus = stack.clone();
        let mut minus = stack.clone();
        plus.arrays[0].blocks[0].conv_w[0] += epsilon;
        minus.arrays[0].blocks[0].conv_w[0] -= epsilon;
        check(plus, minus, gradient.arrays[0].blocks[0].conv_w[0]);

        let mut plus = stack.clone();
        let mut minus = stack.clone();
        plus.arrays[0].head_w[0] += epsilon;
        minus.arrays[0].head_w[0] -= epsilon;
        check(plus, minus, gradient.arrays[0].head_w[0]);

        let mut plus = stack.clone();
        let mut minus = stack.clone();
        plus.head_w[0] += epsilon;
        minus.head_w[0] -= epsilon;
        check(plus, minus, gradient.head_w[0]);

        let model = SimpleWaveNetModel {
            dilations: Vec::new(),
            filter_w: Vec::new(),
            filter_now_w: Vec::new(),
            gate_w: Vec::new(),
            gate_now_w: Vec::new(),
            res_w: Vec::new(),
            skip_w: Vec::new(),
            head_scale: 1.0,
            head_w: 0.0,
            head_b: 0.0,
            channelized: Some(stack),
        };
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.convnet_channels = 2;
        let pair = AudioPair {
            x: vec![0.0; 8],
            y: vec![0.0; 8],
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let exported = export_channelized_wavenet(&model, &pair, &args).unwrap();
        let imported = import_wavenet_nam(&exported).unwrap();
        assert!(imported.channelized.is_some());
    }

    #[test]
    fn slimmable_container_imports_fixed_width_submodels() {
        let linear = |weight: f32| {
            serde_json::json!({
                "version": "0.7.0",
                "architecture": "Linear",
                "config": {"receptive_field": 1, "bias": false},
                "weights": [weight],
                "sample_rate": 48000.0
            })
        };
        let model = super::NamFile {
            version: "0.7.0".to_string(),
            architecture: "SlimmableContainer".to_string(),
            config: serde_json::json!({
                "submodels": [
                    {"max_value": 0.5, "model": linear(1.0)},
                    {"max_value": 1.0, "model": linear(2.0)}
                ]
            }),
            weights: Vec::new(),
            sample_rate: 48000.0,
            metadata: None,
        };
        let imported = super::import_nam_model(&model).unwrap();
        assert_eq!(imported.architecture(), "SlimmableContainer");
        let super::ImportedNamModel::SlimmableContainer(submodels) = imported else {
            panic!("expected a SlimmableContainer");
        };
        assert_eq!(submodels.len(), 2);
        assert_eq!(submodels[1].1.architecture(), "Linear");
    }

    #[test]
    fn loss_values_and_gradients_match_reference_formulas() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.loss = super::LossKind::Mse;
        let (mse, mse_grad) = super::loss_value_and_grad(&args, 2.0, 3.0, 0.0, 0.0, 0);
        assert_eq!(mse, 1.0);
        assert_eq!(mse_grad, 2.0);

        args.loss = super::LossKind::Esr;
        let (esr, esr_grad) = super::loss_value_and_grad(&args, 2.0, 3.0, 0.0, 0.0, 0);
        assert_eq!(esr, 1.0);
        assert_eq!(esr_grad, 0.5);

        args.loss = super::LossKind::Mse;
        args.loss_mask_first = 2;
        let (masked, masked_grad) = super::loss_value_and_grad(&args, 2.0, 3.0, 0.0, 0.0, 1);
        assert_eq!((masked, masked_grad), (0.0, 0.0));

        args.loss_mask_first = 0;
        args.loss_pre_emph_weight = 1.0;
        args.loss_pre_emph_coef = 0.5;
        let (pre_emphasized, pre_emphasized_grad) =
            super::loss_value_and_grad(&args, 2.0, 3.0, 1.0, 1.0, 0);
        assert_eq!(pre_emphasized, 2.0);
        assert_eq!(pre_emphasized_grad, 8.0);
    }

    #[test]
    fn adam_update_matches_first_bias_corrected_step() {
        let mut parameter = 1.0;
        let mut first_moment = 0.0;
        let mut second_moment = 0.0;
        super::adam_update_scalar(
            &mut parameter,
            1.0,
            &mut first_moment,
            &mut second_moment,
            0.1,
            1,
            super::ADAM_CONFIG,
        );
        assert!((parameter - 0.9).abs() < 1.0e-7);
        assert!((first_moment - 0.1).abs() < 1.0e-7);
        assert!((second_moment - 0.001).abs() < 1.0e-7);
    }

    #[test]
    fn learning_rate_schedules_match_expected_step_timing() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.learning_rate = 0.1;
        args.warmup_steps = 2;
        assert!((super::lr_at(&args, 1) - 0.05).abs() < 1.0e-7);
        assert!((super::lr_at(&args, 2) - 0.1).abs() < 1.0e-7);

        args.warmup_steps = 0;
        args.steps = 4;
        args.lr_schedule = super::LrSchedule::Cosine;
        assert!((super::lr_at(&args, 2) - 0.05).abs() < 1.0e-7);

        args.lr_schedule = super::LrSchedule::Exponential;
        args.lr_decay = 0.1;
        assert!((super::lr_at(&args, 1) - 0.09).abs() < 1.0e-7);
    }

    #[test]
    fn seeded_batch_sampling_is_repeatable() {
        let split = vec![SplitPair {
            pair: AudioPair {
                x: vec![0.0; 32],
                y: vec![0.0; 32],
                sample_rate: 48_000.0,
                detected_input_version: None,
                calibration_gain: None,
                a2_latency: None,
                training_latency: None,
                a2_checks: None,
                output_scale: 1.0,
            },
            train_start: 4,
            train_end: 20,
            val_start: 20,
            val_end: 32,
        }];
        let mut first_rng = rand::rngs::StdRng::seed_from_u64(99);
        let mut second_rng = rand::rngs::StdRng::seed_from_u64(99);
        let first = super::sample_indices(&split, 8, &mut first_rng, true).unwrap();
        let second = super::sample_indices(&split, 8, &mut second_rng, true).unwrap();
        assert_eq!(first, second);
        assert!(
            first
                .iter()
                .all(|index| (4..20).contains(&(*index as usize)))
        );
        let next = super::sample_indices(&split, 8, &mut first_rng, true).unwrap();
        assert_ne!(first, next);
    }

    #[test]
    fn sequence_windows_match_reference_nx_ny_layout() {
        let pair = AudioPair {
            x: (0..12).map(|value| value as f32).collect(),
            y: (100..112).map(|value| value as f32).collect(),
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let window = super::sequence_window(&pair, 4, 3, 2).unwrap();
        assert_eq!(window.input, &[2.0, 3.0, 4.0, 5.0]);
        assert_eq!(window.target, &[104.0, 105.0]);
        assert_eq!(window.input_start, 2);
        assert_eq!(window.output_start, 4);
        assert_eq!(window.nx, 3);
        assert_eq!(window.ny, 2);

        let mut first_rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut second_rng = rand::rngs::StdRng::seed_from_u64(7);
        let first = super::sequence_batch_output_starts(0, 12, 3, 2, 4, &mut first_rng).unwrap();
        let second = super::sequence_batch_output_starts(0, 12, 3, 2, 4, &mut second_rng).unwrap();
        assert_eq!(first, second);
        assert!(first.iter().all(|start| *start >= 2 && *start + 2 <= 12));
        assert!(super::sequence_batch_output_starts(0, 12, 3, 2, 8, &mut first_rng).is_err());
        assert!(super::sequence_window(&pair, 1, 3, 2).is_err());
    }

    #[test]
    fn a2_mode_is_enabled_by_default_and_can_be_disabled() {
        let args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        assert!(args.a2_mode);

        let args = Args::parse_from(["trainer", "--output-nam", "test.nam", "--a2-mode", "false"]);
        assert!(!args.a2_mode);
    }

    #[test]
    fn model_receptive_field_uses_architecture_parameters() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.taps = 17;
        assert_eq!(super::model_receptive_field(&args), 17);

        args.architecture = super::Architecture::ConvNet;
        args.convnet_blocks = 3;
        assert_eq!(super::model_receptive_field(&args), 8);

        args.architecture = super::Architecture::Lstm;
        args.unroll_steps = 11;
        assert_eq!(super::model_receptive_field(&args), 11);
    }

    #[test]
    fn unsupported_mrstft_training_is_rejected_explicitly() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.input_wav = Some(std::path::PathBuf::from("input.wav"));
        args.output_wav = Some(std::path::PathBuf::from("output.wav"));
        args.fit_mrstft = true;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("output-spectrum gradients"));
    }

    #[test]
    fn channelized_wavenet_channels_are_accepted() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.input_wav = Some(std::path::PathBuf::from("input.wav"));
        args.output_wav = Some(std::path::PathBuf::from("output.wav"));
        args.architecture = super::Architecture::Wavenet;
        args.convnet_channels = 2;
        super::validate_args(&args).unwrap();
    }

    #[test]
    fn sequence_batches_are_supported_for_causal_nonrecurrent_models() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.input_wav = Some(std::path::PathBuf::from("input.wav"));
        args.output_wav = Some(std::path::PathBuf::from("output.wav"));
        args.sequence_output_size = 4;
        args.architecture = super::Architecture::ConvNet;
        super::validate_args(&args).unwrap();

        args.architecture = super::Architecture::Lstm;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("recurrent sequence gradients"));
    }

    #[test]
    fn packed_and_slimmable_imports_are_rejected_with_guidance() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_linear.nam");
        let mut model = super::nam_format::read(path).unwrap();
        model
            .config
            .as_object_mut()
            .unwrap()
            .insert("slimmable".to_string(), serde_json::json!(true));
        let error = super::import_nam_model(&model).unwrap_err();
        assert!(error.to_string().contains("packed/slimmable"));
        assert!(error.to_string().contains("fixed-width"));
    }

    #[test]
    fn zero_early_stop_patience_is_rejected() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.input_wav = Some(std::path::PathBuf::from("input.wav"));
        args.output_wav = Some(std::path::PathBuf::from("output.wav"));
        args.early_stop_patience = 0;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("early-stop-patience"));
    }

    #[test]
    fn zero_step_and_log_intervals_are_rejected() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.input_wav = Some(std::path::PathBuf::from("input.wav"));
        args.output_wav = Some(std::path::PathBuf::from("output.wav"));
        args.steps = 0;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("--steps"));

        args.steps = 1;
        args.log_every = 0;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("--log-every"));

        args.log_every = 1;
        args.unroll_steps = 0;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("--unroll-steps"));
    }

    #[test]
    fn invalid_optimizer_numbers_are_rejected() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.input_wav = Some(std::path::PathBuf::from("input.wav"));
        args.output_wav = Some(std::path::PathBuf::from("output.wav"));
        args.learning_rate = -1.0;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("--learning-rate"));

        args.learning_rate = 0.001;
        args.momentum = 1.0;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("--momentum"));

        args.momentum = 0.0;
        args.min_learning_rate = 0.01;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("must not exceed"));
    }

    #[test]
    fn invalid_loss_numbers_are_rejected() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.input_wav = Some(std::path::PathBuf::from("input.wav"));
        args.output_wav = Some(std::path::PathBuf::from("output.wav"));
        args.loss_pre_emph_weight = -1.0;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("loss-pre-emph-weight"));

        args.loss_pre_emph_weight = 0.0;
        args.loss_pre_emph_coef = f32::NAN;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("loss-pre-emph-coef"));
    }

    #[test]
    fn invalid_validation_thresholds_are_rejected() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.input_wav = Some(std::path::PathBuf::from("input.wav"));
        args.output_wav = Some(std::path::PathBuf::from("output.wav"));
        args.early_stop_min_delta = -1.0;
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("early-stop-min-delta"));

        args.early_stop_min_delta = 0.0;
        args.threshold_esr = Some(f32::NAN);
        let error = super::validate_args(&args).unwrap_err();
        assert!(error.to_string().contains("threshold-esr"));
    }

    #[test]
    fn empty_vulkan_sampling_ranges_return_errors() {
        let split = vec![SplitPair {
            pair: AudioPair {
                x: vec![0.0; 4],
                y: vec![0.0; 4],
                sample_rate: 48_000.0,
                detected_input_version: None,
                calibration_gain: None,
                a2_latency: None,
                training_latency: None,
                a2_checks: None,
                output_scale: 1.0,
            },
            train_start: 2,
            train_end: 2,
            val_start: 0,
            val_end: 1,
        }];
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let error = super::sample_indices(&split, 1, &mut rng, true).unwrap_err();
        assert_eq!(error.to_string(), "empty sample range");
    }

    #[test]
    fn mismatched_pair_sample_rates_are_rejected() {
        let pair = |sample_rate| AudioPair {
            x: vec![0.0],
            y: vec![0.0],
            sample_rate,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let error =
            super::validate_pair_sample_rates(&[pair(48_000.0), pair(44_100.0)]).unwrap_err();
        assert_eq!(error.to_string(), "sample rate mismatch in pair index 1");
    }

    #[test]
    fn simplified_trainer_requires_48khz_but_a2_accepts_proteus_rate() {
        let error = super::validate_simplified_sample_rate(44_100.0, false).unwrap_err();
        assert!(error.to_string().contains("requires 48000 Hz"));
        super::validate_simplified_sample_rate(44_100.0, true).unwrap();
        super::validate_simplified_sample_rate(48_000.0, false).unwrap();
    }

    #[test]
    fn linear_prediction_rejects_insufficient_history() {
        let error = linear_predict_sample(&[1.0, 2.0], 0.0, &[1.0], 0).unwrap_err();

        assert!(error.to_string().contains("requires 2 input samples"));
    }

    #[test]
    fn nonlinear_models_are_not_zero_initialized() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);

        let mut convnet = SimpleConvNetModel {
            blocks: vec![ConvBlock {
                w: vec![0.0; 4],
                b: vec![0.0; 2],
            }],
            dilations: vec![1],
            head_w: vec![0.0; 2],
            head_b: 1.0,
            tanh: true,
            channels: 2,
            groups: 1,
            batchnorm: false,
        };
        initialize_convnet_model(&mut convnet, &mut rng);
        assert!(convnet.blocks[0].w.iter().any(|value| *value != 0.0));
        assert!(convnet.blocks[0].b.iter().any(|value| *value != 0.0));
        assert!(convnet.head_w.iter().any(|value| *value != 0.0));
        assert_ne!(convnet.head_b, 0.0);

        let mut lstm = SimpleLstmModel {
            w_ih: vec![0.0; 8],
            w_hh: vec![0.0; 16],
            b_ih: vec![0.0; 8],
            b_hh: vec![0.0; 8],
            initial_hidden: vec![0.0; 2],
            initial_cell: vec![0.0; 2],
            head_w: vec![0.0; 2],
            head_b: 1.0,
        };
        initialize_lstm_model(&mut lstm, &mut rng);
        assert!(lstm.w_ih.iter().any(|value| *value != 0.0));
        assert!(lstm.w_hh.iter().any(|value| *value != 0.0));
        assert_eq!(&lstm.b_ih[0..2], &[-2.0, -2.0]);
        assert_eq!(&lstm.b_hh[0..2], &[-2.0, -2.0]);
        assert_eq!(&lstm.b_ih[2..4], &[2.0, 2.0]);
        assert_eq!(&lstm.b_hh[2..4], &[2.0, 2.0]);
        assert_ne!(lstm.head_b, 0.0);
        assert_eq!(lstm.initial_hidden, vec![0.0; 2]);
        assert_eq!(lstm.initial_cell, vec![0.0; 2]);

        let mut wavenet = SimpleWaveNetModel {
            dilations: vec![1, 2],
            filter_w: vec![0.0; 2],
            filter_now_w: vec![0.0; 2],
            gate_w: vec![0.0; 2],
            gate_now_w: vec![0.0; 2],
            res_w: vec![0.0; 2],
            skip_w: vec![0.0; 2],
            head_scale: 1.0,
            head_w: 0.0,
            head_b: 1.0,
            channelized: None,
        };
        initialize_wavenet_model(&mut wavenet, &mut rng);
        assert!(wavenet.filter_w.iter().any(|value| *value != 0.0));
        assert!(wavenet.gate_w.iter().any(|value| *value != 0.0));
        assert!(wavenet.res_w.iter().any(|value| *value != 0.0));
        assert!(wavenet.skip_w.iter().any(|value| *value != 0.0));
        assert_ne!(wavenet.head_w, 0.0);
        assert_ne!(wavenet.head_b, 0.0);
    }

    #[test]
    fn linear_initialization_matches_uniform_reference_shape() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let mut weights = vec![0.0; 4];
        let mut bias = 0.0;
        super::initialize_linear_model(&mut weights, &mut bias, &mut rng);
        assert!(weights.iter().any(|value| *value != 0.0));
        assert_ne!(bias, 0.0);
        assert!(weights.iter().all(|value| value.abs() <= 0.5));
        assert!(bias.abs() <= 0.5);
    }

    #[test]
    fn convnet_export_preserves_all_layer_weights() {
        let model = SimpleConvNetModel {
            blocks: vec![
                ConvBlock {
                    w: vec![1.0, 2.0],
                    b: vec![3.0],
                },
                ConvBlock {
                    w: vec![4.0, 5.0],
                    b: vec![6.0],
                },
            ],
            dilations: vec![1, 2],
            head_w: vec![7.0],
            head_b: 8.0,
            tanh: true,
            channels: 1,
            groups: 1,
            batchnorm: false,
        };

        assert_eq!(
            super::convnet_export_weights(&model, 1.0),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
    }

    #[test]
    fn convnet_inference_uses_block_dilations() {
        let model = SimpleConvNetModel {
            blocks: vec![
                ConvBlock {
                    w: vec![1.0, 2.0],
                    b: vec![0.0],
                },
                ConvBlock {
                    w: vec![3.0, 4.0],
                    b: vec![0.0],
                },
            ],
            dilations: vec![1, 2],
            head_w: vec![1.0],
            head_b: 0.0,
            tanh: false,
            channels: 1,
            groups: 1,
            batchnorm: false,
        };

        assert_eq!(
            super::convnet_predict_sample(&model, &[1.0, 2.0, 3.0], 2).unwrap(),
            38.0
        );
    }

    #[test]
    fn convnet_gradients_cover_dilated_blocks_and_head() {
        let model = SimpleConvNetModel {
            blocks: vec![
                ConvBlock {
                    w: vec![1.0, 2.0],
                    b: vec![0.0],
                },
                ConvBlock {
                    w: vec![3.0, 4.0],
                    b: vec![0.0],
                },
            ],
            dilations: vec![1, 2],
            head_w: vec![1.0],
            head_b: 0.0,
            tanh: false,
            channels: 1,
            groups: 1,
            batchnorm: false,
        };

        let (gradients, head, head_bias) =
            super::convnet_sample_grad(&model, &[1.0, 2.0, 3.0], 2, 1.0).unwrap();
        assert_eq!(gradients[0].w, vec![8.0, 15.0]);
        assert_eq!(gradients[0].b, vec![7.0]);
        assert_eq!(gradients[1].w, vec![2.0, 8.0]);
        assert_eq!(gradients[1].b, vec![1.0]);
        assert_eq!(head, vec![38.0]);
        assert_eq!(head_bias, 1.0);
    }

    #[test]
    fn grouped_convnet_forward_and_gradients_route_channels_by_group() {
        let model = SimpleConvNetModel {
            blocks: vec![
                ConvBlock {
                    w: vec![1.0, 0.0, 2.0, 0.0],
                    b: vec![0.0, 0.0],
                },
                ConvBlock {
                    w: vec![1.0, 0.0, 1.0, 0.0],
                    b: vec![0.0, 0.0],
                },
            ],
            dilations: vec![1, 1],
            head_w: vec![1.0, 1.0],
            head_b: 0.0,
            tanh: false,
            channels: 2,
            groups: 2,
            batchnorm: false,
        };
        let input = [1.0, 2.0, 3.0, 4.0];
        let prediction = super::convnet_predict_sample(&model, &input, 3).unwrap();
        assert!(prediction.is_finite());
        let (blocks, head, bias) = super::convnet_sample_grad(&model, &input, 3, 1.0).unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].w.len(), 4);
        assert_eq!(blocks[1].w.len(), 4);
        assert_eq!(head.len(), 2);
        assert_eq!(bias, 1.0);
    }

    #[test]
    fn batchnorm_convnet_uses_running_statistics_and_roundtrips_export() {
        let model = SimpleConvNetModel {
            blocks: vec![ConvBlock {
                w: vec![1.0, 2.0, 0.0, 1.0, 2.0, 1.0e-5],
                b: vec![0.5],
            }],
            dilations: vec![1],
            head_w: vec![1.0],
            head_b: 0.0,
            tanh: false,
            channels: 1,
            groups: 1,
            batchnorm: true,
        };
        let args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        let pair = AudioPair {
            x: vec![1.0, 2.0],
            y: vec![0.0, 0.0],
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let exported = super::export_convnet(&model, &pair, &args);
        let restored = super::import_convnet_nam(&exported).unwrap();
        assert!(restored.batchnorm);
        assert_eq!(restored.blocks[0].w, model.blocks[0].w);
        assert_eq!(restored.blocks[0].b, model.blocks[0].b);
        let prediction = super::convnet_predict_sample(&restored, &pair.x, 1).unwrap();
        assert!((prediction - 10.5).abs() < 1.0e-3);
    }

    #[test]
    fn utc_date_has_reference_metadata_fields() {
        let date = super::utc_date_json();
        assert!(date["year"].as_i64().unwrap() >= 2025);
        assert!((1..=12).contains(&date["month"].as_i64().unwrap()));
        assert!((1..=31).contains(&date["day"].as_i64().unwrap()));
        assert!((0..=23).contains(&date["hour"].as_u64().unwrap()));
        assert!((0..=59).contains(&date["minute"].as_u64().unwrap()));
        assert!((0..=59).contains(&date["second"].as_u64().unwrap()));
    }

    #[test]
    fn metadata_preserves_recurrent_window_settings() {
        let mut args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        args.unroll_steps = 64;
        args.lstm_burn_in = 12;
        let pair = AudioPair {
            x: vec![0.0],
            y: vec![0.0],
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let metadata = super::metadata_json(&args, &pair).unwrap();
        assert_eq!(metadata["training_orchestration"]["unroll_steps"], 64);
        assert_eq!(metadata["training_orchestration"]["lstm_burn_in"], 12);
    }

    #[test]
    fn checkpoint_roundtrip_preserves_learned_lstm_state_and_optimizer() {
        let checkpoint = super::TrainingCheckpoint {
            architecture: "LSTM".to_string(),
            step: 17,
            rng_seed: 99,
            linear: None,
            convnet: None,
            lstm: Some(SimpleLstmModel {
                w_ih: vec![1.0; 4],
                w_hh: vec![2.0],
                b_ih: vec![3.0; 4],
                b_hh: vec![4.0; 4],
                initial_hidden: vec![0.25],
                initial_cell: vec![-0.5],
                head_w: vec![0.75],
                head_b: 0.1,
            }),
            wavenet: None,
            packed_wavenet: None,
            linear_opt: None,
            convnet_opt: None,
            lstm_opt: Some(super::LstmOptState {
                v_initial_hidden: vec![0.01],
                v_initial_cell: vec![0.02],
                ..Default::default()
            }),
            wavenet_opt: None,
            best_linear: None,
            best_convnet: None,
            best_lstm: None,
            best_wavenet: None,
            best_esr: Some(0.3),
            stale_evals: Some(2),
        };
        let restored: super::TrainingCheckpoint =
            serde_json::from_str(&serde_json::to_string(&checkpoint).unwrap()).unwrap();
        let restored_lstm = restored.lstm.unwrap();
        assert_eq!(restored_lstm.initial_hidden, vec![0.25]);
        assert_eq!(restored_lstm.initial_cell, vec![-0.5]);
        assert_eq!(restored.lstm_opt.unwrap().v_initial_cell, vec![0.02]);
    }

    #[test]
    fn checkpoint_architecture_mismatch_is_rejected() {
        let checkpoint = super::TrainingCheckpoint {
            architecture: "LSTM".to_string(),
            step: 0,
            rng_seed: 0,
            linear: None,
            convnet: None,
            lstm: None,
            wavenet: None,
            packed_wavenet: None,
            linear_opt: None,
            convnet_opt: None,
            lstm_opt: None,
            wavenet_opt: None,
            best_linear: None,
            best_convnet: None,
            best_lstm: None,
            best_wavenet: None,
            best_esr: None,
            stale_evals: None,
        };
        let error = super::require_checkpoint_architecture(&checkpoint, "Linear").unwrap_err();
        assert!(
            error
                .to_string()
                .contains("checkpoint architecture mismatch")
        );
    }

    #[test]
    fn input_gain_uses_decibel_to_linear_conversion() {
        let mut samples = vec![1.0, -0.5];
        super::apply_input_gain(&mut samples, 6.020_6).unwrap();

        assert!((samples[0] - 2.0).abs() < 1.0e-5);
        assert!((samples[1] + 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn signed_delay_matches_reference_alignment() {
        let mut x = vec![0.0, 1.0, 2.0, 3.0];
        let mut y = vec![10.0, 11.0, 12.0, 13.0];
        super::apply_signed_delay(&mut x, &mut y, 1).unwrap();
        assert_eq!(x, vec![0.0, 1.0, 2.0]);
        assert_eq!(y, vec![11.0, 12.0, 13.0]);

        let mut x = vec![0.0, 1.0, 2.0, 3.0];
        let mut y = vec![10.0, 11.0, 12.0, 13.0];
        super::apply_signed_delay(&mut x, &mut y, -1).unwrap();
        assert_eq!(x, vec![1.0, 2.0, 3.0]);
        assert_eq!(y, vec![10.0, 11.0, 12.0]);
    }

    #[test]
    fn a2_latency_analysis_prefers_manual_value_and_finds_correlation() {
        let mut input = vec![0.0_f32; 4096];
        let mut output = vec![0.0_f32; 4096];
        for index in [200, 1200, 3000] {
            input[index] = 0.5;
            output[index + 7] = 0.5;
        }
        let analyzed = super::analyze_a2_latency(&input, &output, None, None);
        assert_eq!(analyzed.recommended, Some(7));
        assert_eq!(
            super::choose_final_latency(&super::A2LatencyCalibration {
                recommended: analyzed.recommended,
                manual: Some(11),
                ..analyzed
            })
            .unwrap(),
            11
        );
    }

    #[test]
    fn a2_data_checks_accept_clean_aligned_signal() {
        let args = Args::parse_from(["trainer", "--output-nam", "test.nam"]);
        let input: Vec<f32> = (0..4096)
            .map(|index| if index % 2 == 0 { 0.1 } else { -0.1 })
            .collect();
        let checks = super::run_a2_data_checks(&input, &input, &args, None, 0);
        assert!(checks.passed);
        assert!(checks.snr_db.is_finite());
        assert!(checks.snr_db > args.a2_min_snr_db);
    }

    #[test]
    fn pre_silence_check_matches_reference_duration() {
        let mut silent = vec![0.0; 5];
        silent.push(0.5);
        assert!(super::has_required_pre_silence(&silent, 10.0));

        let active = vec![0.5; 6];
        assert!(!super::has_required_pre_silence(&active, 10.0));
    }

    #[test]
    fn output_normalization_uses_joint_training_rms() {
        let pair = AudioPair {
            x: vec![0.0, 0.0],
            y: vec![1.0, 1.0],
            sample_rate: 48_000.0,
            detected_input_version: None,
            calibration_gain: None,
            a2_latency: None,
            training_latency: None,
            a2_checks: None,
            output_scale: 1.0,
        };
        let mut split = vec![SplitPair {
            pair,
            train_start: 0,
            train_end: 2,
            val_start: 2,
            val_end: 2,
        }];

        super::normalize_training_outputs(&mut split).unwrap();
        let expected_scale = 10.0_f32.powf(-18.0 / 20.0);
        assert!((split[0].pair.output_scale - expected_scale).abs() < 1.0e-6);
        assert!(
            split[0]
                .pair
                .y
                .iter()
                .all(|sample| (*sample - expected_scale).abs() < 1.0e-6)
        );
    }
}
