use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearFirModel {
    pub(crate) weights: Vec<f32>,
    pub(crate) bias: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleConvNetModel {
    pub(crate) blocks: Vec<ConvBlock>,
    #[serde(default)]
    pub(crate) dilations: Vec<usize>,
    pub(crate) head_w: Vec<f32>,
    pub(crate) head_b: f32,
    pub(crate) tanh: bool,
    pub(crate) channels: usize,
    pub(crate) groups: usize,
    pub(crate) batchnorm: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConvBlock {
    pub(crate) w: Vec<f32>,
    pub(crate) b: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleLstmModel {
    pub(crate) w_ih: Vec<f32>,
    pub(crate) w_hh: Vec<f32>,
    pub(crate) b_ih: Vec<f32>,
    pub(crate) b_hh: Vec<f32>,
    #[serde(default)]
    pub(crate) initial_hidden: Vec<f32>,
    #[serde(default)]
    pub(crate) initial_cell: Vec<f32>,
    pub(crate) head_w: Vec<f32>,
    pub(crate) head_b: f32,
}

pub(crate) struct LstmTraceStep {
    pub(crate) x: Vec<f32>,
    pub(crate) h_prev: Vec<f32>,
    pub(crate) c_prev: Vec<f32>,
    pub(crate) i: Vec<f32>,
    pub(crate) f: Vec<f32>,
    pub(crate) g: Vec<f32>,
    pub(crate) o: Vec<f32>,
    pub(crate) c: Vec<f32>,
    pub(crate) h: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimpleWaveNetModel {
    pub(crate) dilations: Vec<usize>,
    pub(crate) filter_w: Vec<f32>,
    #[serde(default)]
    pub(crate) filter_now_w: Vec<f32>,
    pub(crate) gate_w: Vec<f32>,
    #[serde(default)]
    pub(crate) gate_now_w: Vec<f32>,
    pub(crate) res_w: Vec<f32>,
    pub(crate) skip_w: Vec<f32>,
    #[serde(default = "default_head_scale")]
    pub(crate) head_scale: f32,
    pub(crate) head_w: f32,
    pub(crate) head_b: f32,
    #[serde(default)]
    pub(crate) channelized: Option<WaveNetStack>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WaveNetStack {
    pub(crate) arrays: Vec<WaveNetLayerArray>,
    pub(crate) head_scale: f32,
    pub(crate) head_w: Vec<f32>,
    pub(crate) head_b: Vec<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WaveNetLayerArray {
    pub(crate) input_channels: usize,
    pub(crate) condition_channels: usize,
    pub(crate) channels: usize,
    pub(crate) blocks: Vec<WaveNetBlock>,
    pub(crate) rechannel_w: Vec<f32>,
    pub(crate) head_w: Vec<f32>,
    pub(crate) head_b: Vec<f32>,
    pub(crate) head_kernel_size: usize,
    pub(crate) head_dilation: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct WaveNetBlock {
    pub(crate) kernel_size: usize,
    pub(crate) dilation: usize,
    pub(crate) gated: bool,
    pub(crate) activation: String,
    pub(crate) conv_w: Vec<f32>,
    pub(crate) conv_b: Vec<f32>,
    pub(crate) mixer_w: Vec<f32>,
    pub(crate) layer_w: Vec<f32>,
    pub(crate) layer_b: Vec<f32>,
    pub(crate) head_w: Vec<f32>,
    pub(crate) head_b: Vec<f32>,
}

fn default_head_scale() -> f32 {
    1.0
}
