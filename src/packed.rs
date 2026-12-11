use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::models::SimpleWaveNetModel;
use super::nam_format::NamFile;

pub(crate) const SLIMMABLE_METHOD: &str = "slice_channels_uniform";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChannelSegment {
    pub(crate) start: usize,
    pub(crate) size: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackedMask {
    pub(crate) input_segments: Vec<ChannelSegment>,
    pub(crate) output_segments: Vec<ChannelSegment>,
    pub(crate) shared_input: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct PackedParameterBank {
    pub(crate) values: Vec<f32>,
    pub(crate) masks: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct PackedWaveNetCheckpoint {
    pub(crate) submodels: Vec<SimpleWaveNetModel>,
    pub(crate) max_values: Vec<f32>,
    #[serde(default)]
    pub(crate) masks: Vec<Vec<f32>>,
}

impl PackedWaveNetCheckpoint {
    pub(crate) fn new(
        submodels: Vec<SimpleWaveNetModel>,
        max_values: Vec<f32>,
        masks: Vec<Vec<f32>>,
    ) -> Result<Self> {
        if submodels.is_empty() || submodels.len() != max_values.len() {
            bail!("packed checkpoint model and width counts must match");
        }
        if max_values.windows(2).any(|pair| pair[0] >= pair[1])
            || max_values.last().copied() != Some(1.0)
        {
            bail!("packed checkpoint widths must be increasing and end at 1.0");
        }
        if masks.iter().any(|mask| mask.is_empty()) {
            bail!("packed checkpoint masks must not be empty");
        }
        Ok(Self {
            submodels,
            max_values,
            masks,
        })
    }

    pub(crate) fn extract_submodel(&self, index: usize) -> Result<SimpleWaveNetModel> {
        self.submodels
            .get(index)
            .cloned()
            .context("packed checkpoint submodel index is out of range")
    }
}

impl PackedParameterBank {
    pub(crate) fn new(values: Vec<f32>, masks: Vec<Vec<f32>>) -> Result<Self> {
        if masks.iter().any(|mask| mask.len() != values.len()) {
            bail!("packed parameter masks must match the parameter size");
        }
        let mut bank = Self { values, masks };
        bank.apply_masks();
        Ok(bank)
    }

    pub(crate) fn apply_masks(&mut self) {
        for mask in &self.masks {
            for (value, &enabled) in self.values.iter_mut().zip(mask) {
                *value *= enabled;
            }
        }
    }

    pub(crate) fn mask_gradient(&self, gradient: &mut [f32]) -> Result<()> {
        if gradient.len() != self.values.len() {
            bail!("packed gradient must match the parameter size");
        }
        for mask in &self.masks {
            for (value, &enabled) in gradient.iter_mut().zip(mask) {
                *value *= enabled;
            }
        }
        Ok(())
    }

    pub(crate) fn sgd_step(&mut self, gradient: &mut [f32], learning_rate: f32) -> Result<()> {
        self.mask_gradient(gradient)?;
        for (value, update) in self.values.iter_mut().zip(gradient.iter()) {
            *value -= learning_rate * *update;
        }
        self.apply_masks();
        Ok(())
    }
}

impl PackedMask {
    pub(crate) fn from_sizes(
        input_sizes: &[usize],
        output_sizes: &[usize],
        shared_input: bool,
    ) -> Result<Self> {
        if input_sizes.is_empty() || output_sizes.is_empty() {
            bail!("packed channel segments must not be empty");
        }
        if !shared_input && input_sizes.len() != output_sizes.len() {
            bail!("packed input/output segment counts must match");
        }
        let segments = |sizes: &[usize]| -> Result<Vec<ChannelSegment>> {
            let mut start = 0;
            let mut result = Vec::with_capacity(sizes.len());
            for &size in sizes {
                if size == 0 {
                    bail!("packed channel segment sizes must be positive");
                }
                result.push(ChannelSegment { start, size });
                start += size;
            }
            Ok(result)
        };
        Ok(Self {
            input_segments: segments(input_sizes)?,
            output_segments: segments(output_sizes)?,
            shared_input,
        })
    }

    pub(crate) fn allows(&self, output: usize, input: usize) -> bool {
        let Some((output_index, _output_segment)) = self
            .output_segments
            .iter()
            .enumerate()
            .find(|(_, segment)| segment.start <= output && output < segment.start + segment.size)
        else {
            return false;
        };
        let input_index = if self.shared_input { 0 } else { output_index };
        let Some(input_segment) = self.input_segments.get(input_index) else {
            return false;
        };
        input_segment.start <= input && input < input_segment.start + input_segment.size
    }

    pub(crate) fn mask(&self, output_channels: usize, input_channels: usize) -> Vec<f32> {
        (0..output_channels)
            .flat_map(|output| {
                (0..input_channels).map(
                    move |input| {
                        if self.allows(output, input) { 1.0 } else { 0.0 }
                    },
                )
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SlimmableSpec {
    pub(crate) allowed_channels: Vec<usize>,
    pub(crate) boosting: bool,
}

impl SlimmableSpec {
    pub(crate) fn from_value(value: &Value) -> Result<Self> {
        let object = value
            .as_object()
            .context("slimmable configuration must be an object")?;
        if object.get("method").and_then(Value::as_str) != Some(SLIMMABLE_METHOD) {
            bail!("slimmable config only supports method `{SLIMMABLE_METHOD}`");
        }
        let kwargs = object
            .get("kwargs")
            .and_then(Value::as_object)
            .context("slimmable configuration is missing kwargs")?;
        let allowed_channels = kwargs
            .get("allowed_channels")
            .and_then(Value::as_array)
            .context("slimmable configuration is missing allowed_channels")?
            .iter()
            .map(|value| {
                value
                    .as_u64()
                    .map(|value| value as usize)
                    .filter(|value| *value > 0)
                    .context("slimmable channel counts must be positive")
            })
            .collect::<Result<Vec<_>>>()?;
        if allowed_channels.is_empty() {
            bail!("slimmable allowed_channels must not be empty");
        }
        if allowed_channels.windows(2).any(|pair| pair[0] >= pair[1]) {
            bail!("slimmable allowed_channels must be strictly increasing");
        }
        Ok(Self {
            allowed_channels,
            boosting: kwargs
                .get("boosting")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })
    }

    pub(crate) fn channels_at(&self, ratio: f32) -> usize {
        let ratio = ratio.clamp(0.0, 1.0);
        let index = ((ratio * self.allowed_channels.len() as f32).floor() as usize)
            .min(self.allowed_channels.len() - 1);
        self.allowed_channels[index]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PackedSubmodel {
    pub(crate) name: String,
    pub(crate) config: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PackedConfig {
    pub(crate) submodels: Vec<PackedSubmodel>,
    pub(crate) container_max_values: Vec<f32>,
}

pub(crate) fn export_slimmable_container(
    submodels: &[(f32, NamFile)],
    sample_rate: f32,
    metadata: Option<Value>,
) -> Result<NamFile> {
    if submodels.is_empty() {
        bail!("SlimmableContainer requires at least one submodel");
    }
    let mut previous_max = 0.0_f32;
    let mut entries = Vec::with_capacity(submodels.len());
    for (index, (max_value, model)) in submodels.iter().enumerate() {
        if !(0.0..=1.0).contains(max_value) || *max_value <= previous_max {
            bail!("SlimmableContainer max_value entries must be increasing in [0, 1]");
        }
        if model.architecture == "SlimmableContainer" {
            bail!("nested SlimmableContainer models are unsupported");
        }
        model
            .validate()
            .with_context(|| format!("invalid SlimmableContainer submodel {index}"))?;
        if (model.sample_rate - sample_rate).abs() > f32::EPSILON {
            bail!("SlimmableContainer submodels must use the container sample rate");
        }
        entries.push(serde_json::json!({
            "max_value": max_value,
            "model": model,
        }));
        previous_max = *max_value;
    }
    if (previous_max - 1.0).abs() > f32::EPSILON {
        bail!("SlimmableContainer must include a submodel with max_value 1.0");
    }
    Ok(NamFile {
        version: super::nam_format::MODEL_VERSION.to_string(),
        architecture: "SlimmableContainer".to_string(),
        config: serde_json::json!({"submodels": entries}),
        weights: Vec::new(),
        sample_rate,
        metadata,
    })
}

impl PackedConfig {
    pub(crate) fn parse(config: &Value) -> Result<Self> {
        let object = config
            .as_object()
            .context("PackedWaveNet config must be an object")?;
        let values = object
            .get("submodels")
            .and_then(Value::as_array)
            .context("PackedWaveNet config is missing submodels")?;
        if values.is_empty() {
            bail!("PackedWaveNet requires at least one submodel");
        }
        let mut submodels = Vec::with_capacity(values.len());
        for (index, value) in values.iter().enumerate() {
            let item = value
                .as_object()
                .context("PackedWaveNet submodel must be an object")?;
            let model_config = item
                .get("config")
                .context("PackedWaveNet submodel is missing config")?;
            let layers = model_config
                .get("layers_configs")
                .or_else(|| model_config.get("layers"))
                .and_then(Value::as_array)
                .context("PackedWaveNet submodel is missing layers_configs")?;
            if layers.is_empty() {
                bail!("PackedWaveNet submodel {index} has no layers");
            }
            if layers.iter().any(|layer| layer.get("slimmable").is_some()) {
                bail!("PackedWaveNet and slimmable WaveNet are mutually exclusive");
            }
            for layer in layers {
                if let Some(packing) = layer.get("packing").and_then(Value::as_object) {
                    let inputs = packing
                        .get("input_channels")
                        .and_then(Value::as_array)
                        .context("packed layer is missing input_channels")?
                        .iter()
                        .map(|value| value.as_u64().unwrap_or(0) as usize)
                        .collect::<Vec<_>>();
                    let outputs = packing
                        .get("channels")
                        .and_then(Value::as_array)
                        .context("packed layer is missing channels")?
                        .iter()
                        .map(|value| value.as_u64().unwrap_or(0) as usize)
                        .collect::<Vec<_>>();
                    let mask = PackedMask::from_sizes(&inputs, &outputs, false)?;
                    let mask_values =
                        mask.mask(outputs.iter().sum::<usize>(), inputs.iter().sum::<usize>());
                    let mut bank =
                        PackedParameterBank::new(vec![0.0; mask_values.len()], vec![mask_values])?;
                    let mut gradient = vec![0.0; bank.values.len()];
                    bank.sgd_step(&mut gradient, 0.0)?;
                }
            }
            submodels.push(PackedSubmodel {
                name: item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("submodel")
                    .to_string(),
                config: model_config.clone(),
            });
        }
        let max_values = match object
            .get("export")
            .and_then(Value::as_object)
            .and_then(|export| export.get("container_max_values"))
        {
            Some(Value::String(value)) if value == "uniform" => (1..=submodels.len())
                .map(|index| index as f32 / submodels.len() as f32)
                .collect(),
            Some(Value::Array(values)) => values
                .iter()
                .map(|value| {
                    value
                        .as_f64()
                        .map(|value| value as f32)
                        .context("container max values must be numbers")
                })
                .collect::<Result<Vec<_>>>()?,
            _ => (1..=submodels.len())
                .map(|index| index as f32 / submodels.len() as f32)
                .collect(),
        };
        if max_values.len() != submodels.len()
            || max_values.iter().any(|value| !(0.0..=1.0).contains(value))
            || max_values.windows(2).any(|pair| pair[0] >= pair[1])
        {
            bail!("container max values must be increasing values in [0, 1]");
        }
        Ok(Self {
            submodels,
            container_max_values: max_values,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_mask_is_block_diagonal() {
        let mask = PackedMask::from_sizes(&[1, 2], &[2, 1], false).unwrap();
        assert_eq!(
            mask.mask(3, 3),
            vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
        );
    }

    #[test]
    fn packed_parameter_updates_preserve_masked_values() {
        let mut bank =
            PackedParameterBank::new(vec![1.0, 2.0, 3.0], vec![vec![1.0, 0.0, 1.0]]).unwrap();
        let mut gradient = vec![1.0, 1.0, 1.0];
        bank.sgd_step(&mut gradient, 0.5).unwrap();
        assert_eq!(bank.values, vec![0.5, 0.0, 2.5]);
        assert_eq!(gradient, vec![1.0, 0.0, 1.0]);
    }

    #[test]
    fn slimmable_ratio_matches_reference_indexing() {
        let spec = SlimmableSpec::from_value(&serde_json::json!({
            "method": "slice_channels_uniform",
            "kwargs": {"allowed_channels": [3, 12]}
        }))
        .unwrap();
        assert_eq!(spec.channels_at(0.0), 3);
        assert_eq!(spec.channels_at(0.49), 3);
        assert_eq!(spec.channels_at(0.5), 12);
        assert_eq!(spec.channels_at(1.0), 12);
    }

    #[test]
    fn packed_config_parses_submodels_and_export_values() {
        let config = PackedConfig::parse(&serde_json::json!({
            "submodels": [
                {"name": "small", "config": {"layers_configs": [{}]}},
                {"name": "large", "config": {"layers_configs": [{}]}}
            ],
            "export": {"container_max_values": [0.4, 1.0]}
        }))
        .unwrap();
        assert_eq!(config.submodels[0].name, "small");
        assert_eq!(config.container_max_values, vec![0.4, 1.0]);
    }

    #[test]
    fn exports_a_slimmable_container_from_fixed_width_models() {
        let model = NamFile {
            version: crate::nam_format::MODEL_VERSION.to_string(),
            architecture: "Linear".to_string(),
            config: serde_json::json!({"receptive_field": 1, "bias": false}),
            weights: vec![1.0],
            sample_rate: 48_000.0,
            metadata: None,
        };
        let container =
            export_slimmable_container(&[(0.5, model.clone()), (1.0, model)], 48_000.0, None)
                .unwrap();
        assert_eq!(container.architecture, "SlimmableContainer");
        assert_eq!(container.config["submodels"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn packed_checkpoint_round_trips_and_extracts_widths() {
        let model = SimpleWaveNetModel {
            dilations: vec![1],
            filter_w: vec![1.0],
            filter_now_w: vec![0.0],
            gate_w: vec![1.0],
            gate_now_w: vec![0.0],
            res_w: vec![1.0],
            skip_w: vec![1.0],
            head_scale: 1.0,
            head_w: 1.0,
            head_b: 0.0,
            channelized: None,
        };
        let checkpoint = PackedWaveNetCheckpoint::new(
            vec![model.clone(), model],
            vec![0.5, 1.0],
            vec![vec![1.0]],
        )
        .unwrap();
        let restored: PackedWaveNetCheckpoint =
            serde_json::from_str(&serde_json::to_string(&checkpoint).unwrap()).unwrap();
        assert_eq!(restored.max_values, vec![0.5, 1.0]);
        assert_eq!(restored.extract_submodel(1).unwrap().head_w, 1.0);
    }
}
