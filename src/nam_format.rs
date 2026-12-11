use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

/// Version of the model-file format used by the reference NAM implementation.
pub const MODEL_VERSION: &str = "0.7.0";
const SUPPORTED_MODEL_VERSIONS: &[&str] = &["0.5.4", MODEL_VERSION];

/// The portable JSON representation of a NAM model.
///
/// The fields intentionally mirror the reference format instead of exposing
/// architecture-specific Rust types. This keeps serialization independent from
/// the trainer implementation and allows the same reader to validate models
/// produced by other NAM-compatible trainers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NamFile {
    pub version: String,
    pub architecture: String,
    pub config: Value,
    pub weights: Vec<f32>,
    pub sample_rate: f32,
    #[serde(default)]
    pub metadata: Option<Value>,
}

impl NamFile {
    pub fn validate(&self) -> Result<()> {
        if self.version.trim().is_empty() {
            bail!("NAM model version must not be empty");
        }
        if !SUPPORTED_MODEL_VERSIONS.contains(&self.version.as_str()) {
            bail!(
                "unsupported NAM model version {}, supported versions are {}",
                self.version,
                SUPPORTED_MODEL_VERSIONS.join(", ")
            );
        }
        if self.architecture.trim().is_empty() {
            bail!("NAM model architecture must not be empty");
        }
        if !self.sample_rate.is_finite() || self.sample_rate <= 0.0 {
            bail!("NAM model sample rate must be finite and positive");
        }
        if self.weights.iter().any(|weight| !weight.is_finite()) {
            bail!("NAM model weights must all be finite");
        }
        Ok(())
    }
}

pub fn read(path: impl AsRef<Path>) -> Result<NamFile> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read NAM model {}", path.display()))?;
    let model: NamFile = serde_json::from_str(&text)
        .with_context(|| format!("invalid NAM model JSON {}", path.display()))?;
    model.validate()?;
    Ok(model)
}

pub fn write(path: impl AsRef<Path>, model: &NamFile) -> Result<()> {
    model.validate()?;
    let path = path.as_ref();
    let text = serde_json::to_string_pretty(model).context("failed to serialize NAM model")?;
    std::fs::write(path, text)
        .with_context(|| format!("failed to write NAM model {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_a_model() {
        let model = NamFile {
            version: MODEL_VERSION.to_string(),
            architecture: "Linear".to_string(),
            config: serde_json::json!({"receptive_field": 2, "bias": true}),
            weights: vec![0.25, -0.5, 0.1],
            sample_rate: 48_000.0,
            metadata: Some(serde_json::json!({"name": "fixture"})),
        };

        let text = serde_json::to_string(&model).unwrap();
        let decoded: NamFile = serde_json::from_str(&text).unwrap();
        assert_eq!(decoded, model);
        decoded.validate().unwrap();
    }

    #[test]
    fn accepts_models_without_metadata() {
        let model: NamFile = serde_json::from_str(
            r#"{
                "version": "0.7.0",
                "architecture": "Linear",
                "config": {},
                "weights": [],
                "sample_rate": 48000.0
            }"#,
        )
        .unwrap();

        assert_eq!(model.metadata, None);
        model.validate().unwrap();
    }

    #[test]
    fn reads_reference_style_fixture() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_linear.nam");
        let model = read(path).unwrap();

        assert_eq!(model.version, MODEL_VERSION);
        assert_eq!(model.architecture, "Linear");
        assert_eq!(model.sample_rate, 48_000.0);
        assert_eq!(model.weights, vec![1.0, -0.5, 0.25]);
        assert!(model.metadata.is_some());
    }

    #[test]
    fn reads_legacy_reference_linear_fixture() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_linear_legacy.nam");
        let model = read(path).unwrap();

        assert_eq!(model.version, "0.5.4");
        assert_eq!(model.architecture, "Linear");
        assert_eq!(model.weights, vec![1.0]);
    }

    #[test]
    fn reads_reference_wavenet_fixture() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/reference_wavenet_minimal.nam");
        let model = read(path).unwrap();

        assert_eq!(model.version, MODEL_VERSION);
        assert_eq!(model.architecture, "WaveNet");
        assert_eq!(model.weights.len(), 9);
        assert_eq!(
            model.config["layers"][0]["dilations"],
            serde_json::json!([1])
        );
        assert_eq!(model.metadata.as_ref().unwrap()["gain"], 0.0);
    }

    #[test]
    fn rejects_non_finite_weights() {
        let model = NamFile {
            version: MODEL_VERSION.to_string(),
            architecture: "Linear".to_string(),
            config: Value::Null,
            weights: vec![f32::NAN],
            sample_rate: 48_000.0,
            metadata: None,
        };

        assert!(model.validate().is_err());
    }

    #[test]
    fn rejects_unsupported_versions() {
        let model = NamFile {
            version: "0.8.0".to_string(),
            architecture: "Linear".to_string(),
            config: Value::Null,
            weights: vec![],
            sample_rate: 48_000.0,
            metadata: None,
        };

        let error = model.validate().unwrap_err();
        assert!(error.to_string().contains("unsupported NAM model version"));
    }

    #[test]
    fn writes_and_reads_a_model_file() {
        let model = NamFile {
            version: MODEL_VERSION.to_string(),
            architecture: "Linear".to_string(),
            config: serde_json::json!({"receptive_field": 1, "bias": false}),
            weights: vec![0.75],
            sample_rate: 48_000.0,
            metadata: None,
        };
        let path = std::env::temp_dir().join(format!(
            "maolan-trainer-nam-format-{}.nam",
            std::process::id()
        ));

        write(&path, &model).unwrap();
        let decoded = read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(decoded, model);
    }
}
