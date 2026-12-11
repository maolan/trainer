use anyhow::{Context, Result, bail};
use std::fs;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::{CODEC_TYPE_NULL, DecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

pub(crate) fn read_wav_mono(path: &Path) -> Result<(Vec<f32>, f32)> {
    let file =
        fs::File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let probed = symphonia::default::get_probe()
        .format(
            &hint,
            mss,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .with_context(|| format!("failed to probe audio format for {}", path.display()))?;
    let mut format = probed.format;

    let track = format
        .tracks()
        .iter()
        .find(|t| t.codec_params.codec != CODEC_TYPE_NULL)
        .or_else(|| format.tracks().first())
        .ok_or_else(|| anyhow::anyhow!("no usable audio track in {}", path.display()))?;

    let channels = track.codec_params.channels.map(|c| c.count()).unwrap_or(1);
    if channels != 1 {
        bail!(
            "{} must be mono; found {} channels",
            path.display(),
            channels
        );
    }
    let sample_rate = track
        .codec_params
        .sample_rate
        .ok_or_else(|| anyhow::anyhow!("{} has no sample-rate metadata", path.display()))?
        as f32;
    let track_id = track.id;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .with_context(|| format!("failed to create decoder for {}", path.display()))?;

    let mut sample_buf = None;
    let mut samples = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(SymphoniaError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                break;
            }
            Err(e) => {
                return Err(anyhow::anyhow!("read error for {}: {}", path.display(), e));
            }
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = decoder
            .decode(&packet)
            .with_context(|| format!("decode error for {}", path.display()))?;

        if sample_buf.is_none() {
            let spec = *decoded.spec();
            sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        }
        let buf = sample_buf.as_mut().unwrap();
        buf.copy_interleaved_ref(decoded);
        samples.extend_from_slice(buf.samples());
    }

    validate_decoded_audio(path, &samples, sample_rate)?;
    Ok((samples, sample_rate))
}

pub(crate) fn validate_decoded_audio(path: &Path, samples: &[f32], sample_rate: f32) -> Result<()> {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        bail!("{} has invalid sample rate {}", path.display(), sample_rate);
    }
    if samples.is_empty() {
        bail!("no samples decoded from {}", path.display());
    }
    if samples.iter().any(|sample| !sample.is_finite()) {
        bail!("{} contains non-finite audio samples", path.display());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_decoded_audio;

    #[test]
    fn decoded_audio_validation_rejects_invalid_data() {
        let path = std::path::Path::new("fixture.wav");
        assert!(validate_decoded_audio(path, &[], 48_000.0).is_err());
        assert!(validate_decoded_audio(path, &[0.0], 0.0).is_err());
        assert!(validate_decoded_audio(path, &[f32::NAN], 48_000.0).is_err());
        validate_decoded_audio(path, &[0.0, -0.5, 0.5], 48_000.0).unwrap();
    }
}
