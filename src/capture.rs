use super::*;

#[derive(clap::Args, Debug)]
pub(crate) struct Capture {
    /// OSS recording device (use --output-wav for the captured return).
    #[arg(long,requires_all=["output_device","input_channel","output_channel","input_wav","output_wav"])]
    input_device: Option<String>,
    /// OSS device used to play the dry sweep.
    #[arg(long, requires = "input_device")]
    output_device: Option<String>,
    /// Physical channel number, starting at one.
    #[arg(long,requires="input_device",value_parser=clap::value_parser!(u16).range(1..))]
    input_channel: Option<u16>,
    /// Physical channel number, starting at one.
    #[arg(long,requires="input_device",value_parser=clap::value_parser!(u16).range(1..))]
    output_channel: Option<u16>,
    /// OSS period to match against the saved Maolan calibration.
    #[arg(long,default_value_t=256,value_parser=clap::value_parser!(u16).range(1..=8192))]
    period_frames: u16,
    /// Override ~/.config/maolan/daw/config.toml.
    #[arg(long, requires = "input_device")]
    maolan_config: Option<PathBuf>,
}

impl Capture {
    pub(super) fn run(&self, args: &Args) -> Result<Option<serde_json::Value>> {
        if self.input_device.is_none() {
            return Ok(None);
        }
        #[cfg(target_os = "freebsd")]
        return self.record(args).map(Some);
        #[cfg(not(target_os = "freebsd"))]
        {
            let _ = args;
            bail!("hardware capture requires FreeBSD OSS");
        }
    }
}

#[cfg(target_os = "freebsd")]
impl Capture {
    fn record(&self, args: &Args) -> Result<serde_json::Value> {
        use std::io::{Read, Write};
        use std::os::fd::AsRawFd;
        use std::os::unix::fs::OpenOptionsExt;
        unsafe extern "C" {
            fn trainer_configure(fd: i32, rate: i32, period: i32, input: i32) -> i32;
        }
        #[derive(Deserialize)]
        struct Config {
            oss_calibrations: Vec<Record>,
        }
        #[derive(Deserialize)]
        struct Record {
            input_device_id: String,
            output_device_id: String,
            period_frames: u16,
            sample_rate_hz: u32,
            bits: u16,
            nperiods: u16,
            exclusive: bool,
            sync_mode: bool,
            input_latency_frames: usize,
            output_latency_frames: usize,
        }
        let input = self.input_device.as_deref().unwrap();
        let output = self.output_device.as_deref().unwrap();
        let (sweep, rate) = read_wav_mono(args.input_wav.as_ref().unwrap())?;
        validate_simplified_sample_rate(rate, args.a2_mode)?;
        let path = self
            .maolan_config
            .clone()
            .or_else(|| {
                std::env::var_os("HOME")
                    .map(|p| PathBuf::from(p).join(".config/maolan/daw/config.toml"))
            })
            .context("missing Maolan config path")?;
        let config: Config = toml::from_str(
            &fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?,
        )?;
        let record = config
            .oss_calibrations
            .iter()
            .find(|r| {
                r.input_device_id == input
                    && r.output_device_id == output
                    && r.period_frames == self.period_frames
                    && r.sample_rate_hz == rate as u32
                    && r.bits == 32
                    && r.nperiods == 2
                    && !r.sync_mode
                    && r.exclusive
            })
            .context(
                "no matching exclusive async 32-bit, two-period OSS calibration in Maolan config",
            )?;
        let delay = record
            .input_latency_frames
            .checked_add(record.output_latency_frames)
            .context("invalid calibration")?;
        anyhow::ensure!(delay < sweep.len(), "calibration exceeds sweep length");
        anyhow::ensure!(
            args.user_latency.unwrap_or(0) == 0 && !args.a2_mode,
            "capture already applies calibrated latency; use WAV-pair mode for additional alignment"
        );
        let dest = args.output_wav.as_ref().unwrap();
        anyhow::ensure!(
            !dest.try_exists()?,
            "capture destination {} already exists",
            dest.display()
        );
        let temporary = tempfile::NamedTempFile::new_in(
            dest.parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )?;
        let file = temporary.as_file();
        let period = usize::from(self.period_frames);
        let open = |name: &str, read: bool| -> Result<_> {
            let f = fs::OpenOptions::new()
                .read(read)
                .write(!read)
                .custom_flags(libc::O_EXCL)
                .open(name)
                .with_context(|| format!("opening {name}"))?;
            // The descriptor is live throughout configuration; the C shim owns no buffers.
            let channels = unsafe {
                trainer_configure(f.as_raw_fd(), rate as i32, period as i32, i32::from(read))
            };
            if channels < 1 {
                return Err(std::io::Error::last_os_error())
                    .with_context(|| format!("configuring {name} for {period} frames"));
            }
            Ok((f, channels as usize))
        };
        let (mut rec, nin) = open(input, true)?;
        let (mut play, nout) = open(output, false)?;
        let ic = usize::from(self.input_channel.unwrap()) - 1;
        let oc = usize::from(self.output_channel.unwrap()) - 1;
        anyhow::ensure!(
            ic < nin && oc < nout,
            "selected channel exceeds negotiated OSS channels"
        );
        let mut tx = vec![0i32; period * nout];
        let mut rx = vec![0i32; period * nin];
        eprintln!(
            "Capturing {} frames, applying {} input + {} output latency frames",
            sweep.len(),
            record.input_latency_frames,
            record.output_latency_frames
        );
        // In async mode the two endpoints start independently. T3K v3
        // includes two timing pulses that resolve their residual start offset.
        let version = detect_known_input_version(args.input_wav.as_ref().unwrap())?;
        let check_blips = version.contains("v3.0.0");
        let margin = if check_blips { 2048 } else { 0 };
        let total = sweep.len() + delay + margin;
        let mut recorded = Vec::with_capacity(total + period);
        for base in (0..total).step_by(period) {
            for (i, frame) in tx.chunks_exact_mut(nout).enumerate() {
                frame[oc] = (sweep.get(base + i).copied().unwrap_or(0.) * 2147483648.) as i32;
            }
            play.write_all(bytemuck::cast_slice(&tx))?;
            rec.read_exact(bytemuck::cast_slice_mut(&mut rx))?;
            recorded.extend(rx.chunks_exact(nin).map(|frame| frame[ic]));
        }
        drop(play);
        drop(rec);
        let start = if check_blips {
            v3_capture_start(&recorded, delay, margin)?
        } else {
            delay
        };
        let aligned = &recorded[start..start + sweep.len()];
        let peak = aligned
            .iter()
            .map(|sample| sample.unsigned_abs())
            .max()
            .unwrap_or(0);
        anyhow::ensure!(peak > 0, "selected return channel was silent");
        let mut wav = hound::WavWriter::new(
            std::io::BufWriter::new(file),
            hound::WavSpec {
                channels: 1,
                sample_rate: rate as u32,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Int,
            },
        )?;
        for &sample in aligned {
            wav.write_sample(sample)?;
        }
        wav.finalize()?;
        temporary.persist_noclobber(dest)?;
        eprintln!(
            "Recorded {} (peak {:.2} dBFS)",
            dest.display(),
            20. * (peak as f64 / 2147483648.).log10()
        );
        Ok(serde_json::json!({
            "input_device":input, "input_channel":ic+1, "output_device":output, "output_channel":oc+1,
            "sample_rate_hz":rate as u32, "period_frames":period, "nperiods":2, "bits":32,
            "exclusive":true, "sync_mode":false,
            "input_latency_frames":record.input_latency_frames, "output_latency_frames":record.output_latency_frames,
            "applied_delay_frames":start
        }))
    }
}

#[cfg(any(target_os = "freebsd", test))]
fn v3_capture_start(recorded: &[i32], calibrated: usize, margin: usize) -> Result<usize> {
    let mut offsets = [0; 2];
    for (offset, pulse) in offsets.iter_mut().zip([504000usize, 552000]) {
        let start = pulse + calibrated.saturating_sub(margin);
        let end = pulse + calibrated + margin;
        let window = recorded
            .get(start..end)
            .context("capture too short for T3K v3 timing pulses")?;
        let peak = window.iter().map(|s| s.unsigned_abs()).max().unwrap_or(0);
        let noise = recorded[pulse - 6000..pulse - 4000]
            .iter()
            .map(|v| v.unsigned_abs())
            .max()
            .unwrap_or(0);
        anyhow::ensure!(
            peak > noise.saturating_mul(8),
            "T3K v3 return pulse is indistinguishable from background noise"
        );
        let threshold = (peak / 32).max(noise.saturating_mul(2)).max(1 << 20);
        let onset = window
            .iter()
            .position(|s| s.unsigned_abs() > threshold)
            .context("T3K v3 timing pulse missing on selected return")?;
        *offset = (start + onset - pulse).saturating_sub(1);
    }
    anyhow::ensure!(
        offsets[0].abs_diff(offsets[1]) <= 8,
        "T3K v3 pulse offsets disagree: {offsets:?}"
    );
    let start = (offsets[0] + offsets[1]) / 2;
    eprintln!("T3K v3 pulses confirm {start} frames of capture delay (calibrated {calibrated})");
    Ok(start)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn v3_alignment_resolves_early_start_and_rejects_missing_pulses() {
        let mut audio = vec![0; 560000];
        for i in [504000, 552000] {
            audio[i + 319] = 1 << 28;
        }
        assert_eq!(v3_capture_start(&audio, 761, 2048).unwrap(), 318);
        audio[552319] = 0;
        assert!(v3_capture_start(&audio, 761, 2048).is_err());
    }
}
