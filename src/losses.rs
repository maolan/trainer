use super::LossKind;

#[derive(Debug, Clone, Copy)]
pub(crate) struct LossConfig {
    pub(crate) kind: LossKind,
    pub(crate) mask_first: usize,
    pub(crate) pre_emph_weight: f32,
    pub(crate) pre_emph_coef: f32,
    pub(crate) dc_weight: f32,
    pub(crate) fit_mrstft: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct WeightedLossConfig {
    pub(crate) mse_weight: f32,
    pub(crate) esr_weight: f32,
    pub(crate) mrstft_weight: f32,
    pub(crate) dc_weight: f32,
}

pub fn apply_pre_emphasis(signal: &[f32], coefficient: f32) -> Vec<f32> {
    let mut filtered = Vec::with_capacity(signal.len());
    for (index, &sample) in signal.iter().enumerate() {
        let previous = if index == 0 { 0.0 } else { signal[index - 1] };
        filtered.push(sample - coefficient * previous);
    }
    filtered
}

pub fn dc_loss_and_grad(prediction: &[f32], target: &[f32]) -> (f32, Vec<f32>) {
    if prediction.is_empty() || prediction.len() != target.len() {
        return (0.0, vec![0.0; prediction.len()]);
    }
    let inv_len = 1.0 / prediction.len() as f32;
    let prediction_mean = prediction.iter().sum::<f32>() * inv_len;
    let target_mean = target.iter().sum::<f32>() * inv_len;
    let difference = prediction_mean - target_mean;
    (
        difference * difference,
        vec![2.0 * difference * inv_len; prediction.len()],
    )
}

pub fn multi_resolution_stft_loss(prediction: &[f32], target: &[f32]) -> (f32, Vec<f32>) {
    if prediction.is_empty() || prediction.len() != target.len() {
        return (0.0, vec![0.0; prediction.len()]);
    }
    let value = multi_resolution_stft_value(prediction, target);
    if value <= 1.0e-7 {
        return (0.0, vec![0.0; prediction.len()]);
    }
    let epsilon = 1.0e-4_f32;
    let mut gradient = vec![0.0; prediction.len()];
    for index in 0..prediction.len() {
        let mut plus = prediction.to_vec();
        let mut minus = prediction.to_vec();
        plus[index] += epsilon;
        minus[index] -= epsilon;
        gradient[index] = (multi_resolution_stft_value(&plus, target)
            - multi_resolution_stft_value(&minus, target))
            / (2.0 * epsilon);
    }
    (value, gradient)
}

pub fn weighted_loss_and_grad(
    prediction: &[f32],
    target: &[f32],
    config: WeightedLossConfig,
) -> (f32, Vec<f32>) {
    if prediction.len() != target.len() {
        return (0.0, vec![0.0; prediction.len()]);
    }
    let error = prediction
        .iter()
        .zip(target)
        .map(|(prediction, target)| prediction - target)
        .collect::<Vec<_>>();
    let inv_len = 1.0 / prediction.len().max(1) as f32;
    let mse = error.iter().map(|value| value * value).sum::<f32>() * inv_len;
    let mse_gradient = error.iter().map(|value| 2.0 * value * inv_len);
    let denominator = target
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .max(1.0e-4);
    let esr = error.iter().map(|value| value * value).sum::<f32>() / denominator;
    let esr_gradient = error.iter().map(|value| 2.0 * value / denominator);
    let mse_gradient = mse_gradient.collect::<Vec<_>>();
    let esr_gradient = esr_gradient.collect::<Vec<_>>();
    let (mrstft, mrstft_gradient) = multi_resolution_stft_loss(prediction, target);
    let (dc, dc_gradient) = dc_loss_and_grad(prediction, target);
    let mut gradient = vec![0.0; prediction.len()];
    for (index, value) in gradient.iter_mut().enumerate() {
        *value = config.mse_weight * mse_gradient[index]
            + config.esr_weight * esr_gradient[index]
            + config.mrstft_weight * mrstft_gradient[index]
            + config.dc_weight * dc_gradient[index];
    }
    (
        config.mse_weight * mse
            + config.esr_weight * esr
            + config.mrstft_weight * mrstft
            + config.dc_weight * dc,
        gradient,
    )
}

pub(crate) fn loss_value_and_grad(
    config: LossConfig,
    y: f32,
    yhat: f32,
    y_prev: f32,
    yhat_prev: f32,
    n: usize,
) -> (f32, f32) {
    let e = yhat - y;
    if n < config.mask_first {
        return (0.0, 0.0);
    }
    if config.pre_emph_weight == 0.0 && !config.fit_mrstft && config.dc_weight == 0.0 {
        let (mse_weight, esr_weight) = match config.kind {
            LossKind::Mse => (1.0, 0.0),
            LossKind::Esr => (0.0, 1.0),
        };
        let (_, gradient) = weighted_loss_and_grad(
            &[yhat],
            &[y],
            WeightedLossConfig {
                mse_weight,
                esr_weight,
                mrstft_weight: 0.0,
                dc_weight: 0.0,
            },
        );
        return (yhat - y, gradient[0]);
    }
    let mut loss_e = e;
    let mut grad_scale = 1.0_f32;
    if config.pre_emph_weight > 0.0 {
        let predicted = apply_pre_emphasis(&[yhat_prev, yhat], config.pre_emph_coef)[1];
        let expected = apply_pre_emphasis(&[y_prev, y], config.pre_emph_coef)[1];
        let eph = predicted - expected;
        loss_e += config.pre_emph_weight * eph;
        grad_scale += config.pre_emph_weight;
    }
    if config.fit_mrstft {
        let hf_err = (yhat - yhat_prev) - (y - y_prev);
        loss_e += 2.0e-4 * hf_err;
        grad_scale += 2.0e-4;
    }
    let dc_gradient = dc_loss_and_grad(&[yhat], &[y]).1[0];
    let gradient =
        grad_scale * loss_grad_scalar(config.kind, y, loss_e) + config.dc_weight * dc_gradient;
    (loss_e, gradient)
}

fn loss_grad_scalar(loss: LossKind, y: f32, error: f32) -> f32 {
    match loss {
        LossKind::Mse => 2.0 * error,
        LossKind::Esr => {
            let denominator = (y * y).max(1.0e-4);
            2.0 * error / denominator
        }
    }
}

pub(crate) fn mrstft_frame_loss(x: &[f32], y: &[f32], n: usize) -> f32 {
    if n >= x.len() || n >= y.len() {
        return 0.0;
    }
    let start = n.saturating_sub(255);
    multi_resolution_stft_loss(&x[start..=n], &y[start..=n]).0
}

fn multi_resolution_stft_value(x: &[f32], y: &[f32]) -> f32 {
    let windows = [64usize, 128, 256];
    let mut accumulation = 0.0_f32;
    let mut count = 0usize;
    for &window in &windows {
        if x.len() < window || y.len() < window {
            continue;
        }
        let input_spectrum = stft_magnitude_bins(&x[x.len() - window..], 16);
        let target_spectrum = stft_magnitude_bins(&y[y.len() - window..], 16);
        let mut l1 = 0.0_f32;
        let mut target_l1 = 0.0_f32;
        let mut squared_difference = 0.0_f32;
        let mut target_squared = 0.0_f32;
        let mut log_l1 = 0.0_f32;
        for i in 0..input_spectrum.len().min(target_spectrum.len()) {
            let difference = input_spectrum[i] - target_spectrum[i];
            l1 += difference.abs();
            target_l1 += target_spectrum[i].abs();
            squared_difference += difference * difference;
            target_squared += target_spectrum[i] * target_spectrum[i];
            log_l1 +=
                ((input_spectrum[i] + 1.0e-6).ln() - (target_spectrum[i] + 1.0e-6).ln()).abs();
        }
        let spectral_convergence = squared_difference.sqrt() / target_squared.sqrt().max(1.0e-6);
        let magnitude = l1 / target_l1.max(1.0e-6);
        let log_magnitude = log_l1 / input_spectrum.len().max(1) as f32;
        accumulation += (spectral_convergence + magnitude + log_magnitude) / 3.0;
        count += 1;
    }
    if count == 0 {
        0.0
    } else {
        accumulation / count as f32
    }
}

fn stft_magnitude_bins(frame: &[f32], bins: usize) -> Vec<f32> {
    let length = frame.len().max(1);
    let windowed: Vec<f32> = frame
        .iter()
        .enumerate()
        .map(|(index, &sample)| {
            let window = 0.5_f32
                - 0.5_f32
                    * (2.0 * std::f32::consts::PI * index as f32 / (length - 1).max(1) as f32)
                        .cos();
            sample * window
        })
        .collect();
    let mut output = vec![0.0_f32; bins];
    for (bin, magnitude) in output.iter_mut().enumerate() {
        let mut real = 0.0_f32;
        let mut imaginary = 0.0_f32;
        for (index, &sample) in windowed.iter().enumerate() {
            let angle = 2.0 * std::f32::consts::PI * bin as f32 * index as f32 / length as f32;
            real += sample * angle.cos();
            imaginary -= sample * angle.sin();
        }
        *magnitude = (real * real + imaginary * imaginary).sqrt();
    }
    output
}

#[cfg(test)]
mod tests {
    use super::{
        WeightedLossConfig, dc_loss_and_grad, multi_resolution_stft_loss, weighted_loss_and_grad,
    };

    #[test]
    fn dc_loss_matches_mean_error_gradient() {
        let (loss, gradient) = dc_loss_and_grad(&[1.0, 3.0], &[0.0, 0.0]);
        assert!((loss - 4.0).abs() < 1.0e-6);
        assert_eq!(gradient, vec![2.0, 2.0]);
    }

    #[test]
    fn multi_resolution_stft_is_zero_for_identical_signals() {
        let signal = (0..256)
            .map(|index| (index as f32 * 0.07).sin())
            .collect::<Vec<_>>();
        let (loss, gradient) = multi_resolution_stft_loss(&signal, &signal);
        assert!(loss.abs() < 1.0e-6);
        assert!(gradient.iter().all(|value| value.abs() < 1.0e-4));
    }

    #[test]
    fn weighted_loss_composes_terms() {
        let (loss, gradient) = weighted_loss_and_grad(
            &[1.0, 2.0],
            &[0.0, 0.0],
            WeightedLossConfig {
                mse_weight: 1.0,
                esr_weight: 0.0,
                mrstft_weight: 0.0,
                dc_weight: 0.5,
            },
        );
        assert!((loss - 3.625).abs() < 1.0e-6);
        assert!((gradient[0] - 1.75).abs() < 1.0e-5);
        assert!((gradient[1] - 2.75).abs() < 1.0e-5);
    }
}
