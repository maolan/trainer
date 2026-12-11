#[derive(Clone, Copy)]
pub(crate) struct AdamConfig {
    pub(crate) beta1: f32,
    pub(crate) beta2: f32,
    pub(crate) epsilon: f32,
}

pub(crate) const ADAM_CONFIG: AdamConfig = AdamConfig {
    beta1: 0.9,
    beta2: 0.999,
    epsilon: 1.0e-8,
};

pub(crate) fn clip(gradient: f32, max_abs: f32) -> f32 {
    if max_abs > 0.0 {
        gradient.clamp(-max_abs, max_abs)
    } else {
        gradient
    }
}

pub(crate) fn adam_update_scalar(
    parameter: &mut f32,
    gradient: f32,
    first_moment: &mut f32,
    second_moment: &mut f32,
    learning_rate: f32,
    step: usize,
    config: AdamConfig,
) {
    *first_moment = config.beta1 * *first_moment + (1.0 - config.beta1) * gradient;
    *second_moment = config.beta2 * *second_moment + (1.0 - config.beta2) * gradient * gradient;
    let step = step.max(1) as f32;
    let first_corrected = *first_moment / (1.0 - config.beta1.powf(step));
    let second_corrected = *second_moment / (1.0 - config.beta2.powf(step));
    *parameter -= learning_rate * first_corrected / (second_corrected.sqrt() + config.epsilon);
}

pub(crate) fn sgd_momentum_update(
    parameter: &mut f32,
    velocity: &mut f32,
    gradient: f32,
    learning_rate: f32,
    momentum: f32,
) {
    *velocity = momentum * *velocity + gradient;
    *parameter -= learning_rate * *velocity;
}

#[cfg(test)]
mod tests {
    use super::{ADAM_CONFIG, adam_update_scalar, clip, sgd_momentum_update};

    #[test]
    fn clipping_is_symmetric_and_disabled_at_zero() {
        assert_eq!(clip(2.0, 1.0), 1.0);
        assert_eq!(clip(-2.0, 1.0), -1.0);
        assert_eq!(clip(2.0, 0.0), 2.0);
    }

    #[test]
    fn adam_first_step_uses_bias_correction() {
        let mut parameter = 1.0;
        let mut first = 0.0;
        let mut second = 0.0;
        adam_update_scalar(
            &mut parameter,
            2.0,
            &mut first,
            &mut second,
            0.1,
            1,
            ADAM_CONFIG,
        );
        assert!((parameter - 0.9).abs() < 1.0e-6);
        assert!((first - 0.2).abs() < 1.0e-6);
        assert!((second - 0.004).abs() < 1.0e-6);
    }

    #[test]
    fn sgd_momentum_uses_gradient_then_velocity_update_order() {
        let mut parameter = 1.0;
        let mut velocity = 0.0;
        sgd_momentum_update(&mut parameter, &mut velocity, 2.0, 0.1, 0.9);
        assert!((velocity - 2.0).abs() < 1.0e-6);
        assert!((parameter - 0.8).abs() < 1.0e-6);
        sgd_momentum_update(&mut parameter, &mut velocity, 1.0, 0.1, 0.9);
        assert!((velocity - 2.8).abs() < 1.0e-6);
        assert!((parameter - 0.52).abs() < 1.0e-6);
    }
}
