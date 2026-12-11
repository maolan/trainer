use anyhow::{Result, bail};

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(shape: &[usize]) -> Result<Self> {
        let len = checked_len(shape)?;
        Ok(Self {
            shape: shape.to_vec(),
            data: vec![0.0; len],
        })
    }

    pub fn from_vec(shape: &[usize], data: Vec<f32>) -> Result<Self> {
        let expected = checked_len(shape)?;
        if data.len() != expected {
            bail!(
                "tensor data has length {}, expected {} for shape {:?}",
                data.len(),
                expected,
                shape
            );
        }
        Ok(Self {
            shape: shape.to_vec(),
            data,
        })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn get(&self, indices: &[usize]) -> Result<f32> {
        Ok(self.data[self.offset(indices)?])
    }

    pub fn set(&mut self, indices: &[usize], value: f32) -> Result<()> {
        let offset = self.offset(indices)?;
        self.data[offset] = value;
        Ok(())
    }

    pub fn reshape(mut self, shape: &[usize]) -> Result<Self> {
        if checked_len(shape)? != self.data.len() {
            bail!("cannot reshape {} values to {:?}", self.data.len(), shape);
        }
        self.shape = shape.to_vec();
        Ok(self)
    }

    pub fn slice_axis(&self, axis: usize, start: usize, end: usize) -> Result<Self> {
        if axis >= self.shape.len() || start > end || end > self.shape[axis] {
            bail!("invalid tensor slice axis={axis}, start={start}, end={end}");
        }
        let inner = self.shape[axis + 1..].iter().product::<usize>();
        let outer = self.shape[..axis].iter().product::<usize>();
        let width = (end - start) * inner;
        let mut data = Vec::with_capacity(outer * width);
        for block in 0..outer {
            let base = block * self.shape[axis] * inner + start * inner;
            data.extend_from_slice(&self.data[base..base + width]);
        }
        let mut shape = self.shape.clone();
        shape[axis] = end - start;
        Self::from_vec(&shape, data)
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.shape != rhs.shape {
            bail!(
                "tensor shapes {:?} and {:?} cannot be added",
                self.shape,
                rhs.shape
            );
        }
        Self::from_vec(
            &self.shape,
            self.data
                .iter()
                .zip(&rhs.data)
                .map(|(a, b)| a + b)
                .collect(),
        )
    }

    pub fn broadcast_add(&self, rhs: &Self) -> Result<Self> {
        if rhs.shape.len() > self.shape.len()
            || !rhs
                .shape
                .iter()
                .rev()
                .zip(self.shape.iter().rev())
                .all(|(right, left)| *right == 1 || right == left)
        {
            bail!(
                "tensor shapes {:?} and {:?} cannot be broadcast",
                self.shape,
                rhs.shape
            );
        }
        let mut output = self.clone();
        let offset = self.shape.len() - rhs.shape.len();
        for index in 0..output.data.len() {
            let mut remaining = index;
            let mut rhs_index = 0;
            for axis in (0..self.shape.len()).rev() {
                let coordinate = remaining % self.shape[axis];
                remaining /= self.shape[axis];
                if axis >= offset {
                    let rhs_axis = axis - offset;
                    let rhs_coordinate = if rhs.shape[rhs_axis] == 1 {
                        0
                    } else {
                        coordinate
                    };
                    rhs_index +=
                        rhs_coordinate * rhs.shape[rhs_axis + 1..].iter().product::<usize>();
                }
            }
            output.data[index] += rhs.data[rhs_index];
        }
        Ok(output)
    }

    pub fn mul_scalar(&self, scalar: f32) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().map(|value| value * scalar).collect(),
        }
    }

    pub fn map(&self, mut f: impl FnMut(f32) -> f32) -> Self {
        Self {
            shape: self.shape.clone(),
            data: self.data.iter().copied().map(&mut f).collect(),
        }
    }

    pub fn relu(&self) -> Self {
        self.map(|value| value.max(0.0))
    }

    pub fn tanh(&self) -> Self {
        self.map(f32::tanh)
    }

    pub fn sigmoid(&self) -> Self {
        self.map(|value| 1.0 / (1.0 + (-value).exp()))
    }

    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.shape.len() != 2 || rhs.shape.len() != 2 || self.shape[1] != rhs.shape[0] {
            bail!("matmul requires compatible rank-2 tensors");
        }
        let (m, k) = (self.shape[0], self.shape[1]);
        let n = rhs.shape[1];
        let mut output = vec![0.0; m * n];
        for row in 0..m {
            for inner in 0..k {
                let value = self.data[row * k + inner];
                for column in 0..n {
                    output[row * n + column] += value * rhs.data[inner * n + column];
                }
            }
        }
        Self::from_vec(&[m, n], output)
    }

    pub fn matmul_backward(lhs: &Self, rhs: &Self, grad_output: &Self) -> Result<(Self, Self)> {
        if lhs.shape.len() != 2
            || rhs.shape.len() != 2
            || grad_output.shape != [lhs.shape[0], rhs.shape[1]]
            || lhs.shape[1] != rhs.shape[0]
        {
            bail!("matmul backward requires compatible rank-2 tensors");
        }
        let (m, k, n) = (lhs.shape[0], lhs.shape[1], rhs.shape[1]);
        let mut grad_lhs = vec![0.0; m * k];
        let mut grad_rhs = vec![0.0; k * n];
        for row in 0..m {
            for inner in 0..k {
                for column in 0..n {
                    let grad = grad_output.data[row * n + column];
                    grad_lhs[row * k + inner] += grad * rhs.data[inner * n + column];
                    grad_rhs[inner * n + column] += grad * lhs.data[row * k + inner];
                }
            }
        }
        Ok((
            Self::from_vec(&[m, k], grad_lhs)?,
            Self::from_vec(&[k, n], grad_rhs)?,
        ))
    }

    pub fn causal_conv1d(
        input: &Self,
        weights: &Self,
        bias: &Self,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        if input.shape.len() != 2
            || weights.shape.len() != 3
            || bias.shape != [weights.shape[0]]
            || dilation == 0
            || groups == 0
        {
            bail!("invalid causal convolution shapes or parameters");
        }
        let (in_channels, time) = (input.shape[0], input.shape[1]);
        let (out_channels, kernel) = (weights.shape[0], weights.shape[2]);
        if in_channels % groups != 0 || out_channels % groups != 0 {
            bail!("convolution channels must be divisible by groups");
        }
        let in_per_group = in_channels / groups;
        let out_per_group = out_channels / groups;
        if weights.shape[1] != in_per_group {
            bail!("grouped convolution weight shape is incompatible with input");
        }
        let mut output = vec![0.0; out_channels * time];
        for out in 0..out_channels {
            let group = out / out_per_group;
            for t in 0..time {
                let mut value = bias.data[out];
                for input_offset in 0..in_per_group {
                    let input_channel = group * in_per_group + input_offset;
                    for k in 0..kernel {
                        let Some(source) = t.checked_sub(k * dilation) else {
                            continue;
                        };
                        value += weights.data[(out * in_per_group + input_offset) * kernel + k]
                            * input.data[input_channel * time + source];
                    }
                }
                output[out * time + t] = value;
            }
        }
        Self::from_vec(&[out_channels, time], output)
    }

    pub fn causal_conv1d_backward(
        input: &Self,
        weights: &Self,
        bias: &Self,
        grad_output: &Self,
        dilation: usize,
        groups: usize,
    ) -> Result<(Self, Self, Self)> {
        let output = Self::causal_conv1d(input, weights, bias, dilation, groups)?;
        if grad_output.shape != output.shape {
            bail!("convolution gradient shape does not match output shape");
        }
        let (in_channels, time) = (input.shape[0], input.shape[1]);
        let (out_channels, kernel) = (weights.shape[0], weights.shape[2]);
        let in_per_group = in_channels / groups;
        let out_per_group = out_channels / groups;
        let mut grad_input = vec![0.0; input.data.len()];
        let mut grad_weights = vec![0.0; weights.data.len()];
        let mut grad_bias = vec![0.0; bias.data.len()];
        for (out, bias_gradient) in grad_bias.iter_mut().enumerate() {
            let group = out / out_per_group;
            for t in 0..time {
                let grad = grad_output.data[out * time + t];
                *bias_gradient += grad;
                for input_offset in 0..in_per_group {
                    let input_channel = group * in_per_group + input_offset;
                    for k in 0..kernel {
                        let Some(source) = t.checked_sub(k * dilation) else {
                            continue;
                        };
                        let weight_index = (out * in_per_group + input_offset) * kernel + k;
                        let input_index = input_channel * time + source;
                        grad_weights[weight_index] += grad * input.data[input_index];
                        grad_input[input_index] += grad * weights.data[weight_index];
                    }
                }
            }
        }
        Ok((
            Self::from_vec(&input.shape, grad_input)?,
            Self::from_vec(&weights.shape, grad_weights)?,
            Self::from_vec(&bias.shape, grad_bias)?,
        ))
    }

    pub fn batch_norm_channels(
        input: &Self,
        gamma: &Self,
        beta: &Self,
        epsilon: f32,
    ) -> Result<Self> {
        if input.shape.len() != 2
            || gamma.shape != [input.shape[0]]
            || beta.shape != [input.shape[0]]
            || !epsilon.is_finite()
            || epsilon <= 0.0
        {
            bail!("invalid channel batch-normalization shapes or epsilon");
        }
        let channels = input.shape[0];
        let time = input.shape[1];
        let mut output = vec![0.0; input.data.len()];
        for channel in 0..channels {
            let values = &input.data[channel * time..(channel + 1) * time];
            let mean = values.iter().sum::<f32>() / time as f32;
            let variance = values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f32>()
                / time as f32;
            let scale = gamma.data[channel] / (variance + epsilon).sqrt();
            for (offset, value) in values.iter().enumerate() {
                output[channel * time + offset] = (value - mean) * scale + beta.data[channel];
            }
        }
        Self::from_vec(&input.shape, output)
    }

    pub fn recurrent_state(hidden_size: usize) -> Result<(Self, Self)> {
        Ok((Self::zeros(&[hidden_size])?, Self::zeros(&[hidden_size])?))
    }

    fn offset(&self, indices: &[usize]) -> Result<usize> {
        if indices.len() != self.shape.len() || indices.iter().zip(&self.shape).any(|(i, n)| i >= n)
        {
            bail!(
                "tensor index {:?} is invalid for shape {:?}",
                indices,
                self.shape
            );
        }
        let mut offset = 0;
        for (index, size) in indices.iter().zip(&self.shape) {
            offset = offset * size + index;
        }
        Ok(offset)
    }
}

fn checked_len(shape: &[usize]) -> Result<usize> {
    shape.iter().try_fold(1usize, |length, size| {
        length
            .checked_mul(*size)
            .ok_or_else(|| anyhow::anyhow!("tensor shape is too large"))
    })
}

#[cfg(test)]
mod tests {
    use super::Tensor;

    #[test]
    fn tensor_shape_and_elementwise_operations() {
        let tensor = Tensor::from_vec(&[2, 2], vec![-1.0, 2.0, 3.0, -4.0]).unwrap();
        assert_eq!(tensor.relu().data(), &[0.0, 2.0, 3.0, 0.0]);
        assert_eq!(tensor.get(&[1, 0]).unwrap(), 3.0);
        assert_eq!(tensor.reshape(&[4]).unwrap().shape(), &[4]);
    }

    #[test]
    fn tensor_matmul_and_slice() {
        let left = Tensor::from_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Tensor::from_vec(&[2, 2], vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        assert_eq!(
            left.matmul(&right).unwrap().data(),
            &[19.0, 22.0, 43.0, 50.0]
        );
        assert_eq!(left.slice_axis(0, 1, 2).unwrap().data(), &[3.0, 4.0]);
    }

    #[test]
    fn matrix_multiplication_backward_matches_direct_derivatives() {
        let left = Tensor::from_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Tensor::from_vec(&[2, 2], vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let gradient = Tensor::from_vec(&[2, 2], vec![1.0; 4]).unwrap();
        let (left_gradient, right_gradient) =
            Tensor::matmul_backward(&left, &right, &gradient).unwrap();
        assert_eq!(left_gradient.data(), &[11.0, 15.0, 11.0, 15.0]);
        assert_eq!(right_gradient.data(), &[4.0, 4.0, 6.0, 6.0]);
    }

    #[test]
    fn grouped_causal_convolution_matches_reference_indexing() {
        let input = Tensor::from_vec(&[2, 3], vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0]).unwrap();
        let weights = Tensor::from_vec(&[2, 1, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let bias = Tensor::from_vec(&[2], vec![0.0, 1.0]).unwrap();
        let output = Tensor::causal_conv1d(&input, &weights, &bias, 1, 2).unwrap();
        assert_eq!(output.data(), &[1.0, 4.0, 7.0, 31.0, 101.0, 171.0]);
    }

    #[test]
    fn causal_convolution_backward_matches_direct_derivatives() {
        let input = Tensor::from_vec(&[1, 3], vec![1.0, 2.0, 3.0]).unwrap();
        let weights = Tensor::from_vec(&[1, 1, 2], vec![1.0, 2.0]).unwrap();
        let bias = Tensor::from_vec(&[1], vec![0.0]).unwrap();
        let gradient = Tensor::from_vec(&[1, 3], vec![1.0; 3]).unwrap();
        let (input_gradient, weight_gradient, bias_gradient) =
            Tensor::causal_conv1d_backward(&input, &weights, &bias, &gradient, 1, 1).unwrap();
        assert_eq!(input_gradient.data(), &[3.0, 3.0, 1.0]);
        assert_eq!(weight_gradient.data(), &[6.0, 3.0]);
        assert_eq!(bias_gradient.data(), &[3.0]);
    }

    #[test]
    fn broadcasting_and_channel_batch_norm_match_expected_values() {
        let input = Tensor::from_vec(&[2, 2], vec![1.0, 3.0, 10.0, 14.0]).unwrap();
        let bias = Tensor::from_vec(&[2, 1], vec![2.0, -1.0]).unwrap();
        assert_eq!(
            input.broadcast_add(&bias).unwrap().data(),
            &[3.0, 5.0, 9.0, 13.0]
        );
        let gamma = Tensor::from_vec(&[2], vec![1.0, 2.0]).unwrap();
        let beta = Tensor::from_vec(&[2], vec![0.0, 1.0]).unwrap();
        let normalized = Tensor::batch_norm_channels(&input, &gamma, &beta, 1.0e-6).unwrap();
        assert!((normalized.data()[0] + 1.0).abs() < 1.0e-5);
        assert!((normalized.data()[1] - 1.0).abs() < 1.0e-5);
        assert!((normalized.data()[2] + 1.0).abs() < 1.0e-5);
        assert!((normalized.data()[3] - 3.0).abs() < 1.0e-5);
    }
}
