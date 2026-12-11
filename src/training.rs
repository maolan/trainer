use anyhow::Result;

use super::nam_format::NamFile;
use super::{
    Architecture, Args, SplitPair, export_channelized_wavenet, export_convnet, export_linear,
    export_lstm, export_wavenet, init_backend, train_channelized_wavenet, train_linear,
    train_simple_convnet, train_simple_lstm, train_simple_wavenet,
};

/// Dispatches training and export for the selected architecture.
///
/// The architecture-specific optimizers remain in the main trainer module for
/// now; this boundary owns the top-level orchestration and export selection.
pub(crate) fn train_and_export(
    split: &[SplitPair],
    args: &Args,
) -> Result<(NamFile, &'static str)> {
    match args.architecture {
        Architecture::Linear => {
            let backend = init_backend(args.device)?;
            let model = train_linear(split, args, backend)?;
            Ok((export_linear(&model, &split[0].pair, args), "Linear"))
        }
        Architecture::ConvNet => {
            let backend = init_backend(args.device)?;
            let model = train_simple_convnet(split, args, backend)?;
            Ok((export_convnet(&model, &split[0].pair, args), "ConvNet"))
        }
        Architecture::Lstm => {
            let model = train_simple_lstm(split, args)?;
            Ok((export_lstm(&model, &split[0].pair, args), "LSTM"))
        }
        Architecture::Wavenet => {
            anyhow::ensure!(
                args.device == super::Device::Vulkan,
                "WaveNet training is Vulkan-only; use --device vulkan"
            );
            anyhow::ensure!(
                !args.fit_mrstft
                    && args.loss == super::LossKind::Mse
                    && args.loss_pre_emph_weight == 0.
                    && args.loss_dc_weight == 0.,
                "WaveNet Vulkan requires plain MSE without MRSTFT, pre-emphasis or DC loss"
            );
            anyhow::ensure!(split.len() == 1, "WaveNet Vulkan requires one audio pair");
            if args.convnet_channels > 1 || !args.packed_widths.is_empty() {
                let model = train_channelized_wavenet(split, args)?;
                Ok((
                    export_channelized_wavenet(&model, &split[0].pair, args)?,
                    "WaveNet",
                ))
            } else {
                let model = train_simple_wavenet(split, args)?;
                Ok((export_wavenet(&model, &split[0].pair, args), "WaveNet"))
            }
        }
    }
}
