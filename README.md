# trainer

Pure Rust trainer that fits NAM-compatible models from WAV pair(s) and exports `.nam`.

## A2-focused capabilities

- A2 trainer presets (longer run + windowing defaults) are enabled by default; use `--a2-mode false` for legacy training or hardware capture.
- `--a2-strict`: enforces strict A2 checks (48kHz, min length, Proteus-like detection).
- `--detect-input-version`: strong + weak version/hash detection (v1/v1.1/v2/v3/proteus patterns).
- `--run-calibration --calibration-mode none|rms|rms-dc-block --calibration-target-rms <f>`.
- A2 latency analysis is computed and exported in metadata (`recommended`, `manual`, warning flags).
- A2 data checks (clipping/DC/SNR heuristics) are computed and exported in metadata.
- Strict thresholds: `--a2-min-snr-db`, `--a2-max-dc-offset`.

## Architectures

- `Linear`
- `ConvNet`
- `LSTM`
- `WaveNet` trains on Vulkan with one mono pair, one channel, and plain MSE. SGD with momentum and Adam both support checkpoint resume. The maximum receptive field is 1024 samples.

## Training controls

- `--final-eval-only` runs validation at the final step.
- `--quiet-batch-log` suppresses per-batch callback logs.
- `--loss mse|esr`
- `--lr-schedule constant|cosine`
- `--warmup-steps`, `--min-learning-rate`
- `--weight-decay`, `--momentum`, `--grad-clip`
- `--window-size`, `--window-hop`
- checkpointing/resume with optimizer state:
  - `--checkpoint-path`, `--checkpoint-every`, `--resume-checkpoint`

## Config-driven mode

Use `--trainer-config trainer.json` to override core trainer values.

## Notes

- WAV files must be mono and pair-matched in sample rate and length.
- Linear and limited ConvNet configurations also have Vulkan fast paths.
- Full bit-exact equivalence still requires iterative validation/tuning.

## Recording an amplifier on FreeBSD

Use the same one-based device channels as `maolan-calibrate`. The trainer plays
the mono input WAV, records the selected return to a new WAV, and trains from
that pair. For example:

```sh
trainer --input-wav T3K-sweep-v3.wav --output-wav amp-return.wav \
  --a2-mode false \
  --output-device /dev/dsp5 --output-channel 3 \
  --input-device /dev/dsp5 --input-channel 4 \
  --architecture wavenet --device vulkan --output-nam amp.nam
```

Capture reads `~/.config/maolan/daw/config.toml` (override with
`--maolan-config`) and matches both device IDs, the sweep rate, and the
requested `--period-frames` (default 256). It uses exclusive, asynchronous
32-bit OSS I/O with two periods. A missing calibration stops playback before
the sweep starts. Input and output latencies are summed. On the T3K v3 sweep,
the two timing pulses refine the offset for the actual stream start.
The return WAV already includes this timing correction. To train another
model from the same take, pass both WAV paths and omit the device options.

