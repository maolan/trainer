use anyhow::{Context, Result, bail};
use std::fs;
use std::path::{Path, PathBuf};

use super::{Args, TrainerLifecycleState, TrainingCheckpoint};

pub(crate) fn maybe_load(args: &Args) -> Result<Option<TrainingCheckpoint>> {
    if !args.resume_checkpoint {
        return Ok(None);
    }
    let Some(path) = &args.checkpoint_path else {
        bail!("--resume-checkpoint requires --checkpoint-path");
    };
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed reading checkpoint {}", path.display()))?;
    let checkpoint: TrainingCheckpoint =
        serde_json::from_str(&text).context("invalid checkpoint JSON")?;
    Ok(Some(checkpoint))
}

pub(crate) fn require_architecture(checkpoint: &TrainingCheckpoint, expected: &str) -> Result<()> {
    if checkpoint.architecture != expected {
        bail!(
            "checkpoint architecture mismatch: expected {}, found {}",
            expected,
            checkpoint.architecture
        );
    }
    Ok(())
}

pub(crate) fn maybe_save(args: &Args, checkpoint: &TrainingCheckpoint, step: usize) -> Result<()> {
    let Some(path) = &args.checkpoint_path else {
        return Ok(());
    };
    if args.checkpoint_every == 0 || !step.is_multiple_of(args.checkpoint_every) {
        return Ok(());
    }
    atomic_write(path, &serde_json::to_string_pretty(checkpoint)?)?;
    let state = TrainerLifecycleState {
        global_step: step,
        epoch: if args.eval_every_steps > 0 {
            ((step.saturating_sub(1)) / args.eval_every_steps.max(1)) + 1
        } else {
            1
        },
        best_val_esr: checkpoint.best_esr,
        last_val_esr: checkpoint.best_esr,
        interrupted: false,
    };
    atomic_write(
        &lifecycle_state_path(path),
        &serde_json::to_string_pretty(&state)?,
    )?;
    Ok(())
}

fn lifecycle_state_path(checkpoint_path: &Path) -> PathBuf {
    let mut path = checkpoint_path.to_path_buf();
    let stem = checkpoint_path
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("checkpoint");
    path.set_file_name(format!("{stem}.state.json"));
    path
}

fn atomic_write(path: &Path, contents: &str) -> Result<()> {
    let mut temporary = path.to_path_buf();
    temporary.set_extension("tmp");
    fs::write(&temporary, contents)
        .with_context(|| format!("failed writing temporary file {}", temporary.display()))?;
    fs::rename(&temporary, path)
        .with_context(|| format!("failed replacing file {}", path.display()))?;
    Ok(())
}
