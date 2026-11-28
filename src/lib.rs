pub mod asr;
pub mod audio;
pub mod capture;
pub mod diarize;
pub mod diarization_setup;
pub mod domain;
pub mod download;
pub mod engine;
mod http;
mod process;
pub mod settings;
pub mod storage;
pub mod summary;
pub mod ui;
pub mod vad;

pub const SAMPLE_RATE: u32 = 16_000;

fn onnx_environment() -> anyhow::Result<ort::environment::Environment> {
    // ONNX Runtime allows one environment per process, shared by ASR and VAD.
    static ENVIRONMENT: std::sync::Mutex<Option<ort::environment::Environment>> = std::sync::Mutex::new(None);
    let mut environment = ENVIRONMENT.lock().map_err(|_| anyhow::anyhow!("ONNX Runtime initialization was interrupted"))?;
    if let Some(environment) = environment.as_ref() {
        return Ok(environment.clone());
    }
    let initialized = ort::init().build()?;
    *environment = Some(initialized.clone());
    Ok(initialized)
}
