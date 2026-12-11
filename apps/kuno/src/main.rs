use kuno::{config::Config, gateway::Gateway, systemd, takeover};
use std::{path::Path, time::Duration};
use tokio::net::TcpListener;

const HELP: &str = "Kuno — local inference gateway (development)\n\n\
Usage:\n  kuno [--host URL] [--config FILE] run MODEL [PROMPT] [OLLAMA_OPTIONS]\n  kuno [--host URL] [--config FILE] COMMAND [ARGS]\n    Commands: list (ls), ps, show, pull, push, stop, cp, rm, create\n  kuno fetch-models COLLECTION --directory ABSOLUTE_DIRECTORY\n  kuno serve [--config FILE]\n  kuno resources [--config FILE]\n  kuno check [--config FILE]\n  kuno doctor [--service ollama.service]\n  kuno install [--yes] [--service ollama.service] [--cli-user USER]\n  kuno upgrade [--yes] [--cli-user USER]\n  kuno configure-cli [--user USER]\n  kuno configure-managed (--workers FILE | --disable) [--yes]\n  kuno configure-image (--settings FILE | --disable) [--yes]\n  kuno configure-audio (--models ABSOLUTE_DIRECTORY [--gpu PCI_ADDRESS] | --disable) [--yes]\n  kuno configure-glm (--models ABSOLUTE_DIRECTORY [--gpu PCI_ADDRESS] [--context TOKENS] [--mmproj FILE] | --disable) [--yes]\n  kuno configure-vectorize (--workflow ID (--model GGUF [--gpu PCI_ADDRESS] | --disable) | --disable) [--yes]\n  kuno configure-takeover (--models OLLAMA_MODELS_DIRECTORY --model NAME... [--gpu PCI_ADDRESS] [--context TOKENS] | --disable) [--yes]\n  kuno configure-native-text (--settings FILE | --remove MODEL | --disable) [--yes]\n  kuno benchmark [--model NAME]... [--device PCI_ADDRESS]...   (as root; requests wait meanwhile)\n  kuno configure-timeouts [--response-headers SECONDS] [--stream-idle SECONDS] [--yes]\n  kuno recover [--yes]\n  kuno takeover-restore [--yes]\n  kuno takeover-plan [--config FILE] [--service ollama.service]\n  kuno takeover-bundle --output NEW_DIRECTORY [--config FILE] [--service ollama.service]\n\n\
Inference CLI endpoint: --host, KUNO_HOST, selected/installed config.listen, then 127.0.0.1:11434.\n\
The original Ollama client is required on PATH; its readline history starts disabled.\n\
OLLAMA_HOST never selects Kuno's CLI endpoint.\n\
serve requires KUNO_CONTROL_TOKEN or KUNO_CONTROL_TOKEN_FILE (32–256 URL-safe characters).\n\
configure-timeouts requires at least one timeout; 0 disables that inference deadline.\n\
Default gateway: 127.0.0.1:11433; control: 127.0.0.1:11432; upstream: 127.0.0.1:11434.\n\
takeover-plan is read-only. It never changes services, ports, or model limits.\n";

fn main() {
    match kuno::cli::run_if_requested(&std::env::args_os().skip(1).collect::<Vec<_>>()) {
        Ok(true) => return,
        Ok(false) => {}
        Err(code) => {
            eprintln!("kuno: {code}");
            std::process::exit(1);
        }
    }
    // Enter the private worker before creating any Tokio threads. All native
    // threads must inherit its filesystem policy from this initial thread.
    let result = if std::env::args().nth(1).as_deref() == Some("audio-worker") {
        kuno::audio::run_worker()
    } else if std::env::args().nth(1).as_deref() == Some("llm-worker") {
        kuno::llm::run_worker()
    } else if std::env::args().nth(1).as_deref() == Some("llm-cache-fill") {
        kuno::llm::fill_cache()
    } else if std::env::args().nth(1).as_deref() == Some("svg-import") {
        let args: Vec<String> = std::env::args().collect();
        match (args.get(2), args.get(3)) {
            (Some(dir), Some(out)) => kuno::svg_import::run(std::path::Path::new(dir), std::path::Path::new(out)),
            _ => Err("usage: kuno svg-import <Unlimited-SVG dir> <out.gguf>"),
        }
    } else if std::env::args().nth(1).as_deref() == Some("image-worker") {
        run_image_worker()
    } else if std::env::args().nth(1).as_deref() == Some("image-worker-resident") {
        run_resident_image_worker()
    } else {
        match tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
        {
            Ok(runtime) => runtime.block_on(run()),
            Err(_) => Err("runtime_initialization_failed"),
        }
    };
    if let Err(code) = result {
        eprintln!("kuno: {code}");
        std::process::exit(1);
    }
}

/// `kuno benchmark`: asks the installed service to measure its models on this host's GPUs
/// (requests wait meanwhile) and prints each run as it finishes.
fn benchmark(models: Vec<String>, devices: Vec<String>) -> Result<(), &'static str> {
    use std::io::BufRead;
    let config = Config::read(Path::new("/etc/kuno/config.json"))?;
    let token = std::fs::read_to_string("/etc/kuno/control-token").map_err(|_| "control_token_unreadable_run_as_root")?;
    let client = reqwest::blocking::Client::builder().timeout(None).build().map_err(|_| "http_client_failed")?;
    let response = client
        .post(format!("http://{}/kuno/v1/benchmark", config.control_listen))
        .bearer_auth(token.trim())
        .json(&serde_json::json!({"models": models, "devices": devices}))
        .send()
        .map_err(|_| "benchmark_request_failed")?;
    if !response.status().is_success() {
        let body: serde_json::Value = response.json().unwrap_or_default();
        eprintln!("{body}");
        return Err("benchmark_refused");
    }
    let gib = |b: &serde_json::Value| b.as_u64().map_or("-".into(), |b| format!("{:.1}", b as f64 / (1u64 << 30) as f64));
    let num = |v: &serde_json::Value| v.as_f64().map_or("-".into(), |v| format!("{v:.1}"));
    println!("{:<34} {:<13} {:>7} {:>8} {:>8} {:>7} {:>7} {:>9} {:>8} {}", "model", "device", "experts", "cold s", "warm s", "VRAM", "RAM", "prefill/s", "decode/s", "check");
    for line in std::io::BufReader::new(response).lines() {
        let line = line.map_err(|_| "benchmark_stream_failed")?;
        let run: serde_json::Value = serde_json::from_str(&line).map_err(|_| "benchmark_stream_failed")?;
        if run.get("done").is_some() {
            return Ok(());
        }
        let outcome = run["outcome"].as_str().unwrap_or("?");
        let check = match (outcome, run["output_correct"].as_bool()) {
            ("ok", Some(true)) => "correct".to_owned(),
            ("ok", Some(false)) => "WRONG OUTPUT".to_owned(),
            (code, _) => code.to_owned(),
        };
        let experts = run["expert_mib"].as_u64().map_or("default".into(), |m| format!("{m} MiB"));
        println!(
            "{:<34} {:<13} {:>7} {:>8} {:>8} {:>7} {:>7} {:>9} {:>8} {check}",
            run["model"].as_str().unwrap_or("?"),
            run["device"].as_str().unwrap_or("?"),
            experts,
            num(&run["load_cold_s"]),
            num(&run["load_warm_s"]),
            gib(&run["vram_bytes"]),
            gib(&run["ram_bytes"]),
            num(&run["prefill_tok_s"]),
            num(&run["decode_tok_s"]),
        );
    }
    Err("benchmark_stream_ended_early")
}

#[cfg(not(feature = "rust-image"))]
fn run_resident_image_worker() -> Result<(), &'static str> {
    Err("image_engine_not_in_this_build")
}

#[cfg(feature = "rust-image")]
fn run_resident_image_worker() -> Result<(), &'static str> {
    // Protect the original thread before creating a session/vendor threads or
    // reading content. Model/session identity is supplied only by the gateway.
    kuno::image_privacy::protect_process()?;
    kuno::image_privacy::require_no_swap()?;
    kuno::image_privacy::restrict_filesystem()?;
    let mut args = std::env::args().skip(2);
    let directory = args.next().ok_or("missing_image_models")?;
    let pci = args.next().ok_or("missing_image_device")?;
    if args.next().is_some() {
        return Err("unknown_argument");
    }
    let session = kuno_image::native::Session::new(Path::new(&directory), &pci)?;
    let previews = std::env::var_os("KUNO_IMAGE_PREVIEWS").is_some();
    // Both closures borrow the one session; jobs are strictly sequential.
    let session = std::cell::RefCell::new(session);
    kuno::image_worker::serve_with_video(
        &mut std::io::stdin().lock(),
        &mut std::io::stdout(),
        |recipe| session.borrow_mut().generate(recipe, previews),
        |recipe| session.borrow_mut().generate_video(recipe, previews),
    )
}

#[cfg(not(feature = "rust-image"))]
fn run_image_worker() -> Result<(), &'static str> {
    Err("image_engine_not_in_this_build")
}

#[cfg(feature = "rust-image")]
fn run_image_worker() -> Result<(), &'static str> {
    let mut args = std::env::args().skip(2);
    use std::io::{Read, Write};
    disable_core_dumps()?;
    kuno::image_privacy::require_no_swap()?;
    kuno::image_privacy::restrict_filesystem()?;
    let directory = args.next().ok_or("missing_image_models")?;
    let pci = args.next().ok_or("missing_image_device")?;
    if args.next().is_some() {
        return Err("unknown_argument");
    }
    let mut bytes = Vec::new();
    std::io::stdin()
        .take(kuno_protocol::MAX_IMAGE_REQUEST_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "image_request_read_failed")?;
    if bytes.len() > kuno_protocol::MAX_IMAGE_REQUEST_BYTES {
        return Err("image_request_too_large");
    }
    let recipe = serde_json::from_slice(&bytes).map_err(|_| "image_request_invalid")?;
    let previews = std::env::var_os("KUNO_IMAGE_PREVIEWS").is_some();
    let png = kuno_image::native::generate(Path::new(&directory), &pci, &recipe, previews)?;
    if previews {
        return kuno_image::preview::write_frame(2, &png).map_err(|_| "image_output_failed");
    }
    std::io::stdout()
        .write_all(&png)
        .map_err(|_| "image_output_failed")?;
    Ok(())
}

async fn run() -> Result<(), &'static str> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_else(|| "help".into());
    if matches!(command.as_str(), "help" | "--help" | "-h") {
        print!("{HELP}");
        return Ok(());
    }
    if command == "auto-recover" {
        if args.next().is_some() {
            return Err("unknown_argument");
        }
        return tokio::task::spawn_blocking(systemd::auto_recover)
            .await
            .map_err(|_| "auto_recovery_task_failed")?;
    }
    if command == "fetch-models" {
        let id = args.next().ok_or("missing_collection_id")?;
        if args.next().as_deref() != Some("--directory") {
            return Err("missing_model_directory");
        }
        let directory = args.next().ok_or("missing_model_directory")?;
        if args.next().is_some() {
            return Err("unknown_argument");
        }
        tokio::task::spawn_blocking(move || kuno::collections::fetch(&id, Path::new(&directory)))
            .await
            .map_err(|_| "model_download_task_failed")??;
        println!("model_collection_ready");
        return Ok(());
    }
    if command == "benchmark" {
        let (mut models, mut devices) = (Vec::new(), Vec::new());
        while let Some(a) = args.next() {
            match a.as_str() {
                "--model" => models.push(args.next().ok_or("missing_model")?),
                "--device" => devices.push(args.next().ok_or("missing_device")?),
                _ => return Err("unknown_argument"),
            }
        }
        return tokio::task::spawn_blocking(move || benchmark(models, devices))
            .await
            .map_err(|_| "benchmark_task_failed")?;
    }
    if command == "configure-native-text" {
        let action = args.next().ok_or("missing_native_configuration")?;
        let native = match action.as_str() {
            // (Every native text model.)
            "--disable" => systemd::NativeChange::Disable,
            "--remove" => systemd::NativeChange::Remove(args.next().ok_or("missing_native_configuration")?),
            // Adds the model, or replaces the one of its name.
            "--settings" => {
                let path = args.next().ok_or("missing_native_configuration")?;
                let bytes = std::fs::read(path).map_err(|_| "native_configuration_read_failed")?;
                systemd::NativeChange::Set(serde_json::from_slice(&bytes).map_err(|_| "native_configuration_invalid")?)
            }
            _ => return Err("unknown_argument"),
        };
        let yes = match args.next().as_deref() {
            Some("--yes") => true,
            None => false,
            _ => return Err("unknown_argument"),
        };
        if args.next().is_some() {
            return Err("unknown_argument");
        }
        confirm_interruption(yes)?;
        tokio::task::spawn_blocking(move || systemd::configure_native_text(native))
            .await
            .map_err(|_| "native_configuration_task_failed")??;
        println!("native_text_configuration_active");
        return Ok(());
    }
    if command == "configure-takeover" {
        let mut takeover = match args.next().as_deref() {
            Some("--disable") => None,
            Some("--models") => Some(kuno::ollama_models::Config {
                models_dir: std::path::PathBuf::from(args.next().ok_or("missing_takeover_models")?),
                models: Vec::new(),
                pci_address: "0000:2d:00.0".into(),
                context: kuno::native_protocol::MAX_CONTEXT,
            }),
            _ => return Err("missing_takeover_configuration"),
        };
        let mut yes = false;
        while let Some(arg) = args.next() {
            match (arg.as_str(), takeover.as_mut()) {
                ("--model", Some(t)) => t.models.push(args.next().ok_or("missing_takeover_model")?),
                ("--gpu", Some(t)) => t.pci_address = args.next().ok_or("missing_takeover_gpu")?,
                ("--context", Some(t)) => {
                    t.context = args.next().and_then(|v| v.parse().ok()).ok_or("takeover_context_invalid")?;
                }
                ("--yes", _) => yes = true,
                _ => return Err("unknown_argument"),
            }
        }
        confirm_interruption(yes)?;
        tokio::task::spawn_blocking(move || systemd::configure_takeover(takeover))
            .await
            .map_err(|_| "takeover_configuration_task_failed")??;
        println!("takeover_configuration_active");
        return Ok(());
    }
    if command == "configure-vectorize" {
        // --workflow ID --model GGUF [--gpu PCI]: set that workflow's model;
        // --workflow ID --disable: remove it; --disable alone: remove every workflow.
        let (mut workflow, mut model, mut disable, mut gpu, mut yes) = (None, None, false, None, false);
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--workflow" => workflow = Some(args.next().ok_or("missing_vectorize_workflow")?),
                "--model" => model = Some(std::path::PathBuf::from(args.next().ok_or("missing_vectorize_model")?)),
                "--gpu" => gpu = Some(args.next().ok_or("missing_vectorize_gpu")?),
                "--disable" => disable = true,
                "--yes" => yes = true,
                _ => return Err("unknown_argument"),
            }
        }
        let model = match (&workflow, model, disable) {
            (Some(_), Some(model), false) => Some(kuno::vectorize::Model {
                model,
                pci_address: gpu.unwrap_or_else(|| "0000:2d:00.0".into()),
            }),
            (_, None, true) if gpu.is_none() => None,
            _ => return Err("missing_vectorize_configuration"),
        };
        confirm_interruption(yes)?;
        tokio::task::spawn_blocking(move || systemd::configure_vectorize(workflow, model))
            .await
            .map_err(|_| "vectorize_configuration_task_failed")??;
        println!("vectorize_configuration_active");
        return Ok(());
    }
    if command == "configure-glm" {
        let mut glm = match args.next().as_deref() {
            Some("--disable") => None,
            Some("--models") => Some(kuno::glm::Config {
                model: "kuno-glm-5.3-flash:iq3_xxs".into(),
                models: std::path::PathBuf::from(args.next().ok_or("missing_glm_models")?),
                pci_address: "0000:2d:00.0".into(),
                context: kuno::native_protocol::DEFAULT_CONTEXT,
                mmproj: None,
                funky: None,
            }),
            _ => return Err("missing_glm_configuration"),
        };
        let mut yes = false;
        while let Some(arg) = args.next() {
            match (arg.as_str(), glm.as_mut()) {
                ("--gpu", Some(glm)) => {
                    glm.pci_address = args.next().ok_or("missing_glm_gpu")?;
                }
                ("--mmproj", Some(glm)) => {
                    glm.mmproj = Some(std::path::PathBuf::from(args.next().ok_or("missing_glm_mmproj")?));
                }
                ("--funky", Some(glm)) => {
                    glm.funky = Some(args.next().and_then(|v| v.parse().ok()).ok_or("glm_funky_invalid")?);
                }
                ("--context", Some(glm)) => {
                    glm.context = args
                        .next()
                        .and_then(|v| v.parse().ok())
                        .ok_or("glm_context_invalid")?;
                }
                ("--yes", _) => yes = true,
                _ => return Err("unknown_argument"),
            }
        }
        confirm_interruption(yes)?;
        tokio::task::spawn_blocking(move || systemd::configure_glm(glm))
            .await
            .map_err(|_| "glm_configuration_task_failed")??;
        println!("glm_configuration_active");
        return Ok(());
    }
    if command == "configure-audio" {
        let audio = match args.next().as_deref() {
            Some("--disable") => None,
            Some("--models") => Some(kuno::config::AudioConfig {
                models: std::path::PathBuf::from(args.next().ok_or("missing_audio_models")?),
                gpu: None,
            }),
            _ => return Err("missing_audio_configuration"),
        };
        let mut audio = audio;
        let mut yes = false;
        while let Some(arg) = args.next() {
            match (arg.as_str(), audio.as_mut()) {
                ("--gpu", Some(audio)) => {
                    audio.gpu = Some(args.next().ok_or("missing_audio_gpu")?);
                }
                ("--yes", _) => yes = true,
                _ => return Err("unknown_argument"),
            }
        }
        confirm_interruption(yes)?;
        tokio::task::spawn_blocking(move || systemd::configure_audio(audio))
            .await
            .map_err(|_| "audio_configuration_task_failed")??;
        println!("audio_configuration_active");
        return Ok(());
    }
    if command == "configure-image" {
        let action = args.next().ok_or("missing_image_configuration")?;
        let image = match action.as_str() {
            "--disable" => None,
            "--settings" => {
                let path = args.next().ok_or("missing_image_configuration")?;
                let bytes = std::fs::read(path).map_err(|_| "image_configuration_read_failed")?;
                Some(serde_json::from_slice(&bytes).map_err(|_| "image_configuration_invalid")?)
            }
            _ => return Err("unknown_argument"),
        };
        let yes = match args.next().as_deref() {
            Some("--yes") => true,
            None => false,
            _ => return Err("unknown_argument"),
        };
        if args.next().is_some() {
            return Err("unknown_argument");
        }
        confirm_interruption(yes)?;
        tokio::task::spawn_blocking(move || systemd::configure_image(image))
            .await
            .map_err(|_| "image_configuration_task_failed")??;
        println!("image_configuration_active");
        return Ok(());
    }
    if command == "install-image-runtime" {
        // Earlier versions installed a separate image runtime; this executable is now the
        // only image and video worker, so there is nothing to install.
        return Err("image_runtime_not_needed");
    }
    let mut config = Config::default();
    let mut explicit_config = false;
    let mut service = "ollama.service".to_owned();
    let mut output = None;
    let mut yes = false;
    let mut workers_file = None;
    let mut disable_managed = false;
    let mut response_headers = None;
    let mut stream_idle = None;
    let mut cli_user = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cli-user" if matches!(command.as_str(), "install" | "upgrade") => {
                if cli_user.is_some() {
                    return Err("duplicate_cli_user");
                }
                cli_user = Some(args.next().ok_or("missing_cli_user")?);
            }
            "--user" if command == "configure-cli" => {
                if cli_user.is_some() {
                    return Err("duplicate_cli_user");
                }
                cli_user = Some(args.next().ok_or("missing_cli_user")?);
            }
            "--response-headers" if command == "configure-timeouts" => {
                if response_headers.is_some() {
                    return Err("duplicate_response_header_timeout");
                }
                let seconds = args
                    .next()
                    .ok_or("missing_response_header_timeout")?
                    .parse::<u64>()
                    .map_err(|_| "response_header_timeout_invalid")?;
                config.response_header_timeout_seconds = seconds;
                response_headers = Some(seconds);
            }
            "--stream-idle" if command == "configure-timeouts" => {
                if stream_idle.is_some() {
                    return Err("duplicate_stream_idle_timeout");
                }
                let seconds = args
                    .next()
                    .ok_or("missing_stream_idle_timeout")?
                    .parse::<u64>()
                    .map_err(|_| "stream_idle_timeout_invalid")?;
                config.stream_idle_timeout_seconds = seconds;
                stream_idle = Some(seconds);
            }
            "--workers" if command == "configure-managed" => {
                workers_file = Some(args.next().ok_or("missing_workers_path")?);
            }
            "--disable" if command == "configure-managed" => disable_managed = true,
            "--config"
                if matches!(
                    command.as_str(),
                    "serve"
                        | "resources"
                        | "check"
                        | "install"
                        | "doctor"
                        | "takeover-plan"
                        | "takeover-bundle"
                ) =>
            {
                config = Config::read(Path::new(&args.next().ok_or("missing_config_path")?))?;
                explicit_config = true;
            }
            "--service"
                if matches!(
                    command.as_str(),
                    "takeover-plan" | "takeover-bundle" | "install" | "doctor"
                ) =>
            {
                service = args.next().ok_or("missing_service_name")?
            }
            "--output" if command == "takeover-bundle" => {
                output = Some(args.next().ok_or("missing_output_directory")?)
            }
            "--yes"
                if matches!(
                    command.as_str(),
                    "install"
                        | "upgrade"
                        | "takeover-restore"
                        | "recover"
                        | "configure-managed"
                        | "configure-timeouts"
                ) =>
            {
                yes = true;
            }
            _ => return Err("unknown_argument"),
        }
    }
    config.validate()?;
    match command.as_str() {
        "resources" => {
            if !explicit_config && Path::new("/etc/kuno/config.json").exists() {
                config = Config::read(Path::new("/etc/kuno/config.json"))?;
            }
            let report = kuno::resources::snapshot(config.upstream).await;
            println!(
                "{}",
                serde_json::to_string_pretty(&report)
                    .map_err(|_| "resource_report_encoding_failed")?
            );
            Ok(())
        }
        "check" => {
            println!("configuration_valid");
            Ok(())
        }
        "takeover-plan" => {
            let plan = takeover::inspect(&service, &config)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&plan).map_err(|_| "plan_encoding_failed")?
            );
            Ok(())
        }
        "serve" => serve(config).await,
        "install" => {
            confirm_interruption(yes)?;
            tokio::task::spawn_blocking(move || {
                systemd::install_for_user(&service, &config, cli_user.as_deref())
            })
            .await
            .map_err(|_| "installation_task_failed")??;
            println!("kuno_installed_and_active");
            Ok(())
        }
        "upgrade" => {
            confirm_interruption(yes)?;
            tokio::task::spawn_blocking(move || systemd::upgrade_for_user(cli_user.as_deref()))
                .await
                .map_err(|_| "upgrade_task_failed")??;
            println!("kuno_upgraded_and_active");
            Ok(())
        }
        "configure-cli" => {
            tokio::task::spawn_blocking(move || systemd::configure_cli(cli_user.as_deref()))
                .await
                .map_err(|_| "cli_configuration_task_failed")??;
            println!("ollama_cli_environment_configured");
            Ok(())
        }
        "configure-managed" => {
            if workers_file.is_some() == disable_managed {
                return Err("choose_workers_file_or_disable");
            }
            let pool = if let Some(path) = workers_file {
                if std::fs::metadata(&path)
                    .map_err(|_| "workers_file_unavailable")?
                    .len()
                    > 1024 * 1024
                {
                    return Err("workers_file_too_large");
                }
                Some(
                    serde_json::from_slice(
                        &std::fs::read(path).map_err(|_| "workers_file_unavailable")?,
                    )
                    .map_err(|_| "workers_configuration_invalid")?,
                )
            } else {
                None
            };
            confirm_interruption(yes)?;
            tokio::task::spawn_blocking(move || systemd::configure_managed(pool))
                .await
                .map_err(|_| "managed_configuration_task_failed")??;
            println!("kuno_managed_configuration_active");
            Ok(())
        }
        "configure-timeouts" => {
            if response_headers.is_none() && stream_idle.is_none() {
                return Err("missing_timeout_configuration");
            }
            confirm_interruption(yes)?;
            tokio::task::spawn_blocking(move || {
                systemd::configure_timeouts(response_headers, stream_idle)
            })
            .await
            .map_err(|_| "timeout_configuration_task_failed")??;
            println!("kuno_timeout_configuration_active");
            Ok(())
        }
        "takeover-restore" => {
            confirm_interruption(yes)?;
            tokio::task::spawn_blocking(systemd::restore)
                .await
                .map_err(|_| "restore_task_failed")??;
            println!("original_ollama_service_restored");
            Ok(())
        }
        "doctor" => {
            let report = tokio::task::spawn_blocking(move || systemd::doctor(&service, &config))
                .await
                .map_err(|_| "diagnostic_task_failed")??;
            println!(
                "{}",
                serde_json::to_string_pretty(&report).map_err(|_| "diagnostic_encoding_failed")?
            );
            Ok(())
        }
        "recover" => {
            confirm_interruption(yes)?;
            tokio::task::spawn_blocking(systemd::recover)
                .await
                .map_err(|_| "recovery_task_failed")??;
            println!("managed_upstream_restarted_admission_recovered");
            Ok(())
        }
        "takeover-bundle" => {
            let plan = takeover::inspect(&service, &config)?;
            let executable =
                std::fs::read(std::env::current_exe().map_err(|_| "executable_unavailable")?)
                    .map_err(|_| "executable_unavailable")?;
            takeover::bundle(
                &plan,
                Path::new(&output.ok_or("output_directory_required")?),
                &executable,
            )?;
            println!("takeover_bundle_staged; install_with_kuno_install");
            Ok(())
        }
        _ => Err("unknown_command"),
    }
}

fn confirm_interruption(yes: bool) -> Result<(), &'static str> {
    use std::io::{IsTerminal, Write};
    eprintln!(
        "kuno: This operation briefly interrupts inference. Connected clients may need to retry."
    );
    if yes {
        return Ok(());
    }
    // Never infer consent from a pipe or EOF. Scripts must explicitly pass --yes.
    if !std::io::stdin().is_terminal() {
        return Err("confirmation_required_run_interactively_or_pass_--yes");
    }
    eprint!("Continue? [y/N] ");
    std::io::stderr()
        .flush()
        .map_err(|_| "confirmation_prompt_failed")?;
    let mut answer = String::new();
    std::io::stdin()
        .read_line(&mut answer)
        .map_err(|_| "confirmation_read_failed")?;
    if matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
        Ok(())
    } else {
        Err("cancelled_no_services_changed")
    }
}

async fn serve(mut config: Config) -> Result<(), &'static str> {
    disable_core_dumps()?;
    let token = control_token()?;
    if config.activation_file.is_some() {
        // systemd DynamicUser exposes StateDirectory through a root-controlled
        // symlink. Resolve this one installation path before the ordinary
        // no-symlink state-store check; arbitrary state paths retain that check.
        if config.state_dir == Path::new("/var/lib/kuno") {
            config.state_dir = std::fs::canonicalize(&config.state_dir)
                .map_err(|_| "managed_state_directory_unavailable")?;
        }
        if let Some(pool) = &mut config.managed {
            // The generated unit exposes only the configured shared store at
            // this service-private read-only mount. Keep its host path in the
            // owned config for repeatable upgrades and rollback.
            for worker in &mut pool.workers {
                worker.models = config.state_dir.join("models");
            }
        }
        if let Some(image) = &mut config.image {
            image.models = config.state_dir.join("image-models");
        }
        if let Some(audio) = &mut config.audio {
            audio.models = config.state_dir.join("audio-models");
        }
        if let Some(glm) = &mut config.glm {
            glm.models = config.state_dir.join("glm-models");
            if let Some(name) = glm.mmproj.as_ref().and_then(|p| p.file_name()) {
                glm.mmproj = Some(config.state_dir.join("glm-vision").join(name));
            }
        }
        if let Some(t) = &mut config.ollama_takeover {
            t.models_dir = config.state_dir.join("takeover-models");
        }
        // Each workflow's model directory is bound at its position (as in the unit).
        if let Some(vectorize) = &mut config.vectorize {
            for (index, model) in vectorize.workflows.values_mut().enumerate() {
                if let Some(name) = model.model.file_name() {
                    model.model = config.state_dir.join(kuno::vectorize::Config::mount(index)).join(name);
                }
            }
        }
        let client = reqwest::Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(Duration::from_secs(2))
            .build()
            .map_err(|_| "startup_health_client_failed")?;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(45);
        loop {
            if let Ok(response) = client
                .get(format!("http://{}/api/version", config.upstream))
                .send()
                .await
                && response.status().is_success()
            {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err("upstream_not_ready_at_startup");
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
    // (Before any worker starts: their cache directories live under it.)
    kuno::chat_cache::init(&config.state_dir);
    let gateway = Gateway::persistent(config.clone(), &token)?;
    gateway.initialize_workers().await?;
    if let Some(path) = &config.activation_file {
        gateway.admission.pause(!systemd::activation_ready(path)?);
    }
    // Bind both before accepting traffic, so a control-port collision cannot
    // leave an orphan compatibility listener running without operator access.
    let listener = TcpListener::bind(config.listen)
        .await
        .map_err(|_| "gateway_bind_failed")?;
    let control = TcpListener::bind(config.control_listen)
        .await
        .map_err(|_| "control_bind_failed")?;
    if config.managed.is_some() {
        eprintln!(
            "kuno: managed_experimental; supported inference routes use verified GPU workers; opaque fallback remains unmanaged"
        );
    } else {
        eprintln!("kuno: gateway_only; GPU placement and host memory privacy are not yet verified");
    }
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let shutdown = move || {
        let mut rx = shutdown_rx.clone();
        async move {
            let _ = rx.wait_for(|value| *value).await;
        }
    };
    let server = axum::serve(listener, gateway.compatibility()).with_graceful_shutdown(shutdown());
    let control_server = axum::serve(control, gateway.control()).with_graceful_shutdown(shutdown());
    let both = async {
        tokio::try_join!(server, control_server).map_err(|_| "listener_failed")?;
        Ok(())
    };
    tokio::pin!(both);
    tokio::select! {
        result = &mut both => result,
        _ = shutdown_signal() => {
            gateway.admission.pause(true);
            gateway.stop_images();
            let _ = shutdown_tx.send(true);
            let grace = if config.image.is_some() { 120 } else { 30 };
            let cleanup = async {
                both.await?;
                // A disconnected HTTP request can leave a detached supervisor
                // draining GPU work. Keep the runtime alive until its lease is
                // released, even when both listeners have already drained.
                while gateway.admission.status().active {
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
                gateway.evict_images().await?;
                gateway.evict_native_text().await?;
                Ok(())
            };
            match tokio::time::timeout(Duration::from_secs(grace), cleanup).await {
                Ok(result) => result,
                Err(_) => Err("shutdown_interrupted_upstream_verify_before_restart"),
            }
        }
    }
}

fn control_token() -> Result<String, &'static str> {
    match (
        std::env::var("KUNO_CONTROL_TOKEN").ok(),
        std::env::var_os("KUNO_CONTROL_TOKEN_FILE"),
    ) {
        (Some(token), None) => Ok(token),
        (None, Some(path)) => {
            use std::io::Read;
            let mut token = String::new();
            std::fs::File::open(path)
                .and_then(|f| f.take(257).read_to_string(&mut token))
                .map_err(|_| "control_token_read_failed")?;
            Ok(token)
        }
        (Some(_), Some(_)) => Err("control_token_sources_conflict"),
        _ => Err("control_token_required"),
    }
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        if let Ok(mut terminate) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = terminate.recv() => {} }
        } else {
            let _ = tokio::signal::ctrl_c().await;
        }
    }
    #[cfg(not(unix))]
    let _ = tokio::signal::ctrl_c().await;
}

fn disable_core_dumps() -> Result<(), &'static str> {
    #[cfg(unix)]
    {
        let limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: valid pointer to a local rlimit; only this process is affected.
        if unsafe { libc::setrlimit(libc::RLIMIT_CORE, &limit) } != 0 {
            return Err("disable_core_dumps_failed");
        }
    }
    #[cfg(target_os = "linux")]
    // Linux pipe-based crash collectors may ignore RLIMIT_CORE. Prevent dumps
    // at the process level as well. This does not prevent swapping memory.
    if unsafe { libc::prctl(libc::PR_SET_DUMPABLE, 0, 0, 0, 0) } != 0 {
        return Err("disable_dumpable_failed");
    }
    Ok(())
}
