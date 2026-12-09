use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

use crate::enhance::{EnhanceOptions, Enhancer};
use crate::imageops::RgbaImage;
use crate::model::{self, Model};
use crate::segmentation::{Predictor, SegmentationOptions};
use crate::settings::Settings;

pub const PREVIEW_MAX: u32 = 1200;

pub enum Job {
    LoadItem {
        id: u64,
        path: PathBuf,
    },
    Process {
        items: Vec<(u64, PathBuf)>,
        model: Model,
        options: SegmentationOptions,
        cache_dir: PathBuf,
    },
    Enhance {
        source: PathBuf,
        model: Model,
        options: EnhanceOptions,
        cache_dir: PathBuf,
    },
    Download {
        model: Model,
    },
    ExportAll {
        items: Vec<ExportItem>,
        folder: PathBuf,
        settings: Settings,
    },
    ExportOne {
        cache: PathBuf,
        target: PathBuf,
        settings: Settings,
    },
}

pub struct ExportItem {
    pub cache: PathBuf,
    pub source_name: String,
    pub source_path: PathBuf,
}

pub enum Msg {
    ItemLoaded {
        id: u64,
        width: u32,
        height: u32,
        file_size: u64,
        thumbnail: RgbaImage,
        original: RgbaImage,
    },
    ItemLoadFailed {
        id: u64,
        error: String,
    },
    Stage {
        text: String,
        fraction: f32,
    },
    ItemProcessed {
        id: u64,
        cache: PathBuf,
        preview: RgbaImage,
        coverage: f32,
        elapsed_ms: u64,
        provider: String,
    },
    ItemFailed {
        id: u64,
        error: String,
    },
    ProcessDone {
        success: usize,
        failed: usize,
        cancelled: bool,
    },
    DownloadProgress {
        model_id: String,
        received: u64,
        total: u64,
        speed: f64,
        fraction: f32,
    },
    DownloadDone {
        model_id: String,
        error: Option<String>,
    },
    ExportDone {
        folder: PathBuf,
        exported: usize,
        failed: usize,
        target: Option<PathBuf>,
    },
    Enhanced {
        cache: PathBuf,
        preview: RgbaImage,
        width: u32,
        height: u32,
        elapsed_ms: u64,
        provider: String,
    },
    EnhanceFailed(String),
    JobError(String),
}

pub fn spawn_worker(
    job_rx: Receiver<Job>,
    msg_tx: Sender<Msg>,
    cancel: Arc<AtomicBool>,
) {
    std::thread::spawn(move || worker_loop(job_rx, msg_tx, cancel));
}

fn worker_loop(job_rx: Receiver<Job>, msg_tx: Sender<Msg>, cancel: Arc<AtomicBool>) {
    let mut predictor: Option<Predictor> = None;
    let mut enhancer: Option<Enhancer> = None;

    while let Ok(job) = job_rx.recv() {
        match job {
            Job::LoadItem { id, path } => match load_item(id, &path) {
                Ok((width, height, file_size, thumbnail, original)) => {
                    let _ = msg_tx.send(Msg::ItemLoaded {
                        id,
                        width,
                        height,
                        file_size,
                        thumbnail,
                        original,
                    });
                }
                Err(error) => {
                    let _ = msg_tx.send(Msg::ItemLoadFailed {
                        id,
                        error: format!("{error:#}"),
                    });
                }
            },
            Job::Process {
                items,
                model,
                options,
                cache_dir,
            } => {
                if cancel.load(Ordering::Relaxed) {
                    let _ = msg_tx.send(Msg::ProcessDone {
                        success: 0,
                        failed: 0,
                        cancelled: true,
                    });
                    continue;
                }

                let key = model.path().to_string_lossy().to_string();
                if predictor.as_ref().map(|p| p.key() != key).unwrap_or(true) {
                    predictor = None;
                    let _ = msg_tx.send(Msg::Stage {
                        text: "Đang nạp mô hình AI…".to_string(),
                        fraction: 0.0,
                    });
                    match Predictor::new(&model) {
                        Ok(value) => predictor = Some(value),
                        Err(error) => {
                            let _ = msg_tx.send(Msg::JobError(format!(
                                "Không nạp được mô hình: {error:#}"
                            )));
                            let _ = msg_tx.send(Msg::ProcessDone {
                                success: 0,
                                failed: items.len(),
                                cancelled: false,
                            });
                            continue;
                        }
                    }
                }

                let total = items.len();
                let mut success = 0;
                let mut failed = 0;
                let mut cancelled = false;
                let _ = std::fs::create_dir_all(&cache_dir);

                for (index, (id, path)) in items.into_iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        cancelled = true;
                        break;
                    }

                    let fraction = index as f32 / total.max(1) as f32;
                    let name = path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("ảnh")
                        .to_string();
                    let _ = msg_tx.send(Msg::Stage {
                        text: format!("Đang xử lý {}/{}: {}", index + 1, total, name),
                        fraction,
                    });

                    let result = {
                        let predictor = predictor.as_mut().expect("predictor exists");
                        predictor.process(&path, &model, &options, &mut |stage| {
                            let _ = msg_tx.send(Msg::Stage {
                                text: stage.to_string(),
                                fraction,
                            });
                        })
                    };

                    match result {
                        Ok(processed) => {
                            let cache = cache_dir.join(format!("{id}.png"));
                            match crate::imageops::save_png(&processed.image, &cache) {
                                Ok(()) => {
                                    let preview = processed.image.preview(PREVIEW_MAX);
                                    let _ = msg_tx.send(Msg::ItemProcessed {
                                        id,
                                        cache,
                                        preview,
                                        coverage: processed.coverage,
                                        elapsed_ms: processed.elapsed_ms,
                                        provider: processed.provider,
                                    });
                                    success += 1;
                                }
                                Err(error) => {
                                    failed += 1;
                                    let _ = msg_tx.send(Msg::ItemFailed {
                                        id,
                                        error: format!("Không lưu được kết quả: {error:#}"),
                                    });
                                }
                            }
                        }
                        Err(error) => {
                            failed += 1;
                            let _ = msg_tx.send(Msg::ItemFailed {
                                id,
                                error: format!("{error:#}"),
                            });
                        }
                    }
                }

                let _ = msg_tx.send(Msg::ProcessDone {
                    success,
                    failed,
                    cancelled,
                });
            }
            Job::Enhance {
                source,
                model,
                options,
                cache_dir,
            } => {
                if cancel.load(Ordering::Relaxed) {
                    let _ = msg_tx.send(Msg::EnhanceFailed("Đã dừng tăng chất lượng.".to_string()));
                    continue;
                }

                let key = model.path().to_string_lossy().to_string();
                if enhancer.as_ref().map(|e| e.key() != key).unwrap_or(true) {
                    enhancer = None;
                    let _ = msg_tx.send(Msg::Stage {
                        text: "Đang nạp mô hình tăng chất lượng…".to_string(),
                        fraction: 0.0,
                    });
                    match Enhancer::new(&model, options.tile) {
                        Ok(value) => enhancer = Some(value),
                        Err(error) => {
                            let _ = msg_tx.send(Msg::JobError(format!(
                                "Không nạp được mô hình: {error:#}"
                            )));
                            let _ = msg_tx.send(Msg::EnhanceFailed(format!("{error:#}")));
                            continue;
                        }
                    }
                }

                let image = match crate::imageops::load(&source) {
                    Ok(image) => image,
                    Err(error) => {
                        let _ = msg_tx.send(Msg::EnhanceFailed(format!("{error:#}")));
                        continue;
                    }
                };

                let result = {
                    let enhancer = enhancer.as_mut().expect("enhancer exists");
                    enhancer.enhance(&image, &options, &cancel, &mut |fraction, text| {
                        let _ = msg_tx.send(Msg::Stage {
                            text: text.to_string(),
                            fraction,
                        });
                    })
                };

                match result {
                    Ok(enhanced) => {
                        let _ = std::fs::create_dir_all(&cache_dir);
                        let cache = cache_dir.join("enhance.png");
                        match crate::imageops::save_png(&enhanced.image, &cache) {
                            Ok(()) => {
                                let preview = enhanced.image.preview(PREVIEW_MAX);
                                let width = enhanced.image.width;
                                let height = enhanced.image.height;
                                let _ = msg_tx.send(Msg::Enhanced {
                                    cache,
                                    preview,
                                    width,
                                    height,
                                    elapsed_ms: enhanced.elapsed_ms,
                                    provider: enhanced.provider,
                                });
                            }
                            Err(error) => {
                                let _ = msg_tx.send(Msg::EnhanceFailed(format!(
                                    "Không lưu được kết quả: {error:#}"
                                )));
                            }
                        }
                    }
                    Err(error) => {
                        let _ = msg_tx.send(Msg::EnhanceFailed(format!("{error:#}")));
                    }
                }
            }
            Job::Download { model } => {
                let model_id = model.manifest.id.clone();
                let id_for_progress = model_id.clone();
                let result = model::download_model(
                    &model,
                    |received, total, speed| {
                        let fraction = if total > 0 {
                            received as f32 / total as f32
                        } else {
                            0.0
                        };
                        let _ = msg_tx.send(Msg::DownloadProgress {
                            model_id: id_for_progress.clone(),
                            received,
                            total,
                            speed,
                            fraction,
                        });
                    },
                    &cancel,
                );
                let _ = msg_tx.send(Msg::DownloadDone {
                    model_id,
                    error: result.err().map(|error| format!("{error:#}")),
                });
            }
            Job::ExportAll {
                items,
                folder,
                settings,
            } => {
                let total = items.len();
                let mut exported = 0;
                let mut failed = 0;
                let _ = std::fs::create_dir_all(&folder);
                for (index, item) in items.into_iter().enumerate() {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let _ = msg_tx.send(Msg::Stage {
                        text: format!(
                            "Đang xuất {}/{}: {}",
                            index + 1,
                            total,
                            item.source_name
                        ),
                        fraction: (index + 1) as f32 / total.max(1) as f32,
                    });

                    let target = crate::settings::export_target(
                        &folder,
                        &item.source_name,
                        &settings.output_suffix,
                        settings.export_format,
                        Some(&item.source_path),
                    );
                    match crate::imageops::export_cached(&item.cache, &target, &settings) {
                        Ok(()) => exported += 1,
                        Err(_) => failed += 1,
                    }
                }

                let _ = msg_tx.send(Msg::ExportDone {
                    folder,
                    exported,
                    failed,
                    target: None,
                });
            }
            Job::ExportOne {
                cache,
                target,
                settings,
            } => match crate::imageops::export_cached(&cache, &target, &settings) {
                Ok(()) => {
                    let _ = msg_tx.send(Msg::ExportDone {
                        folder: target
                            .parent()
                            .map(|p| p.to_path_buf())
                            .unwrap_or_default(),
                        exported: 1,
                        failed: 0,
                        target: Some(target),
                    });
                }
                Err(error) => {
                    let _ = msg_tx.send(Msg::JobError(format!("Không lưu được ảnh: {error:#}")));
                    let _ = msg_tx.send(Msg::ExportDone {
                        folder: PathBuf::new(),
                        exported: 0,
                        failed: 1,
                        target: None,
                    });
                }
            },
        }
    }
}

fn load_item(
    _id: u64,
    path: &std::path::Path,
) -> anyhow::Result<(u32, u32, u64, RgbaImage, RgbaImage)> {
    let image = crate::imageops::load(path)?;
    let width = image.width;
    let height = image.height;
    let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let thumbnail = image.preview(96);
    let original = image.preview(PREVIEW_MAX);
    Ok((width, height, file_size, thumbnail, original))
}
