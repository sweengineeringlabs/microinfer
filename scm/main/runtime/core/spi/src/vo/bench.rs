//! Saturation bench — empirically derives the safe `max_concurrent` threshold
//! for `[throttle.semaphore]` by probing the running infer server.
//!
//! Usage: `infer bench --url http://127.0.0.1:8090`

use std::time::{Duration, Instant};

/// Summary of a saturation probe run.
pub struct LoadReport {
    requests_active_max: usize,
    requests_per_sec_max: f64,
    latency_p99_ms_max: f64,
    total_requests: usize,
    failed_requests: usize,
}

impl LoadReport {
    /// Run a lightweight saturation probe against `base_url` and return the report.
    pub async fn run_bench(base_url: &str) -> anyhow::Result<LoadReport> {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(10))
        .build()?;
    let url = format!("{}/health", base_url.trim_end_matches('/'));

    let mut best_active = 1usize;
    let mut best_rps = 0.0f64;
    let mut p99_ms = 0.0f64;
    let mut total = 0usize;
    let mut failed = 0usize;

    for concurrency in [1usize, 2, 4, 8, 16] {
        let start = Instant::now();
        let mut handles = Vec::with_capacity(concurrency * 4);
        for _ in 0..(concurrency * 4) {
            let client = client.clone();
            let url = url.clone();
            handles.push(tokio::spawn(async move {
                let req_start = Instant::now();
                let res = client.get(&url).send().await;
                let elapsed_ms = req_start.elapsed().as_secs_f64() * 1000.0;
                match res {
                    Ok(resp) if resp.status().is_success() => Ok(elapsed_ms),
                    Ok(resp) => Err(anyhow::anyhow!("HTTP {}", resp.status())),
                    Err(e) => Err(anyhow::anyhow!("{}", e)),
                }
            }));
        }

        let mut latencies = Vec::new();
        let mut step_failed = 0usize;
        for h in handles {
            total += 1;
            match h.await {
                Ok(Ok(ms)) => latencies.push(ms),
                _ => {
                    failed += 1;
                    step_failed += 1;
                }
            }
        }
        let elapsed = start.elapsed().as_secs_f64().max(1e-6);
        let rps = latencies.len() as f64 / elapsed;
        if !latencies.is_empty() {
            latencies.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let idx = ((latencies.len() as f64) * 0.99).floor() as usize;
            p99_ms = latencies[idx.min(latencies.len() - 1)];
        }
        if step_failed == 0 && rps >= best_rps {
            best_rps = rps;
            best_active = concurrency;
        }
    }

    Ok(LoadReport {
        requests_active_max: best_active,
        requests_per_sec_max: best_rps,
        latency_p99_ms_max: p99_ms,
        total_requests: total,
        failed_requests: failed,
    })
}

    /// Print the bench report and the recommended application.toml snippet.
    pub fn print_report(report: &LoadReport) {
        println!(
            "total={} failed={} best_concurrency={} peak_rps={:.1} p99_ms={:.1}",
            report.total_requests,
            report.failed_requests,
            report.requests_active_max,
            report.requests_per_sec_max,
            report.latency_p99_ms_max
        );
        println!("# Paste into application.toml:");
        println!("[throttle.semaphore]");
        println!("max_concurrent = {}", report.requests_active_max);
    }
}


