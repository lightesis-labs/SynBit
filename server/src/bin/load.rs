//! HTTP load. Closed loop by default: each connection sends one request, waits for
//! the answer, checks it, sends the next.
//!
//! With `--rate R` it is open loop: requests are due at a fixed total rate R per
//! second, spread evenly over the connections, whatever the server does. Latency is
//! counted from the moment a request was due, so a late answer also delays the
//! requests queued behind it on the same connection (no coordinated omission).
//!
//! load --addr HOST:PORT --queries q.bin --expected a.bin [--connections 64]
//!      [--warmup 1] [--seconds 3] [--rate 0]
//! q.bin / a.bin: raw little-endian i32. Prints one JSON line. A server started with
//! SYNBIT_TOKEN is called with the same variable set here.
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

struct Plan {
    addr: String,
    queries: Vec<i32>,
    expected: Vec<i32>,
    start: Instant,
    end: Instant,
    /// Open loop: when connection 0 sends its first request, and the gap between
    /// two requests on one connection.
    schedule: Option<(Instant, Duration)>,
    connections: usize,
    /// Header lines every request carries: the server's key, when it wants one.
    headers: String,
}

/// Read one response; returns its status line and body.
async fn response(stream: &mut TcpStream, buffer: &mut Vec<u8>) -> Result<(String, String), String> {
    buffer.clear();
    loop {
        let mut chunk = [0u8; 4096];
        let n = stream.read(&mut chunk).await.map_err(|e| e.to_string())?;
        if n == 0 {
            return Err("connection closed by the server".into());
        }
        buffer.extend_from_slice(&chunk[..n]);
        let Some(head) = buffer.windows(4).position(|w| w == b"\r\n\r\n") else {
            continue;
        };
        let text = String::from_utf8_lossy(&buffer[..head]);
        let length: usize = text
            .lines()
            .filter_map(|line| line.split_once(':'))
            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, value)| value.trim().parse().ok())
            .ok_or("response without content-length")?;
        if buffer.len() >= head + 4 + length {
            let status = text.lines().next().unwrap_or_default().to_string();
            let body = String::from_utf8_lossy(&buffer[head + 4..head + 4 + length]).into_owned();
            return Ok((status, body));
        }
    }
}

/// Latencies in microseconds of the answers inside the measured window.
async fn connection(plan: Arc<Plan>, mut index: usize, step: usize) -> Result<Vec<u32>, String> {
    let mut stream = TcpStream::connect(&plan.addr)
        .await
        .map_err(|e| e.to_string())?;
    stream.set_nodelay(true).map_err(|e| e.to_string())?;
    // Close with a reset: thousands of connections per run would otherwise sit in
    // TIME_WAIT and exhaust Windows' 16k ephemeral ports.
    stream
        .set_linger(Some(Duration::ZERO))
        .map_err(|e| e.to_string())?;
    let (mut buffer, mut latencies) = (Vec::new(), Vec::new());
    let first = index;
    let mut previous_done = Instant::now();
    for turn in 0u32.. {
        let sent = match plan.schedule {
            Some((origin, gap)) => {
                // Stagger the connections so the requests arrive evenly.
                let due = origin + gap * turn + gap.mul_f64(first as f64 / plan.connections as f64);
                if due >= plan.end {
                    return Ok(latencies);
                }
                tokio::time::sleep_until(due.into()).await;
                // Count from `due` only when the previous answer held this request
                // back. Otherwise the wait was the client's timer (Windows wakes up
                // to ~15 ms late), which is not the server's fault.
                if previous_done > due { due } else { Instant::now() }
            }
            None => Instant::now(),
        };
        if sent >= plan.end {
            return Ok(latencies);
        }
        let k = index % plan.queries.len();
        let request = format!("GET /?q={} HTTP/1.1\r\nHost: x\r\n{}\r\n", plan.queries[k], plan.headers);
        stream
            .write_all(request.as_bytes())
            .await
            .map_err(|e| e.to_string())?;
        let (status, body) = response(&mut stream, &mut buffer).await?;
        if !status.contains(" 200 ") || body.parse() != Ok(plan.expected[k]) {
            return Err(format!("wrong answer for request {k}: {status} {body}"));
        }
        let done = Instant::now();
        previous_done = done;
        // Open loop counts every request due inside the window, however late it ends.
        let counted = match plan.schedule {
            Some(_) => sent >= plan.start && sent < plan.end,
            None => done >= plan.start && done < plan.end,
        };
        if counted {
            latencies.push((done - sent).as_micros() as u32);
        }
        index += step;
    }
    Ok(latencies)
}

fn words(path: &str) -> Result<Vec<i32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    Ok(bytes
        .chunks_exact(4)
        .map(|w| i32::from_le_bytes(w.try_into().unwrap()))
        .collect())
}

#[tokio::main]
async fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut options: HashMap<&str, &str> = [("--connections", "64"), ("--warmup", "1"), ("--seconds", "3"), ("--rate", "0")].into();
    for pair in args.chunks(2) {
        let [name, value] = pair else {
            return Err(format!("{} needs a value", pair[0]));
        };
        options.insert(name, value);
    }
    let get = |name: &str| options.get(name).copied().ok_or(format!("missing {name}"));
    let number = |name: &str| get(name)?.parse::<u64>().map_err(|e| format!("{name}: {e}"));
    let connections = number("--connections")? as usize;
    let seconds = number("--seconds")?;
    let rate = get("--rate")?.parse::<f64>().map_err(|e| format!("--rate: {e}"))?;
    if !(rate >= 0.0 && rate.is_finite()) || connections == 0 {
        return Err("--rate must be >= 0 and --connections > 0".into());
    }
    let origin = Instant::now();
    let start = origin + Duration::from_secs(number("--warmup")?);
    let schedule = (rate > 0.0).then(|| (origin, Duration::from_secs_f64(connections as f64 / rate)));
    let plan = Arc::new(Plan {
        addr: get("--addr")?.to_string(),
        queries: words(get("--queries")?)?,
        expected: words(get("--expected")?)?,
        start,
        end: start + Duration::from_secs(seconds),
        schedule,
        connections,
        headers: match std::env::var("SYNBIT_TOKEN") {
            Ok(token) if !token.is_empty() => format!("Authorization: Bearer {token}\r\n"),
            _ => String::new(),
        },
    });
    if plan.queries.is_empty() || plan.queries.len() != plan.expected.len() {
        return Err("queries and expected must be non-empty and equally long".into());
    }
    let tasks: Vec<_> = (0..connections)
        .map(|i| tokio::spawn(connection(plan.clone(), i, connections)))
        .collect();
    let mut latencies = Vec::new();
    for task in tasks {
        latencies.extend(task.await.map_err(|e| e.to_string())??);
    }
    if latencies.is_empty() {
        return Err("no request finished inside the measured window".into());
    }
    latencies.sort_unstable();
    let at = |q: f64| latencies[((latencies.len() - 1) as f64 * q) as usize] as f64 / 1000.0;
    println!(
        "{}",
        serde_json::json!({
            "requests_per_s": latencies.len() as f64 / seconds as f64,
            "p50_ms": at(0.5),
            "p90_ms": at(0.9),
            "p99_ms": at(0.99),
            "p999_ms": at(0.999),
            "max_ms": at(1.0),
            "offered_per_s": rate,
        })
    );
    Ok(())
}
