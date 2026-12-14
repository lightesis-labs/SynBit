//! HTTP front end of a batched SynBit kernel:
//!   GET  /?q=<value>   -> <answer>
//!   POST /batch        -> binary little-endian u32/i32/f32 words (or JSON array)
//!   GET  /healthz      -> readiness JSON (200 ok / 503 shutting down)
//!   GET  /stats        -> runtime counters JSON
//!   GET  /metrics      -> Prometheus text exposition
//!   GET  /info         -> mô tả các trường, giới hạn và phiên bản bảng
//!   PUT  /table        -> thay toàn bộ bảng bằng SYNBIT_ADMIN_TOKEN
//!   Xác thực bằng Authorization Bearer và SYNBIT_TOKEN.
//!
//! synbit-server --program kernel.json --table table.bin [--listen 127.0.0.1:8080]
//!     [--backend gpu|vulkan|cpu] [--device 0] [--max-batch 65536] [--max-wait-us 200]
//!     [--reduce reduce.json] [--split-threads 0]
//!     [--fields N] [--pipeline-depth 1|2] [--then next.json]...
//!     [--request-timeout-ms 30000] [--max-queue 0] [--max-body-bytes 16777216]
//!     [--shutdown-timeout-ms 5000]
mod batcher;

use batcher::{BatchError, Command, Metrics, Payload, Reply};
use http_body_util::{BodyExt, Full};
use hyper::body::{Bytes, Incoming};
use hyper::header::{HeaderValue, AUTHORIZATION, CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, WWW_AUTHENTICATE};
use hyper::{server::conn::http1, service::service_fn, Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use std::collections::HashMap;
use std::convert::Infallible;
use std::fmt::Display;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use synbit_core::{Program, Result};
use tokio::sync::{mpsc, oneshot, Notify};

struct Service {
    queue: mpsc::UnboundedSender<Command>,
    metrics: Arc<Metrics>,
    shutting_down: AtomicBool,
    started_at: Instant,
    backend_label: String,
    /// Scalar type of requests and of answers.
    argument: String,
    arguments: Vec<String>,
    argument_names: Vec<String>,
    table_type: String,
    token: Option<String>,
    admin: Option<String>,
    table_gate: tokio::sync::RwLock<()>,
    depth: usize,
    /// Chained programs after the first.
    stages: usize,
    returns: String,
    max_batch: usize,
    request_timeout: Option<Duration>,
    max_queue: usize,
    max_body_bytes: usize,
}

struct InFlightGuard<'a>(&'a Metrics);

impl Drop for InFlightGuard<'_> {
    fn drop(&mut self) {
        self.0.in_flight.fetch_sub(1, Ordering::AcqRel);
    }
}

fn try_enter_queue(service: &Service) -> std::result::Result<InFlightGuard<'_>, Response<Full<Bytes>>> {
    if service.shutting_down.load(Ordering::Acquire) || service.queue.is_closed() {
        return Err(reply_text(
            StatusCode::SERVICE_UNAVAILABLE,
            "server is shutting down",
        ));
    }
    if service.max_queue > 0 {
        let mut cur = service.metrics.in_flight.load(Ordering::Acquire);
        loop {
            if cur >= service.max_queue {
                service.metrics.rejected.fetch_add(1, Ordering::Relaxed);
                return Err(reply_text(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "request queue full",
                ));
            }
            match service.metrics.in_flight.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    } else {
        service.metrics.in_flight.fetch_add(1, Ordering::AcqRel);
    }
    Ok(InFlightGuard(&service.metrics))
}

fn parse(kind: &str, text: &str) -> Option<u32> {
    match kind {
        "i32" => text.parse::<i32>().ok().map(|v| v as u32),
        "u32" => text.parse::<u32>().ok(),
        _ => text
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .map(f32::to_bits),
    }
}

fn format_scalar(kind: &str, bits: u32) -> String {
    match kind {
        "i32" => (bits as i32).to_string(),
        "u32" => bits.to_string(),
        _ => f32::from_bits(bits).to_string(),
    }
}

fn reply_bytes(status: StatusCode, content_type: &str, body: Bytes) -> Response<Full<Bytes>> {
    let mut response = Response::new(Full::new(body));
    *response.status_mut() = status;
    response
        .headers_mut()
        .insert(CONTENT_TYPE, content_type.parse().unwrap());
    response
}

/// Mark a reply sent while the request body is still unread: the connection cannot be
/// reused, and a client that is told so does not send its next request into a closing socket.
fn closing(mut response: Response<Full<Bytes>>) -> Response<Full<Bytes>> {
    response
        .headers_mut()
        .insert(CONNECTION, HeaderValue::from_static("close"));
    response
}

fn reply_text(status: StatusCode, body: impl Into<Bytes>) -> Response<Full<Bytes>> {
    reply_bytes(status, "text/plain; charset=utf-8", body.into())
}

fn reply_json(status: StatusCode, body: impl Into<Bytes>) -> Response<Full<Bytes>> {
    reply_bytes(status, "application/json", body.into())
}

fn batch_error_response(err: BatchError) -> Response<Full<Bytes>> {
    match err {
        BatchError::TimedOut => reply_text(StatusCode::GATEWAY_TIMEOUT, "request timed out"),
        BatchError::Engine(msg) => reply_text(StatusCode::INTERNAL_SERVER_ERROR, msg),
    }
}

async fn await_answer<T>(
    service: &Service,
    rx: oneshot::Receiver<std::result::Result<T, BatchError>>,
    deadline: Option<Instant>,
) -> std::result::Result<T, Response<Full<Bytes>>> {
    let outcome = match deadline {
        Some(dl) => match tokio::time::timeout_at(tokio::time::Instant::from_std(dl), rx).await {
            Ok(res) => res,
            Err(_) => {
                service.metrics.timed_out.fetch_add(1, Ordering::Relaxed);
                return Err(reply_text(
                    StatusCode::GATEWAY_TIMEOUT,
                    "request timed out",
                ));
            }
        },
        None => rx.await,
    };
    match outcome {
        Ok(Ok(val)) => Ok(val),
        Ok(Err(err)) => Err(batch_error_response(err)),
        Err(_) => Err(reply_text(
            StatusCode::SERVICE_UNAVAILABLE,
            "worker stopped",
        )),
    }
}

async fn handle_query(service: &Service, request: Request<Incoming>) -> Response<Full<Bytes>> {
    if service.arguments.len() != 1 {
        return reply_text(StatusCode::BAD_REQUEST, "use POST /batch for multiple fields");
    }
    let value = request
        .uri()
        .query()
        .and_then(|q| q.strip_prefix("q="))
        .and_then(|v| parse(&service.argument, v));
    let Some(value) = value else {
        let expected = format!("expected ?q=<{}>", service.argument);
        return reply_text(StatusCode::BAD_REQUEST, expected);
    };
    let _guard = match try_enter_queue(service) {
        Ok(guard) => guard,
        Err(resp) => return resp,
    };
    let deadline = service.request_timeout.map(|d| Instant::now() + d);
    let (sender, answer) = oneshot::channel();
    let req = batcher::Request {
        payload: Payload::Single(value),
        deadline,
        reply: Reply::Single(sender),
    };
    if service.queue.send(Command::Run(req)).is_err() {
        return reply_text(StatusCode::SERVICE_UNAVAILABLE, "worker stopped");
    }
    match await_answer(service, answer, deadline).await {
        Ok(bits) => reply_text(StatusCode::OK, format_scalar(&service.returns, bits)),
        Err(resp) => resp,
    }
}

async fn read_body_limited(
    mut body: Incoming,
    max_bytes: usize,
) -> std::result::Result<Vec<u8>, Response<Full<Bytes>>> {
    let mut out = Vec::new();
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res
            .map_err(|e| reply_text(StatusCode::BAD_REQUEST, format!("body read failed: {e}")))?;
        if let Ok(data) = frame.into_data() {
            if max_bytes > 0 && out.len().saturating_add(data.len()) > max_bytes {
                return Err(reply_text(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!("body exceeds --max-body-bytes ({max_bytes})"),
                ));
            }
            out.extend_from_slice(&data);
        }
    }
    Ok(out)
}

fn parse_json_batch(kinds: &[String], bytes: &[u8]) -> std::result::Result<Vec<u32>, String> {
    let values: Vec<serde_json::Value> =
        serde_json::from_slice(bytes).map_err(|e| format!("invalid JSON array: {e}"))?;
    if values.is_empty() {
        return Err("batch must not be empty".into());
    }
    let mut words = Vec::with_capacity(values.len() * kinds.len());
    for (idx, row) in values.iter().enumerate() {
        let columns = if kinds.len() == 1 {
            std::slice::from_ref(row)
        } else {
            row.as_array().filter(|v| v.len() == kinds.len())
                .ok_or_else(|| format!("row {idx} requires {} fields", kinds.len()))?.as_slice()
        };
        for (item, kind) in columns.iter().zip(kinds) {
            let word = match kind.as_str() {
            "i32" => item
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .map(|v| v as u32),
            "u32" => item.as_u64().and_then(|v| u32::try_from(v).ok()),
            _ => item
                .as_f64()
                .map(|v| v as f32)
                .filter(|v| v.is_finite())
                .map(f32::to_bits),
        }
        .ok_or_else(|| format!("element {idx} is not a valid {kind}"))?;
            words.push(word);
        }
    }
    Ok(words)
}

fn format_json_batch(kind: &str, words: &[u32]) -> std::result::Result<Bytes, String> {
    let json = match kind {
        "i32" => {
            let typed: Vec<i32> = words.iter().map(|&w| w as i32).collect();
            serde_json::to_vec(&typed)
        }
        "u32" => serde_json::to_vec(words),
        _ => {
            let typed: Vec<f32> = words.iter().map(|&w| f32::from_bits(w)).collect();
            serde_json::to_vec(&typed)
        }
    }
    .map_err(|e| format!("failed to serialize JSON response: {e}"))?;
    Ok(Bytes::from(json))
}

async fn handle_batch(service: &Service, request: Request<Incoming>) -> Response<Full<Bytes>> {
    let replacing = request.method() == Method::PUT;
    let kinds = if replacing {
        std::slice::from_ref(&service.table_type)
    } else {
        service.arguments.as_slice()
    };
    let content_type = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/octet-stream")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();

    let is_json = match content_type.as_str() {
        "" | "application/octet-stream" => false,
        "application/json" => true,
        other => {
            return closing(reply_text(
                StatusCode::UNSUPPORTED_MEDIA_TYPE,
                format!("unsupported Content-Type: {other}; expected application/octet-stream or application/json"),
            ));
        }
    };

    if service.max_body_bytes > 0 {
        if let Some(cl) = request
            .headers()
            .get(CONTENT_LENGTH)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<usize>().ok())
        {
            if cl > service.max_body_bytes {
                return closing(reply_text(
                    StatusCode::PAYLOAD_TOO_LARGE,
                    format!("Content-Length {cl} exceeds --max-body-bytes ({})", service.max_body_bytes),
                ));
            }
        }
    }

    let _guard = match try_enter_queue(service) {
        Ok(guard) => guard,
        Err(resp) => return closing(resp),
    };

    let deadline = service.request_timeout.map(|d| Instant::now() + d);
    let read = read_body_limited(request.into_body(), service.max_body_bytes);
    let body = match if let Some(timeout) = service.request_timeout {
        match tokio::time::timeout(timeout, read).await {
            Ok(result) => result,
            Err(_) => return closing(reply_text(StatusCode::REQUEST_TIMEOUT, "body timed out")),
        }
    } else {
        read.await
    } {
        Ok(bytes) => bytes,
        Err(resp) => return closing(resp),
    };

    let words = if is_json {
        match parse_json_batch(kinds, &body) {
            Ok(w) => w,
            Err(msg) => return reply_text(StatusCode::BAD_REQUEST, msg),
        }
    } else {
        if body.is_empty() {
            return reply_text(StatusCode::BAD_REQUEST, "empty binary batch");
        }
        if body.len() % (4 * kinds.len()) != 0 {
            return reply_text(
                StatusCode::BAD_REQUEST,
                "incomplete binary row",
            );
        }
        body.chunks_exact(4)
            .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
            .collect()
    };

    if replacing {
        // Chờ các yêu cầu dài đã chia nhỏ gửi xong trước khi xếp lệnh đổi bảng.
        let guard = service.table_gate.write().await;
        let (sender, answer) = oneshot::channel();
        if service.queue.send(Command::Replace(words, sender)).is_err() {
            return reply_text(StatusCode::SERVICE_UNAVAILABLE, "worker stopped");
        }
        drop(guard);
        // Bảng đã xếp hàng thì phải đợi kết quả thật, không bỏ dở vì hết hạn thường.
        return match await_answer(service, answer, None).await {
            Ok(generation) => reply_json(StatusCode::OK, serde_json::json!({"generation":generation}).to_string()),
            Err(resp) => resp,
        };
    }
    let total = words.len() / kinds.len();
    let answers = if total <= service.max_batch {
        let (sender, answer) = oneshot::channel();
        let req = batcher::Request {
            payload: Payload::Batch(words),
            deadline,
            reply: Reply::Batch(sender),
        };
        if service.queue.send(Command::Run(req)).is_err() {
            return reply_text(StatusCode::SERVICE_UNAVAILABLE, "worker stopped");
        }
        match await_answer(service, answer, deadline).await {
            Ok(ans) => ans,
            Err(resp) => return resp,
        }
    } else {
        // Một yêu cầu dùng một phiên bản bảng. Chỉ xếp trước hai phần để giới hạn bộ nhớ.
        let _guard = service.table_gate.read().await;
        let mut combined = Vec::with_capacity(total);
        let mut pending = std::collections::VecDeque::new();
        let mut chunks = words.chunks(service.max_batch * kinds.len());
        loop {
            while pending.len() < 2 {
                let Some(chunk) = chunks.next() else { break };
                let (sender, answer) = oneshot::channel();
                let req = batcher::Request {
                    payload: Payload::Batch(chunk.to_vec()),
                    deadline,
                    reply: Reply::Batch(sender),
                };
                if service.queue.send(Command::Run(req)).is_err() {
                    return reply_text(StatusCode::SERVICE_UNAVAILABLE, "worker stopped");
                }
                pending.push_back(answer);
            }
            let Some(rx) = pending.pop_front() else { break };
            match await_answer(service, rx, deadline).await {
                Ok(part) => combined.extend_from_slice(&part),
                Err(resp) => return resp,
            }
        }
        combined
    };

    if is_json {
        match format_json_batch(&service.returns, &answers) {
            Ok(bytes) => reply_json(StatusCode::OK, bytes),
            Err(msg) => reply_text(StatusCode::INTERNAL_SERVER_ERROR, msg),
        }
    } else {
        let mut out = Vec::with_capacity(answers.len() * 4);
        for word in answers {
            out.extend_from_slice(&word.to_le_bytes());
        }
        reply_bytes(StatusCode::OK, "application/octet-stream", Bytes::from(out))
    }
}

fn handle_health(service: &Service) -> Response<Full<Bytes>> {
    let ready = !service.shutting_down.load(Ordering::Acquire) && !service.queue.is_closed();
    let status = if ready {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    let payload = serde_json::json!({
        "status": if ready { "ok" } else { "unavailable" },
        "ready": ready,
        "shutting_down": service.shutting_down.load(Ordering::Acquire),
        "backend": service.backend_label,
        "argument": service.argument,
        "arguments": service.arguments,
        "argument_names": service.argument_names,
        "table_type": service.table_type,
        "max_body_bytes": service.max_body_bytes,
        "pipeline_depth": service.depth,
        "generation": service.metrics.generation.load(Ordering::Acquire),
        "returns": service.returns,
        "max_batch": service.max_batch,
        "in_flight": service.metrics.in_flight.load(Ordering::Acquire),
    });
    reply_json(status, payload.to_string())
}

fn handle_stats(service: &Service) -> Response<Full<Bytes>> {
    let m = &service.metrics;
    let payload = serde_json::json!({
        "uptime_s": service.started_at.elapsed().as_secs_f64(),
        "backend": service.backend_label,
        "argument": service.argument,
        "arguments": service.arguments,
        "generation": m.generation.load(Ordering::Acquire),
        "overlap_submissions": m.overlap_submissions.load(Ordering::Relaxed),
        "returns": service.returns,
        "max_batch": service.max_batch,
        "shutting_down": service.shutting_down.load(Ordering::Acquire),
        "in_flight": m.in_flight.load(Ordering::Acquire),
        "batches": m.batches.load(Ordering::Relaxed),
        "requests": m.requests.load(Ordering::Relaxed),
        "largest_batch": m.largest_batch.load(Ordering::Relaxed),
        "failed_batches": m.failed_batches.load(Ordering::Relaxed),
        "timed_out": m.timed_out.load(Ordering::Relaxed),
        "rejected": m.rejected.load(Ordering::Relaxed),
        "batch_ns_total": m.batch_ns_total.load(Ordering::Relaxed),
    });
    reply_json(StatusCode::OK, payload.to_string())
}

fn handle_metrics(service: &Service) -> Response<Full<Bytes>> {
    let m = &service.metrics;
    let ready = usize::from(!service.shutting_down.load(Ordering::Acquire) && !service.queue.is_closed());
    let batch_seconds = m.batch_ns_total.load(Ordering::Relaxed) as f64 / 1e9;
    let text = format!(
        "# HELP synbit_ready Whether the server is ready to serve requests (1 or 0).\n\
         # TYPE synbit_ready gauge\n\
         synbit_ready {ready}\n\
         # HELP synbit_in_flight Current requests accepted and waiting or running.\n\
         # TYPE synbit_in_flight gauge\n\
         synbit_in_flight {}\n\
         # HELP synbit_batches_total Total executed kernel batches.\n\
         # TYPE synbit_batches_total counter\n\
         synbit_batches_total {}\n\
         # HELP synbit_requests_total Total individual query elements processed.\n\
         # TYPE synbit_requests_total counter\n\
         synbit_requests_total {}\n\
         # HELP synbit_largest_batch Largest kernel batch size observed.\n\
         # TYPE synbit_largest_batch gauge\n\
         synbit_largest_batch {}\n\
         # HELP synbit_failed_batches_total Total batches that failed execution.\n\
         # TYPE synbit_failed_batches_total counter\n\
         synbit_failed_batches_total {}\n\
         # HELP synbit_timed_out_total Total requests that exceeded request timeout.\n\
         # TYPE synbit_timed_out_total counter\n\
         synbit_timed_out_total {}\n\
         # HELP synbit_rejected_total Total requests rejected by queue limit.\n\
         # TYPE synbit_rejected_total counter\n\
         synbit_rejected_total {}\n\
         # HELP synbit_batch_duration_seconds_total Cumulative kernel batch execution seconds.\n\
         # TYPE synbit_batch_duration_seconds_total counter\n\
         synbit_batch_duration_seconds_total {batch_seconds:.9}\n",
        m.in_flight.load(Ordering::Acquire),
        m.batches.load(Ordering::Relaxed),
        m.requests.load(Ordering::Relaxed),
        m.largest_batch.load(Ordering::Relaxed),
        m.failed_batches.load(Ordering::Relaxed),
        m.timed_out.load(Ordering::Relaxed),
        m.rejected.load(Ordering::Relaxed),
    );
    reply_bytes(
        StatusCode::OK,
        "text/plain; version=0.0.4; charset=utf-8",
        Bytes::from(text),
    )
}

/// So sánh không dừng sớm, để thời gian trả lời không lộ ký tự đúng đầu tiên.
fn same_secret(left: &[u8], right: &[u8]) -> bool {
    let mut diff = left.len() ^ right.len();
    for i in 0..left.len().max(right.len()) {
        diff |= usize::from(left.get(i).copied().unwrap_or(0) ^ right.get(i).copied().unwrap_or(0));
    }
    diff == 0
}

fn bearer_matches(request: &Request<Incoming>, secret: &str) -> bool {
    request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.split_once(' '))
        .is_some_and(|(scheme, token)| scheme.eq_ignore_ascii_case("bearer") && same_secret(token.trim().as_bytes(), secret.as_bytes()))
}

/// None nghĩa là được qua. Đổi bảng chỉ nhận khoá quản trị; mọi đường khác chỉ nhận khoá thường.
fn authorize(service: &Service, request: &Request<Incoming>) -> Option<Response<Full<Bytes>>> {
    let admin_route = request.method() == Method::PUT && request.uri().path() == "/table";
    let secret = if admin_route {
        match &service.admin {
            Some(secret) => Some(secret),
            None => return Some(closing(reply_text(StatusCode::FORBIDDEN, "table replacement is disabled: set SYNBIT_ADMIN_TOKEN"))),
        }
    } else {
        service.token.as_ref()
    };
    let secret = secret?;
    if bearer_matches(request, secret) {
        return None;
    }
    let mut response = closing(reply_text(StatusCode::UNAUTHORIZED, "missing or invalid bearer token"));
    response.headers_mut().insert(WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    Some(response)
}

fn handle_info(service: &Service) -> Response<Full<Bytes>> {
    let payload = serde_json::json!({
        "arguments": service.arguments,
        "argument_names": service.argument_names,
        "returns": service.returns,
        "table_type": service.table_type,
        "generation": service.metrics.generation.load(Ordering::Acquire),
        "max_batch": service.max_batch,
        "max_body_bytes": service.max_body_bytes,
        "pipeline_depth": service.depth,
        "stages": service.stages,
        "auth": service.token.is_some(),
        "table_replace": service.admin.is_some(),
    });
    reply_json(StatusCode::OK, payload.to_string())
}

async fn handle(service: Arc<Service>, request: Request<Incoming>) -> Response<Full<Bytes>> {
    if let Some(denied) = authorize(&service, &request) {
        return denied;
    }
    let path = request.uri().path();
    match (request.method(), path) {
        (&Method::GET, "/") => handle_query(&service, request).await,
        (&Method::POST, "/batch") | (&Method::PUT, "/table") => handle_batch(&service, request).await,
        (&Method::GET, "/info") => handle_info(&service),
        (&Method::GET, "/healthz") | (&Method::GET, "/readyz") => handle_health(&service),
        (&Method::GET, "/stats") => handle_stats(&service),
        (&Method::GET, "/metrics") => handle_metrics(&service),
        (_, "/" | "/batch" | "/table" | "/info" | "/healthz" | "/readyz" | "/stats" | "/metrics") => {
            reply_text(StatusCode::METHOD_NOT_ALLOWED, "method not allowed")
        }
        _ => reply_text(StatusCode::NOT_FOUND, "not found"),
    }
}

/// Named options, and the `--then` programs in the order given.
fn options() -> Result<(HashMap<String, String>, Vec<String>)> {
    let mut then = Vec::new();
    let mut options: HashMap<String, String> = [
        ("--listen", "127.0.0.1:8080"),
        ("--backend", "gpu"),
        ("--device", "0"),
        ("--max-batch", "65536"),
        ("--pipeline-depth", "2"),
        ("--max-wait-us", "200"),
        ("--split-threads", "0"),
        ("--request-timeout-ms", "30000"),
        ("--max-queue", "0"),
        ("--max-body-bytes", "16777216"),
        ("--shutdown-timeout-ms", "5000"),
    ]
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .into();
    let mut args = std::env::args().skip(1);
    while let Some(name) = args.next() {
        if !options.contains_key(&name)
            && !["--program", "--table", "--reduce", "--fields", "--then"].contains(&name.as_str())
        {
            return Err(format!("unknown option {name}"));
        }
        let value = args.next().ok_or(format!("{name} needs a value"))?;
        if name == "--then" {
            then.push(value);
        } else {
            options.insert(name, value);
        }
    }
    Ok((options, then))
}

/// Parse an option straight into the type that holds it, so an out of range
/// value is refused instead of truncated.
fn number<T>(options: &HashMap<String, String>, name: &str) -> Result<T>
where
    T: FromStr,
    T::Err: Display,
{
    let text = options.get(name).ok_or(format!("missing {name}"))?;
    text.parse().map_err(|e| format!("{name}: {e}"))
}

fn load_program(name: &str, path: &str) -> Result<Program> {
    let bytes = std::fs::read(path).map_err(|e| format!("{name} {path}: {e}"))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{name} {path}: {e}"))
}

fn config(options: &HashMap<String, String>, then: &[String]) -> Result<(batcher::Config, String)> {
    let get = |name: &str| options.get(name).ok_or(format!("missing {name}"));
    let program = |name: &str| load_program(name, get(name)?);
    let reduce = match options.contains_key("--reduce") {
        true => Some(program("--reduce")?),
        false => None,
    };
    let then = then.iter().map(|path| load_program("--then", path)).collect::<Result<_>>()?;
    let bytes = std::fs::read(get("--table")?).map_err(|e| format!("--table: {e}"))?;
    if bytes.len() % 4 != 0 {
        return Err("--table: size is not a multiple of 4 bytes".into());
    }
    let table = bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let (backend, backend_label) = match get("--backend")?.as_str() {
        "cpu" => (batcher::Backend::Cpu, "cpu".to_string()),
        "gpu" => {
            let dev: i32 = number(options, "--device")?;
            (batcher::Backend::Gpu(dev), format!("gpu:{dev}"))
        }
        "vulkan" => {
            let dev: i32 = number(options, "--device")?;
            (batcher::Backend::Vulkan(dev), format!("vulkan:{dev}"))
        }
        other => return Err(format!("unknown backend {other}")),
    };
    // kernels index with u32, which bounds both thread counts
    let max_batch = number::<u32>(options, "--max-batch")? as usize;
    if max_batch == 0 {
        return Err("--max-batch must be at least 1".into());
    }
    let program = program("--program")?;
    let fields = match options.contains_key("--fields") {
        true => number::<usize>(options, "--fields")?,
        // Có --reduce: cột yêu cầu mặc định là một, phần sau là vùng nháp.
        false if reduce.is_some() => 1,
        false => program.arrays.len().saturating_sub(1),
    };
    Ok((
        batcher::Config {
            fields,
            depth: number(options, "--pipeline-depth")?,
            program,
            reduce,
            then,
            table,
            backend,
            max_batch,
            max_wait: Duration::from_micros(number(options, "--max-wait-us")?),
            split_threads: number::<u32>(options, "--split-threads")? as usize,
        },
        backend_label,
    ))
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        let mut term = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = term {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let (options, then) = options()?;
    let request_timeout_ms = number::<u64>(&options, "--request-timeout-ms")?;
    let max_queue = number::<usize>(&options, "--max-queue")?;
    let max_body_bytes = number::<usize>(&options, "--max-body-bytes")?;
    let shutdown_timeout_ms = number::<u64>(&options, "--shutdown-timeout-ms")?;

    let (config, backend_label) = config(&options, &then)?;
    let arguments: Vec<String> = config.program.arrays.iter().skip(1).take(config.fields).cloned().collect();
    if arguments.len() != config.fields || config.fields == 0 {
        return Err("--fields does not match the program's arrays".into());
    }
    let argument = arguments[0].clone();
    let argument_names: Vec<String> = config.program.array_names.iter().skip(1).take(config.fields).cloned().collect();
    let table_type = config.program.arrays[0].clone();
    let depth = config.depth;
    let secret = |name: &str| std::env::var(name).ok().filter(|v| !v.is_empty());
    let (token, admin) = (secret("SYNBIT_TOKEN"), secret("SYNBIT_ADMIN_TOKEN"));
    if token.is_none() {
        use std::net::ToSocketAddrs;
        let local = options["--listen"]
            .to_socket_addrs()
            .map_err(|e| format!("--listen: {e}"))?
            .all(|a| a.ip().is_loopback());
        if !local {
            return Err("listening beyond this machine requires SYNBIT_TOKEN".into());
        }
    }
    let returns = config
        .then
        .last()
        .or(config.reduce.as_ref())
        .unwrap_or(&config.program)
        .returns
        .clone();
    let stages = config.then.len();
    let max_batch = config.max_batch;
    let metrics = Arc::new(Metrics::default());
    let (queue, worker) = batcher::start(config, metrics.clone())?;
    let service = Arc::new(Service {
        queue,
        metrics,
        shutting_down: AtomicBool::new(false),
        started_at: Instant::now(),
        backend_label,
        argument,
        arguments,
        argument_names,
        table_type,
        token,
        admin,
        table_gate: tokio::sync::RwLock::new(()),
        depth,
        stages,
        returns,
        max_batch,
        request_timeout: (request_timeout_ms > 0).then(|| Duration::from_millis(request_timeout_ms)),
        max_queue,
        max_body_bytes,
    });
    let listener = tokio::net::TcpListener::bind(&options["--listen"])
        .await
        .map_err(|e| e.to_string())?;
    println!(
        "listening on {}",
        listener.local_addr().map_err(|e| e.to_string())?
    );

    let active_conns = Arc::new(AtomicUsize::new(0));
    let shutdown_notify = Arc::new(Notify::new());
    let drained_notify = Arc::new(Notify::new());

    let shutdown = shutdown_signal();
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            _ = &mut shutdown => {
                service.shutting_down.store(true, Ordering::Release);
                shutdown_notify.notify_waiters();
                break;
            }
            accepted = listener.accept() => {
                let (stream, _) = match accepted {
                    Ok(connection) => connection,
                    Err(error) => {
                        // e.g. out of file handles: keep serving the open connections
                        eprintln!("accept failed: {error}");
                        tokio::time::sleep(Duration::from_millis(10)).await;
                        continue;
                    }
                };
                if let Err(error) = stream.set_nodelay(true) {
                    eprintln!("set_nodelay failed: {error}");
                }
                active_conns.fetch_add(1, Ordering::AcqRel);
                let service = service.clone();
                let active_conns = active_conns.clone();
                let shutdown_notify = shutdown_notify.clone();
                let drained_notify = drained_notify.clone();
                tokio::spawn(async move {
                    let handler = service_fn(move |request| {
                        let service = service.clone();
                        async move { Ok::<_, Infallible>(handle(service, request).await) }
                    });
                    let conn = http1::Builder::new().serve_connection(TokioIo::new(stream), handler);
                    tokio::pin!(conn);
                    tokio::select! {
                        res = conn.as_mut() => {
                            let _ = res;
                        }
                        _ = shutdown_notify.notified() => {
                            conn.as_mut().graceful_shutdown();
                            let _ = conn.await;
                        }
                    }
                    if active_conns.fetch_sub(1, Ordering::AcqRel) == 1 {
                        drained_notify.notify_waiters();
                    }
                });
            }
        }
    }

    if active_conns.load(Ordering::Acquire) > 0 {
        let deadline = Duration::from_millis(shutdown_timeout_ms);
        if deadline.is_zero() {
            // Do not wait if configured to 0.
        } else {
            let _ = tokio::time::timeout(deadline, async {
                while active_conns.load(Ordering::Acquire) > 0 {
                    drained_notify.notified().await;
                }
            })
            .await;
        }
    }
    let _ = service.queue.send(Command::Shutdown);
    let _ = worker.join();
    Ok(())
}
