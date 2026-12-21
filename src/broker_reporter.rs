//! K3s / Workflow progress & output reporter for `cangling-broker`.
//!
//! Automatically connects to `cangling-broker` over gRPC (`dispatcher.v1.MessageQueue/AcceptMessages`)
//! when broker environment variables are configured, emitting the standard ImageBot / `cangling-ai`
//! workflow lifecycle messages (`node_begin`, `step_begin`, `step_progress`, `node_progress`,
//! `step_end`, `output`, `node_end`) and optionally persisting `<NODE_OUTPUT>/output.json`.
//!
//! Supported environment variables (100% compatible with `cangling-broker` & `cangling-ai`):
//! - Broker address: `CL_BROKER_ADDR` or `KAFKA_SERVER_IP_PORT` (e.g. `cangling-broker:7500`)
//! - Topic: `CL_BROKER_TOPIC` or `KAFKA_TOPIC`
//! - Task ID: `CL_BROKER_TASK_ID` or `KAFKA_TASK_ID` (defaults to `"unknown-task"`)
//! - Auth token: `CL_BROKER_AUTH_TOKEN` (optional Bearer token)
//! - Client host: `CL_BROKER_CLIENT_HOST` (optional; falls back to `HOSTNAME`)
//! - Node title: `CL_BROKER_NODE_TITLE` or `NODE_TITLE`
//! - Output file dir: `NODE_OUTPUT` (writes `<NODE_OUTPUT>/output.json` when set)

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::Duration;

use chrono::Local;
use prost::Message;
use serde_json::{Map, Value, json};
use tokio::sync::{mpsc, oneshot};
use tokio_stream::StreamExt;
use tonic::Code;
use tonic::client::Grpc;
use tonic::codec::ProstCodec;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, Endpoint};
use tracing::{debug, info, warn};
use uuid::Uuid;

use crate::pipeline::ProgressEvent;

const ACCEPT_MESSAGES_PATH: &str = "/dispatcher.v1.MessageQueue/AcceptMessages";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
const RPC_TIMEOUT: Duration = Duration::from_secs(15);
const KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
const KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(10);

/// Wire-compatible mirror of `dispatcher.v1.AcceptMessageRequest` in `cangling-broker/proto/queue.proto`.
#[derive(Clone, PartialEq, Message)]
pub struct AcceptMessageRequest {
    #[prost(string, tag = "1")]
    pub idempotency_key: String,
    #[prost(string, tag = "2")]
    pub topic: String,
    #[prost(bytes = "vec", tag = "3")]
    pub payload: Vec<u8>,
    #[prost(map = "string, string", tag = "4")]
    pub attributes: HashMap<String, String>,
}

/// Wire-compatible mirror of `dispatcher.v1.AcceptMessageResponse` in `cangling-broker/proto/queue.proto`.
#[derive(Clone, PartialEq, Message)]
pub struct AcceptMessageResponse {
    #[prost(string, tag = "1")]
    pub message_id: String,
    #[prost(bool, tag = "2")]
    pub duplicate: bool,
}

#[derive(Debug, Clone)]
pub struct BrokerConfig {
    pub broker_addr: Option<String>,
    pub topic: Option<String>,
    pub task_id: String,
    pub auth_token: Option<String>,
    pub client_host: Option<String>,
    pub node_title: String,
    pub node_output_dir: Option<PathBuf>,
}

impl BrokerConfig {
    pub fn from_env() -> Self {
        let broker_addr =
            first_non_empty_env(&["CL_BROKER_ADDR", "KAFKA_SERVER_IP_PORT", "CL_BROKER_URL"]);
        let topic = first_non_empty_env(&["CL_BROKER_TOPIC", "KAFKA_TOPIC"]);
        let task_id = first_non_empty_env(&["CL_BROKER_TASK_ID", "KAFKA_TASK_ID"])
            .unwrap_or_else(|| "unknown-task".to_string());
        let auth_token = first_non_empty_env(&["CL_BROKER_AUTH_TOKEN", "CANGLING_BROKER_TOKEN"]);
        let client_host = first_non_empty_env(&["CL_BROKER_CLIENT_HOST", "HOSTNAME"]);
        let node_title = first_non_empty_env(&["CL_BROKER_NODE_TITLE", "NODE_TITLE"])
            .unwrap_or_else(|| "苍灵空间数据预处理".to_string());
        let node_output_dir = first_non_empty_env(&["NODE_OUTPUT"]).map(PathBuf::from);

        Self {
            broker_addr,
            topic,
            task_id,
            auth_token,
            client_host,
            node_title,
            node_output_dir,
        }
    }

    pub fn is_broker_enabled(&self) -> bool {
        self.broker_addr.as_deref().is_some_and(|s| !s.is_empty())
            && self.topic.as_deref().is_some_and(|s| !s.is_empty())
    }
}

enum BrokerCommand {
    Send(Vec<u8>),
    Flush(oneshot::Sender<()>),
}

#[derive(Default)]
struct StepTracker {
    current_step: Option<u32>,
    last_sent_pct: Option<i32>,
    output_values: Map<String, Value>,
}

/// Non-blocking workflow progress reporter that bridges `cangling-data` pipeline events
/// to `cangling-broker` over gRPC and optionally writes `<NODE_OUTPUT>/output.json`.
pub struct BrokerReporter {
    cfg: BrokerConfig,
    tx: Option<mpsc::UnboundedSender<BrokerCommand>>,
    state: Mutex<StepTracker>,
}

impl BrokerReporter {
    /// Initialize from environment variables. If broker address/topic are not configured,
    /// creates an inert reporter (zero network overhead) that still honors `NODE_OUTPUT`.
    pub fn from_env() -> Self {
        Self::new(BrokerConfig::from_env())
    }

    pub fn new(cfg: BrokerConfig) -> Self {
        let tx = if cfg.is_broker_enabled() {
            let addr = cfg.broker_addr.clone().unwrap_or_default();
            let topic = cfg.topic.clone().unwrap_or_default();
            info!(
                broker = %addr,
                topic = %topic,
                task_id = %cfg.task_id,
                "cangling-broker progress reporter enabled"
            );
            let (tx, rx) = mpsc::unbounded_channel::<BrokerCommand>();
            let worker_cfg = cfg.clone();
            tokio::spawn(async move {
                run_broker_sender_loop(worker_cfg, rx).await;
            });
            Some(tx)
        } else {
            debug!(
                "cangling-broker progress reporter disabled (CL_BROKER_ADDR/KAFKA_SERVER_IP_PORT or CL_BROKER_TOPIC/KAFKA_TOPIC not set)"
            );
            None
        };

        Self {
            cfg,
            tx,
            state: Mutex::new(StepTracker::default()),
        }
    }

    pub fn is_broker_enabled(&self) -> bool {
        self.tx.is_some()
    }

    pub fn node_begin(&self, title: Option<&str>, step_count: u32) {
        let title_str = title.unwrap_or(&self.cfg.node_title);
        let msg = json!({
            "taskId": self.cfg.task_id,
            "sendTime": now_local_ymdhms(),
            "messageType": "node_begin",
            "title": title_str,
            "step_count": step_count,
        });
        self.enqueue_json(&msg);
    }

    pub fn report_progress(&self, ev: &ProgressEvent) {
        let pct = ev.percent.round().clamp(0.0, 100.0) as i32;
        let (step_idx, step_title) = map_stage_to_step(ev.stage);

        let mut guard = self.state.lock().expect("broker tracker lock");
        let prev_step = guard.current_step;

        if prev_step != Some(step_idx) {
            if let Some(old_step) = prev_step {
                let end_msg = json!({
                    "taskId": self.cfg.task_id,
                    "sendTime": now_local_ymdhms(),
                    "messageType": "step_end",
                    "step": old_step,
                    "message": "completed",
                    "success": true,
                });
                self.enqueue_json(&end_msg);
            }
            let begin_msg = json!({
                "taskId": self.cfg.task_id,
                "sendTime": now_local_ymdhms(),
                "messageType": "step_begin",
                "step": step_idx,
                "title": step_title,
            });
            self.enqueue_json(&begin_msg);
            guard.current_step = Some(step_idx);
            guard.last_sent_pct = None;
        }

        if guard.last_sent_pct == Some(pct) && ev.event != "completed" {
            return;
        }
        guard.last_sent_pct = Some(pct);
        drop(guard);

        let ts = now_local_ymdhms();
        let step_prog = json!({
            "taskId": self.cfg.task_id,
            "sendTime": ts,
            "messageType": "step_progress",
            "step": step_idx,
            "progress": pct,
            "message": ev.message,
        });
        let node_prog = json!({
            "taskId": self.cfg.task_id,
            "sendTime": ts,
            "messageType": "node_progress",
            "progress": pct,
            "message": format!("{step_title}: {}", ev.message),
        });
        self.enqueue_json(&step_prog);
        self.enqueue_json(&node_prog);
    }

    pub fn write_outputs(&self, outputs: Vec<(String, Value)>) {
        if outputs.is_empty() {
            return;
        }
        let mut kv_list = Vec::with_capacity(outputs.len());
        {
            let mut guard = self.state.lock().expect("broker tracker lock");
            for (k, v) in outputs {
                kv_list.push(json!({ "name": k, "value": v }));
                guard.output_values.insert(k, v);
            }
        }
        let msg = json!({
            "taskId": self.cfg.task_id,
            "sendTime": now_local_ymdhms(),
            "messageType": "output",
            "kvList": kv_list,
        });
        self.enqueue_json(&msg);
    }

    pub fn node_end(&self, success: bool, message: &str) {
        let open_step = {
            let mut guard = self.state.lock().expect("broker tracker lock");
            guard.current_step.take()
        };
        if let Some(step) = open_step {
            let step_end = json!({
                "taskId": self.cfg.task_id,
                "sendTime": now_local_ymdhms(),
                "messageType": "step_end",
                "step": step,
                "message": message,
                "success": success,
            });
            self.enqueue_json(&step_end);
        }

        let end_msg = json!({
            "taskId": self.cfg.task_id,
            "sendTime": now_local_ymdhms(),
            "messageType": "node_end",
            "message": message,
            "success": success,
        });
        self.enqueue_json(&end_msg);

        self.persist_node_output_file();
    }

    /// Wait up to 10 seconds for all queued progress/output/end messages to be delivered to `cangling-broker`.
    pub async fn flush(&self) {
        let Some(tx) = &self.tx else {
            return;
        };
        let (done_tx, done_rx) = oneshot::channel();
        if tx.send(BrokerCommand::Flush(done_tx)).is_ok() {
            let _ = tokio::time::timeout(Duration::from_secs(10), done_rx).await;
        }
    }

    fn persist_node_output_file(&self) {
        let Some(out_dir) = &self.cfg.node_output_dir else {
            return;
        };
        let values = {
            let guard = self.state.lock().expect("broker tracker lock");
            guard.output_values.clone()
        };
        if values.is_empty() {
            return;
        }
        if let Err(e) = fs::create_dir_all(out_dir) {
            warn!(dir = %out_dir.display(), error = %e, "Failed to create NODE_OUTPUT directory");
            return;
        }
        let path = out_dir.join("output.json");
        match serde_json::to_string_pretty(&Value::Object(values)) {
            Ok(text) => {
                if let Err(e) = fs::write(&path, text) {
                    warn!(path = %path.display(), error = %e, "Failed to write NODE_OUTPUT/output.json");
                } else {
                    info!(path = %path.display(), "Persisted workflow output variables");
                }
            }
            Err(e) => warn!(error = %e, "Failed to serialize workflow output variables"),
        }
    }

    fn enqueue_json(&self, val: &Value) {
        let Some(tx) = &self.tx else {
            return;
        };
        if let Ok(bytes) = serde_json::to_vec(val) {
            let _ = tx.send(BrokerCommand::Send(bytes));
        }
    }
}

async fn run_broker_sender_loop(cfg: BrokerConfig, mut rx: mpsc::UnboundedReceiver<BrokerCommand>) {
    let raw_addr = cfg.broker_addr.as_deref().unwrap_or_default().trim();
    let topic = cfg.topic.as_deref().unwrap_or_default().trim().to_string();
    let endpoint_url = normalize_broker_endpoint(raw_addr);

    let endpoint = match Endpoint::from_shared(endpoint_url.clone()) {
        Ok(ep) => ep
            .connect_timeout(CONNECT_TIMEOUT)
            .timeout(RPC_TIMEOUT)
            .http2_keep_alive_interval(KEEPALIVE_INTERVAL)
            .keep_alive_timeout(KEEPALIVE_TIMEOUT)
            .keep_alive_while_idle(true),
        Err(e) => {
            warn!(url = %endpoint_url, error = %e, "Invalid cangling-broker endpoint URL; disabling broker reporting");
            drain_until_closed(&mut rx).await;
            return;
        }
    };

    let mut channel: Option<Channel> = None;

    while let Some(cmd) = rx.recv().await {
        match cmd {
            BrokerCommand::Flush(done) => {
                let _ = done.send(());
            }
            BrokerCommand::Send(payload) => {
                let idempotency_key = Uuid::new_v4().to_string();
                let mut sent = false;
                for attempt in 0..3u32 {
                    if channel.is_none() {
                        match endpoint.connect().await {
                            Ok(ch) => channel = Some(ch),
                            Err(e) => {
                                warn!(
                                    url = %endpoint_url,
                                    attempt = attempt + 1,
                                    error = %e,
                                    "Failed to connect to cangling-broker"
                                );
                                tokio::time::sleep(backoff_duration(attempt)).await;
                                continue;
                            }
                        }
                    }

                    let Some(ch) = channel.clone() else {
                        continue;
                    };
                    match send_accept_message(
                        ch,
                        &topic,
                        &idempotency_key,
                        &payload,
                        cfg.auth_token.as_deref(),
                        cfg.client_host.as_deref(),
                    )
                    .await
                    {
                        Ok(resp) => {
                            debug!(
                                topic = %topic,
                                message_id = %resp.message_id,
                                duplicate = resp.duplicate,
                                "Published progress message to cangling-broker"
                            );
                            sent = true;
                            break;
                        }
                        Err(status) => {
                            let retryable = matches!(
                                status.code(),
                                Code::Unavailable
                                    | Code::DeadlineExceeded
                                    | Code::Aborted
                                    | Code::Unknown
                            );
                            warn!(
                                topic = %topic,
                                code = ?status.code(),
                                attempt = attempt + 1,
                                error = %status.message(),
                                "Failed to publish progress message to cangling-broker"
                            );
                            channel = None;
                            if !retryable {
                                break;
                            }
                            tokio::time::sleep(backoff_duration(attempt)).await;
                        }
                    }
                }
                if !sent {
                    debug!(topic = %topic, "Dropped progress message after retries");
                }
            }
        }
    }
}

async fn drain_until_closed(rx: &mut mpsc::UnboundedReceiver<BrokerCommand>) {
    while let Some(cmd) = rx.recv().await {
        if let BrokerCommand::Flush(done) = cmd {
            let _ = done.send(());
        }
    }
}

async fn send_accept_message(
    channel: Channel,
    topic: &str,
    idempotency_key: &str,
    payload: &[u8],
    auth_token: Option<&str>,
    client_host: Option<&str>,
) -> Result<AcceptMessageResponse, Box<tonic::Status>> {
    let mut grpc = Grpc::new(channel);
    grpc.ready().await.map_err(|e| {
        Box::new(tonic::Status::unavailable(format!(
            "broker service not ready: {e}"
        )))
    })?;

    let req_msg = AcceptMessageRequest {
        idempotency_key: idempotency_key.to_string(),
        topic: topic.to_string(),
        payload: payload.to_vec(),
        attributes: HashMap::new(),
    };

    let stream = tokio_stream::once(req_msg);
    let mut request = tonic::Request::new(stream);
    request.set_timeout(RPC_TIMEOUT);

    let md = request.metadata_mut();
    let client_ver = format!("rust/cangling-data-{}", env!("CARGO_PKG_VERSION"));
    if let Ok(v) = MetadataValue::try_from(client_ver) {
        md.insert("x-client-version", v);
    }
    if let Some(host) = client_host.filter(|h| !h.trim().is_empty()) {
        let ascii_host: String = host
            .chars()
            .filter(|c| *c >= ' ' && (*c as u32) < 127)
            .collect();
        if let Ok(v) = MetadataValue::try_from(ascii_host.trim()) {
            md.insert("x-client-host", v);
        }
    }
    if let Some(raw_token) = auth_token.map(str::trim).filter(|t| !t.is_empty()) {
        let bearer = if raw_token.to_ascii_lowercase().starts_with("bearer ") {
            raw_token.to_string()
        } else {
            format!("Bearer {raw_token}")
        };
        if let Ok(v) = MetadataValue::try_from(bearer) {
            md.insert("authorization", v);
        }
    }

    let codec: ProstCodec<AcceptMessageRequest, AcceptMessageResponse> = ProstCodec::default();
    let path = tonic::codegen::http::uri::PathAndQuery::from_static(ACCEPT_MESSAGES_PATH);
    let response = grpc
        .streaming(request, path, codec)
        .await
        .map_err(Box::new)?;
    let mut inbound = response.into_inner();
    match inbound.next().await {
        Some(Ok(resp)) => Ok(resp),
        Some(Err(status)) => Err(Box::new(status)),
        None => Err(Box::new(tonic::Status::unknown(
            "broker publish stream closed without response",
        ))),
    }
}

fn normalize_broker_endpoint(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    }
}

fn backoff_duration(attempt: u32) -> Duration {
    match attempt {
        0 => Duration::from_millis(200),
        1 => Duration::from_millis(600),
        _ => Duration::from_millis(1500),
    }
}

fn now_local_ymdhms() -> String {
    Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

fn first_non_empty_env(keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Ok(v) = std::env::var(k) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

fn map_stage_to_step(stage: &str) -> (u32, &'static str) {
    match stage {
        "s3_stage_input" => (1, "拉取 S3 输入数据"),
        "unpack_and_probe" => (1, "解包与元数据解析"),
        "load_dem" => (2, "加载高程模型 DEM"),
        "auto_coregister" => (3, "基准影像几何精配准"),
        "fit_pan_fusion" => (4, "全色锐化模型拟合"),
        "ortho_and_fuse" => (5, "正射纠正与全色融合"),
        "radiometric_and_gpu_overviews" => (6, "辐射增强与金字塔构建"),
        "encode_cog_and_quicklook" => (7, "输出 COG 与精度报告"),
        "s3_upload_output" => (7, "上传产物至 S3 对象存储"),
        "batch_skip" => (1, "批处理跳过已完成景"),
        "done" | "batch_done" => (7, "处理完成"),
        _ => (1, "数据处理"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_broker_endpoint_with_http_scheme() {
        assert_eq!(
            normalize_broker_endpoint("cangling-broker:7500"),
            "http://cangling-broker:7500"
        );
        assert_eq!(
            normalize_broker_endpoint("http://127.0.0.1:7500"),
            "http://127.0.0.1:7500"
        );
        assert_eq!(
            normalize_broker_endpoint("https://broker.example.com:7500"),
            "https://broker.example.com:7500"
        );
    }

    #[test]
    fn prost_accept_message_request_roundtrips() {
        let mut attrs = HashMap::new();
        attrs.insert("source".to_string(), "cangling-data".to_string());
        let req = AcceptMessageRequest {
            idempotency_key: "key-1".to_string(),
            topic: "workflow-progress".to_string(),
            payload: br#"{"messageType":"node_progress","progress":50}"#.to_vec(),
            attributes: attrs,
        };
        let encoded = req.encode_to_vec();
        let decoded = AcceptMessageRequest::decode(encoded.as_slice()).unwrap();
        assert_eq!(decoded, req);
    }

    #[test]
    fn writes_node_output_json_when_offline() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = BrokerConfig {
            broker_addr: None,
            topic: None,
            task_id: "task-test-1".to_string(),
            auth_token: None,
            client_host: None,
            node_title: "测试节点".to_string(),
            node_output_dir: Some(tmp.path().to_path_buf()),
        };
        let reporter = BrokerReporter::new(cfg);
        assert!(!reporter.is_broker_enabled());
        reporter.write_outputs(vec![
            ("output_dir".to_string(), json!("/data/out")),
            ("target_crs".to_string(), json!("EPSG:4490")),
        ]);
        reporter.node_end(true, "ok");

        let out_file = tmp.path().join("output.json");
        assert!(out_file.is_file());
        let parsed: Value = serde_json::from_str(&fs::read_to_string(out_file).unwrap()).unwrap();
        assert_eq!(parsed["output_dir"], "/data/out");
        assert_eq!(parsed["target_crs"], "EPSG:4490");
    }
}
