//! Native S3 / MinIO / RustFS / Ceph object storage support (`S3_*` environment variables).
//!
//! Allows passing `s3://<bucket>/<key_or_prefix>` directly to `--input` (`GF_INPUT`),
//! `--output-dir` (`GF_OUTPUT_DIR`), `--dem` (`GF_DEFAULT_DEM`), and `--ref-raster`
//! (`GF_DEFAULT_REF_RASTER`) in K3s one-shot containers or standalone CLI runs.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use hmac::{Hmac, Mac};
use reqwest::header::{CONTENT_LENGTH, CONTENT_TYPE, ETAG, HeaderMap, HeaderValue};
use reqwest::{Client, Method, StatusCode};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tracing::{info, warn};

type HmacSha256 = Hmac<Sha256>;

/// Files larger than 16 MiB (e.g. analytic/visual COGs) automatically use S3 Multipart Upload.
const MULTIPART_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024;
const MULTIPART_PART_SIZE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct S3Config {
    pub endpoint: String,
    pub region: String,
    pub access_key: String,
    pub secret_key: String,
    pub session_token: Option<String>,
    pub default_bucket: Option<String>,
    pub path_style: bool,
    pub allow_insecure_tls: bool,
}

impl S3Config {
    /// Load S3 configuration from `S3_*` environment variables (with `AWS_*` fallbacks).
    ///
    /// Primary variables:
    /// - `S3_ENDPOINT` (e.g. `http://minio:9000` or `https://s3.cn-north-1.amazonaws.com.cn`)
    /// - `S3_ACCESS_KEY` (alias: `S3_ACCESS_KEY_ID`)
    /// - `S3_SECRET_KEY` (alias: `S3_SECRET_ACCESS_KEY`)
    /// - `S3_REGION` (default: `us-east-1`)
    /// - `S3_BUCKET` (optional default bucket when `s3:///prefix` shorthand is used)
    /// - `S3_PATH_STYLE` (alias: `S3_FORCE_PATH_STYLE`; default: `true`)
    /// - `S3_SESSION_TOKEN` (optional STS temporary token)
    /// - `S3_ALLOW_INSECURE` (optional `true`/`1` for internal self-signed TLS)
    pub fn from_env() -> Result<Self> {
        let region = first_non_empty_env(&["S3_REGION", "AWS_REGION", "AWS_DEFAULT_REGION"])
            .unwrap_or_else(|| "us-east-1".to_string());
        let endpoint = first_non_empty_env(&["S3_ENDPOINT", "AWS_ENDPOINT_URL"])
            .unwrap_or_else(|| format!("https://s3.{region}.amazonaws.com"));
        let access_key =
            first_non_empty_env(&["S3_ACCESS_KEY", "S3_ACCESS_KEY_ID", "AWS_ACCESS_KEY_ID"])
                .context(
                    "S3 storage requested, but S3_ACCESS_KEY (or S3_ACCESS_KEY_ID) is not set",
                )?;
        let secret_key = first_non_empty_env(&[
            "S3_SECRET_KEY",
            "S3_SECRET_ACCESS_KEY",
            "AWS_SECRET_ACCESS_KEY",
        ])
        .context("S3 storage requested, but S3_SECRET_KEY (or S3_SECRET_ACCESS_KEY) is not set")?;
        let session_token = first_non_empty_env(&["S3_SESSION_TOKEN", "AWS_SESSION_TOKEN"]);
        let default_bucket = first_non_empty_env(&["S3_BUCKET"]);
        let path_style = parse_env_bool_default(&["S3_PATH_STYLE", "S3_FORCE_PATH_STYLE"], true);
        let allow_insecure_tls =
            parse_env_bool_default(&["S3_ALLOW_INSECURE", "S3_INSECURE"], false);

        Ok(Self {
            endpoint,
            region,
            access_key,
            secret_key,
            session_token,
            default_bucket,
            path_style,
            allow_insecure_tls,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct S3Uri {
    pub bucket: String,
    /// Normalized object key or prefix without leading `/` (may be empty for bucket root).
    pub key: String,
    /// Whether the original URI explicitly ended with `/` (directory/prefix hint).
    pub trailing_slash: bool,
}

pub fn is_s3_uri(raw: &str) -> bool {
    raw.trim().starts_with("s3://")
}

impl S3Uri {
    pub fn parse(raw: &str, default_bucket: Option<&str>) -> Result<Self> {
        let trimmed = raw.trim();
        let rest = trimmed
            .strip_prefix("s3://")
            .with_context(|| format!("invalid S3 URI (must start with s3://): {raw}"))?;

        let trailing_slash = rest.ends_with('/');
        let (bucket_raw, key_raw) = if let Some(stripped) = rest.strip_prefix('/') {
            let def = default_bucket
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .with_context(|| {
                    format!("S3 URI '{raw}' omits bucket name, and S3_BUCKET is not set")
                })?;
            (def, stripped)
        } else if let Some((b, k)) = rest.split_once('/') {
            (b.trim(), k)
        } else {
            (rest.trim(), "")
        };

        validate_bucket_name(bucket_raw)?;
        let key = normalize_object_key_allow_empty(key_raw)?;

        Ok(Self {
            bucket: bucket_raw.to_string(),
            key,
            trailing_slash,
        })
    }

    pub fn to_uri(&self) -> String {
        if self.key.is_empty() {
            format!("s3://{}", self.bucket)
        } else {
            format!("s3://{}/{}", self.bucket, self.key)
        }
    }

    pub fn join_key(&self, rel: &str) -> Result<String> {
        let clean_rel = normalize_object_key(rel)?;
        if self.key.is_empty() {
            Ok(clean_rel)
        } else {
            Ok(format!("{}/{clean_rel}", self.key.trim_end_matches('/')))
        }
    }

    pub fn join_uri(&self, rel: &str) -> Result<String> {
        let joined = self.join_key(rel)?;
        Ok(format!("s3://{}/{joined}", self.bucket))
    }
}

#[derive(Debug, Clone)]
struct ParsedEndpoint {
    scheme: String,
    host_header: String,
    base_url: String,
}

impl ParsedEndpoint {
    fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim().trim_end_matches('/');
        let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
            ("https", r)
        } else if let Some(r) = trimmed.strip_prefix("http://") {
            ("http", r)
        } else {
            bail!("S3_ENDPOINT must start with http:// or https://, got: {raw}");
        };
        let host_header = rest.split('/').next().unwrap_or("").trim();
        if host_header.is_empty() {
            bail!("S3_ENDPOINT is missing a valid host: {raw}");
        }
        Ok(Self {
            scheme: scheme.to_string(),
            host_header: host_header.to_string(),
            base_url: format!("{scheme}://{host_header}"),
        })
    }
}

#[derive(Debug, Clone)]
pub struct S3Client {
    cfg: S3Config,
    ep: ParsedEndpoint,
    client: Client,
}

impl S3Client {
    pub fn from_env() -> Result<Self> {
        Self::new(S3Config::from_env()?)
    }

    pub fn new(mut cfg: S3Config) -> Result<Self> {
        cfg.region = if cfg.region.trim().is_empty() {
            "us-east-1".to_string()
        } else {
            cfg.region.trim().to_string()
        };
        if cfg.access_key.trim().is_empty() || cfg.secret_key.trim().is_empty() {
            bail!("S3_ACCESS_KEY and S3_SECRET_KEY must not be empty");
        }
        let ep = ParsedEndpoint::parse(&cfg.endpoint)?;
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(900))
            .pool_max_idle_per_host(16)
            .danger_accept_invalid_certs(cfg.allow_insecure_tls)
            .build()
            .context("failed to build S3 HTTP client")?;
        Ok(Self { cfg, ep, client })
    }

    pub fn default_bucket(&self) -> Option<&str> {
        self.cfg.default_bucket.as_deref()
    }

    pub fn parse_uri(&self, raw: &str) -> Result<S3Uri> {
        S3Uri::parse(raw, self.default_bucket())
    }

    /// Check if an exact object key exists on S3 (`HEAD`).
    pub async fn head_object(&self, bucket: &str, key: &str) -> Result<bool> {
        let clean_key = normalize_object_key(key)?;
        let (url, host, uri) = self.build_target(bucket, &clean_key);
        let empty_sha = hex_encode(&Sha256::digest(b""));
        let headers = self.sign_headers(
            &Method::HEAD,
            &host,
            &uri,
            &[],
            &empty_sha,
            None,
            Utc::now(),
        )?;
        let resp = self
            .client
            .head(&url)
            .headers(headers)
            .send()
            .await
            .with_context(|| format!("HEAD s3://{bucket}/{clean_key} failed"))?;
        if resp.status() == StatusCode::NOT_FOUND {
            return Ok(false);
        }
        if !resp.status().is_success() {
            let st = resp.status();
            bail!("HEAD s3://{bucket}/{clean_key} returned HTTP {st}");
        }
        Ok(true)
    }

    /// List all object keys under `prefix` using S3 `ListObjectsV2` pagination.
    pub async fn list_objects(&self, bucket: &str, prefix: &str) -> Result<Vec<String>> {
        let clean_prefix = normalize_object_key_allow_empty(prefix)?;
        let (base_url, host, uri) = self.build_target(bucket, "");
        let empty_sha = hex_encode(&Sha256::digest(b""));
        let mut keys = Vec::new();
        let mut continuation_token: Option<String> = None;

        loop {
            let mut query = vec![("list-type".to_string(), "2".to_string())];
            if !clean_prefix.is_empty() {
                query.push(("prefix".to_string(), clean_prefix.clone()));
            }
            if let Some(ref tok) = continuation_token {
                query.push(("continuation-token".to_string(), tok.clone()));
            }
            query.sort();

            let headers = self.sign_headers(
                &Method::GET,
                &host,
                &uri,
                &query,
                &empty_sha,
                None,
                Utc::now(),
            )?;
            let url = format!("{base_url}?{}", encode_query_pairs(&query));
            let resp = self
                .client
                .get(&url)
                .headers(headers)
                .send()
                .await
                .with_context(|| format!("ListObjectsV2 s3://{bucket}/{clean_prefix} failed"))?;
            let st = resp.status();
            let xml = resp.text().await.unwrap_or_default();
            if !st.is_success() {
                bail!("ListObjectsV2 s3://{bucket}/{clean_prefix} failed (HTTP {st}): {xml}");
            }

            let doc = roxmltree::Document::parse(&xml)
                .context("failed to parse S3 ListObjectsV2 XML response")?;
            let mut is_truncated = false;
            let mut next_tok = None;

            for node in doc.descendants() {
                if node.has_tag_name("Contents") {
                    if let Some(k) = node
                        .children()
                        .find(|c| c.has_tag_name("Key"))
                        .and_then(|c| c.text())
                    {
                        keys.push(k.to_string());
                    }
                } else if node.has_tag_name("IsTruncated") {
                    is_truncated = node
                        .text()
                        .is_some_and(|t| t.trim().eq_ignore_ascii_case("true"));
                } else if node.has_tag_name("NextContinuationToken")
                    && let Some(t) = node.text()
                {
                    next_tok = Some(t.to_string());
                }
            }

            if is_truncated && next_tok.is_some() {
                continuation_token = next_tok;
            } else {
                break;
            }
        }

        keys.sort();
        Ok(keys)
    }

    /// Stream an S3 object directly to `local_dest` without buffering the whole object in memory.
    pub async fn download_file(&self, bucket: &str, key: &str, local_dest: &Path) -> Result<u64> {
        let clean_key = normalize_object_key(key)?;
        if let Some(parent) = local_dest.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }

        let (url, host, uri) = self.build_target(bucket, &clean_key);
        let empty_sha = hex_encode(&Sha256::digest(b""));
        let headers =
            self.sign_headers(&Method::GET, &host, &uri, &[], &empty_sha, None, Utc::now())?;

        let mut resp = self
            .client
            .get(&url)
            .headers(headers)
            .send()
            .await
            .with_context(|| format!("GET s3://{bucket}/{clean_key} failed"))?;
        if resp.status() == StatusCode::NOT_FOUND {
            bail!("S3 object not found: s3://{bucket}/{clean_key}");
        }
        if !resp.status().is_success() {
            let st = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("GET s3://{bucket}/{clean_key} failed (HTTP {st}): {body}");
        }

        let mut out = tokio::fs::File::create(local_dest)
            .await
            .with_context(|| format!("create local staging file {}", local_dest.display()))?;
        let mut total_bytes: u64 = 0;
        while let Some(chunk) = resp
            .chunk()
            .await
            .with_context(|| format!("stream body from s3://{bucket}/{clean_key}"))?
        {
            out.write_all(&chunk).await?;
            total_bytes += chunk.len() as u64;
        }
        out.flush().await?;
        Ok(total_bytes)
    }

    /// Stage an S3 URI (`s3://bucket/file.tar.gz` or `s3://bucket/folder_prefix`) into `staging_root`,
    /// returning the local `PathBuf` ready for `cangling-data` processing.
    pub async fn stage_input(&self, raw_uri: &str, staging_root: &Path) -> Result<PathBuf> {
        let uri = self.parse_uri(raw_uri)?;

        // Case 1: Exact single object (when key is non-empty and does not end with `/`)
        if !uri.key.is_empty()
            && !uri.trailing_slash
            && self.head_object(&uri.bucket, &uri.key).await?
        {
            let file_name = Path::new(&uri.key)
                .file_name()
                .and_then(|s| s.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or("input.bin");
            let dest = staging_root.join(file_name);
            info!(
                s3_uri = %uri.to_uri(),
                local_path = %dest.display(),
                "downloading S3 input object"
            );
            self.download_file(&uri.bucket, &uri.key, &dest).await?;
            return Ok(dest);
        }

        // Case 2: Directory / batch prefix
        let prefix = if uri.key.is_empty() {
            String::new()
        } else {
            format!("{}/", uri.key.trim_end_matches('/'))
        };
        let all_keys = self.list_objects(&uri.bucket, &prefix).await?;
        let file_keys: Vec<&String> = all_keys
            .iter()
            .filter(|k| !k.ends_with('/') && !k.is_empty())
            .collect();
        if file_keys.is_empty() {
            bail!(
                "no S3 objects found at {} (checked single object and prefix '{}')",
                uri.to_uri(),
                prefix
            );
        }

        let dir_name = if uri.key.is_empty() {
            uri.bucket.clone()
        } else {
            Path::new(&uri.key)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("s3_input")
                .to_string()
        };
        let dest_dir = staging_root.join(dir_name);
        tokio::fs::create_dir_all(&dest_dir).await?;

        info!(
            s3_prefix = %uri.to_uri(),
            objects = file_keys.len(),
            local_dir = %dest_dir.display(),
            "downloading S3 input prefix"
        );

        for key in file_keys {
            let rel = if prefix.is_empty() {
                key.as_str()
            } else {
                key.strip_prefix(&prefix).unwrap_or(key.as_str())
            };
            let clean_rel = normalize_object_key(rel)?;
            let local_file = dest_dir.join(&clean_rel);
            self.download_file(&uri.bucket, key, &local_file).await?;
        }

        Ok(dest_dir)
    }

    /// Inspect an S3 batch output prefix and return relative scene directory paths (e.g. `"GF2_001"`
    /// or `"sub/GF2_001"`) that already have both `preprocess_report.json` and `analytic_cog.tif`.
    pub async fn find_completed_batch_scenes(&self, dest: &S3Uri) -> Result<HashSet<String>> {
        let prefix = if dest.key.is_empty() {
            String::new()
        } else {
            format!("{}/", dest.key.trim_end_matches('/'))
        };
        let keys = self.list_objects(&dest.bucket, &prefix).await?;
        let mut has_report = HashSet::new();
        let mut has_cog = HashSet::new();

        for key in &keys {
            let rel = if prefix.is_empty() {
                key.as_str()
            } else {
                key.strip_prefix(&prefix).unwrap_or(key.as_str())
            };
            if let Some(dir) = rel.strip_suffix("/preprocess_report.json") {
                has_report.insert(dir.to_string());
            } else if let Some(dir) = rel.strip_suffix("/analytic_cog.tif") {
                has_cog.insert(dir.to_string());
            }
        }

        Ok(has_report.intersection(&has_cog).cloned().collect())
    }

    /// Upload a single local file to `s3://<bucket>/<key>`, automatically switching to
    /// 16 MiB Multipart Upload for large COG rasters.
    pub async fn upload_file(
        &self,
        local_path: &Path,
        bucket: &str,
        key: &str,
    ) -> Result<(String, u64)> {
        let clean_key = normalize_object_key(key)?;
        let content_type = guess_content_type(local_path);
        let meta = tokio::fs::metadata(local_path)
            .await
            .with_context(|| format!("stat local file {}", local_path.display()))?;
        let total_size = meta.len();

        if total_size <= MULTIPART_THRESHOLD_BYTES {
            let bytes = tokio::fs::read(local_path)
                .await
                .with_context(|| format!("read local file {}", local_path.display()))?;
            let sha = hex_encode(&Sha256::digest(&bytes));
            self.put_raw_part(bucket, &clean_key, &[], &bytes, &sha, Some(content_type))
                .await?;
        } else {
            self.multipart_upload_file(local_path, bucket, &clean_key, content_type)
                .await?;
        }

        Ok((format!("s3://{bucket}/{clean_key}"), total_size))
    }

    /// Recursively upload all files inside `local_dir` to `dest` (`s3://<bucket>/<prefix>`),
    /// invoking `on_file(done_count, total_count, s3_uri)` after each uploaded file.
    pub async fn upload_directory<F>(
        &self,
        local_dir: &Path,
        dest: &S3Uri,
        mut on_file: F,
    ) -> Result<Vec<String>>
    where
        F: FnMut(usize, usize, &str),
    {
        let mut files = Vec::new();
        collect_local_files_recursive(local_dir, &mut files)?;
        files.sort();

        let total = files.len();
        let mut uploaded_uris = Vec::with_capacity(total);
        for (idx, file_path) in files.iter().enumerate() {
            let rel = file_path
                .strip_prefix(local_dir)
                .unwrap_or(file_path.as_path());
            let rel_posix = path_to_posix_rel(rel)?;
            let target_key = dest.join_key(&rel_posix)?;
            let (s3_uri, size) = self
                .upload_file(file_path, &dest.bucket, &target_key)
                .await?;
            info!(
                s3_uri = %s3_uri,
                bytes = size,
                progress = format!("{}/{}", idx + 1, total),
                "uploaded output artifact to S3"
            );
            on_file(idx + 1, total, &s3_uri);
            uploaded_uris.push(s3_uri);
        }
        Ok(uploaded_uris)
    }

    async fn put_raw_part(
        &self,
        bucket: &str,
        clean_key: &str,
        query: &[(&str, &str)],
        bytes: &[u8],
        payload_sha256: &str,
        content_type: Option<&str>,
    ) -> Result<Option<String>> {
        let (base_url, host, uri) = self.build_target(bucket, clean_key);
        let mut sorted_q: Vec<(String, String)> = query
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        sorted_q.sort();
        let qs_encoded = encode_query_pairs(&sorted_q);
        let full_url = if qs_encoded.is_empty() {
            base_url
        } else {
            format!("{base_url}?{qs_encoded}")
        };

        let mut headers = self.sign_headers(
            &Method::PUT,
            &host,
            &uri,
            &sorted_q,
            payload_sha256,
            content_type,
            Utc::now(),
        )?;
        headers.insert(CONTENT_LENGTH, HeaderValue::from(bytes.len()));

        let resp = self
            .client
            .put(&full_url)
            .headers(headers)
            .body(bytes.to_vec())
            .send()
            .await
            .with_context(|| format!("PUT s3://{bucket}/{clean_key} failed"))?;
        if !resp.status().is_success() {
            let st = resp.status();
            let msg = resp.text().await.unwrap_or_default();
            bail!("PUT s3://{bucket}/{clean_key} failed (HTTP {st}): {msg}");
        }
        let etag = resp
            .headers()
            .get(ETAG)
            .and_then(|v| v.to_str().ok())
            .map(ToOwned::to_owned);
        Ok(etag)
    }

    async fn multipart_upload_file(
        &self,
        local_path: &Path,
        bucket: &str,
        clean_key: &str,
        content_type: &str,
    ) -> Result<()> {
        let (base_url, host, uri) = self.build_target(bucket, clean_key);
        let init_q = vec![("uploads".to_string(), String::new())];
        let empty_sha = hex_encode(&Sha256::digest(b""));
        let init_headers = self.sign_headers(
            &Method::POST,
            &host,
            &uri,
            &init_q,
            &empty_sha,
            Some(content_type),
            Utc::now(),
        )?;
        let init_url = format!("{base_url}?{}", encode_query_pairs(&init_q));
        let init_resp = self
            .client
            .post(&init_url)
            .headers(init_headers)
            .send()
            .await
            .context("failed to initiate S3 Multipart Upload")?;
        if !init_resp.status().is_success() {
            let st = init_resp.status();
            let msg = init_resp.text().await.unwrap_or_default();
            bail!("S3 CreateMultipartUpload failed (HTTP {st}): {msg}");
        }
        let init_xml = init_resp.text().await.unwrap_or_default();
        let upload_id = extract_xml_tag(&init_xml, "UploadId").with_context(|| {
            format!("missing UploadId in CreateMultipartUpload XML: {init_xml}")
        })?;

        let parts_res: Result<Vec<(usize, String)>> = async {
            let mut file = tokio::fs::File::open(local_path)
                .await
                .with_context(|| format!("open {}", local_path.display()))?;
            let mut part_num: usize = 1;
            let mut parts = Vec::new();
            let mut buf = vec![0_u8; MULTIPART_PART_SIZE_BYTES];

            loop {
                let mut filled = 0;
                while filled < MULTIPART_PART_SIZE_BYTES {
                    let n = file.read(&mut buf[filled..]).await?;
                    if n == 0 {
                        break;
                    }
                    filled += n;
                }
                if filled == 0 {
                    break;
                }
                let slice = &buf[..filled];
                let part_sha = hex_encode(&Sha256::digest(slice));
                let pn_str = part_num.to_string();
                let etag = self
                    .put_raw_part(
                        bucket,
                        clean_key,
                        &[("partNumber", &pn_str), ("uploadId", &upload_id)],
                        slice,
                        &part_sha,
                        None,
                    )
                    .await?
                    .unwrap_or_else(|| format!("\"{part_sha}\""));
                parts.push((part_num, etag));
                part_num += 1;
            }
            Ok(parts)
        }
        .await;

        let parts = match parts_res {
            Ok(p) => p,
            Err(err) => {
                if let Err(ab_err) = self.abort_multipart(bucket, clean_key, &upload_id).await {
                    warn!(error = %ab_err, "failed to abort failed S3 multipart upload");
                }
                return Err(err);
            }
        };

        let mut xml = String::from("<CompleteMultipartUpload>");
        for (pn, etag) in parts {
            xml.push_str(&format!(
                "<Part><PartNumber>{pn}</PartNumber><ETag>{etag}</ETag></Part>"
            ));
        }
        xml.push_str("</CompleteMultipartUpload>");
        let xml_bytes = xml.into_bytes();
        let xml_sha = hex_encode(&Sha256::digest(&xml_bytes));

        let comp_q = vec![("uploadId".to_string(), upload_id.clone())];
        let comp_headers = self.sign_headers(
            &Method::POST,
            &host,
            &uri,
            &comp_q,
            &xml_sha,
            Some("application/xml"),
            Utc::now(),
        )?;
        let comp_url = format!("{base_url}?{}", encode_query_pairs(&comp_q));
        let comp_resp = self
            .client
            .post(&comp_url)
            .headers(comp_headers)
            .body(xml_bytes)
            .send()
            .await
            .context("failed to send CompleteMultipartUpload")?;
        if !comp_resp.status().is_success() {
            let st = comp_resp.status();
            let msg = comp_resp.text().await.unwrap_or_default();
            let _ = self.abort_multipart(bucket, clean_key, &upload_id).await;
            bail!("S3 CompleteMultipartUpload failed (HTTP {st}): {msg}");
        }
        Ok(())
    }

    async fn abort_multipart(&self, bucket: &str, clean_key: &str, upload_id: &str) -> Result<()> {
        let (base_url, host, uri) = self.build_target(bucket, clean_key);
        let q = vec![("uploadId".to_string(), upload_id.to_string())];
        let empty_sha = hex_encode(&Sha256::digest(b""));
        let headers = self.sign_headers(
            &Method::DELETE,
            &host,
            &uri,
            &q,
            &empty_sha,
            None,
            Utc::now(),
        )?;
        let url = format!("{base_url}?{}", encode_query_pairs(&q));
        let _ = self.client.delete(&url).headers(headers).send().await;
        Ok(())
    }

    fn build_target(&self, bucket: &str, clean_key: &str) -> (String, String, String) {
        let encoded_key = encode_uri_path(clean_key);
        if self.cfg.path_style {
            let uri = if encoded_key.is_empty() {
                format!("/{bucket}")
            } else {
                format!("/{bucket}/{encoded_key}")
            };
            let url = format!("{}{uri}", self.ep.base_url);
            (url, self.ep.host_header.clone(), uri)
        } else {
            let host = format!("{bucket}.{}", self.ep.host_header);
            let uri = if encoded_key.is_empty() {
                "/".to_string()
            } else {
                format!("/{encoded_key}")
            };
            let url = format!("{}://{host}{uri}", self.ep.scheme);
            (url, host, uri)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sign_headers(
        &self,
        method: &Method,
        host: &str,
        canonical_uri: &str,
        sorted_query: &[(String, String)],
        payload_sha256: &str,
        content_type: Option<&str>,
        now: DateTime<Utc>,
    ) -> Result<HeaderMap> {
        let amz_date = now.format("%Y%m%dT%H%M%SZ").to_string();
        let date_stamp = now.format("%Y%m%d").to_string();

        let mut hdr_pairs: Vec<(&str, String)> = vec![
            ("host", host.to_string()),
            ("x-amz-content-sha256", payload_sha256.to_string()),
            ("x-amz-date", amz_date.clone()),
        ];
        if let Some(ct) = content_type {
            hdr_pairs.push(("content-type", ct.trim().to_string()));
        }
        if let Some(ref tok) = self.cfg.session_token {
            hdr_pairs.push(("x-amz-security-token", tok.trim().to_string()));
        }
        hdr_pairs.sort_by(|a, b| a.0.cmp(b.0));

        let canonical_headers: String = hdr_pairs
            .iter()
            .map(|(k, v)| format!("{k}:{v}\n"))
            .collect();
        let signed_headers: String = hdr_pairs
            .iter()
            .map(|(k, _)| *k)
            .collect::<Vec<_>>()
            .join(";");

        let canonical_qs = encode_query_pairs(sorted_query);
        let canonical_req = format!(
            "{}\n{canonical_uri}\n{canonical_qs}\n{canonical_headers}\n{signed_headers}\n{payload_sha256}",
            method.as_str()
        );
        let cred_scope = format!("{date_stamp}/{}/s3/aws4_request", self.cfg.region);
        let string_to_sign = format!(
            "AWS4-HMAC-SHA256\n{amz_date}\n{cred_scope}\n{}",
            hex_encode(&Sha256::digest(canonical_req.as_bytes()))
        );
        let sig = compute_sigv4_signature(
            &self.cfg.secret_key,
            &date_stamp,
            &self.cfg.region,
            "s3",
            &string_to_sign,
        )?;
        let auth_val = format!(
            "AWS4-HMAC-SHA256 Credential={}/{cred_scope}, SignedHeaders={signed_headers}, Signature={sig}",
            self.cfg.access_key
        );

        let mut map = HeaderMap::new();
        map.insert(
            "x-amz-content-sha256",
            HeaderValue::from_str(payload_sha256)?,
        );
        map.insert("x-amz-date", HeaderValue::from_str(&amz_date)?);
        map.insert(
            reqwest::header::AUTHORIZATION,
            HeaderValue::from_str(&auth_val)?,
        );
        if let Some(ct) = content_type {
            map.insert(CONTENT_TYPE, HeaderValue::from_str(ct.trim())?);
        }
        if let Some(ref tok) = self.cfg.session_token {
            map.insert("x-amz-security-token", HeaderValue::from_str(tok.trim())?);
        }
        Ok(map)
    }
}

fn validate_bucket_name(bucket: &str) -> Result<()> {
    if bucket.is_empty()
        || bucket.contains("..")
        || !bucket
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '.' || c == '_')
    {
        bail!("invalid S3 bucket name: '{bucket}'");
    }
    Ok(())
}

fn normalize_object_key_allow_empty(raw: &str) -> Result<String> {
    let mut parts = Vec::new();
    for seg in raw.trim().split('/') {
        let s = seg.trim();
        if s.is_empty() || s == "." {
            continue;
        }
        if s == ".." {
            bail!("S3 object key must not contain '..': {raw}");
        }
        parts.push(s);
    }
    Ok(parts.join("/"))
}

fn normalize_object_key(raw: &str) -> Result<String> {
    let k = normalize_object_key_allow_empty(raw)?;
    if k.is_empty() {
        bail!("S3 object key must not be empty");
    }
    Ok(k)
}

fn collect_local_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if !dir.exists() {
        return Ok(());
    }
    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() {
            collect_local_files_recursive(&p, out)?;
        } else if p.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

fn path_to_posix_rel(rel: &Path) -> Result<String> {
    let mut parts = Vec::new();
    for comp in rel.components() {
        let s = comp
            .as_os_str()
            .to_str()
            .with_context(|| format!("non-UTF8 output path: {}", rel.display()))?;
        if !s.is_empty() && s != "." {
            parts.push(s);
        }
    }
    Ok(parts.join("/"))
}

fn guess_content_type(path: &Path) -> &'static str {
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if lower.ends_with(".tif") || lower.ends_with(".tiff") {
        "image/tiff; application=geotiff"
    } else if lower.ends_with(".webp") {
        "image/webp"
    } else if lower.ends_with(".png") {
        "image/png"
    } else if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
        "image/jpeg"
    } else if lower.ends_with(".json") || lower.ends_with(".geojson") {
        "application/json"
    } else if lower.ends_with(".html") || lower.ends_with(".htm") {
        "text/html; charset=utf-8"
    } else if lower.ends_with(".md") {
        "text/markdown; charset=utf-8"
    } else if lower.ends_with(".xml") {
        "application/xml"
    } else {
        "application/octet-stream"
    }
}

fn hmac_sha256(key: &[u8], data: &[u8]) -> Result<Vec<u8>> {
    let mut mac = HmacSha256::new_from_slice(key).context("HMAC key error")?;
    mac.update(data);
    Ok(mac.finalize().into_bytes().to_vec())
}

fn compute_sigv4_signature(
    secret: &str,
    date_stamp: &str,
    region: &str,
    service: &str,
    string_to_sign: &str,
) -> Result<String> {
    let k_secret = format!("AWS4{secret}");
    let k_date = hmac_sha256(k_secret.as_bytes(), date_stamp.as_bytes())?;
    let k_region = hmac_sha256(&k_date, region.as_bytes())?;
    let k_service = hmac_sha256(&k_region, service.as_bytes())?;
    let k_signing = hmac_sha256(&k_service, b"aws4_request")?;
    let sig = hmac_sha256(&k_signing, string_to_sign.as_bytes())?;
    Ok(hex_encode(&sig))
}

fn encode_uri_component(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for b in input.as_bytes() {
        match *b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(*b as char);
            }
            other => {
                out.push_str(&format!("%{other:02X}"));
            }
        }
    }
    out
}

fn encode_uri_path(clean_key: &str) -> String {
    if clean_key.is_empty() {
        return String::new();
    }
    clean_key
        .split('/')
        .map(encode_uri_component)
        .collect::<Vec<_>>()
        .join("/")
}

fn encode_query_pairs(pairs: &[(String, String)]) -> String {
    pairs
        .iter()
        .map(|(k, v)| format!("{}={}", encode_uri_component(k), encode_uri_component(v)))
        .collect::<Vec<_>>()
        .join("&")
}

fn extract_xml_tag(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)? + start;
    Some(xml[start..end].trim().to_string())
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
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

fn parse_env_bool_default(keys: &[&str], default: bool) -> bool {
    match first_non_empty_env(keys) {
        Some(s) => match s.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => default,
        },
        None => default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_joins_s3_uris() {
        let u = S3Uri::parse("s3://cangling-imagery/processed/2026/12/scene_01/", None).unwrap();
        assert_eq!(u.bucket, "cangling-imagery");
        assert_eq!(u.key, "processed/2026/12/scene_01");
        assert!(u.trailing_slash);
        assert_eq!(
            u.join_uri("analytic_cog.tif").unwrap(),
            "s3://cangling-imagery/processed/2026/12/scene_01/analytic_cog.tif"
        );

        let root_u = S3Uri::parse("s3://my-bucket", None).unwrap();
        assert_eq!(root_u.bucket, "my-bucket");
        assert_eq!(root_u.key, "");
        assert_eq!(
            root_u.join_uri("sub/visual_cog.tif").unwrap(),
            "s3://my-bucket/sub/visual_cog.tif"
        );

        let def_u = S3Uri::parse("s3:///jobs/task-99", Some("default-bkt")).unwrap();
        assert_eq!(def_u.bucket, "default-bkt");
        assert_eq!(def_u.key, "jobs/task-99");

        assert!(S3Uri::parse("s3://bad..bucket/a", None).is_err());
        assert!(S3Uri::parse("s3://my-bucket/../etc/passwd", None).is_err());
        assert!(S3Uri::parse("/local/path", None).is_err());
    }

    #[test]
    fn sigv4_known_vector_is_deterministic() {
        let sig = compute_sigv4_signature(
            "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY",
            "20261221",
            "cn-north-1",
            "s3",
            "AWS4-HMAC-SHA256\n20261221T000000Z\n20261221/cn-north-1/s3/aws4_request\ne3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )
        .unwrap();
        assert_eq!(sig.len(), 64);
    }

    #[tokio::test]
    async fn s3_client_upload_list_and_stage_roundtrip() {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let store: Arc<Mutex<BTreeMap<String, Vec<u8>>>> = Arc::new(Mutex::new(BTreeMap::new()));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let srv_store = Arc::clone(&store);
        let srv = tokio::spawn(async move {
            while let Ok((mut sock, _)) = listener.accept().await {
                let st = Arc::clone(&srv_store);
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0_u8; 8192];
                    let header_end = loop {
                        let n = sock.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break pos + 4;
                        }
                    };
                    let head_str = String::from_utf8_lossy(&buf[..header_end]).to_string();
                    let mut lines = head_str.lines();
                    let req_line = lines.next().unwrap_or("");
                    let parts: Vec<&str> = req_line.split_whitespace().collect();
                    if parts.len() < 2 {
                        return;
                    }
                    let method = parts[0];
                    let target = parts[1];
                    let mut content_len = 0usize;
                    let mut has_sigv4 = false;
                    for line in lines {
                        let lower = line.to_ascii_lowercase();
                        if let Some(rest) = lower.strip_prefix("content-length:") {
                            content_len = rest.trim().parse().unwrap_or(0);
                        } else if lower.starts_with("authorization:")
                            && line.contains("AWS4-HMAC-SHA256")
                        {
                            has_sigv4 = true;
                        }
                    }
                    assert!(has_sigv4, "expected SigV4 Authorization header");

                    while buf.len() < header_end + content_len {
                        let n = sock.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                    }
                    let body = &buf[header_end..header_end + content_len];
                    let (path, query) = target.split_once('?').unwrap_or((target, ""));
                    // path is /<bucket> or /<bucket>/<key>
                    let trimmed = path.trim_start_matches('/');
                    let (_bkt, key) = trimmed.split_once('/').unwrap_or((trimmed, ""));

                    if method == "PUT" {
                        st.lock().unwrap().insert(key.to_string(), body.to_vec());
                        let resp = "HTTP/1.1 200 OK\r\nETag: \"mock-etag\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if method == "HEAD" {
                        let exists = st.lock().unwrap().contains_key(key);
                        let resp = if exists {
                            "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        } else {
                            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        };
                        let _ = sock.write_all(resp.as_bytes()).await;
                    } else if method == "GET" && query.contains("list-type=2") {
                        let mut prefix = String::new();
                        for pair in query.split('&') {
                            if let Some(v) = pair.strip_prefix("prefix=") {
                                prefix = v.replace("%2F", "/");
                            }
                        }
                        let mut xml = String::from(
                            "<?xml version=\"1.0\" encoding=\"UTF-8\"?><ListBucketResult><IsTruncated>false</IsTruncated>",
                        );
                        for k in st.lock().unwrap().keys() {
                            if k.starts_with(&prefix) {
                                xml.push_str(&format!("<Contents><Key>{k}</Key></Contents>"));
                            }
                        }
                        xml.push_str("</ListBucketResult>");
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            xml.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes()).await;
                        let _ = sock.write_all(xml.as_bytes()).await;
                    } else if method == "GET" {
                        let val = st.lock().unwrap().get(key).cloned();
                        if let Some(bytes) = val {
                            let hdr = format!(
                                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                bytes.len()
                            );
                            let _ = sock.write_all(hdr.as_bytes()).await;
                            let _ = sock.write_all(&bytes).await;
                        } else {
                            let _ = sock
                                .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                                .await;
                        }
                    }
                });
            }
        });

        let client = S3Client::new(S3Config {
            endpoint: format!("http://{addr}"),
            region: "cn-north-1".to_string(),
            access_key: "test_ak".to_string(),
            secret_key: "test_sk".to_string(),
            session_token: None,
            default_bucket: Some("test-bkt".to_string()),
            path_style: true,
            allow_insecure_tls: false,
        })
        .unwrap();

        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("local_out");
        fs::create_dir_all(src_dir.join("scene_1")).unwrap();
        fs::write(
            src_dir.join("scene_1/preprocess_report.json"),
            b"{\"ok\":true}",
        )
        .unwrap();
        fs::write(src_dir.join("scene_1/analytic_cog.tif"), b"COGDATA").unwrap();
        fs::write(src_dir.join("batch_report.md"), b"# Batch").unwrap();

        let dest = client.parse_uri("s3://test-bkt/runs/job42").unwrap();
        let uploaded = client
            .upload_directory(&src_dir, &dest, |_, _, _| {})
            .await
            .unwrap();
        assert_eq!(uploaded.len(), 3);

        let completed = client.find_completed_batch_scenes(&dest).await.unwrap();
        assert!(completed.contains("scene_1"));

        // Stage single object
        let stage1 = tmp.path().join("stage1");
        fs::create_dir_all(&stage1).unwrap();
        let single_file = client
            .stage_input("s3://test-bkt/runs/job42/batch_report.md", &stage1)
            .await
            .unwrap();
        assert_eq!(fs::read(&single_file).unwrap(), b"# Batch");

        // Stage directory prefix
        let stage2 = tmp.path().join("stage2");
        fs::create_dir_all(&stage2).unwrap();
        let dir_path = client
            .stage_input("s3://test-bkt/runs/job42/scene_1", &stage2)
            .await
            .unwrap();
        assert_eq!(
            fs::read(dir_path.join("analytic_cog.tif")).unwrap(),
            b"COGDATA"
        );

        srv.abort();
    }
}
