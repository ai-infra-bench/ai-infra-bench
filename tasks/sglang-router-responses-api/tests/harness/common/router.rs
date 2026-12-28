//! The candidate's `sgl-router` binary, started as its own process under the unprivileged `agent`
//! user and reached only over HTTP. It cannot write anything this process reads except its
//! replies, so a test passes only on what the router answers.

use axum::http::{HeaderMap, StatusCode};
use serde_json::Value;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub const MODEL: &str = "tiny";

/// How long a router may take to listen and register its workers.
const STARTUP: Duration = Duration::from_secs(60);
/// One request, including a streamed body; the router's own upstream timeout is 5s.
const REQUEST: Duration = Duration::from_secs(60);
/// How much of the router's log a failing test prints.
const LOG_TAIL: u64 = 32 * 1024;

fn verifier_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("{name} must be set by the verifier"))
}

/// Base's `tests/fixtures/tiny_tokenizer.json`, next to Base's `tokenizer_config.json`.
pub fn tiny_tokenizer() -> String {
    verifier_env("RESPONSES_TOKENIZER")
}

/// A temporary directory next to the tokenizer fixture that the router can read. Files written
/// into it need mode 0644 (`make_readable`).
pub fn router_readable_dir() -> tempfile::TempDir {
    let tokenizer = tiny_tokenizer();
    let parent = Path::new(&tokenizer).parent().unwrap();
    let dir = tempfile::Builder::new().prefix("fixture").tempdir_in(parent).unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
    dir
}

pub fn make_readable(path: &Path) {
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o644)).unwrap();
}

pub struct Reply {
    pub status: StatusCode,
    pub headers: HeaderMap,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn content_type(&self) -> String {
        self.headers
            .get("content-type")
            .map(|v| v.to_str().unwrap().to_owned())
            .unwrap_or_default()
    }
}

pub struct Router {
    pub url: String,
    child: Child,
    log: File,
    client: reqwest::Client,
}

impl Router {
    /// A router over `workers` with `--request-timeout-secs 5` and `flags`. Unless `flags` set
    /// them, it serves model `tiny` with the tiny tokenizer and no circuit breaker. Returns once
    /// it is ready and has registered every worker.
    pub async fn start(workers: &[&str], flags: &[&str]) -> Router {
        Router::start_probing(workers, flags, "/readyz").await
    }

    /// [`Router::start`] for workers that serve none of the router's models, so it never
    /// reports ready: returns once it is live and has registered every worker.
    pub async fn start_unready(workers: &[&str], flags: &[&str]) -> Router {
        Router::start_probing(workers, flags, "/healthz").await
    }

    async fn start_probing(workers: &[&str], flags: &[&str], probe: &str) -> Router {
        let mut attempt = 0;
        loop {
            attempt += 1;
            let mut router = Router::spawn(workers, flags);
            match router.wait_ready(workers.len(), probe).await {
                Ok(()) => return router,
                // Another socket took the free port before the router bound it.
                Err(_) if attempt < 3 && router.log_tail().contains("Address already in use") => {}
                Err(e) => panic!("{e}"),
            }
        }
    }

    fn spawn(workers: &[&str], flags: &[&str]) -> Router {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .unwrap()
            .port();
        let mut args: Vec<String> = vec![
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
        ];
        if !flags.contains(&"--model-id") {
            args.push("--model-id".into());
            args.push(MODEL.into());
        }
        args.push("--request-timeout-secs".into());
        args.push("5".into());
        if !flags.contains(&"--cb-threshold") {
            args.push("--disable-circuit-breaker".into());
        }
        if !flags.contains(&"--tokenizer-path") {
            args.push("--tokenizer-path".into());
            args.push(tiny_tokenizer());
        }
        args.extend(flags.iter().map(|f| f.to_string()));
        args.push("--worker-urls".into());
        args.extend(workers.iter().map(|w| w.to_string()));
        // The log is an unlinked file of this process; the router writes it through the
        // inherited descriptors and cannot reach anything else of the verifier's.
        let log = tempfile::tempfile().unwrap();
        let child = Command::new("/usr/bin/setpriv")
            .args(["--reuid=agent", "--regid=agent", "--init-groups", "--"])
            .arg(verifier_env("RESPONSES_ROUTER_BIN"))
            .args(&args)
            .env_clear()
            .env("PATH", "/usr/local/bin:/usr/bin:/bin")
            .env("HOME", "/home/agent")
            .current_dir("/home/agent")
            .stdin(Stdio::null())
            .stdout(log.try_clone().unwrap())
            .stderr(log.try_clone().unwrap())
            .process_group(0)
            .spawn()
            .expect("start the router");
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(REQUEST)
            .build()
            .unwrap();
        Router {
            url: format!("http://127.0.0.1:{port}"),
            child,
            log,
            client,
        }
    }

    async fn wait_ready(&mut self, workers: usize, probe: &str) -> Result<(), String> {
        let deadline = Instant::now() + STARTUP;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                return Err(format!("the router exited ({status}) before it was ready"));
            }
            if self.status_of(probe).await == Some(StatusCode::OK)
                && self.registered_workers().await == Some(workers)
            {
                return Ok(());
            }
            if Instant::now() > deadline {
                return Err(format!(
                    "the router did not pass {probe} with {workers} registered workers within \
                     {STARTUP:?}"
                ));
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn status_of(&self, path: &str) -> Option<StatusCode> {
        let res = self.client.get(format!("{}{path}", self.url)).send().await.ok()?;
        Some(res.status())
    }

    /// The `sgl_router_workers` gauges summed over every mode.
    async fn registered_workers(&self) -> Option<usize> {
        let res = self.client.get(format!("{}/metrics", self.url)).send().await.ok()?;
        let text = res.text().await.ok()?;
        let mut total = 0;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("sgl_router_workers{mode=\"") {
                total += rest.rsplit(' ').next()?.parse::<usize>().ok()?;
            }
        }
        Some(total)
    }

    pub async fn request(
        &self,
        method: &str,
        path: &str,
        body: Option<Vec<u8>>,
        headers: &[(&str, &str)],
    ) -> Reply {
        let method = reqwest::Method::from_bytes(method.as_bytes()).unwrap();
        let mut req = self.client.request(method, format!("{}{path}", self.url));
        for (name, value) in headers {
            req = req.header(*name, *value);
        }
        if let Some(body) = body {
            req = req.body(body);
        }
        let res = req.send().await.unwrap_or_else(|e| panic!("{path}: {e}"));
        let status = res.status();
        let headers = res.headers().clone();
        let body = res
            .bytes()
            .await
            .unwrap_or_else(|e| panic!("{path}: reading the reply: {e}"))
            .to_vec();
        Reply {
            status,
            headers,
            body,
        }
    }

    /// Posts `body` and returns the response as soon as its headers arrive, so the caller decides
    /// when to read the stream. Dropping it closes the connection. No overall timeout applies.
    pub async fn open_stream(&self, path: &str, body: &Value) -> reqwest::Response {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let res = client
            .post(format!("{}{path}", self.url))
            .header("content-type", "application/json")
            .body(serde_json::to_vec(body).unwrap())
            .send()
            .await
            .unwrap_or_else(|e| panic!("{path}: {e}"));
        assert_eq!(res.status(), StatusCode::OK, "{path}");
        res
    }

    /// A request with an optional JSON body; returns the status, content type and body.
    pub async fn send(
        &self,
        method: &str,
        path: &str,
        body: Option<Value>,
        headers: &[(&str, &str)],
    ) -> (StatusCode, String, Vec<u8>) {
        let mut all = headers.to_vec();
        let body = body.map(|v| {
            all.push(("content-type", "application/json"));
            serde_json::to_vec(&v).unwrap()
        });
        let reply = self.request(method, path, body, &all).await;
        let ct = reply.content_type();
        (reply.status, ct, reply.body)
    }

    pub async fn metrics(&self) -> String {
        let reply = self.request("GET", "/metrics", None, &[]).await;
        assert_eq!(reply.status, StatusCode::OK, "GET /metrics");
        String::from_utf8_lossy(&reply.body).into_owned()
    }

    fn log_tail(&mut self) -> String {
        let len = self.log.metadata().map(|m| m.len()).unwrap_or(0);
        let mut out = Vec::new();
        if self.log.seek(SeekFrom::Start(len.saturating_sub(LOG_TAIL))).is_ok() {
            let _ = (&self.log).take(LOG_TAIL).read_to_end(&mut out);
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

impl Drop for Router {
    fn drop(&mut self) {
        // The router and anything it started stay in the process group it was started with.
        unsafe {
            libc::kill(-(self.child.id() as libc::pid_t), libc::SIGKILL);
        }
        let _ = self.child.wait();
        if std::thread::panicking() {
            eprintln!("---- router log (last {LOG_TAIL} bytes) ----\n{}", self.log_tail());
        }
    }
}
