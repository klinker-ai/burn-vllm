//! Resumable Hugging Face model downloader.
//!
//! Files are listed from the public model API, streamed into `<file>.incomplete`
//! with HTTP Range resume, and renamed once their size and, where the API
//! publishes it, sha256 match. Requests carry connect and idle timeouts and are retried with
//! exponential backoff, so a connection that dies mid-transfer resumes instead
//! of wedging the process.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
    thread,
    time::{Duration, Instant},
};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use ureq::Agent;
use winnow_args::Args;

const API_ROOT: &str = "https://huggingface.co/api/models";
const FILE_ROOT: &str = "https://huggingface.co";
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const IDLE_TIMEOUT: Duration = Duration::from_secs(30);
const CHUNK: usize = 64 * 1024;

#[derive(Args, Debug)]
#[arg(name = "hf-download", version)]
struct Cli {
    /// Hugging Face repo id, e.g. `unsloth/DeepSeek-V4.1-Flash-1214-GGUF`.
    #[arg(long, short)]
    repo: String,
    /// Only download files matching this glob; repeatable (default: every file).
    #[arg(long, short = 'i')]
    include: Vec<String>,
    /// Output directory (default: `./<repo name>`).
    #[arg(long, short)]
    out: Option<PathBuf>,
    /// Parallel downloads.
    #[arg(long, short, default = "4")]
    jobs: usize,
    /// Stop after this many bytes this run, leaving partial files resumable (0 = no limit).
    #[arg(long, default = "0")]
    max_bytes: u64,
    /// List the matching files and exit without downloading.
    #[arg(long)]
    dry_run: bool,
}

fn main() -> Result<()> {
    run(Cli::parse())
}

fn run(args: Cli) -> Result<()> {
    ensure!(args.jobs >= 1, "--jobs must be at least 1");
    let includes = args
        .include
        .iter()
        .map(|pattern| {
            glob::Pattern::new(pattern)
                .with_context(|| format!("invalid --include glob {pattern:?}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let agent = agent();
    let files = remote_files(&agent, &args.repo)?
        .into_iter()
        .filter(|file| includes.is_empty() || includes.iter().any(|p| p.matches(&file.name)))
        .collect::<Vec<_>>();
    ensure!(
        !files.is_empty(),
        "{} has no files matching {:?}",
        args.repo,
        args.include
    );
    let dest = args
        .out
        .unwrap_or_else(|| PathBuf::from(repo_name(&args.repo)));
    let total = files.iter().map(|file| file.size).sum::<u64>();

    if args.dry_run {
        for file in &files {
            let path = dest.join(&file.name);
            let state = if path.exists() {
                "present".to_string()
            } else {
                match fs::metadata(partial_path(&path)) {
                    Ok(meta) => format!("partial {}", human(meta.len())),
                    Err(_) => "-".to_string(),
                }
            };
            println!("{:>10}  {:<16}  {}", human(file.size), state, file.name);
        }
        println!("{} files, {} total", files.len(), human(total));
        return Ok(());
    }

    fs::create_dir_all(&dest).with_context(|| format!("create {}", dest.display()))?;
    let jobs = args.jobs.min(files.len());
    let opts = Options {
        dest,
        retry: Retry::default(),
        budget: (args.max_bytes > 0).then(|| Budget::new(args.max_bytes)),
        progress: Progress::new(total, files.len()),
    };
    let queue = Mutex::new(files.into_iter());
    let mut results = Vec::new();
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..jobs {
            handles.push(scope.spawn(|| {
                let mut finished = Vec::new();
                loop {
                    let Some(file) = queue.lock().unwrap().next() else {
                        break;
                    };
                    let url = file_url(&args.repo, &file.name);
                    let outcome = sync_file(&agent, &url, &file, &opts);
                    finished.push((file.name, outcome));
                }
                finished
            }));
        }
        for handle in handles {
            results.extend(handle.join().expect("download worker panicked"));
        }
    });

    let mut failed = 0;
    let mut budget_hit = false;
    for (name, outcome) in results {
        match outcome {
            Ok(Outcome::BudgetExhausted) => budget_hit = true,
            Ok(_) => {}
            Err(err) => {
                failed += 1;
                eprintln!("  failed {name}: {err:#}");
            }
        }
    }
    opts.progress.finish();
    if budget_hit {
        eprintln!("  stopped at --max-bytes {}", args.max_bytes);
    }
    ensure!(failed == 0, "{failed} file(s) failed");
    Ok(())
}

fn agent() -> Agent {
    Agent::config_builder()
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_recv_response(Some(IDLE_TIMEOUT))
        .timeout_per_read(Some(IDLE_TIMEOUT))
        .user_agent(concat!("hf-download/", env!("CARGO_PKG_VERSION")))
        .build()
        .into()
}

fn repo_name(repo: &str) -> &str {
    repo.rsplit('/').next().unwrap_or(repo)
}

fn file_url(repo: &str, name: &str) -> String {
    format!("{FILE_ROOT}/{repo}/resolve/main/{}", encode_path(name))
}

fn encode_path(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for byte in name.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'/' => {
                out.push(byte as char);
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

#[derive(Debug, Clone)]
struct RemoteFile {
    name: String,
    size: u64,
    sha256: Option<String>,
}

#[derive(Deserialize)]
struct ApiModel {
    siblings: Vec<ApiSibling>,
}

#[derive(Deserialize)]
struct ApiSibling {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<ApiLfs>,
}

#[derive(Deserialize)]
struct ApiLfs {
    sha256: String,
    size: u64,
}

fn remote_files(agent: &Agent, repo: &str) -> Result<Vec<RemoteFile>> {
    let url = format!("{API_ROOT}/{repo}?blobs=true");
    let mut response = agent
        .get(&url)
        .call()
        .with_context(|| format!("list {repo}"))?;
    let body = response
        .body_mut()
        .read_to_vec()
        .with_context(|| format!("read {url}"))?;
    parse_api(&body)
}

fn parse_api(body: &[u8]) -> Result<Vec<RemoteFile>> {
    let model: ApiModel = serde_json::from_slice(body).context("parse model listing")?;
    Ok(model
        .siblings
        .into_iter()
        .filter_map(|sibling| {
            let size = sibling.lfs.as_ref().map(|lfs| lfs.size).or(sibling.size)?;
            Some(RemoteFile {
                name: sibling.rfilename,
                size,
                sha256: sibling.lfs.map(|lfs| lfs.sha256),
            })
        })
        .collect())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Downloaded,
    Skipped,
    BudgetExhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Transfer {
    Done,
    Budget,
}

fn sync_file(agent: &Agent, url: &str, file: &RemoteFile, opts: &Options) -> Result<Outcome> {
    let final_path = opts.dest.join(&file.name);
    let partial = partial_path(&final_path);

    if final_path.exists() {
        match verify(&final_path, file) {
            Ok(()) => {
                opts.progress.file_done();
                opts.progress
                    .message(&format!("  skip   {} (already complete)", file.name));
                return Ok(Outcome::Skipped);
            }
            Err(err) => {
                opts.progress
                    .message(&format!("  redo   {}: {err}", file.name));
                fs::remove_file(&final_path)
                    .with_context(|| format!("remove {}", final_path.display()))?;
            }
        }
    }
    if let Some(parent) = final_path.parent() {
        fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    if opts
        .budget
        .as_ref()
        .is_some_and(|budget| budget.remaining() == 0)
    {
        return Ok(Outcome::BudgetExhausted);
    }
    opts.progress
        .message(&format!("  start  {} ({})", file.name, human(file.size)));

    let mut attempt = 0;
    loop {
        attempt += 1;
        let err = match transfer_once(agent, url, file, &partial, opts) {
            Ok(Transfer::Budget) => return Ok(Outcome::BudgetExhausted),
            Ok(Transfer::Done) => match verify(&partial, file) {
                Ok(()) => {
                    fs::rename(&partial, &final_path)
                        .with_context(|| format!("rename {}", partial.display()))?;
                    opts.progress.file_done();
                    opts.progress.message(&format!(
                        "  done   {} ({})",
                        file.name,
                        human(file.size)
                    ));
                    return Ok(Outcome::Downloaded);
                }
                // The bytes are wrong, so keep nothing and fetch them again.
                Err(err) => {
                    let _ = fs::remove_file(&partial);
                    err
                }
            },
            Err(err) => err,
        };
        if attempt >= opts.retry.attempts {
            return Err(err.context(format!("{}: gave up after {attempt} attempts", file.name)));
        }
        let delay = opts.retry.backoff(attempt);
        opts.progress.message(&format!(
            "  retry  {} in {:.1}s: {err:#}",
            file.name,
            delay.as_secs_f64()
        ));
        thread::sleep(delay);
    }
}

fn transfer_once(
    agent: &Agent,
    url: &str,
    file: &RemoteFile,
    partial: &Path,
    opts: &Options,
) -> Result<Transfer> {
    let mut have = fs::metadata(partial).map(|meta| meta.len()).unwrap_or(0);
    if have > file.size {
        fs::remove_file(partial)?;
        have = 0;
    }
    if have == file.size {
        return Ok(Transfer::Done);
    }

    let mut request = agent.get(url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let mut response = request.call().with_context(|| format!("GET {url}"))?;
    match response.status().as_u16() {
        200 => {
            // The server ignored the Range header: start over.
            if have > 0 {
                fs::remove_file(partial)?;
            }
        }
        206 => {
            let start = response
                .headers()
                .get("content-range")
                .and_then(|value| value.to_str().ok())
                .and_then(content_range_start);
            ensure!(
                start == Some(have),
                "{}: server resumed at {start:?}, expected {have}",
                file.name
            );
        }
        status => bail!("{}: unexpected HTTP {status}", file.name),
    }

    let mut out = OpenOptions::new()
        .create(true)
        .append(true)
        .open(partial)
        .with_context(|| format!("open {}", partial.display()))?;
    let mut body = response.body_mut().as_reader();
    let mut buf = vec![0u8; CHUNK];
    loop {
        let read = body.read(&mut buf).with_context(|| format!("read {url}"))?;
        if read == 0 {
            break;
        }
        let take = match &opts.budget {
            Some(budget) => budget.take(read),
            None => read,
        };
        if take > 0 {
            out.write_all(&buf[..take])
                .with_context(|| format!("write {}", partial.display()))?;
            opts.progress.add(take as u64);
        }
        if take < read {
            out.flush()?;
            return Ok(Transfer::Budget);
        }
    }
    out.flush()?;
    let have = out.metadata()?.len();
    ensure!(
        have >= file.size,
        "{}: connection closed after {have} of {} bytes",
        file.name,
        file.size
    );
    Ok(Transfer::Done)
}

fn content_range_start(value: &str) -> Option<u64> {
    value
        .strip_prefix("bytes ")?
        .split('-')
        .next()?
        .trim()
        .parse()
        .ok()
}

fn partial_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".incomplete");
    PathBuf::from(name)
}

fn verify(path: &Path, file: &RemoteFile) -> Result<()> {
    let len = fs::metadata(path)
        .with_context(|| format!("stat {}", path.display()))?
        .len();
    ensure!(
        len == file.size,
        "{}: size {len} != {}",
        file.name,
        file.size
    );
    if let Some(expected) = &file.sha256 {
        let actual = sha256_file(path)?;
        ensure!(
            actual.eq_ignore_ascii_case(expected),
            "{}: sha256 {actual} != {expected}",
            file.name
        );
    }
    Ok(())
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; CHUNK];
    loop {
        let read = file.read(&mut buf)?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

struct Options {
    dest: PathBuf,
    retry: Retry,
    budget: Option<Budget>,
    progress: Progress,
}

#[derive(Clone, Copy)]
struct Retry {
    attempts: usize,
    base: Duration,
    max: Duration,
}

impl Default for Retry {
    fn default() -> Self {
        Self {
            attempts: 6,
            base: Duration::from_millis(500),
            max: Duration::from_secs(30),
        }
    }
}

impl Retry {
    fn backoff(&self, attempt: usize) -> Duration {
        let shift = attempt.saturating_sub(1).min(16) as u32;
        self.base.saturating_mul(1 << shift).min(self.max)
    }
}

struct Budget(AtomicU64);

impl Budget {
    fn new(bytes: u64) -> Self {
        Self(AtomicU64::new(bytes))
    }

    fn remaining(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }

    fn take(&self, want: usize) -> usize {
        let want = want as u64;
        match self
            .0
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                (left > 0).then(|| left.saturating_sub(want))
            }) {
            Ok(prev) => prev.min(want) as usize,
            Err(_) => 0,
        }
    }
}

struct Progress {
    total: u64,
    files: usize,
    written: AtomicU64,
    done: AtomicU64,
    started: Instant,
    render: Mutex<Render>,
}

struct Render {
    last: Instant,
    width: usize,
}

impl Render {
    fn line(&mut self, text: &str) {
        let width = text.chars().count();
        let pad = self.width.saturating_sub(width);
        let mut err = io::stderr().lock();
        let _ = write!(err, "\r{text}{}", " ".repeat(pad));
        let _ = err.flush();
        self.width = width;
    }

    fn message(&mut self, text: &str) {
        let pad = self.width;
        let mut err = io::stderr().lock();
        let _ = write!(err, "\r{}{text}\n", " ".repeat(pad));
        let _ = err.flush();
        self.width = 0;
    }
}

impl Progress {
    fn new(total: u64, files: usize) -> Self {
        Self {
            total,
            files,
            written: AtomicU64::new(0),
            done: AtomicU64::new(0),
            started: Instant::now(),
            render: Mutex::new(Render {
                last: Instant::now(),
                width: 0,
            }),
        }
    }

    fn add(&self, bytes: u64) {
        let written = self.written.fetch_add(bytes, Ordering::Relaxed) + bytes;
        let mut render = self.render.lock().unwrap();
        if render.last.elapsed() < Duration::from_millis(200) {
            return;
        }
        render.last = Instant::now();
        let done = self.done.load(Ordering::Relaxed);
        let rate = written as f64 / self.started.elapsed().as_secs_f64().max(1e-3);
        render.line(&format!(
            "  {done}/{} files  {} / {}  {}/s",
            self.files,
            human(written),
            human(self.total),
            human(rate as u64)
        ));
    }

    fn file_done(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
    }

    fn message(&self, text: &str) {
        self.render.lock().unwrap().message(text);
    }

    fn finish(&self) {
        let done = self.done.load(Ordering::Relaxed);
        let written = self.written.load(Ordering::Relaxed);
        let secs = self.started.elapsed().as_secs_f64();
        self.message(&format!(
            "  {done}/{} files, {} downloaded in {secs:.1}s",
            self.files,
            human(written)
        ));
    }
}

fn human(bytes: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 {
        format!("{bytes} B")
    } else {
        format!("{value:.1} {}", UNITS[unit])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader},
        net::{TcpListener, TcpStream},
    };

    #[derive(Clone, Copy)]
    enum Reply {
        DropAfter(usize),
        Full,
        Stall(Duration),
    }

    fn sha_hex(data: &[u8]) -> String {
        hex::encode(Sha256::digest(data))
    }

    fn content(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i.wrapping_mul(31) % 251) as u8).collect()
    }

    fn test_agent() -> Agent {
        Agent::config_builder()
            .timeout_connect(Some(Duration::from_secs(2)))
            .timeout_recv_response(Some(Duration::from_millis(200)))
            .timeout_per_read(Some(Duration::from_secs(2)))
            .build()
            .into()
    }

    fn test_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("hf-download-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn test_options(dest: &Path, total: u64, max_bytes: Option<u64>) -> Options {
        Options {
            dest: dest.to_path_buf(),
            retry: Retry {
                attempts: 4,
                base: Duration::from_millis(1),
                max: Duration::from_millis(10),
            },
            budget: max_bytes.map(Budget::new),
            progress: Progress::new(total, 1),
        }
    }

    fn read_headers(stream: &mut TcpStream) -> Vec<(String, String)> {
        let mut reader = BufReader::new(stream.try_clone().unwrap());
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let mut headers = Vec::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
            }
        }
        headers
    }

    fn spawn_server(
        body: Vec<u8>,
        script: Vec<Reply>,
    ) -> (String, thread::JoinHandle<Vec<Option<String>>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let total = body.len();
            let mut ranges = Vec::new();
            for reply in script {
                let (mut socket, _) = listener.accept().unwrap();
                let headers = read_headers(&mut socket);
                let range = headers
                    .iter()
                    .find(|(name, _)| name == "range")
                    .map(|(_, value)| value.clone());
                ranges.push(range.clone());
                let start = range
                    .as_deref()
                    .and_then(|value| value.strip_prefix("bytes="))
                    .and_then(|value| value.split('-').next())
                    .and_then(|value| value.parse::<usize>().ok())
                    .unwrap_or(0);
                match reply {
                    Reply::Stall(delay) => thread::sleep(delay),
                    Reply::DropAfter(send) => {
                        let _ = write!(
                            socket,
                            "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                        );
                        let _ = socket.write_all(&body[..send.min(total)]);
                        let _ = socket.flush();
                    }
                    Reply::Full => {
                        let rest = &body[start..];
                        if start == 0 {
                            let _ = write!(
                                socket,
                                "HTTP/1.1 200 OK\r\nContent-Length: {total}\r\nConnection: close\r\n\r\n"
                            );
                        } else {
                            let _ = write!(
                                socket,
                                "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {}-{}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                start,
                                total - 1,
                                rest.len()
                            );
                        }
                        let _ = socket.write_all(rest);
                        let _ = socket.flush();
                    }
                }
            }
            ranges
        });
        (format!("http://{addr}/data.bin"), handle)
    }

    fn remote(body: &[u8]) -> RemoteFile {
        RemoteFile {
            name: "data.bin".into(),
            size: body.len() as u64,
            sha256: Some(sha_hex(body)),
        }
    }

    #[test]
    fn resumes_after_a_dropped_connection() {
        let body = content(256 * 1024);
        let half = body.len() / 2;
        let (url, server) = spawn_server(body.clone(), vec![Reply::DropAfter(half), Reply::Full]);
        let dest = test_dir("resume");
        let opts = test_options(&dest, body.len() as u64, None);

        let outcome = sync_file(&test_agent(), &url, &remote(&body), &opts).unwrap();

        assert_eq!(outcome, Outcome::Downloaded);
        assert_eq!(fs::read(dest.join("data.bin")).unwrap(), body);
        let ranges = server.join().unwrap();
        assert_eq!(ranges[0], None);
        assert_eq!(ranges[1], Some(format!("bytes={half}-")));
        fs::remove_dir_all(dest).unwrap();
    }

    #[test]
    fn retries_after_a_stalled_response() {
        let body = content(64 * 1024);
        let (url, server) = spawn_server(
            body.clone(),
            vec![Reply::Stall(Duration::from_millis(600)), Reply::Full],
        );
        let dest = test_dir("stall");
        // The idle timeout fires first; the retry waits longer than the stall so
        // the next request is the one the server answers.
        let opts = Options {
            retry: Retry {
                attempts: 4,
                base: Duration::from_millis(500),
                max: Duration::from_millis(500),
            },
            ..test_options(&dest, body.len() as u64, None)
        };
        let started = Instant::now();

        let outcome = sync_file(&test_agent(), &url, &remote(&body), &opts).unwrap();

        assert_eq!(outcome, Outcome::Downloaded);
        assert!(started.elapsed() < Duration::from_secs(5));
        assert_eq!(fs::read(dest.join("data.bin")).unwrap(), body);
        server.join().unwrap();
        fs::remove_dir_all(dest).unwrap();
    }

    #[test]
    fn max_bytes_leaves_a_resumable_partial() {
        let body = content(256 * 1024);
        let limit = 64 * 1024;
        let (url, server) = spawn_server(body.clone(), vec![Reply::Full, Reply::Full]);
        let dest = test_dir("budget");
        let agent = test_agent();

        let opts = test_options(&dest, body.len() as u64, Some(limit as u64));
        let outcome = sync_file(&agent, &url, &remote(&body), &opts).unwrap();
        assert_eq!(outcome, Outcome::BudgetExhausted);
        assert_eq!(
            fs::metadata(dest.join("data.bin.incomplete"))
                .unwrap()
                .len(),
            limit as u64
        );

        let opts = test_options(&dest, body.len() as u64, None);
        let outcome = sync_file(&agent, &url, &remote(&body), &opts).unwrap();
        assert_eq!(outcome, Outcome::Downloaded);
        assert_eq!(fs::read(dest.join("data.bin")).unwrap(), body);
        let ranges = server.join().unwrap();
        assert_eq!(ranges[1], Some(format!("bytes={limit}-")));
        fs::remove_dir_all(dest).unwrap();
    }

    #[test]
    fn api_listing_maps_lfs_metadata() {
        let body = br#"{"siblings":[
            {"rfilename":"weights.gguf","size":10,"lfs":{"sha256":"abc","size":10,"pointerSize":134}},
            {"rfilename":"README.md","size":3,"blobId":"def"},
            {"rfilename":"no-size.bin"}
        ]}"#;

        let files = parse_api(body).unwrap();

        assert_eq!(files.len(), 2);
        assert_eq!(files[0].name, "weights.gguf");
        assert_eq!(files[0].size, 10);
        assert_eq!(files[0].sha256.as_deref(), Some("abc"));
        assert_eq!(files[1].name, "README.md");
        assert_eq!(files[1].size, 3);
        assert_eq!(files[1].sha256, None);
    }
}
