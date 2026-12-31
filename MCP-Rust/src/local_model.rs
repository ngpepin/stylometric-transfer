//! Loads a model on this machine only while requests need it.
//!
//! With `local_server` in the LLM settings, the first request starts the model
//! server (for example `llama-server`), provided that the GPU has enough free
//! memory. The model is unloaded again once it has been idle for a while, and
//! when this program ends. A model server that somebody else started is used as
//! it is, and never stopped.

use crate::control::RunControl;
use crate::llm::LlmConfig;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::net::{TcpStream, ToSocketAddrs};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Prefix of the error raised when the model cannot be loaded now.
pub const UNAVAILABLE: &str = "The local model was not loaded";

/// Pause between two looks at a model that is loading or idle.
const POLL: Duration = Duration::from_millis(250);
/// Time a model server gets to end by itself before it is killed.
const STOP_TIMEOUT: Duration = Duration::from_secs(10);
/// Time to wait for an answer from a model server that may be busy loading.
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// How to start the model server that `base_url` points to.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalServer {
    /// Program and arguments. They may hold a key, so never put them in a message.
    pub command: Vec<String>,
    /// Free GPU memory that must be available before the program is started.
    pub min_free_vram_mib: u64,
    /// Index of the GPU to look at, as `nvidia-smi` counts.
    pub gpu: u64,
    pub start_timeout_seconds: u64,
    pub unload_after_seconds: u64,
}

impl LocalServer {
    /// Read the `local_server` setting; blank means that there is none.
    pub fn parse(value: Option<&Value>, base_url: &str) -> Result<Option<Self>, String> {
        let fields = match value {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::Object(fields)) => fields,
            Some(_) => return Err("local_server must be an object".into()),
        };
        const KNOWN: [&str; 5] = ["command", "min_free_vram_mib", "gpu", "start_timeout_seconds", "unload_after_seconds"];
        if let Some(name) = fields.keys().find(|name| !KNOWN.contains(&name.as_str())) {
            return Err(format!("unknown setting local_server.{name}"));
        }
        let command: Option<Vec<String>> = fields
            .get("command")
            .and_then(Value::as_array)
            .and_then(|parts| parts.iter().map(|part| part.as_str().map(str::to_string)).collect());
        let command = command
            .filter(|parts| parts.first().is_some_and(|program| !program.trim().is_empty()))
            .ok_or("local_server.command must be a list of texts: the program and its arguments")?;
        let number = |name: &str, default: Option<u64>| match fields.get(name) {
            None | Some(Value::Null) => default.ok_or_else(|| {
                format!("local_server.{name} is missing: give the free GPU memory in MiB that the model needs, or 0 to load it without a check")
            }),
            Some(value) => value.as_u64().ok_or_else(|| format!("local_server.{name} must be a whole number")),
        };
        if !authority(base_url).is_some_and(is_this_machine) {
            return Err("local_server needs a base_url on this machine, such as http://127.0.0.1:18080/v1".into());
        }
        Ok(Some(Self {
            command,
            min_free_vram_mib: number("min_free_vram_mib", None)?,
            gpu: number("gpu", Some(0))?,
            start_timeout_seconds: number("start_timeout_seconds", Some(300))?.max(1),
            unload_after_seconds: number("unload_after_seconds", Some(1800))?,
        }))
    }

    /// The setting as it was read, for roster entries that inherit it.
    pub fn to_json(&self) -> Value {
        json!({
            "command": self.command,
            "min_free_vram_mib": self.min_free_vram_mib,
            "gpu": self.gpu,
            "start_timeout_seconds": self.start_timeout_seconds,
            "unload_after_seconds": self.unload_after_seconds,
        })
    }
}

/// `host:port` of an http address, with the default port filled in.
fn authority(base_url: &str) -> Option<String> {
    let (scheme, rest) = base_url.split_once("://")?;
    let authority = rest.split(['/', '?', '#']).next()?.rsplit('@').next()?;
    let has_port = authority.rsplit_once(':').is_some_and(|(_, port)| !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()));
    let port = if scheme.eq_ignore_ascii_case("https") { 443 } else { 80 };
    (!authority.is_empty()).then(|| if has_port { authority.to_string() } else { format!("{authority}:{port}") })
}

fn is_this_machine(authority: String) -> bool {
    let host = authority.rsplit_once(':').map_or("", |(host, _)| host).trim_matches(['[', ']']);
    host.eq_ignore_ascii_case("localhost") || host.parse::<std::net::IpAddr>().is_ok_and(|ip| ip.is_loopback())
}

// ---- GPU memory ----

/// Free memory of one GPU in MiB.
fn free_vram_mib(gpu: u64) -> Result<u64, String> {
    let output = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", &gpu.to_string()])
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("nvidia-smi could not be started: {error}"))?;
    let text = String::from_utf8_lossy(&output.stdout);
    match text.trim().parse() {
        Ok(free) if output.status.success() => Ok(free),
        _ => Err(format!("nvidia-smi gave no figure for GPU {gpu}")),
    }
}

/// Refuse to load a model that does not fit.
fn check_vram(server: &LocalServer, free: impl Fn(u64) -> Result<u64, String>) -> Result<(), String> {
    let (needed, gpu) = (server.min_free_vram_mib, server.gpu);
    if needed == 0 {
        return Ok(());
    }
    match free(gpu) {
        Ok(free) if free >= needed => Ok(()),
        Ok(free) => Err(format!(
            "{UNAVAILABLE}: it needs {needed} MiB of free GPU memory, and GPU {gpu} has {free} MiB free. Close programs that use the GPU and try again."
        )),
        Err(problem) => Err(format!(
            "{UNAVAILABLE}: the free GPU memory could not be checked ({problem}). Set local_server.min_free_vram_mib to 0 to load the model without this check."
        )),
    }
}

// ---- processes ----

#[derive(Debug, Clone, PartialEq)]
enum State {
    /// Not started by this program.
    Absent,
    Running,
    Stopping,
    /// Ended by itself, with its exit status.
    Ended(String),
}

/// One model server, by its `base_url`.
struct Entry {
    state: State,
    /// Requests that need the model now.
    users: usize,
    last_used: Instant,
    stop: bool,
}

static ENTRIES: Mutex<Option<HashMap<String, Entry>>> = Mutex::new(None);
/// Held while deciding about a start, so that two requests never start two servers.
static STARTING: Mutex<()> = Mutex::new(());

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Look at or change one entry while no other thread does.
fn with_entry<T>(key: &str, action: impl FnOnce(&mut Entry) -> T) -> T {
    let mut entries = locked(&ENTRIES);
    let entry = entries.get_or_insert_with(HashMap::new).entry(key.to_string()).or_insert_with(|| Entry {
        state: State::Absent,
        users: 0,
        last_used: Instant::now(),
        stop: false,
    });
    action(entry)
}

fn state_of(key: &str) -> State {
    with_entry(key, |entry| entry.state.clone())
}

fn is_loaded(entry: &Entry) -> bool {
    matches!(entry.state, State::Running | State::Stopping)
}

/// True while a model started by this program is in memory.
pub fn any_loaded() -> bool {
    locked(&ENTRIES).iter().flat_map(HashMap::values).any(is_loaded)
}

/// Unload every model started by this program, and wait until that is done.
pub fn shutdown() {
    stop_where(|_, _| true);
}

/// Stop the matching servers and wait for them. Returns whether there were any.
fn stop_where(matches: impl Fn(&str, &Entry) -> bool) -> bool {
    let mut stopping = Vec::new();
    for (key, entry) in locked(&ENTRIES).iter_mut().flatten() {
        if is_loaded(entry) && matches(key, entry) {
            entry.stop = true;
            stopping.push(key.clone());
        }
    }
    let deadline = Instant::now() + STOP_TIMEOUT + POLL * 4;
    while stopping.iter().any(|key| with_entry(key, |entry| is_loaded(entry))) && Instant::now() < deadline {
        std::thread::sleep(POLL / 5);
    }
    !stopping.is_empty()
}

/// Keeps the model loaded while a request uses it.
#[derive(Debug)]
pub struct InUse(String);

impl InUse {
    fn new(key: &str) -> Self {
        with_entry(key, |entry| entry.users += 1);
        Self(key.to_string())
    }
}

impl Drop for InUse {
    fn drop(&mut self) {
        with_entry(&self.0, |entry| {
            entry.users -= 1;
            entry.last_used = Instant::now();
        });
    }
}

#[derive(Debug, PartialEq)]
enum Probe {
    Ready,
    Loading,
    Absent,
}

/// Ask the model server whether it can take requests.
fn probe(cfg: &LlmConfig) -> Probe {
    let addresses = authority(&cfg.base_url).and_then(|authority| authority.to_socket_addrs().ok());
    let listening = addresses.into_iter().flatten().any(|address| TcpStream::connect_timeout(&address, PROBE_TIMEOUT).is_ok());
    if !listening {
        return Probe::Absent;
    }
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(PROBE_TIMEOUT))
        .http_status_as_error(false)
        .build()
        .into();
    let mut request = agent.get(format!("{}/models", cfg.base_url));
    if !cfg.api_key.trim().is_empty() {
        request = request.header("Authorization", format!("Bearer {}", cfg.api_key));
    }
    match request.call() {
        // llama.cpp answers 503 until the model is in memory.
        Ok(response) if response.status().as_u16() == 503 => Probe::Loading,
        // Any other status shows a running server; the request itself explains the rest.
        Ok(_) => Probe::Ready,
        Err(_) => Probe::Loading,
    }
}

/// Make sure that the model is loaded. Does nothing without `local_server`.
///
/// Keep the returned value while the model is needed.
pub fn acquire(cfg: &LlmConfig, control: &RunControl) -> Result<Option<InUse>, String> {
    let Some(server) = &cfg.local_server else { return Ok(None) };
    let key = cfg.base_url.as_str();
    let in_use = InUse::new(key);
    let deadline = Instant::now() + Duration::from_secs(server.start_timeout_seconds);
    let mut started = false;
    loop {
        control.check()?;
        match state_of(key) {
            State::Stopping => {}
            State::Ended(status) if started => {
                return Err(format!("{UNAVAILABLE}: its server ended while starting ({status}). Its own messages are in the log of this program."));
            }
            state => match probe(cfg) {
                Probe::Ready => return Ok(Some(in_use)),
                Probe::Absent if state != State::Running => {
                    start(key, server)?;
                    started = true;
                }
                _ => {}
            },
        }
        if Instant::now() >= deadline {
            if started {
                stop_where(|other, _| other == key);
            }
            return Err(format!("{UNAVAILABLE}: its server was not ready after {} seconds", server.start_timeout_seconds));
        }
        std::thread::sleep(POLL);
    }
}

/// Check the GPU and start the model server, unless another request just did.
fn start(key: &str, server: &LocalServer) -> Result<(), String> {
    let _only_one = locked(&STARTING);
    if with_entry(key, |entry| is_loaded(entry)) {
        return Ok(());
    }
    let mut room = check_vram(server, free_vram_mib);
    // An idle model of our own must not block the one that is needed now.
    if room.is_err() && stop_where(|other, entry| other != key && entry.users == 0) {
        room = check_vram(server, free_vram_mib);
    }
    room?;
    let (report, outcome) = mpsc::channel();
    let (key, server) = (key.to_string(), server.clone());
    // One thread starts, watches and ends the process: on Linux the process is
    // told to end when this thread does, even if the program is killed.
    std::thread::spawn(move || match spawn(&server.command) {
        Ok(child) => {
            with_entry(&key, |entry| {
                entry.state = State::Running;
                entry.stop = false;
            });
            let _ = report.send(Ok(()));
            supervise(&key, &server, child);
        }
        Err(error) => {
            let _ = report.send(Err(format!("{UNAVAILABLE}: its program could not be started: {error}")));
        }
    });
    outcome.recv().map_err(|_| format!("{UNAVAILABLE}: its program could not be started"))?
}

fn spawn(command: &[String]) -> std::io::Result<Child> {
    let mut process = Command::new(crate::claude_code::expand_home(&command[0]));
    process
        .args(&command[1..])
        .stdin(Stdio::null())
        // Standard output may carry the MCP conversation.
        .stdout(Stdio::null())
        .stderr(Stdio::inherit());
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::process::CommandExt;
        // SAFETY: prctl is async-signal-safe and touches no memory of the parent.
        unsafe {
            process.pre_exec(|| {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
            });
        }
    }
    process.spawn()
}

/// Wait until the process ends, or end it once nobody has needed it for a while.
fn supervise(key: &str, server: &LocalServer, mut child: Child) {
    eprintln!("[MCP local model] Started; loading");
    let unload_after = Duration::from_secs(server.unload_after_seconds);
    loop {
        match child.try_wait() {
            Ok(None) => {}
            Ok(Some(status)) => {
                eprintln!("[MCP local model] Ended by itself: {status}");
                return with_entry(key, |entry| entry.state = State::Ended(status.to_string()));
            }
            Err(error) => {
                eprintln!("[MCP local model] Lost: {error}");
                return with_entry(key, |entry| entry.state = State::Ended(error.to_string()));
            }
        }
        let stop = with_entry(key, |entry| {
            let stop = entry.stop || (entry.users == 0 && entry.last_used.elapsed() >= unload_after);
            if stop {
                // From here on, new requests wait and then start a new process.
                entry.state = State::Stopping;
            }
            stop
        });
        if stop {
            end(&mut child);
            eprintln!("[MCP local model] Unloaded");
            return with_entry(key, |entry| {
                entry.state = State::Absent;
                entry.stop = false;
            });
        }
        std::thread::sleep(POLL);
    }
}

/// Ask the process to end, and kill it if it does not.
fn end(child: &mut Child) {
    #[cfg(unix)]
    {
        // SAFETY: the process has not been waited for, so its id is still its own.
        unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGTERM) };
        let deadline = Instant::now() + STOP_TIMEOUT;
        while matches!(child.try_wait(), Ok(None)) && Instant::now() < deadline {
            std::thread::sleep(POLL / 5);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(test)]
mod tests {
    use super::*;

    const URL: &str = "http://127.0.0.1:18080/v1";

    fn server(needed: u64) -> LocalServer {
        LocalServer::parse(Some(&json!({"command": ["llama-server"], "min_free_vram_mib": needed})), URL).unwrap().unwrap()
    }

    #[test]
    fn settings_are_checked_when_they_are_read() {
        assert_eq!(LocalServer::parse(None, URL), Ok(None));
        assert_eq!(LocalServer::parse(Some(&Value::Null), "https://api.example.com/v1"), Ok(None));
        let full = json!({"command": ["a", "b"], "min_free_vram_mib": 9000, "gpu": 1, "start_timeout_seconds": 60, "unload_after_seconds": 0});
        assert_eq!(LocalServer::parse(Some(&full), URL).unwrap().unwrap().to_json(), full);
        for (value, url, problem) in [
            (json!([]), URL, "must be an object"),
            (json!({"min_free_vram_mib": 1}), URL, "command"),
            (json!({"command": [], "min_free_vram_mib": 1}), URL, "command"),
            (json!({"command": "llama-server", "min_free_vram_mib": 1}), URL, "command"),
            // The check is never left out without saying so.
            (json!({"command": ["a"]}), URL, "min_free_vram_mib is missing"),
            (json!({"command": ["a"], "min_free_vram_mib": "9 GB"}), URL, "whole number"),
            (json!({"command": ["a"], "min_free_vram_mb": 1}), URL, "unknown setting local_server.min_free_vram_mb"),
            (json!({"command": ["a"], "min_free_vram_mib": 1}), "https://api.example.com/v1", "on this machine"),
            (json!({"command": ["a"], "min_free_vram_mib": 1}), "http://127.0.0.1.example.com/v1", "on this machine"),
        ] {
            let error = LocalServer::parse(Some(&value), url).unwrap_err();
            assert!(error.contains(problem), "{error}");
        }
        assert_eq!(authority("http://[::1]/v1").as_deref(), Some("[::1]:80"));
    }

    #[test]
    fn a_model_that_does_not_fit_is_refused_with_both_figures() {
        assert_eq!(check_vram(&server(9000), |_| Ok(9000)), Ok(()));
        let error = check_vram(&server(9000), |gpu| Ok(4728 + gpu)).unwrap_err();
        assert!(error.starts_with(UNAVAILABLE) && error.contains("9000 MiB") && error.contains("4728 MiB"), "{error}");
        // Not knowing is not the same as having enough.
        let error = check_vram(&server(9000), |_| Err("no such program".into())).unwrap_err();
        assert!(error.starts_with(UNAVAILABLE) && error.contains("no such program"), "{error}");
        assert_eq!(check_vram(&server(0), |_| panic!("not asked for")), Ok(()));
    }

    /// A model server in Python: loads for a moment, then answers like llama.cpp.
    #[cfg(target_os = "linux")]
    fn stand_in(load_seconds: f64, unload_after_seconds: u64) -> LlmConfig {
        const PROGRAM: &str = r#"
import http.server, json, sys, time
ready = time.time() + float(sys.argv[2])
class Handler(http.server.BaseHTTPRequestHandler):
    def reply(self, body):
        status = 200 if time.time() >= ready else 503
        data = json.dumps(body).encode()
        self.send_response(status); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self): self.reply({"data": []})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.reply({"choices": [{"message": {"content": "answer"}}]})
    def log_message(self, *args): pass
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
"#;
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let settings = json!({
            "api_key": "", "base_url": format!("http://127.0.0.1:{port}/v1"), "model": "local", "max_retries": 0, "timeout_seconds": 10,
            "local_server": {
                "command": ["python3", "-c", PROGRAM, port.to_string(), load_seconds.to_string()],
                "min_free_vram_mib": 0, "start_timeout_seconds": 20, "unload_after_seconds": unload_after_seconds,
            },
        });
        LlmConfig::parse(&settings.to_string()).unwrap()
    }

    #[cfg(target_os = "linux")]
    fn ask(cfg: &LlmConfig) -> Result<String, String> {
        crate::llm::chat_completions(cfg, &[crate::llm::Message::user("hello")], None).map(|completion| completion.content)
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn model_is_loaded_for_requests_and_unloaded_when_idle() {
        let cfg = stand_in(0.5, 1);
        assert_eq!(probe(&cfg), Probe::Absent);
        // Two requests at once share one server, which is still loading at first.
        let answers: Vec<_> = std::thread::scope(|scope| {
            let requests: Vec<_> = (0..2).map(|_| scope.spawn(|| ask(&cfg))).collect();
            requests.into_iter().map(|request| request.join().unwrap()).collect()
        });
        assert_eq!(answers, [Ok("answer".to_string()), Ok("answer".to_string())]);
        assert_eq!(state_of(&cfg.base_url), State::Running);
        // A request in progress keeps it loaded for longer than the idle limit.
        let in_use = acquire(&cfg, &RunControl::default()).unwrap();
        std::thread::sleep(Duration::from_millis(1600));
        assert_eq!(probe(&cfg), Probe::Ready);
        drop(in_use);
        let deadline = Instant::now() + Duration::from_secs(10);
        while state_of(&cfg.base_url) != State::Absent {
            assert!(Instant::now() < deadline, "still loaded");
            std::thread::sleep(Duration::from_millis(50));
        }
        assert_eq!(probe(&cfg), Probe::Absent);
        // The next request loads it again.
        assert_eq!(ask(&cfg).unwrap(), "answer");
        stop_where(|key, _| key == cfg.base_url);
        assert_eq!(probe(&cfg), Probe::Absent);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn a_model_that_cannot_load_fails_at_once_and_starts_nothing() {
        let mut cfg = stand_in(0.0, 60);
        cfg.max_retries = 3;
        cfg.backoff_base_seconds = 30.0;
        cfg.backoff_max_seconds = 30.0;
        // No GPU has this much memory; a machine without one fails the check as well.
        cfg.local_server.as_mut().unwrap().min_free_vram_mib = u64::MAX;
        let begin = Instant::now();
        let error = ask(&cfg).unwrap_err();
        assert!(error.starts_with(UNAVAILABLE) && crate::llm::is_permanent_error(&error), "{error}");
        assert!(begin.elapsed() < Duration::from_secs(20));
        assert_eq!(probe(&cfg), Probe::Absent);

        let local = cfg.local_server.as_mut().unwrap();
        local.min_free_vram_mib = 0;
        local.command = vec!["sh".into(), "-c".into(), "exit 3".into(), "secret-argument".into()];
        let error = ask(&cfg).unwrap_err();
        assert!(error.contains("exit status: 3") && !error.contains("secret-argument"), "{error}");

        cfg.local_server.as_mut().unwrap().command = vec!["/no/such/program".into()];
        assert!(ask(&cfg).unwrap_err().contains("could not be started"));
    }
}
