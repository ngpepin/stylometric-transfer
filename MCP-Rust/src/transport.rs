//! MCP transports: newline-delimited JSON-RPC over stdio, and a minimal
//! HTTP/1.1 listener that answers one JSON-RPC message per connection.
//!
//! The HTTP listener can take over a socket from systemd and end when it is idle.
//! systemd then keeps the port open without a server process, and starts one for
//! the next connection.

use crate::control::{ProgressFn, RunControl};
use crate::llm::LlmConfig;
use crate::mcp::{calls_llm_tool, error_response, handle_message, SERVER_NAME};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{mpsc, Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// Hard cap on an HTTP request (headers + body) so a bogus Content-Length
/// cannot grow the buffer without bound. Large enough for a corpus of many books.
const MAX_HTTP_REQUEST: usize = 1024 * 1024 * 1024;
/// Cap on the request line and headers alone.
const MAX_HTTP_HEADERS: usize = 64 * 1024;
const NO_STREAM: &str = "405 Method Not Allowed";
/// Time to receive a whole request, and to write each part of an answer, so that a
/// stalled client cannot block a worker.
const HTTP_IO_TIMEOUT: Duration = Duration::from_secs(30);
/// Pause between signs of life while a client waits for a long tool call. Clients
/// give up on a silent connection after one to five minutes.
const KEEP_ALIVE: Duration = if cfg!(test) { Duration::from_millis(50) } else { Duration::from_secs(15) };

/// A panicking holder leaves these simple values usable, so ignore poisoning.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---- stdio ----

/// Serve newline-delimited JSON-RPC over stdin/stdout until EOF.
pub fn serve_stdio(config: &LlmConfig) -> Result<(), String> {
    serve_lines(std::io::stdin().lock(), std::io::stdout(), config)
}

/// Requests that can still be cancelled, by their serialized JSON-RPC id.
type ActiveRequests = Mutex<HashMap<String, Arc<AtomicBool>>>;

/// Writes whole messages from any thread.
struct Output<W> {
    writer: Mutex<W>,
    /// Text around each message: a line for stdio, an event for HTTP.
    frame: (&'static str, &'static str),
    failure: Mutex<Option<String>>,
    active: ActiveRequests,
}

impl<W: Write> Output<W> {
    fn new(writer: W, frame: (&'static str, &'static str)) -> Self {
        Self {
            writer: Mutex::new(writer),
            frame,
            failure: Mutex::new(None),
            active: Mutex::new(HashMap::new()),
        }
    }

    fn send(&self, message: &Value) {
        self.write(&format!("{}{message}{}", self.frame.0, self.frame.1));
    }

    fn write(&self, text: &str) {
        let mut writer = lock(&self.writer);
        let written = writer.write_all(text.as_bytes()).and_then(|()| writer.flush());
        if let Err(error) = written {
            *lock(&self.failure) = Some(format!("output error: {error}"));
            // Nobody can receive further results, so stop paying for them.
            for cancelled in lock(&self.active).values() {
                cancelled.store(true, Ordering::Relaxed);
            }
        }
    }
}

/// Read messages from `input` and answer on `output`.
///
/// Model-backed tools run one at a time on a worker thread. The reader stays
/// free to answer pings and local tools, and to receive cancellations.
fn serve_lines<R, W>(mut input: R, output: W, config: &LlmConfig) -> Result<(), String>
where
    R: BufRead,
    W: Write + Send + 'static,
{
    let output = Arc::new(Output::new(output, ("", "\n")));
    let (jobs, queue) = mpsc::channel::<(Value, Vec<RunControl>)>();
    let worker = {
        let output = output.clone();
        let config = config.clone();
        std::thread::spawn(move || {
            for (message, controls) in queue {
                if let Some(response) = handle_message(&message, &config, &controls) {
                    output.send(&response);
                }
                let mut active = lock(&output.active);
                for request in requests_in(&message) {
                    active.remove(&request["id"].to_string());
                }
            }
        })
    };

    let mut line = Vec::new();
    let result = loop {
        if let Some(error) = lock(&output.failure).clone() {
            break Err(error);
        }
        line.clear();
        match input.read_until(b'\n', &mut line) {
            Ok(0) => break Ok(()),
            Ok(_) => {}
            Err(error) => break Err(format!("stdin error: {error}")),
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        // Parsing bytes also covers invalid UTF-8, which must not end the session.
        let message: Value = match serde_json::from_slice(&line) {
            Ok(message) => message,
            Err(error) => {
                output.send(&error_response(
                    &Value::Null,
                    -32700,
                    &format!("parse error: {error}"),
                ));
                continue;
            }
        };
        for request in requests_in(&message) {
            if request["method"] == "notifications/cancelled" {
                let id = request["params"]["requestId"].to_string();
                if let Some(cancelled) = lock(&output.active).get(&id) {
                    cancelled.store(true, Ordering::Relaxed);
                }
            }
        }
        if calls_llm_tool(&message) {
            let controls = requests_in(&message)
                .iter()
                .map(|request| register(request, &output))
                .collect();
            if jobs.send((message, controls)).is_err() {
                break Err("the tool worker stopped".to_string());
            }
        } else if let Some(response) = handle_message(&message, config, &[]) {
            output.send(&response);
        }
    };
    // Finish accepted work: a client may close stdin right after its last request.
    drop(jobs);
    let _ = worker.join();
    let failure = lock(&output.failure).clone();
    result.and(failure.map_or(Ok(()), Err))
}

fn requests_in(message: &Value) -> &[Value] {
    message
        .as_array()
        .map_or(std::slice::from_ref(message), Vec::as_slice)
}

/// Create the control handle for one queued request.
fn register<W: Write + Send + 'static>(request: &Value, output: &Arc<Output<W>>) -> RunControl {
    let cancelled = Arc::new(AtomicBool::new(false));
    if let Some(id) = request.get("id") {
        lock(&output.active).insert(id.to_string(), cancelled.clone());
    }
    let token = request["params"]["_meta"]["progressToken"].clone();
    let progress = (token.is_string() || token.is_number()).then(|| {
        let output = output.clone();
        // The protocol requires progress to increase with every notification.
        let reported = AtomicI64::new(-1);
        let report = move |done: u64, total: u64, message: &str| {
            let done = done as i64;
            if reported.fetch_max(done, Ordering::Relaxed) < done {
                output.send(&json!({
                    "jsonrpc": "2.0",
                    "method": "notifications/progress",
                    "params": {"progressToken": token, "progress": done, "total": total, "message": message}
                }));
            }
        };
        Arc::new(report) as Arc<ProgressFn>
    });
    RunControl::new(cancelled, progress)
}

// ---- HTTP ----

/// A request that could not be read, with the status that explains why.
struct HttpError {
    status: &'static str,
    message: String,
}

impl HttpError {
    fn new(status: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

/// Locate the byte immediately following the HTTP header terminator.
fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|pos| pos + 4)
}

/// Retrieve a header value using a case-insensitive field-name comparison.
fn header_value<'a>(head: &'a str, name: &str) -> Option<&'a str> {
    head.lines().skip(1).find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// True when a browser page on this machine sent the request.
///
/// The server has no authentication, so a web page that the user merely visits
/// must not be able to reach it, directly or through DNS rebinding. Programs
/// other than browsers send no Origin header.
fn is_local_origin(origin: &str) -> bool {
    let Some((_, authority)) = origin.split_once("://") else {
        return false;
    };
    let host = match authority.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => authority.split([':', '/']).next().unwrap_or(""),
    };
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
}

/// Read with an absolute deadline, preventing slow trickles from extending the request indefinitely.
fn read_http_chunk(
    stream: &mut TcpStream,
    chunk: &mut [u8],
    deadline: Instant,
) -> Result<usize, String> {
    let remaining = deadline
        .checked_duration_since(Instant::now())
        .filter(|duration| !duration.is_zero())
        .ok_or("HTTP request deadline exceeded")?;
    stream
        .set_read_timeout(Some(remaining))
        .map_err(|e| e.to_string())?;
    stream.read(chunk).map_err(|e| e.to_string())
}

/// One request, as far as this server needs it.
struct HttpRequest {
    body: Vec<u8>,
    /// The client can read a stream of events instead of one JSON answer.
    accepts_events: bool,
}

/// Read one Content-Length-delimited POST body; `None` if the client sent nothing.
fn read_http_request(stream: &mut TcpStream) -> Result<Option<HttpRequest>, HttpError> {
    const BAD_REQUEST: &str = "400 Bad Request";
    const TOO_LARGE: &str = "413 Content Too Large";
    let timed_out = |message| HttpError::new("408 Request Timeout", message);
    let deadline = Instant::now() + HTTP_IO_TIMEOUT;
    let mut buffer: Vec<u8> = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    let header_end = loop {
        let read = read_http_chunk(stream, &mut chunk, deadline).map_err(timed_out)?;
        if read == 0 {
            return if buffer.is_empty() {
                Ok(None)
            } else {
                Err(HttpError::new(
                    BAD_REQUEST,
                    "incomplete HTTP request headers",
                ))
            };
        }
        // Search only the new bytes, plus a terminator split across two reads.
        let from = buffer.len().saturating_sub(3);
        buffer.extend_from_slice(&chunk[..read]);
        if let Some(end) = find_header_end(&buffer[from..]) {
            break from + end;
        }
        if buffer.len() > MAX_HTTP_HEADERS {
            return Err(HttpError::new(
                "431 Request Header Fields Too Large",
                "HTTP request headers too large",
            ));
        }
    };
    let head = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
    if head.split_whitespace().next() != Some("POST") {
        return Err(HttpError::new(
            NO_STREAM,
            "send JSON-RPC messages with POST",
        ));
    }
    if header_value(&head, "Origin").is_some_and(|origin| !is_local_origin(origin)) {
        return Err(HttpError::new(
            "403 Forbidden",
            "requests from web pages on other hosts are not accepted",
        ));
    }
    let length: usize = header_value(&head, "Content-Length")
        .ok_or_else(|| HttpError::new("411 Length Required", "missing Content-Length"))?
        .parse()
        .map_err(|_| HttpError::new(BAD_REQUEST, "invalid Content-Length"))?;
    // Reject an oversized declared body before reading any of it.
    let end = header_end
        .checked_add(length)
        .filter(|end| *end <= MAX_HTTP_REQUEST)
        .ok_or_else(|| {
            let limit = MAX_HTTP_REQUEST / (1024 * 1024 * 1024);
            HttpError::new(TOO_LARGE, format!("request too large; the limit is {limit} GB"))
        })?;
    let expects_continue = header_value(&head, "Expect")
        .is_some_and(|value| value.eq_ignore_ascii_case("100-continue"));
    if expects_continue && buffer.len() < end {
        // Without this, clients such as curl pause before sending a large body.
        stream
            .write_all(b"HTTP/1.1 100 Continue\r\n\r\n")
            .map_err(|e| timed_out(e.to_string()))?;
    }
    while buffer.len() < end {
        let read = read_http_chunk(stream, &mut chunk, deadline).map_err(timed_out)?;
        if read == 0 {
            return Err(HttpError::new(BAD_REQUEST, "incomplete HTTP request body"));
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let accepts_events = header_value(&head, "Accept")
        .is_some_and(|value| value.to_ascii_lowercase().contains("text/event-stream"));
    // Cut the body out in place: a second copy of a large corpus would be wasteful.
    buffer.truncate(end);
    buffer.drain(..header_end);
    Ok(Some(HttpRequest { body: buffer, accepts_events }))
}

/// Send a complete response; an absent body is allowed for `202 Accepted`.
fn write_http(stream: &mut TcpStream, status: &str, body: Option<&Value>) -> Result<(), String> {
    let payload = body.map(Value::to_string).unwrap_or_default();
    let content_type = body.map_or("", |_| "Content-Type: application/json\r\n");
    let allow = if status.starts_with("405") {
        "Allow: POST\r\n"
    } else {
        ""
    };
    let reply = format!(
        "HTTP/1.1 {status}\r\n{content_type}{allow}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream
        .write_all(reply.as_bytes())
        .map_err(|e| e.to_string())?;
    stream.flush().map_err(|e| e.to_string())
}

/// Let the client read an error reply before the connection closes.
///
/// Closing a socket with unread input resets the connection, which can discard
/// the reply. Reading is bounded in both size and time.
fn discard_unread_input(stream: &mut TcpStream) {
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let deadline = Instant::now() + Duration::from_secs(1);
    let mut chunk = [0u8; 16 * 1024];
    for _ in 0..64 {
        if !matches!(read_http_chunk(stream, &mut chunk, deadline), Ok(read) if read > 0) {
            break;
        }
    }
}

/// Read one request, dispatch it, and answer with an appropriate HTTP status.
fn handle_http_connection(stream: &mut TcpStream, config: &LlmConfig) -> Result<(), String> {
    stream
        .set_write_timeout(Some(HTTP_IO_TIMEOUT))
        .map_err(|e| e.to_string())?;
    let HttpRequest { body, accepts_events } = match read_http_request(stream) {
        Ok(Some(request)) => request,
        Ok(None) => return Ok(()),
        Err(error) => {
            let reply = error_response(&Value::Null, -32600, &error.message);
            if write_http(stream, error.status, Some(&reply)).is_ok() {
                discard_unread_input(stream);
            }
            // Clients ask with GET whether there is a stream of server messages. There is none.
            return if error.status == NO_STREAM { Ok(()) } else { Err(error.message) };
        }
    };
    let message = serde_json::from_slice::<Value>(&body);
    drop(body); // It can be large, and a tool call can take minutes.
    match message {
        Ok(message) if accepts_events && calls_llm_tool(&message) => {
            stream_answer(stream, &message, config)
        }
        Ok(message) => match handle_message(&message, config, &[]) {
            Some(response) => write_http(stream, "200 OK", Some(&response)),
            // Notifications are acknowledged without a JSON-RPC response.
            None => write_http(stream, "202 Accepted", None),
        },
        Err(e) => {
            let reply = error_response(&Value::Null, -32700, &format!("parse error: {e}"));
            write_http(stream, "400 Bad Request", Some(&reply))
        }
    }
}

/// Answer a tool call that can take minutes as a stream of events.
///
/// The stream carries progress, if the client asked for it, and regular signs of
/// life. There is no way to fetch a missed answer later, so the run stops when the
/// client is gone instead of using the model for nothing.
fn stream_answer(stream: &mut TcpStream, message: &Value, config: &LlmConfig) -> Result<(), String> {
    let mut writer = stream.try_clone().map_err(|e| e.to_string())?;
    writer
        .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n")
        .map_err(|e| e.to_string())?;
    let output = Arc::new(Output::new(writer, ("event: message\ndata: ", "\n\n")));
    let controls: Vec<RunControl> = requests_in(message)
        .iter()
        .map(|request| register(request, &output))
        .collect();
    let (done, finished) = mpsc::channel::<()>();
    std::thread::scope(|scope| {
        let output = &output;
        scope.spawn(move || {
            while finished.recv_timeout(KEEP_ALIVE) == Err(mpsc::RecvTimeoutError::Timeout) {
                output.write(": still working\n\n");
            }
        });
        // Dropped at the end of this block, also after a panic, which ends the thread above.
        let _done = done;
        if let Some(response) = handle_message(message, config, &controls) {
            output.send(&response);
        }
    });
    let failure = lock(&output.failure).clone();
    failure.map_or(Ok(()), Err)
}

/// The listening socket that systemd passed to this process, if any.
///
/// Call this before other threads start: it removes the variables that announce
/// the socket, so that a model process does not take them for its own.
pub fn inherited_listener() -> Result<Option<TcpListener>, String> {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::FromRawFd;
        /// systemd passes sockets from this number on (`sd_listen_fds`).
        const FIRST_SOCKET: std::os::fd::RawFd = 3;
        let number = |name| std::env::var(name).ok().and_then(|value| value.parse::<u32>().ok());
        let (owner, count) = (number("LISTEN_PID"), number("LISTEN_FDS"));
        for name in ["LISTEN_PID", "LISTEN_FDS", "LISTEN_FDNAMES"] {
            std::env::remove_var(name);
        }
        if owner == Some(std::process::id()) && count.is_some_and(|count| count > 0) {
            if count != Some(1) {
                return Err("systemd passed more than one socket; use a single ListenStream".into());
            }
            // SAFETY: LISTEN_PID names this process, so this descriptor is open and
            // was passed for its use; nothing else here refers to it.
            let given = unsafe { TcpListener::from_raw_fd(FIRST_SOCKET) };
            given
                .local_addr()
                .map_err(|e| format!("the socket from systemd is not a TCP socket: {e}"))?;
            // A duplicate is not passed on to model processes, which would keep the port.
            return given.try_clone().map(Some).map_err(|e| e.to_string());
        }
    }
    Ok(None)
}

/// Wait for a connection. Returns whether there is one.
#[cfg(target_os = "linux")]
fn wait_for_connection(listener: &TcpListener, limit: Duration) -> Result<bool, String> {
    use std::os::fd::AsRawFd;
    let mut waiting = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // Rounded up, or the last fraction of a millisecond would be a busy loop.
    let milliseconds = i32::try_from(limit.as_millis() + 1).unwrap_or(i32::MAX);
    // SAFETY: one valid entry, which lives until the call returns.
    let ready = unsafe { libc::poll(&mut waiting, 1, milliseconds) };
    if ready >= 0 {
        return Ok(ready > 0);
    }
    let error = std::io::Error::last_os_error();
    match error.kind() {
        std::io::ErrorKind::Interrupted => Ok(false),
        _ => Err(format!("cannot wait for connections: {error}")),
    }
}

/// Number of open connections, and when the last one ended.
type Activity = Mutex<(usize, Instant)>;

/// Counts a connection as closed when dropped, also after a panic.
struct Open<'a>(&'a Activity);

impl Drop for Open<'_> {
    fn drop(&mut self) {
        let mut activity = lock(self.0);
        *activity = (activity.0 - 1, Instant::now());
    }
}

/// Wait until there is a connection to accept, or return false after `limit` without work.
///
/// Deciding before accepting loses no connection: one that arrives later stays in
/// the queue of the socket, which systemd holds, and starts a new server.
#[cfg(target_os = "linux")]
fn has_work(listener: &TcpListener, limit: Duration, activity: &Activity) -> Result<bool, String> {
    loop {
        let (open, last) = *lock(activity);
        let busy = open > 0 || crate::local_model::any_loaded();
        let left = if busy { limit } else { limit.saturating_sub(last.elapsed()) };
        if left.is_zero() {
            return Ok(false);
        }
        if wait_for_connection(listener, left)? {
            return Ok(true);
        }
    }
}

/// Give freed memory back to the system, which the GNU allocator would otherwise keep:
/// several gigabytes after a request of one.
fn return_free_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: the function takes no pointers and may be called at any time.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Serve JSON-RPC over a minimal HTTP/1.1 listener (one request per connection).
///
/// With `idle_exit`, return once there was nothing to do for that long.
pub fn serve_http(listener: TcpListener, idle_exit: Option<Duration>, config: &LlmConfig) -> Result<(), String> {
    #[cfg(not(target_os = "linux"))]
    if idle_exit.is_some() {
        return Err("--idle-exit is only available on Linux".into());
    }
    let address = listener.local_addr().map_err(|e| e.to_string())?;
    println!("{SERVER_NAME} listening on http://{address}");
    if !address.ip().is_loopback() {
        eprintln!("warning: {address} is reachable from other machines and this server has no authentication");
    }
    let activity: Arc<Activity> = Arc::new(Mutex::new((0, Instant::now())));
    // Bound both concurrent workers and queued connections. Backpressure is
    // applied to the listener when the queue fills rather than spawning
    // an unlimited number of threads.
    const WORKERS: usize = 8;
    let (sender, receiver) = mpsc::sync_channel::<TcpStream>(WORKERS * 2);
    let receiver = Arc::new(Mutex::new(receiver));
    for _ in 0..WORKERS {
        let receiver = receiver.clone();
        let config = config.clone();
        let activity = activity.clone();
        std::thread::spawn(move || loop {
            let stream = lock(&receiver).recv();
            let Ok(mut stream) = stream else { break };
            let _open = Open(&activity);
            if let Err(e) = handle_http_connection(&mut stream, &config) {
                eprintln!("request error: {e}");
            }
            return_free_memory();
        });
    }
    loop {
        #[cfg(target_os = "linux")]
        if let Some(limit) = idle_exit {
            if !has_work(&listener, limit, &activity)? {
                println!("{SERVER_NAME} stopping after {} idle seconds", limit.as_secs());
                return Ok(());
            }
        }
        match listener.accept() {
            Ok((stream, _)) => {
                lock(&activity).0 += 1;
                sender.send(stream).map_err(|_| "HTTP workers stopped")?;
            }
            Err(e) => {
                eprintln!("connection error: {e}");
                // Running out of file descriptors fails instantly; do not spin.
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
}

#[cfg(test)]
mod stdio_tests {
    use super::*;

    /// Output that the test can read while the server is still running.
    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Write for Shared {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            lock(&self.0).extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Shared {
        fn messages(&self) -> Vec<Value> {
            String::from_utf8(lock(&self.0).clone())
                .unwrap()
                .lines()
                .map(|line| serde_json::from_str(line).unwrap())
                .collect()
        }

        fn wait_for(&self, what: &str, found: impl Fn(&Value) -> bool) -> Value {
            let deadline = Instant::now() + Duration::from_secs(10);
            loop {
                if let Some(message) = self.messages().into_iter().find(&found) {
                    return message;
                }
                assert!(
                    Instant::now() < deadline,
                    "no {what} in {:?}",
                    self.messages()
                );
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }

    /// Provider that answers each rewrite only when the test releases it.
    pub(super) fn slow_provider() -> (LlmConfig, mpsc::Sender<()>, mpsc::Receiver<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (release, released) = mpsc::channel::<()>();
        let (arrived, arrivals) = mpsc::channel::<()>();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let body = read_http_request(&mut stream);
                assert!(body.is_ok_and(|body| body.is_some()));
                let _ = arrived.send(());
                if released.recv().is_err() {
                    break;
                }
                let content =
                    json!({"final_markdown": "Rewritten text.", "deviations": []}).to_string();
                let reply = json!({"choices": [{"message": {"content": content}}]});
                let _ = write_http(&mut stream, "200 OK", Some(&reply));
            }
        });
        let config = LlmConfig {
            base_url: format!("http://{address}"),
            model: "mock".into(),
            max_retries: 0,
            timeout_seconds: 10,
            ..Default::default()
        };
        (config, release, arrivals)
    }

    pub(super) fn apply_request(id: i64) -> Value {
        json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{
            "name":"apply",
            "arguments":{"markdown":"One short paragraph of text.","fingerprint":{},"fiction":false,"max_retries":0},
            "_meta":{"progressToken":"token"}
        }})
    }

    #[test]
    fn invalid_input_does_not_end_the_session() {
        let output = Shared::default();
        let mut input = b"{broken\n\xff\xfe\n\n".to_vec();
        input.extend_from_slice(br#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#);
        serve_lines(&input[..], output.clone(), &LlmConfig::default()).unwrap();
        let messages = output.messages();
        assert_eq!(messages.len(), 3);
        assert_eq!(messages[0]["error"]["code"], -32700);
        assert_eq!(messages[1]["error"]["code"], -32700);
        assert_eq!(messages[2], json!({"jsonrpc":"2.0","id":7,"result":{}}));
    }

    #[test]
    fn server_answers_and_reports_progress_during_a_rewrite() {
        let (config, release, arrivals) = slow_provider();
        let output = Shared::default();
        let (reader, mut writer) = std::io::pipe().unwrap();
        let server = {
            let output = output.clone();
            std::thread::spawn(move || {
                serve_lines(std::io::BufReader::new(reader), output, &config)
            })
        };
        writeln!(writer, "{}", apply_request(1)).unwrap();
        arrivals.recv_timeout(Duration::from_secs(10)).unwrap();
        // The rewrite is now waiting for the provider.
        writeln!(writer, r#"{{"jsonrpc":"2.0","id":2,"method":"ping"}}"#).unwrap();
        output.wait_for("ping response", |m| m["id"] == 2);
        assert!(!output.messages().iter().any(|m| m["id"] == 1));
        // Closing stdin must not abandon the accepted request.
        drop(writer);
        release.send(()).unwrap();
        server.join().unwrap().unwrap();
        let messages = output.messages();
        let response = messages.iter().find(|m| m["id"] == 1).unwrap();
        assert_eq!(
            response["result"]["structuredContent"]["final_markdown"],
            "Rewritten text."
        );
        let progress: Vec<i64> = messages
            .iter()
            .filter(|m| m["method"] == "notifications/progress")
            .map(|m| {
                assert_eq!(m["params"]["progressToken"], "token");
                m["params"]["progress"].as_i64().unwrap()
            })
            .collect();
        assert_eq!(progress, [0, 1]);
    }

    #[test]
    fn cancelled_requests_stop_and_are_not_answered() {
        let (config, release, arrivals) = slow_provider();
        let output = Shared::default();
        let (reader, mut writer) = std::io::pipe().unwrap();
        let server = {
            let output = output.clone();
            std::thread::spawn(move || {
                serve_lines(std::io::BufReader::new(reader), output, &config)
            })
        };
        writeln!(writer, "{}", apply_request(1)).unwrap();
        writeln!(writer, "{}", apply_request(2)).unwrap();
        arrivals.recv_timeout(Duration::from_secs(10)).unwrap();
        // Cancel the running request and the one still queued behind it.
        for id in [1, 2] {
            writeln!(writer, r#"{{"jsonrpc":"2.0","method":"notifications/cancelled","params":{{"requestId":{id}}}}}"#).unwrap();
        }
        writeln!(writer, r#"{{"jsonrpc":"2.0","id":3,"method":"ping"}}"#).unwrap();
        output.wait_for("ping response", |m| m["id"] == 3);
        release.send(()).unwrap();
        drop(writer);
        server.join().unwrap().unwrap();
        assert!(!output
            .messages()
            .iter()
            .any(|m| m["id"] == 1 || m["id"] == 2));
        // The queued request never reached the provider.
        assert!(arrivals.try_recv().is_err());
    }
}

#[cfg(test)]
mod service_tests {
    use super::stdio_tests::{apply_request, slow_provider};
    use super::*;

    const PING: &str = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;

    fn send(address: std::net::SocketAddr, headers: &str, body: &str) -> TcpStream {
        let mut client = TcpStream::connect(address).unwrap();
        client.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(client, "POST /mcp HTTP/1.1\r\n{headers}Content-Length: {}\r\n\r\n{body}", body.len()).unwrap();
        client
    }

    fn answer(mut client: TcpStream) -> String {
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        reply
    }

    const EVENTS: &str = "Accept: application/json, text/event-stream\r\n";

    /// Read until `text` has arrived.
    fn read_until(client: &mut TcpStream, text: &str) -> String {
        let mut received = Vec::new();
        let mut byte = [0u8; 1];
        while !String::from_utf8_lossy(&received).contains(text) {
            assert_eq!(client.read(&mut byte).unwrap(), 1, "stream ended early");
            received.push(byte[0]);
        }
        String::from_utf8(received).unwrap()
    }

    #[test]
    fn long_calls_are_streamed_with_progress_and_signs_of_life() {
        let (config, release, arrivals) = slow_provider();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || serve_http(listener, None, &config));
        let mut client = send(address, EVENTS, &apply_request(1).to_string());
        arrivals.recv_timeout(Duration::from_secs(10)).unwrap();
        // The model has not answered yet, and the client already hears something.
        let begin = read_until(&mut client, "notifications/progress");
        assert!(begin.starts_with("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"), "{begin}");
        read_until(&mut client, ": still working\n\n");
        release.send(()).unwrap();
        let rest = answer(client);
        let data = rest.split("event: message\ndata: ").last().unwrap();
        let message: Value = serde_json::from_str(data.trim_end()).unwrap();
        assert_eq!(message["id"], 1);
        assert_eq!(message["result"]["structuredContent"]["final_markdown"], "Rewritten text.");
        // Quick calls, and clients that cannot read events, get a plain answer.
        assert!(answer(send(address, EVENTS, PING)).contains("Content-Type: application/json"));
        let client = send(address, "", &apply_request(2).to_string());
        arrivals.recv_timeout(Duration::from_secs(10)).unwrap();
        release.send(()).unwrap();
        assert!(answer(client).contains("Content-Type: application/json"));
    }

    #[test]
    fn a_run_stops_when_its_client_is_gone() {
        let (config, release, arrivals) = slow_provider();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        std::thread::spawn(move || serve_http(listener, None, &config));
        let mut request = apply_request(1);
        // Several chunks, each of which needs the model.
        request["params"]["arguments"]["markdown"] = json!("One short paragraph of text about the plan.\n\n".repeat(40));
        request["params"]["arguments"]["tunables"] = json!({"chunking": {"max_input_tokens": 60, "min_chunks_when_perturbing": 1}});
        let mut client = send(address, EVENTS, &request.to_string());
        arrivals.recv_timeout(Duration::from_secs(10)).unwrap();
        assert!(read_until(&mut client, "\"total\":").contains("notifications/progress"));
        drop(client);
        std::thread::sleep(KEEP_ALIVE * 6);
        release.send(()).unwrap();
        // The next chunk is never sent to the model.
        assert!(arrivals.recv_timeout(Duration::from_secs(1)).is_err());
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn an_idle_server_ends_and_its_socket_serves_the_next_one() {
        let (config, release, arrivals) = slow_provider();
        // The original stays open here, as it does in systemd.
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = socket.local_addr().unwrap();
        let idle = Duration::from_millis(300);
        let start = || {
            let (listener, config) = (socket.try_clone().unwrap(), config.clone());
            std::thread::spawn(move || serve_http(listener, Some(idle), &config))
        };
        let server = start();
        assert!(answer(send(address, "", PING)).starts_with("HTTP/1.1 200 OK"));
        // A request in progress is work, however long it takes.
        let client = send(address, "", &apply_request(1).to_string());
        arrivals.recv_timeout(Duration::from_secs(10)).unwrap();
        std::thread::sleep(idle * 4);
        assert!(!server.is_finished());
        release.send(()).unwrap();
        assert!(answer(client).contains("Rewritten text."));
        server.join().unwrap().unwrap();
        // Nobody is serving now. The connection waits for the next server.
        let client = send(address, "", PING);
        let server = start();
        assert!(answer(client).starts_with("HTTP/1.1 200 OK"));
        server.join().unwrap().unwrap();
    }
}

#[cfg(test)]
mod http_robustness_tests {
    use super::*;

    fn exchange(request: &[u8]) -> Result<(), String> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(address).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        client.write_all(request).unwrap();
        client.shutdown(std::net::Shutdown::Write).unwrap();
        handle_http_connection(&mut server, &LlmConfig::default())
    }

    #[test]
    fn rejects_truncated_headers_and_body() {
        assert!(exchange(b"POST / HTTP/1.1\r\n")
            .unwrap_err()
            .contains("incomplete"));
        assert!(exchange(b"POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\n{}")
            .unwrap_err()
            .contains("incomplete"));
    }

    #[test]
    fn rejects_oversized_and_invalid_lengths() {
        assert!(
            exchange(format!("POST / HTTP/1.1\r\nContent-Length: {MAX_HTTP_REQUEST}\r\n\r\n").as_bytes())
                .unwrap_err()
                .contains("too large; the limit is 1 GB")
        );
        assert!(exchange(b"POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n").is_err());
        assert!(exchange(b"POST / HTTP/1.1\r\n\r\n").is_err());
    }

    #[test]
    fn expired_deadline_does_not_wait_for_client() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let _client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let mut buffer = [0u8; 8];
        assert!(read_http_chunk(&mut server, &mut buffer, Instant::now())
            .unwrap_err()
            .contains("deadline"));
    }

    /// Send `request` and return the raw reply plus the server-side result.
    fn converse(request: &[u8]) -> (String, Result<(), String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        // Read at the same time: a large request does not fit in the socket's buffers.
        let worker =
            std::thread::spawn(move || handle_http_connection(&mut server, &LlmConfig::default()));
        client.write_all(request).unwrap();
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        drop(client);
        (reply, worker.join().unwrap())
    }

    fn post(headers: &str, body: &str) -> Vec<u8> {
        format!(
            "POST / HTTP/1.1\r\n{headers}Content-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .into_bytes()
    }

    #[test]
    fn errors_are_answered_with_a_status() {
        let ping = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let huge = format!(
            "POST / HTTP/1.1\r\nX: {}",
            "a".repeat(MAX_HTTP_HEADERS + 10)
        );
        for (request, status) in [
            (post("", ping), "200 OK"),
            (post("Origin: http://localhost:3000\r\n", ping), "200 OK"),
            (post("Origin: http://[::1]:3000\r\n", ping), "200 OK"),
            (post("Origin: https://example.com\r\n", ping), "403 "),
            (
                post("Origin: http://localhost.example.com\r\n", ping),
                "403 ",
            ),
            (post("Origin: null\r\n", ping), "403 "),
            (post("", "{oops"), "400 "),
            (
                post(
                    "",
                    r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
                ),
                "202 ",
            ),
            (b"GET / HTTP/1.1\r\n\r\n".to_vec(), "405 "),
            (b"POST / HTTP/1.1\r\n\r\n".to_vec(), "411 "),
            (
                format!("POST / HTTP/1.1\r\nContent-Length: {MAX_HTTP_REQUEST}\r\n\r\n").into_bytes(),
                "413 ",
            ),
            (huge.into_bytes(), "431 "),
        ] {
            let (reply, _) = converse(&request);
            assert!(
                reply.starts_with(&format!("HTTP/1.1 {status}")),
                "expected {status}: {reply}"
            );
        }
        assert!(converse(b"GET / HTTP/1.1\r\n\r\n")
            .0
            .contains("Allow: POST"));
    }

    #[test]
    fn a_large_corpus_fits_in_one_request() {
        let text = "word ".repeat(4 * 1024 * 1024); // 20 MB
        let body = json!({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": {"text": text}}).to_string();
        let (reply, result) = converse(&post("", &body));
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        assert!(result.is_ok());
    }

    #[test]
    fn expect_continue_is_acknowledged_before_the_body() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let (mut server, _) = listener.accept().unwrap();
        let worker =
            std::thread::spawn(move || handle_http_connection(&mut server, &LlmConfig::default()));
        let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        write!(
            client,
            "POST / HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: {}\r\n\r\n",
            body.len()
        )
        .unwrap();
        let mut interim = [0u8; 25];
        client.read_exact(&mut interim).unwrap();
        assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
        client.write_all(body.as_bytes()).unwrap();
        let mut reply = String::new();
        client.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with("HTTP/1.1 200 OK"));
        worker.join().unwrap().unwrap();
    }
}
