//! Shared room presence & utterance client (`kartol-room`).
//!
//! Connects to `kartol-daemon` over a `0o600` Unix domain socket. There are
//! no `task` or `reward` remote-control commands: you simply enter the shared
//! room and speak naturally if you choose.
//!
//! The interactive REPL (no `--say`/`--wait-ms`) adds `/status` (tail of
//! `insights.jsonl`), `/quit`, and auto-reconnect to the daemon socket.

use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use kartol_core::ipc::default_socket_path;

fn main() -> io::Result<()> {
    let mut sock_path: Option<PathBuf> = None;
    let mut say_once: Option<String> = None;
    let mut wait_ms: Option<u64> = None;
    let mut insights_path: Option<PathBuf> = None;
    let mut reconnect_retries: Option<u32> = None;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--socket" => {
                if let Some(p) = args.next() {
                    sock_path = Some(PathBuf::from(p));
                }
            }
            "--say" => {
                if let Some(text) = args.next() {
                    say_once = Some(text);
                }
            }
            "--wait-ms" => {
                if let Some(v) = args.next() {
                    wait_ms = v.parse::<u64>().ok();
                }
            }
            "--insights" => {
                if let Some(p) = args.next() {
                    insights_path = Some(PathBuf::from(p));
                }
            }
            "--reconnect-retries" => {
                if let Some(v) = args.next() {
                    reconnect_retries = v.parse::<u32>().ok();
                }
            }
            _ => {}
        }
    }

    let path = sock_path.unwrap_or_else(default_socket_path);

    // Legacy one-shot modes: keep byte-for-byte identical behavior/output.
    if say_once.is_some() || wait_ms.is_some() {
        let mut stream = UnixStream::connect(&path)?;

        if let Some(text) = say_once {
            writeln!(stream, "{}", text)?;
            stream.flush()?;
        }

        if let Some(limit_ms) = wait_ms {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(50)));
            let deadline = Instant::now() + Duration::from_millis(limit_ms);
            let mut reader = BufReader::new(stream);
            let mut line = String::new();
            while Instant::now() < deadline {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        let trimmed = line.trim_end();
                        if !trimmed.is_empty() {
                            println!("{}", trimmed);
                            let _ = io::stdout().flush();
                        }
                    }
                    Err(ref e)
                        if e.kind() == io::ErrorKind::WouldBlock
                            || e.kind() == io::ErrorKind::TimedOut =>
                    {
                        continue;
                    }
                    Err(_) => break,
                }
            }
            return Ok(());
        }

        // `--say` without `--wait-ms`: legacy interactive loop (raw lines).
        return legacy_interactive(stream);
    }

    // Resilient interactive REPL mode.
    let insights = insights_path.unwrap_or_else(|| {
        path.parent()
            .unwrap_or(Path::new("."))
            .join("insights.jsonl")
    });
    interactive(&path, &insights, reconnect_retries)
}

/// Legacy `--say`-only loop: raw socket lines to stdout, exit on stdin EOF.
fn legacy_interactive(stream: UnixStream) -> io::Result<()> {
    let read_stream = stream.try_clone()?;
    thread::spawn(move || {
        let mut reader = BufReader::new(read_stream);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => break,
                Ok(_) => {
                    let trimmed = line.trim_end();
                    if !trimmed.is_empty() {
                        println!("{}", trimmed);
                        let _ = io::stdout().flush();
                    }
                }
            }
        }
    });

    let stdin = io::stdin();
    let mut stream = stream;
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        writeln!(stream, "{}", trimmed)?;
        stream.flush()?;
    }

    Ok(())
}

/// Connect with 1 s retry backoff (unbounded unless `max_retries` is set).
fn connect_with_retry(
    path: &Path,
    max_retries: Option<u32>,
    attempt: &mut u32,
) -> io::Result<UnixStream> {
    loop {
        match UnixStream::connect(path) {
            Ok(s) => return Ok(s),
            Err(e) => {
                *attempt += 1;
                if let Some(max) = max_retries {
                    if *attempt >= max {
                        return Err(e);
                    }
                }
                eprintln!(
                    "[system] daemon baglantisi yok (deneme {}), 1 sn sonra tekrar denenecek: {}",
                    attempt, e
                );
                thread::sleep(Duration::from_secs(1));
            }
        }
    }
}

/// Print the last 3 non-empty `insights.jsonl` lines (or `henuz kayit yok`).
fn print_status(insights: &Path) {
    let content = std::fs::read_to_string(insights).unwrap_or_default();
    let lines: Vec<&str> = content.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.is_empty() {
        println!("henuz kayit yok");
        return;
    }
    println!("--- insights.jsonl (son 3) ---");
    for l in lines.iter().rev().take(3).rev() {
        println!("{}", l);
    }
}

/// Extract the `"from"` field value from a JSON room frame (fallback `kartol`).
fn extract_from(t: &str) -> String {
    const KEY: &str = "\"from\":\"";
    if let Some(idx) = t.find(KEY) {
        let rest = &t[idx + KEY.len()..];
        let mut out = String::new();
        for ch in rest.chars() {
            if ch == '"' {
                break;
            }
            out.push(ch);
        }
        if !out.is_empty() {
            return out;
        }
    }
    "kartol".to_string()
}

/// Render an incoming room line: JSON frames show `text` prefixed with the
/// sender label from `from` (fallback `kartol`); raw lines get `[kartol]`.
fn display_line(raw: &str) -> String {
    let t = raw.trim();
    if t.starts_with('{') {
        if let Some(idx) = t.find("\"text\":\"") {
            let rest = &t[idx + "\"text\":\"".len()..];
            let mut out = String::new();
            let mut escaped = false;
            for ch in rest.chars() {
                if escaped {
                    // Decode JSON escapes: \n / \r / \t become real control
                    // chars; anything else (e.g. \" or \\) passes through.
                    match ch {
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        other => out.push(other),
                    }
                    escaped = false;
                    continue;
                }
                if ch == '\\' {
                    escaped = true;
                    continue;
                }
                if ch == '"' {
                    break;
                }
                out.push(ch);
            }
            if !out.is_empty() {
                return format!("[{}] {}", extract_from(t), out);
            }
        }
    }
    format!("[kartol] {}", t)
}

#[cfg(test)]
mod tests {
    use super::display_line;

    #[test]
    fn display_line_decodes_escapes_and_keeps_labels() {
        // `\n` in the JSON frame must become a real newline, not literal 'n'.
        let kartol = r#"{"from":"kartol","text":"selam\ndünya\t!"}"#;
        assert_eq!(display_line(kartol), "[kartol] selam\ndünya\t!");

        // Sender label is preserved for non-kartol senders.
        let system = r#"{"from":"system","text":"line1\r\nline2"}"#;
        assert_eq!(display_line(system), "[system] line1\r\nline2");

        // Unknown escapes pass through unchanged; raw lines keep [kartol].
        let raw = r#"{"from":"kartol","text":"a\\b\u0041"}"#;
        assert!(display_line(raw).starts_with("[kartol] "));
        assert_eq!(display_line("düz metin"), "[kartol] düz metin");
    }
}

/// Spawn the reader thread; sets `flag` when the socket dies.
fn spawn_reader(stream: UnixStream, flag: Arc<AtomicBool>) {
    thread::spawn(move || {
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        loop {
            line.clear();
            match reader.read_line(&mut line) {
                Ok(0) | Err(_) => {
                    flag.store(true, Ordering::Relaxed);
                    break;
                }
                Ok(_) => {
                    let trimmed = line.trim_end();
                    if !trimmed.is_empty() {
                        println!("{}", display_line(trimmed));
                        let _ = io::stdout().flush();
                    }
                }
            }
        }
    });
}

/// Resilient REPL: `/status`, `/quit`, auto-reconnect, `[kartol]` framing.
fn interactive(path: &Path, insights: &Path, max_retries: Option<u32>) -> io::Result<()> {
    let mut attempt: u32 = 0;
    let mut stream = connect_with_retry(path, max_retries, &mut attempt)?;
    let mut disconnected = Arc::new(AtomicBool::new(false));
    spawn_reader(stream.try_clone()?, Arc::clone(&disconnected));

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let line = line?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed {
            "/quit" | "/exit" => return Ok(()),
            "/status" => {
                print_status(insights);
                continue;
            }
            _ => {}
        }

        if disconnected.load(Ordering::Relaxed)
            || writeln!(stream, "{}", trimmed).is_err()
            || stream.flush().is_err()
        {
            // Daemon restarted (or socket dropped): reconnect without panicking
            // and deliver the pending utterance to the fresh socket.
            eprintln!("[system] baglanti koptu, yeniden baglaniliyor...");
            stream = connect_with_retry(path, max_retries, &mut attempt)?;
            let fresh = Arc::new(AtomicBool::new(false));
            spawn_reader(stream.try_clone()?, Arc::clone(&fresh));
            // The old reader thread only touches its own Arc, so no race.
            disconnected = fresh;
            writeln!(stream, "{}", trimmed)?;
            stream.flush()?;
        }
        println!("[user] {}", trimmed);
        let _ = io::stdout().flush();
    }

    Ok(())
}