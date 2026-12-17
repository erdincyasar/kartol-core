//! Shared room presence & utterance client (`kartol-room`).
//!
//! Connects to `kartol-daemon` over a `0o600` Unix domain socket. There are
//! no `task` or `reward` remote-control commands: you simply enter the shared
//! room and speak naturally if you choose.

use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use kartol_core::ipc::default_socket_path;

fn main() -> io::Result<()> {
    let mut sock_path: Option<PathBuf> = None;
    let mut say_once: Option<String> = None;
    let mut wait_ms: Option<u64> = None;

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
            _ => {}
        }
    }

    let path = sock_path.unwrap_or_else(default_socket_path);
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

    // Interactive shared-room loop.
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
