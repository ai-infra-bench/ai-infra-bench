// Zero-dependency Rust std-only observation driver speaking length-prefixed JSON frames.
// Returns raw computed checksum ONLY (zero self-reported status or timing).
use std::env;
use std::fs::File;
use std::io::{Read, Write};
use std::os::unix::io::FromRawFd;

fn read_frame(reader: &mut File) -> Option<String> {
    let mut len_buf = [0u8; 4];
    if reader.read_exact(&mut len_buf).is_err() {
        return None;
    }
    let frame_len = u32::from_be_bytes(len_buf) as usize;
    if frame_len == 0 || frame_len > 16 * 1024 * 1024 {
        return None;
    }
    let mut body = vec![0u8; frame_len];
    reader.read_exact(&mut body).ok()?;
    String::from_utf8(body).ok()
}

fn write_frame(writer: &mut File, payload: &str) -> bool {
    let bytes = payload.as_bytes();
    let len_buf = (bytes.len() as u32).to_be_bytes();
    writer.write_all(&len_buf).is_ok() && writer.write_all(bytes).is_ok()
}

fn extract_str<'a>(json: &'a str, key: &str) -> &'a str {
    let pat = format!("\"{}\":\"", key);
    if let Some(idx) = json.find(&pat) {
        let rest = &json[idx + pat.len()..];
        if let Some(end) = rest.find('"') {
            return &rest[..end];
        }
    }
    ""
}

fn extract_u64(json: &str, key: &str, fallback: u64) -> u64 {
    let pat = format!("\"{}\":", key);
    if let Some(idx) = json.find(&pat) {
        let rest = &json[idx + pat.len()..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(v) = digits.parse::<u64>() {
            return v;
        }
    }
    fallback
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        std::process::exit(2);
    }
    let cmd_fd: i32 = args[1].parse().unwrap_or(-1);
    let obs_fd: i32 = args[2].parse().unwrap_or(-1);
    if cmd_fd < 0 || obs_fd < 0 {
        std::process::exit(2);
    }

    // SAFETY: Parent explicitly inherited dedicated O_CLOEXEC pipe FDs via pass_fds.
    let mut reader = unsafe { File::from_raw_fd(cmd_fd) };
    let mut writer = unsafe { File::from_raw_fd(obs_fd) };

    while let Some(frame) = read_frame(&mut reader) {
        let op = extract_str(&frame, "op");
        if op == "shutdown" {
            break;
        }
        let run_nonce = extract_str(&frame, "run_nonce");
        let round_nonce = extract_str(&frame, "round_nonce");
        let ops = extract_u64(&frame, "ops", 1024);
        let seed = extract_u64(&frame, "seed", 1);

        // Replace with candidate Rust library workload in concrete tasks.
        let mut checksum: u64 = 14695981039346656037u64;
        let mut state: u64 = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        for _ in 0..ops {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            checksum ^= state >> 32;
            checksum = checksum.wrapping_mul(1099511628211);
        }

        let reply = format!(
            "{{\"run_nonce\":\"{}\",\"round_nonce\":\"{}\",\"checksum\":{}}}",
            run_nonce, round_nonce, checksum
        );
        if !write_frame(&mut writer, &reply) {
            std::process::exit(5);
        }
    }
}
