//! Own a complete subprocess tree, including uv / pip grandchildren.
use anyhow::{bail, ensure, Context, Result};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Duration;

pub const BATCH_PROCESS_GROUP_ENV: &str = "SONORA_BATCH_PROCESS_GROUP";

#[cfg(unix)]
static INHERITED_BATCH_GROUP: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Called only by the explicit headless installer entry point. A batch parent
/// owns the complete process group, so nested installers must not detach uv or
/// pip into groups which would survive cancellation of that parent.
pub fn inherit_batch_process_group() -> Result<()> {
    #[cfg(unix)]
    if let Some(marker) = std::env::var_os(BATCH_PROCESS_GROUP_ENV) {
        let marker = marker
            .to_str()
            .context("The batch process-group marker is not valid text")?;
        let current = unsafe { libc::getpgrp() };
        let expected = if marker == "self" {
            unsafe { libc::getpid() }
        } else {
            marker
                .parse::<i32>()
                .context("The batch process-group marker must name its owning PID")?
        };
        ensure!(
            expected > 1 && current == expected,
            "The declared batch process group does not match this installer's actual process group"
        );
        INHERITED_BATCH_GROUP.store(expected, Ordering::Relaxed);
    }
    // Windows retains its nested Job Objects. The outer batch's Job Object
    // closes the entire descendant tree, including nested installer jobs.
    Ok(())
}

pub struct ManagedChild {
    child: Child,
    #[cfg(unix)]
    owned_group: Option<i32>,
    #[cfg(windows)]
    job: std::os::windows::io::OwnedHandle,
}

impl ManagedChild {
    pub fn spawn(command: &mut Command) -> Result<Self> {
        #[cfg(unix)]
        let inherit_group = {
            use std::os::unix::process::CommandExt;
            let inherited = INHERITED_BATCH_GROUP.load(Ordering::Relaxed);
            let inherit = inherited > 1 && unsafe { libc::getpgrp() } == inherited;
            if !inherit {
                command.process_group(0);
            }
            inherit
        };
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            command.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let child = command
            .spawn()
            .context("Could not start the selected executable")?;
        #[cfg(windows)]
        {
            use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
            use windows_sys::Win32::System::JobObjects::{
                AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
                SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            };
            let mut child = child;
            // A job handle is private to this task, not inherited by children.
            // Closing it terminates descendants even when pip launched them.
            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if job.is_null() {
                let _ = child.kill();
                let _ = child.wait();
                return Err(std::io::Error::last_os_error())
                    .context("Cannot create the installer process group");
            }
            let job = unsafe { OwnedHandle::from_raw_handle(job) };
            let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
            limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let configured = unsafe {
                SetInformationJobObject(
                    job.as_raw_handle(),
                    JobObjectExtendedLimitInformation,
                    (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                    std::mem::size_of_val(&limits) as u32,
                ) != 0
                    && AssignProcessToJobObject(job.as_raw_handle(), child.as_raw_handle()) != 0
            };
            if !configured {
                let error = std::io::Error::last_os_error();
                let _ = child.kill();
                let _ = child.wait();
                return Err(error).context("Cannot safely own the installer process tree");
            }
            Ok(Self { child, job })
        }
        #[cfg(unix)]
        {
            let owned_group = (!inherit_group).then_some(child.id() as i32);
            Ok(Self { child, owned_group })
        }
        #[cfg(not(any(unix, windows)))]
        Ok(Self { child })
    }

    pub fn terminate(&mut self) {
        #[cfg(unix)]
        // process_group(0) creates this task's group before exec. No other
        // application's children are targeted, and no shell/taskkill is used.
        if let Some(group) = self.owned_group {
            unsafe {
                libc::kill(-group, libc::SIGKILL);
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            unsafe {
                windows_sys::Win32::System::JobObjects::TerminateJobObject(
                    self.job.as_raw_handle(),
                    1,
                );
            }
        }
        let _ = self.child.kill();
    }

    pub fn wait(&mut self) -> std::io::Result<ExitStatus> {
        self.child.wait()
    }
}

impl Drop for ManagedChild {
    fn drop(&mut self) {
        self.terminate();
        let _ = self.child.wait();
    }
}

pub fn configure(command: &mut Command) {
    command
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
}

/// Stream UTF-8 output on a background thread. Cancellation drops the owned
/// process tree before joining readers, so grandchildren cannot hold pipes open.
pub fn run_stream(
    command: &mut Command,
    cancel: &AtomicBool,
    subprocess: &Mutex<Option<ManagedChild>>,
    mut receive: impl FnMut(bool, &str),
) -> Result<ExitStatus> {
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    configure(command);
    let mut child = ManagedChild::spawn(command)?;
    let stdout = child
        .child
        .stdout
        .take()
        .context("Subprocess stdout is unavailable")?;
    let stderr = child
        .child
        .stderr
        .take()
        .context("Subprocess stderr is unavailable")?;
    {
        let mut slot = subprocess
            .lock()
            .map_err(|_| anyhow::anyhow!("Subprocess lock failed"))?;
        ensure!(
            slot.is_none(),
            "A subprocess is already running in this task"
        );
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        *slot = Some(child);
    }
    let (sender, receiver) = mpsc::channel();
    let err_sender = sender.clone();
    let out_reader = std::thread::spawn(move || {
        for line in BufReader::new(stdout).lines() {
            if sender.send((false, line)).is_err() {
                break;
            }
        }
    });
    let err_reader = std::thread::spawn(move || {
        for line in BufReader::new(stderr).lines() {
            if err_sender.send((true, line)).is_err() {
                break;
            }
        }
    });
    let outcome = (|| -> Result<ExitStatus> {
        loop {
            ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
            if let Ok((stderr, line)) = receiver.recv_timeout(Duration::from_millis(40)) {
                receive(
                    stderr,
                    &line.context("Subprocess did not write valid UTF-8")?,
                );
            }
            let status = subprocess
                .lock()
                .map_err(|_| anyhow::anyhow!("Subprocess lock failed"))?
                .as_mut()
                .context("Subprocess disappeared")?
                .child
                .try_wait()?;
            if let Some(status) = status {
                return Ok(status);
            }
        }
    })();
    // Close Windows job / kill Unix process group on every exit path.
    let owned = subprocess.lock().ok().and_then(|mut slot| slot.take());
    drop(owned);
    let _ = out_reader.join();
    let _ = err_reader.join();
    for (stderr, line) in receiver.try_iter() {
        receive(
            stderr,
            &line.context("Subprocess did not write valid UTF-8")?,
        );
    }
    if cancel.load(Ordering::Relaxed) {
        bail!("Cancelled");
    }
    outcome
}

pub fn run_json(
    command: &mut Command,
    cancel: &AtomicBool,
    subprocess: &Mutex<Option<ManagedChild>>,
    mut progress: impl FnMut(f32, String),
) -> Result<serde_json::Value> {
    let mut tail = VecDeque::new();
    let mut result = None;
    let mut failure = None;
    let status = run_stream(command, cancel, subprocess, |stderr, line| {
        if !stderr {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(line) {
                match value.get("event").and_then(|event| event.as_str()) {
                    Some("progress") => {
                        let fraction = value
                            .get("value")
                            .and_then(|v| v.as_f64())
                            .unwrap_or(0.0)
                            .clamp(0.0, 1.0) as f32;
                        progress(
                            fraction,
                            value
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("Working…")
                                .chars()
                                .take(1200)
                                .collect(),
                        );
                        return;
                    }
                    Some("result") => {
                        result = Some(value);
                        return;
                    }
                    Some("error") => {
                        failure = Some(
                            value
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("The subprocess returned an error")
                                .to_owned(),
                        );
                    }
                    _ => {}
                }
            }
        }
        tail.push_back(line.chars().take(1500).collect::<String>());
        while tail.len() > 24 {
            tail.pop_front();
        }
    })?;
    ensure!(
        status.success() && failure.is_none(),
        "Task failed ({status}). {}\n{}",
        failure.unwrap_or_default(),
        tail.into_iter().collect::<Vec<_>>().join("\n")
    );
    result.context("The task exited without a structured completion event. Check the packaged setup / worker version.")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    #[ignore = "Subprocess fixture for nested batch cancellation"]
    fn nested_batch_installer_fixture() {
        inherit_batch_process_group().unwrap();
        let python = std::env::var("SONORA_BATCH_TEST_PYTHON").unwrap();
        let marker = std::env::var_os("SONORA_BATCH_TEST_MARKER").unwrap();
        let script = "import subprocess,sys,time\nchild=subprocess.Popen([sys.executable,'-c','import pathlib,sys,time;print(\"ready\",flush=True);time.sleep(2);pathlib.Path(sys.argv[1]).write_text(\"leaked\")',sys.argv[1]],stdout=subprocess.PIPE,text=True)\nassert child.stdout.readline().strip() == 'ready'\nprint('SONORA_BATCH_DESCENDANTS_READY',flush=True)\ntime.sleep(30)";
        let mut command = Command::new(python);
        command.args(["-c", script]).arg(marker);
        let status = run_stream(
            &mut command,
            &AtomicBool::new(false),
            &Mutex::new(None),
            |_, line| println!("{line}"),
        )
        .expect("Nested installer fixture could not run its child");
        assert!(status.success(), "Nested installer fixture child: {status}");
    }

    #[test]
    fn batch_cancellation_terminates_nested_native_installer_descendants() {
        let directory = tempfile::tempdir().unwrap();
        let marker = directory.path().join("nested-grandchild-completed");
        let python = std::env::var("PYTHON").unwrap_or_else(|_| {
            if cfg!(windows) {
                "python".into()
            } else {
                "python3".into()
            }
        });
        #[cfg(unix)]
        {
            let mut invalid = Command::new(std::env::current_exe().unwrap());
            invalid
                .args([
                    "--exact",
                    "process::tests::nested_batch_installer_fixture",
                    "--ignored",
                    "--nocapture",
                ])
                .env(BATCH_PROCESS_GROUP_ENV, "1")
                .env("SONORA_BATCH_TEST_PYTHON", &python)
                .env("SONORA_BATCH_TEST_MARKER", &marker);
            let mut output = Vec::new();
            let status = run_stream(
                &mut invalid,
                &AtomicBool::new(false),
                &Mutex::new(None),
                |_, line| output.push(line.to_owned()),
            )
            .unwrap();
            assert!(!status.success());
            assert!(output
                .join("\n")
                .contains("does not match this installer's actual process group"));
            assert!(!marker.exists());
        }
        // This mirrors native batch -> Python coordinator -> native installer
        // -> uv/setup Python -> worker grandchild, including nested Job Objects.
        // Explicit streams also set STARTF_USESTDHANDLES on Windows. A GUI-
        // subsystem test executable has no console to supply default handles;
        // the production Python coordinator likewise supplies all three streams.
        let script = "import os,subprocess,sys\nenv=os.environ.copy()\nif os.name=='posix':\n assert os.getpgrp()==os.getpid()\n env['SONORA_BATCH_PROCESS_GROUP']=str(os.getpgrp())\nelse:\n env['SONORA_BATCH_PROCESS_GROUP']='windows-job'\nchild=subprocess.Popen([sys.argv[1],'--exact','process::tests::nested_batch_installer_fixture','--ignored','--nocapture'],env=env,stdin=subprocess.DEVNULL,stdout=sys.stdout,stderr=sys.stderr)\nraise SystemExit(child.wait())";
        let mut command = Command::new(&python);
        command
            .args(["-c", script])
            .arg(std::env::current_exe().unwrap())
            .env("SONORA_BATCH_TEST_PYTHON", &python)
            .env("SONORA_BATCH_TEST_MARKER", &marker)
            .env_remove(BATCH_PROCESS_GROUP_ENV);
        let cancel = Arc::new(AtomicBool::new(false));
        let subprocess = Mutex::new(None);
        let mut tail = Vec::new();
        let result = run_stream(&mut command, &cancel, &subprocess, |_, line| {
            tail.push(line.to_owned());
            if line.ends_with("SONORA_BATCH_DESCENDANTS_READY") {
                cancel.store(true, Ordering::Relaxed);
            }
        });
        assert!(
            cancel.load(Ordering::Relaxed),
            "Nested fixture never reached cancellation readiness; result={result:?}\n{}",
            tail.join("\n")
        );
        assert!(result.is_err());
        assert!(subprocess.lock().unwrap().is_none());
        std::thread::sleep(Duration::from_millis(2200));
        assert!(
            !marker.exists(),
            "A nested batch descendant survived cancellation"
        );
    }

    #[test]
    fn cancellation_terminates_a_subprocess_and_its_grandchild() {
        let directory = tempfile::tempdir().unwrap();
        let marker = directory.path().join("grandchild-completed");
        let python = std::env::var("PYTHON").unwrap_or_else(|_| {
            if cfg!(windows) {
                "python".into()
            } else {
                "python3".into()
            }
        });
        let script = "import subprocess,sys,time\nchild=subprocess.Popen([sys.executable,'-c','import pathlib,sys,time;print(\"ready\",flush=True);time.sleep(2);pathlib.Path(sys.argv[1]).write_text(\"leaked\")',sys.argv[1]],stdout=subprocess.PIPE,text=True)\nassert child.stdout.readline().strip() == 'ready'\nprint('spawned',flush=True)\ntime.sleep(30)";
        let mut command = Command::new(python);
        command.args(["-c", script]).arg(&marker);
        let cancel = Arc::new(AtomicBool::new(false));
        let subprocess = Mutex::new(None);
        let result = run_stream(&mut command, &cancel, &subprocess, |_, line| {
            if line == "spawned" {
                cancel.store(true, Ordering::Relaxed);
            }
        });
        assert!(result.is_err());
        assert!(subprocess.lock().unwrap().is_none());
        std::thread::sleep(Duration::from_millis(2200));
        assert!(
            !marker.exists(),
            "A descendant survived installation cancellation"
        );
    }
}
