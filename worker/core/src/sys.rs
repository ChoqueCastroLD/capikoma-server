//! What the program asks of Windows: the local date and time, how long the PC has been idle, Capishot's sessions closed
//! with the program. Elsewhere (the tests, a Linux build) the same calls do the plain thing.

/// Today as yyyymmdd (local time).
pub fn today() -> u32 {
    let (y, m, d, ..) = now();
    y * 10000 + m * 100 + d
}

/// "14:03:27" (local time).
pub fn clock() -> String {
    let (.., h, mi, s) = now();
    format!("{h:02}:{mi:02}:{s:02}")
}

#[cfg(windows)]
pub use win::*;

#[cfg(not(windows))]
pub use plain::*;

#[cfg(not(windows))]
mod plain {
    /// (year, month, day, hour, minute, second), UTC.
    pub fn now() -> (u32, u32, u32, u32, u32, u32) {
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let (days, rest) = ((secs / 86400) as i64, secs % 86400);
        // days since 1970-01-01 to a date (Howard Hinnant's civil_from_days)
        let z = days + 719468;
        let era = z.div_euclid(146097);
        let doe = z - era * 146097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
        let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
        let y = (yoe + era * 400 + if m <= 2 { 1 } else { 0 }) as u32;
        (y, m, d, (rest / 3600) as u32, (rest / 60 % 60) as u32, (rest % 60) as u32)
    }

    pub fn idle_secs() -> u64 {
        u64::MAX
    }

    pub fn close_children_with_me() {}
}

#[cfg(windows)]
mod win {
    use windows_sys::Win32::System::JobObjects::*;
    use windows_sys::Win32::System::SystemInformation::GetLocalTime;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetLastInputInfo, LASTINPUTINFO};

    pub fn now() -> (u32, u32, u32, u32, u32, u32) {
        let mut t = unsafe { std::mem::zeroed() };
        unsafe { GetLocalTime(&mut t) };
        (t.wYear as u32, t.wMonth as u32, t.wDay as u32, t.wHour as u32, t.wMinute as u32, t.wSecond as u32)
    }

    /// Seconds since the last mouse or keyboard input.
    pub fn idle_secs() -> u64 {
        let mut li = LASTINPUTINFO { cbSize: std::mem::size_of::<LASTINPUTINFO>() as u32, dwTime: 0 };
        if unsafe { GetLastInputInfo(&mut li) } == 0 {
            return 0;
        }
        let now = unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount() };
        (now.wrapping_sub(li.dwTime) / 1000) as u64
    }

    /// Capishot's sessions close with the program, however it ends (Salir, a crash, the task manager): the program
    /// and its children in one job that Windows closes with it.
    pub fn close_children_with_me() {
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            // (a program started with CREATE_BREAKAWAY_FROM_JOB, the updater's installer, is let out: it outlives us)
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE | JOB_OBJECT_LIMIT_BREAKAWAY_OK;
            SetInformationJobObject(job, JobObjectExtendedLimitInformation, (&info as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(), std::mem::size_of_val(&info) as u32);
            AssignProcessToJobObject(job, GetCurrentProcess());
        }
    }
}
