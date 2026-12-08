//! The Capikoma server's own worker: the PCs' worker loop (`capikoma-core`), on the server's processor, for Manga LaMa
//! only, and only while no PC with a GPU is connected (the server decides both, `api/gpu/next`). Its settings and
//! token are written by the server in `CAPIKOMA_DATA` before it starts it (cpuworker.rs).

use capikoma_core::{config, state, work};

fn main() {
    state::set_app("Capikoma servidor", env!("CARGO_PKG_VERSION"));
    let dir = config::data_dir();
    let (s, notes) = config::Settings::load(&dir);
    state::init(s, Some(dir.join("worker.log")), true);
    for n in notes {
        eprintln!("{n}");
    }
    work::serve(&dir);
}
