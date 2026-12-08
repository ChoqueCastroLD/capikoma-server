//! The native app's GPU worker engine: Capikoma's image AI (upscale, Manga LaMa) on this PC's GPU with Capishot's
//! command line (DirectML, else wgpu, else the processor), and the AI models every part of the app shares. The worker
//! loop ([`work::serve`]) asks the server for the studio's (or only its person's) GPU tasks over HTTPS. No GUI here:
//! the app (`native/app`, its `worker.rs`) runs it on its own thread.

pub mod config;
pub mod models;
pub mod state;
pub mod sys;
pub mod work;
