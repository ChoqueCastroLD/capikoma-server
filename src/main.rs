//! The `capikoma` server binary: everything is in the library (lib.rs).

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    capikoma::main().await
}
