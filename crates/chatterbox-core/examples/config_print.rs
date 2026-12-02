//! Print the default pipeline config as JSON.
//!
//! Run: `cargo run -p chatterbox-core --example config_print`

use chatterbox_core::ChatterboxConfig;

fn main() {
    let cfg = ChatterboxConfig::default();
    println!("{}", serde_json::to_string_pretty(&cfg).unwrap());
}
