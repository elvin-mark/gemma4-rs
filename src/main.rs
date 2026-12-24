fn main() {
    if let Err(e) = gemma4_rs::cli::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
