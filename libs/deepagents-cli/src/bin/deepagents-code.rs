//! The `deepagents-code` command, the same as `dcode`.

fn main() -> Result<(), String> {
    let code = deepagents_cli::run_main("deepagents-code")?;
    std::process::exit(code)
}
