//! The `dcode` command.

fn main() -> Result<(), String> {
    let code = deepagents_cli::run_main("dcode")?;
    std::process::exit(code)
}
