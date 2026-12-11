//! `dcode plugin` (`plugins`), Python's `plugins/commands_cli.py`.

use std::io::Write;

use serde_json::{Value, json};

use crate::commands::CommandContext;
use crate::skills::plugins::discovery::{
    add_marketplace_source, install_plugin, list_available_plugins, reinstall_plugin,
    remove_marketplace, set_installed_plugin_enabled, uninstall_plugin, unversioned_plugin_message,
    update_plugins,
};
use crate::skills::plugins::store::{
    install_path_exists, load_installed_plugins, marketplace_records_in_order,
};
use crate::skills::plugins::url::{redact_marketplace_source, redact_urls_in_text};
use crate::skills::plugins::{PluginContext, PluginError, PluginUpdate, PluginUpdateResult};
use crate::stream::Io;

const USAGE: &str =
    "Usage: plugin {list,install,reinstall,update,uninstall,enable,disable,marketplace}";

fn print(io: &mut Io, text: &str) {
    let _ = writeln!(io.stdout, "{text}");
    let _ = io.stdout.flush();
}

/// An exception Python does not catch: a traceback on standard error,
/// exit 1.
fn uncaught(io: &mut Io, error: &PluginError) -> i32 {
    let _ = io.stdout.flush();
    let _ = writeln!(
        io.stderr,
        "Traceback (most recent call last):\n{}: {}",
        error.python_name(),
        error.message()
    );
    1
}

fn update_row(update: &PluginUpdate) -> Value {
    json!({
        "id": update.plugin_id,
        "installed_version": update.installed_version,
        "available_version": update.available_version,
    })
}

/// Python's `_update_lines`.
pub fn update_lines(result: &PluginUpdateResult) -> Vec<String> {
    let mut lines: Vec<String> = result
        .updated
        .iter()
        .map(|u| {
            format!("Updated {} {} -> {}.", u.plugin_id, u.installed_label(), u.available_version)
        })
        .collect();
    lines.extend(result.available.iter().map(|u| {
        format!(
            "Update available: {} {} -> {}",
            u.plugin_id,
            u.installed_label(),
            u.available_version
        )
    }));
    lines.extend(result.unversioned.iter().map(|p| unversioned_plugin_message(p)));
    if !result.updated.is_empty() {
        lines.push("Run /reload to apply.".into());
    } else if result.available.is_empty()
        && result.unversioned.is_empty()
        && result.errors.is_empty()
    {
        lines.push("All plugins are up to date.".into());
    }
    lines.extend(result.errors.iter().cloned());
    lines
}

/// Runs the command; the exit code.
pub async fn run_plugin_command(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    let pctx = PluginContext { paths: ctx.paths, env: ctx.env, cwd: ctx.cwd };
    let sub = ctx.command.strip_prefix("plugin").map(str::trim).unwrap_or_default();
    let plugin_id = ctx.ns.text("plugin_id").unwrap_or_default().to_owned();
    match sub {
        "" => {
            let screen = crate::help::screen("plugin", ctx.paths, ctx.prog, ctx.width);
            let _ = io.stdout.write_all(screen.as_bytes());
            0
        }
        "list" => list(ctx, &pctx, io),
        "install" => match install_plugin(&pctx, &plugin_id) {
            Ok(instance) => {
                let details = instance
                    .version
                    .as_ref()
                    .map(|v| format!(" (version: {v})"))
                    .unwrap_or_default();
                print(
                    io,
                    &format!(
                        "Installed plugin {}{details}. Run /reload to activate.",
                        instance.plugin_id
                    ),
                );
                0
            }
            Err(error) => {
                print(io, &format!("Failed to install {plugin_id}: {error}"));
                1
            }
        },
        "update" => update(ctx, &pctx, io),
        "reinstall" => match reinstall_plugin(&pctx, &plugin_id) {
            Ok(instance) => {
                print(
                    io,
                    &format!("Reinstalled plugin {}. Run /reload to activate.", instance.plugin_id),
                );
                0
            }
            Err(error) => {
                print(
                    io,
                    &format!(
                        "Failed to reinstall {plugin_id}: {}",
                        redact_urls_in_text(error.message())
                    ),
                );
                1
            }
        },
        "uninstall" => match uninstall_plugin(&pctx, &plugin_id) {
            Ok(()) => {
                print(io, &format!("Uninstalled plugin {plugin_id}."));
                0
            }
            Err(error) => uncaught(io, &error),
        },
        "enable" | "disable" => {
            let enabled = sub == "enable";
            match set_installed_plugin_enabled(&pctx, &plugin_id, enabled) {
                Ok(()) => {
                    let title = if enabled { "Enabled" } else { "Disabled" };
                    print(io, &format!("{title} plugin {plugin_id}."));
                    0
                }
                Err(error) => {
                    print(io, &format!("Failed to {sub} {plugin_id}: {error}"));
                    1
                }
            }
        }
        "marketplace list" => marketplace_list(ctx, &pctx, io),
        "marketplace add" => {
            let source = ctx.ns.text("source").unwrap_or_default().to_owned();
            match add_marketplace_source(&pctx, &source) {
                Ok(marketplace) => {
                    print(
                        io,
                        &format!(
                            "Added marketplace {} ({} plugin(s)).",
                            marketplace.name,
                            marketplace.plugins.len()
                        ),
                    );
                    0
                }
                Err(error) => {
                    print(
                        io,
                        &format!(
                            "Failed to add marketplace {}: {}",
                            redact_marketplace_source(&source),
                            redact_urls_in_text(error.message())
                        ),
                    );
                    1
                }
            }
        }
        "marketplace remove" => {
            let name = ctx.ns.text("name").unwrap_or_default().to_owned();
            match remove_marketplace(&pctx, &name) {
                Ok(true) => {
                    print(io, &format!("Removed marketplace {name} and its installed plugins."));
                    0
                }
                Ok(false) => {
                    print(io, &format!("Marketplace {name} is not configured."));
                    0
                }
                Err(error) => uncaught(io, &error),
            }
        }
        _ => {
            print(io, USAGE);
            0
        }
    }
}

fn list(ctx: &CommandContext<'_>, pctx: &PluginContext<'_>, io: &mut Io) -> i32 {
    let needs_repair: Vec<String> = load_installed_plugins(pctx, false)
        .unwrap_or_default()
        .into_iter()
        .filter(|(_, entry)| !install_path_exists(&entry.install_path))
        .map(|(id, _)| id)
        .collect();
    let rows = match list_available_plugins(pctx) {
        Ok(rows) => rows,
        Err(error) => return uncaught(io, &error),
    };
    if ctx.json_output {
        let data: Vec<Value> = rows
            .iter()
            .map(|(id, description, enabled)| {
                json!({
                    "id": id,
                    "description": description,
                    "enabled": enabled,
                    "needs_repair": needs_repair.contains(id),
                })
            })
            .collect();
        let _ = crate::output::write_json(&mut io.stdout, "plugin list", Value::Array(data));
        return 0;
    }
    if rows.is_empty() {
        print(io, "No plugin marketplaces configured.");
        return 0;
    }
    let lines: Vec<String> = rows
        .iter()
        .map(|(id, description, enabled)| {
            let status = if needs_repair.contains(id) {
                "needs repair"
            } else if *enabled {
                "enabled"
            } else {
                "disabled"
            };
            format!("{status} {id} {description}").trim_end().to_owned()
        })
        .collect();
    print(io, &lines.join("\n"));
    0
}

fn update(ctx: &CommandContext<'_>, pctx: &PluginContext<'_>, io: &mut Io) -> i32 {
    let ids = ctx.ns.list("plugin_ids");
    let result = match update_plugins(pctx, &ids, ctx.ns.flag("check")) {
        Ok(result) => result,
        Err(error) => {
            print(
                io,
                &format!("Failed to update plugins: {}", redact_urls_in_text(error.message())),
            );
            return 1;
        }
    };
    if ctx.json_output {
        let data = json!({
            "updated": result.updated.iter().map(update_row).collect::<Vec<_>>(),
            "available": result.available.iter().map(update_row).collect::<Vec<_>>(),
            "unversioned": result.unversioned,
            "errors": result.errors,
        });
        let _ = crate::output::write_json(&mut io.stdout, "plugin update", data);
    } else {
        print(io, &update_lines(&result).join("\n"));
    }
    i32::from(!result.errors.is_empty())
}

fn marketplace_list(ctx: &CommandContext<'_>, pctx: &PluginContext<'_>, io: &mut Io) -> i32 {
    let records = match marketplace_records_in_order(pctx) {
        Ok(records) => records,
        Err(error) => return uncaught(io, &error),
    };
    let rows: Vec<(String, String, String, String)> = records
        .iter()
        .map(|r| {
            let location = if r.source_type == "directory" || r.source_type == "file" {
                r.install_location.clone()
            } else {
                "<managed cache>".to_owned()
            };
            (r.name.clone(), r.source_type.clone(), redact_marketplace_source(&r.source), location)
        })
        .collect();
    if ctx.json_output {
        let data: Vec<Value> = rows
            .iter()
            .map(|(name, kind, source, location)| {
                json!({"name": name, "source_type": kind, "source": source, "install_location": location})
            })
            .collect();
        let _ = crate::output::write_json(
            &mut io.stdout,
            "plugin marketplace list",
            Value::Array(data),
        );
        return 0;
    }
    if rows.is_empty() {
        print(io, "No plugin marketplaces configured.");
    } else {
        let lines: Vec<String> =
            rows.iter().map(|(name, _, source, _)| format!("{name} {source}")).collect();
        print(io, &lines.join("\n"));
    }
    0
}
