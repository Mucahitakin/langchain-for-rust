//! `dcode skills`, Python's `skills/commands.py`.

use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::cli::Stdin;
use crate::commands::CommandContext;
use crate::paths::find_project_root;
use crate::skills::builtin::ensure_built_in_skills;
use crate::skills::load::{ExtendedSkill, SkillDirs, list_skills};
use crate::skills::trust::{RevokeResult, TrustStore};
use crate::skills::util::{is_relative_to, parent_str, path_str, render_plain, resolve};
use crate::stream::Io;

const MAX_SKILL_NAME_LENGTH: usize = 64;

/// Python's `_validate_name`: `Err(reason)` for an invalid skill or agent
/// name.
pub fn validate_name(name: &str) -> Result<(), &'static str> {
    if name.trim().is_empty() {
        return Err("cannot be empty");
    }
    if name.chars().count() > MAX_SKILL_NAME_LENGTH {
        return Err("cannot exceed 64 characters");
    }
    if name.contains("..") || name.contains('/') || name.contains('\\') {
        return Err("cannot contain path components");
    }
    let bad = "must be lowercase alphanumeric with single hyphens only";
    if name.starts_with('-') || name.ends_with('-') || name.contains("--") {
        return Err(bad);
    }
    for c in name.chars() {
        if c == '-' || (c.is_alphabetic() && c.is_lowercase()) || c.is_numeric() {
            continue;
        }
        return Err(bad);
    }
    Ok(())
}

/// Python's `_generate_template`.
pub fn generate_template(skill_name: &str) -> String {
    let title = py_title(skill_name).replace('-', " ");
    let description = "TODO: Explain what this skill does and when to use it. Include specific \
                       triggers — scenarios, file types, or phrases that should activate this \
                       skill. Example: 'Create and edit PDF documents. Use when the user asks to \
                       merge, split, fill, or annotate PDF files.'";
    format!(
        "---
name: {skill_name}
description: \"{description}\"
# (Warning: SKILL.md files exceeding 10 MB are silently skipped at load time.)
# Optional fields per Agent Skills spec:
# license: Apache-2.0
# compatibility: Designed for Deep Agents Code
# metadata:
#   author: your-org
#   version: \"1.0\"
# allowed-tools: Bash(git:*) Read
---

# {title}

## Overview

[TODO: 1-2 sentences explaining what this skill enables]

## Instructions

### Step 1: [First Action]
[Explain what to do first]

### Step 2: [Second Action]
[Explain what to do next]

### Step 3: [Final Action]
[Explain how to complete the task]

## Best Practices

- [Best practice 1]
- [Best practice 2]
- [Best practice 3]

## Examples

### Example 1: [Scenario Name]

**User Request:** \"[Example user request]\"

**Approach:**
1. [Step-by-step breakdown]
2. [Using tools and commands]
3. [Expected outcome]
"
    )
}

/// Python's `str.title()`.
fn py_title(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_cased = false;
    for c in text.chars() {
        if prev_cased {
            out.extend(c.to_lowercase());
        } else {
            out.extend(c.to_uppercase());
        }
        prev_cased = c.is_alphabetic();
    }
    out
}

/// Python's `_validate_skill_path`.
fn validate_skill_path(skill_dir: &Path, base_dir: &Path, cwd: &Path) -> Result<(), String> {
    if is_relative_to(&resolve(skill_dir, cwd), &resolve(base_dir, cwd)) {
        Ok(())
    } else {
        Err(format!("Skill directory must be within {}", path_str(base_dir)))
    }
}

struct Ctx<'a, 'b> {
    ctx: &'a CommandContext<'b>,
    out: Vec<String>,
}

impl Ctx<'_, '_> {
    fn line(&mut self, text: impl Into<String>) {
        self.out.push(text.into());
    }
}

struct Dirs {
    user: PathBuf,
    project: Option<PathBuf>,
    user_agent: Option<PathBuf>,
    project_agent: Option<PathBuf>,
}

fn dirs(ctx: &CommandContext<'_>, agent: &str) -> Result<Dirs, String> {
    let root = find_project_root(ctx.cwd);
    Ok(Dirs {
        user: ctx.paths.agent_skills_dir(agent)?,
        project: root.as_ref().map(|r| r.join(".deepagents").join("skills")),
        user_agent: ctx.paths.user_agent_skills_dir(),
        project_agent: root.as_ref().map(|r| r.join(".agents").join("skills")),
    })
}

fn has_entries(dir: Option<&PathBuf>) -> bool {
    dir.is_some_and(|d| std::fs::read_dir(d).is_ok_and(|mut e| e.next().is_some()))
}

fn emit_json(ctx: &CommandContext<'_>, io: &mut Io, command: &str, data: Value) {
    let _ = crate::output::write_json(&mut io.stdout, command, data);
    let _ = ctx;
}

/// Runs the command; the exit code.
pub async fn run_skills_command(ctx: &CommandContext<'_>, io: &mut Io) -> i32 {
    let sub = ctx.command.strip_prefix("skills").map(str::trim).unwrap_or_default();
    if sub == "trust" || sub.starts_with("trust ") {
        return trust(ctx, io, sub.strip_prefix("trust").map(str::trim).unwrap_or_default());
    }
    let agent = ctx.ns.text("agent").unwrap_or(crate::paths::DEFAULT_AGENT_NAME).to_owned();
    let mut out = Ctx { ctx, out: Vec::new() };
    if let Some(agent_value) = ctx.ns.text("agent").filter(|a| !a.is_empty())
        && let Err(message) = validate_name(agent_value)
    {
        out.line(format!("Error: Invalid agent name: {message}"));
        out.line("Agent names must only contain letters, numbers, hyphens, and underscores.");
        flush(io, &out.out);
        return 1;
    }
    let code = match sub {
        "list" => list(&mut out, io, &agent),
        "create" => create(&mut out, io, &agent),
        "info" => info(&mut out, io, &agent),
        "delete" => delete(&mut out, io, &agent),
        _ => {
            let _ = io.stdout.write_all(
                crate::help::screen("skills", ctx.paths, ctx.prog, ctx.width).as_bytes(),
            );
            0
        }
    };
    flush(io, &out.out);
    code
}

fn flush(io: &mut Io, lines: &[String]) {
    for line in lines {
        let _ = writeln!(io.stdout, "{line}");
    }
    let _ = io.stdout.flush();
}

fn load(
    ctx: &CommandContext<'_>,
    dirs: &Dirs,
    built_in: bool,
    project_only: bool,
) -> Vec<ExtendedSkill> {
    let skill_dirs = if project_only {
        SkillDirs {
            project: dirs.project.clone(),
            project_agent: dirs.project_agent.clone(),
            ..SkillDirs::default()
        }
    } else {
        SkillDirs {
            built_in: built_in.then(|| ensure_built_in_skills(ctx.paths)),
            user: Some(dirs.user.clone()),
            user_agent: dirs.user_agent.clone(),
            project: dirs.project.clone(),
            project_agent: dirs.project_agent.clone(),
            ..SkillDirs::default()
        }
    };
    list_skills(&skill_dirs, ctx.cwd)
}

fn list(out: &mut Ctx<'_, '_>, io: &mut Io, agent: &str) -> i32 {
    let ctx = out.ctx;
    let project = ctx.ns.flag("project");
    let dirs = match dirs(ctx, agent) {
        Ok(dirs) => dirs,
        Err(error) => return traceback(io, &error),
    };
    let skills;
    if project {
        let Some(project_dir) = dirs.project.clone() else {
            if ctx.json_output {
                emit_json(ctx, io, "skills list", json!([]));
                return 0;
            }
            out.line("Not in a project directory.");
            out.line("Project skills require a .git directory in the project root.");
            return 0;
        };
        if !has_entries(Some(&project_dir)) && !has_entries(dirs.project_agent.as_ref()) {
            if ctx.json_output {
                emit_json(ctx, io, "skills list", json!([]));
                return 0;
            }
            out.line("No project skills found.");
            out.line(format!(
                "Project skills will be created in {} when you add them.",
                path_str(&project_dir)
            ));
            out.line("\nCreate a project skill:\n  dcode skills create my-skill --project");
            return 0;
        }
        skills = load(ctx, &dirs, false, true);
        if ctx.json_output {
            emit_json(
                ctx,
                io,
                "skills list",
                Value::Array(skills.iter().map(ExtendedSkill::to_json).collect()),
            );
            return 0;
        }
        out.line("\nProject Skills:\n");
    } else {
        skills = load(ctx, &dirs, true, false);
        if ctx.json_output {
            emit_json(
                ctx,
                io,
                "skills list",
                Value::Array(skills.iter().map(ExtendedSkill::to_json).collect()),
            );
            return 0;
        }
        if skills.is_empty() {
            out.line("");
            out.line("No skills found.");
            out.line("");
            out.line(format!(
                "Skills are loaded from these directories (highest precedence first):\n  1. \
                 .agents/skills/                 project skills\n  2. .deepagents/skills/             \
                 project skills (alias)\n  3. ~/.agents/skills/               user skills\n  4. {}   \
                 user skills (alias)\n  5. <package>/built_in_skills/      built-in skills",
                ctx.paths.display(&dirs.user)
            ));
            out.line("\nCreate your first skill:\n  dcode skills create my-skill");
            return 0;
        }
        out.line("\nAvailable Skills:\n");
    }
    let bullet = ctx.glyphs.bullet;
    let user: Vec<&ExtendedSkill> = skills.iter().filter(|s| s.source == "user").collect();
    let proj: Vec<&ExtendedSkill> = skills.iter().filter(|s| s.source == "project").collect();
    let built: Vec<&ExtendedSkill> = skills.iter().filter(|s| s.source == "built-in").collect();
    let entry = |out: &mut Ctx<'_, '_>, skill: &ExtendedSkill, with_path: bool| {
        out.line(format!("  {bullet} {}", skill.name));
        if with_path {
            out.line(format!("    {}/", parent_str(&skill.path)));
        }
        out.line("");
        out.line(format!("    {}", skill.description));
        out.line("");
    };
    if !user.is_empty() && !project {
        out.line("User Skills:");
        for skill in &user {
            entry(out, skill, true);
        }
    }
    if !proj.is_empty() {
        if !project && !user.is_empty() {
            out.line("");
        }
        out.line("Project Skills:");
        for skill in &proj {
            entry(out, skill, true);
        }
    }
    if !built.is_empty() && !project {
        if !user.is_empty() || !proj.is_empty() {
            out.line("");
        }
        out.line("Built-in Skills:");
        for skill in &built {
            entry(out, skill, false);
        }
    }
    0
}

/// An uncaught Python exception: the traceback's last line, exit 1.
fn traceback(io: &mut Io, message: &str) -> i32 {
    let _ = writeln!(io.stderr, "Traceback (most recent call last):\nValueError: {message}");
    1
}

fn create(out: &mut Ctx<'_, '_>, io: &mut Io, agent: &str) -> i32 {
    let ctx = out.ctx;
    let name = ctx.ns.text("name").unwrap_or_default().to_owned();
    let project = ctx.ns.flag("project");
    if let Err(message) = validate_name(&name) {
        out.line(format!("Error: Invalid skill name: {message}"));
        out.line(
            "Per Agent Skills spec: names must be lowercase alphanumeric with hyphens only.\n\
             Examples: web-research, code-review, data-analysis",
        );
        return 1;
    }
    let skills_dir = if project {
        let Some(root) = find_project_root(ctx.cwd) else {
            out.line("Error: Not in a project directory.");
            out.line("Project skills require a .git directory in the project root.");
            return 1;
        };
        let dir = root.join(".deepagents").join("skills");
        if let Err(error) = std::fs::create_dir_all(&dir) {
            return traceback(io, &crate::skills::util::py_os_error(&error, &dir));
        }
        dir
    } else {
        let dir = match ctx.paths.agent_skills_dir(agent) {
            Ok(dir) => dir,
            Err(error) => return traceback(io, &error),
        };
        if let Err(error) = std::fs::create_dir_all(&dir) {
            return traceback(io, &crate::skills::util::py_os_error(&error, &dir));
        }
        dir
    };
    let skill_dir = skills_dir.join(&name);
    if let Err(error) = validate_skill_path(&skill_dir, &skills_dir, ctx.cwd) {
        out.line(format!("Error: {error}"));
        return 1;
    }
    if skill_dir.exists() {
        if ctx.json_output {
            emit_json(
                ctx,
                io,
                "skills create",
                json!({"name": name, "path": path_str(&skill_dir), "project": project, "already_existed": true}),
            );
            return 0;
        }
        out.line(render_plain(&format!(
            "Skill '{name}' already exists at {}",
            path_str(&skill_dir)
        )));
        return 0;
    }
    let skill_md = skill_dir.join("SKILL.md");
    let written = std::fs::create_dir_all(&skill_dir)
        .and_then(|()| std::fs::write(&skill_md, generate_template(&name)));
    if let Err(error) = written {
        return traceback(io, &crate::skills::util::py_os_error(&error, &skill_md));
    }
    if ctx.json_output {
        emit_json(
            ctx,
            io,
            "skills create",
            json!({"name": name, "path": path_str(&skill_dir), "project": project}),
        );
        return 0;
    }
    let display = |p: &Path| ctx.paths.display(p);
    out.line(format!("\n{} Skill '{name}' created successfully!", ctx.glyphs.checkmark));
    out.line(format!("Location: {}\n", display(&skill_dir)));
    out.line(format!(
        "Edit the SKILL.md file to customize:\n  1. Update the description in YAML frontmatter\n  \
         2. Fill in the instructions and examples\n  3. Add any supporting files (scripts, \
         configs, etc.)\n\n  nano {}\n\n  See examples/skills/ in the deepagents-code repo for \
         example skills:\n   - web-research: Structured research workflow\n   - langgraph-docs: \
         LangGraph documentation lookup\n\n   Copy an example:\n   cp -r examples/skills/web-research \
         {}\n",
        display(&skill_md),
        display(&skills_dir)
    ));
    0
}

fn info_fields(skill: &ExtendedSkill) -> Vec<(&'static str, String)> {
    let mut fields = Vec::new();
    if let Some(license) = skill.license.as_ref().filter(|l| !l.is_empty()) {
        fields.push(("License", license.clone()));
    }
    if let Some(compat) = skill.compatibility.as_ref().filter(|c| !c.is_empty()) {
        fields.push(("Compatibility", compat.clone()));
    }
    if !skill.allowed_tools.is_empty() {
        fields.push(("Allowed Tools", skill.allowed_tools.join(", ")));
    }
    if !skill.metadata.is_empty() {
        let formatted: Vec<String> =
            skill.metadata.iter().map(|(k, v)| format!("{k}={v}")).collect();
        fields.push(("Metadata", formatted.join(", ")));
    }
    fields
}

fn find_or_report(
    out: &mut Ctx<'_, '_>,
    skills: &[ExtendedSkill],
    name: &str,
    tags: bool,
) -> Option<ExtendedSkill> {
    if let Some(skill) = skills.iter().find(|s| s.name == name) {
        return Some(skill.clone());
    }
    out.line(format!("Error: Skill '{name}' not found."));
    out.line("\nAvailable skills:");
    for skill in skills {
        if tags {
            let tag = if skill.source == "project" { "[project]" } else { "[user]" };
            out.line(format!("  - {} {tag}", skill.name));
        } else {
            out.line(format!("  - {}", skill.name));
        }
    }
    None
}

fn info(out: &mut Ctx<'_, '_>, io: &mut Io, agent: &str) -> i32 {
    let ctx = out.ctx;
    let name = ctx.ns.text("name").unwrap_or_default().to_owned();
    let project = ctx.ns.flag("project");
    let dirs = match dirs(ctx, agent) {
        Ok(dirs) => dirs,
        Err(error) => return traceback(io, &error),
    };
    if project && dirs.project.is_none() {
        out.line("Error: Not in a project directory.");
        return 1;
    }
    let skills = load(ctx, &dirs, !project, project);
    let Some(skill) = find_or_report(out, &skills, &name, false) else { return 1 };
    if ctx.json_output {
        emit_json(ctx, io, "skills info", skill.to_json());
        return 0;
    }
    let host = PathBuf::from(&skill.path);
    let content = match std::fs::read(&host).map(String::from_utf8) {
        Ok(Ok(content)) => content,
        Ok(Err(_)) => return traceback(io, "'utf-8' codec can't decode the skill file"),
        Err(error) => return traceback(io, &crate::skills::util::py_os_error(&error, &host)),
    };
    let label = match skill.source.as_str() {
        "project" => "Project Skill",
        "user" => "User Skill",
        "built-in" => "Built-in Skill",
        _ => "Skill",
    };
    let shadowed = skill.source == "project"
        && !project
        && list_skills(
            &SkillDirs {
                user: Some(dirs.user.clone()),
                user_agent: dirs.user_agent.clone(),
                ..SkillDirs::default()
            },
            ctx.cwd,
        )
        .iter()
        .any(|s| s.name == name);
    out.line(format!("\nSkill: {} ({label})\n", skill.name));
    if shadowed {
        out.line(format!("Note: Overrides user skill '{name}' of the same name\n"));
    }
    let parent = parent_str(&skill.path);
    out.line(format!("Location: {parent}/\n"));
    out.line(format!("Description: {}\n", skill.description));
    for (label, value) in info_fields(&skill) {
        out.line(format!("{label}: {value}\n"));
    }
    let skill_dir = host.parent().map(Path::to_path_buf).unwrap_or_default();
    let supporting: Vec<String> = std::fs::read_dir(&skill_dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n != "SKILL.md")
                .collect()
        })
        .unwrap_or_default();
    if !supporting.is_empty() {
        out.line("Supporting Files:");
        for file in supporting {
            out.line(format!("  - {file}"));
        }
        out.line("");
    }
    out.line("Full SKILL.md Content:\n");
    out.line(render_plain(&content));
    out.line("");
    0
}

/// Python's `input()` for the confirmation: `None` at end of input.
fn read_line(stdin: &Stdin) -> Option<String> {
    match stdin {
        Stdin::Piped(text) => {
            if text.is_empty() {
                None
            } else {
                Some(text.split('\n').next().unwrap_or_default().trim_end_matches('\r').to_owned())
            }
        }
        Stdin::Terminal => {
            let mut line = String::new();
            match std::io::stdin().read_line(&mut line) {
                Ok(0) | Err(_) => None,
                Ok(_) => Some(line.trim_end_matches(['\n', '\r']).to_owned()),
            }
        }
        _ => None,
    }
}

fn count_files(dir: &Path) -> Option<usize> {
    let mut count = 0;
    for entry in std::fs::read_dir(dir).ok()? {
        let path = entry.ok()?.path();
        if path.is_dir() {
            count += count_files(&path)?;
        } else if path.is_file() {
            count += 1;
        }
    }
    Some(count)
}

fn delete(out: &mut Ctx<'_, '_>, io: &mut Io, agent: &str) -> i32 {
    let ctx = out.ctx;
    let name = ctx.ns.text("name").unwrap_or_default().to_owned();
    let project = ctx.ns.flag("project");
    if let Err(message) = validate_name(&name) {
        out.line(format!("Error: Invalid skill name: {message}"));
        return 1;
    }
    let dirs = match dirs(ctx, agent) {
        Ok(dirs) => dirs,
        Err(error) => return traceback(io, &error),
    };
    if project && dirs.project.is_none() {
        out.line("Error: Not in a project directory.");
        return 1;
    }
    let skills = load(ctx, &dirs, false, project);
    let Some(skill) = find_or_report(out, &skills, &name, true) else { return 1 };
    let host = PathBuf::from(&skill.path);
    let skill_dir = host.parent().map(Path::to_path_buf).unwrap_or_default();
    let shown = parent_str(&skill.path);
    let base =
        if skill.source == "project" { dirs.project.clone() } else { Some(dirs.user.clone()) };
    let Some(base) = base else {
        out.line("Error: Cannot determine base skills directory. Refusing to delete.");
        return 1;
    };
    if let Err(error) = validate_skill_path(&skill_dir, &base, ctx.cwd) {
        out.line(format!("Error: {error}"));
        return 1;
    }
    if ctx.ns.flag("dry_run") {
        if ctx.json_output {
            emit_json(
                ctx,
                io,
                "skills delete",
                json!({"name": name, "path": shown, "dry_run": true}),
            );
            return 0;
        }
        out.line(render_plain(&format!("Would delete skill '{name}' at {shown}")));
        out.line("No changes made.");
        return 0;
    }
    if !ctx.json_output {
        let label = if skill.source == "project" { "Project Skill" } else { "User Skill" };
        out.line(format!("\nSkill: {name} ({label})"));
        out.line(format!("Location: {shown}/"));
        match count_files(&skill_dir) {
            Some(count) => out.line(format!("Files: {count} file(s) will be deleted\n")),
            None => out.line("Files: (unable to count files)\n"),
        }
    }
    if !ctx.ns.flag("force") && !ctx.json_output {
        flush(io, &std::mem::take(&mut out.out));
        let _ = write!(io.stdout, "Are you sure you want to delete this skill? (y/N) ");
        let _ = io.stdout.flush();
        let Some(response) = read_line(ctx.stdin) else {
            out.line("\nCancelled.");
            return 0;
        };
        let response = response.trim().to_lowercase();
        if response != "y" && response != "yes" {
            out.line("Cancelled.");
            return 0;
        }
    }
    if std::fs::symlink_metadata(&skill_dir).is_ok_and(|m| m.file_type().is_symlink()) {
        out.line("Error: Skill directory is a symlink. Refusing to delete for safety.");
        return 1;
    }
    if let Err(error) = validate_skill_path(&skill_dir, &base, ctx.cwd) {
        out.line(format!("Error: {error}"));
        return 1;
    }
    if let Err(error) = std::fs::remove_dir_all(&skill_dir) {
        out.line(render_plain(&format!(
            "Error: Failed to fully delete skill: {}\nWarning: Some files may have been \
             partially removed.\nPlease inspect: {shown}/",
            crate::skills::util::py_os_error(&error, &skill_dir)
        )));
        return 1;
    }
    if ctx.json_output {
        emit_json(ctx, io, "skills delete", json!({"name": name, "path": shown, "deleted": true}));
        return 0;
    }
    out.line(format!("{} Skill '{name}' deleted successfully!", ctx.glyphs.checkmark));
    0
}

fn trust(ctx: &CommandContext<'_>, io: &mut Io, sub: &str) -> i32 {
    let store = TrustStore::new(ctx.paths, ctx.env, ctx.cwd);
    let check = ctx.glyphs.checkmark;
    let mut lines: Vec<String> = Vec::new();
    let code = match sub {
        "list" => match store.entries(true) {
            Err(error) => {
                lines.push(format!("Error: Could not read the skill trust store: {error}"));
                1
            }
            Ok(entries) if ctx.json_output => {
                let rows: Vec<Value> =
                    entries.iter().map(|(dir, at)| json!({"dir": dir, "trusted_at": at})).collect();
                emit_json(ctx, io, "skills trust list", Value::Array(rows));
                0
            }
            Ok(entries) if entries.is_empty() => {
                lines.push(String::new());
                lines.push("No trusted skill directories.".into());
                lines.push(
                    "Directories are trusted when you approve a skill that resolves outside the \
                     standard skill roots."
                        .into(),
                );
                lines.push(String::new());
                0
            }
            Ok(entries) => {
                lines.push("\nTrusted skill directories:\n".into());
                for (path, at) in entries {
                    lines.push(format!("  {path}"));
                    if !at.is_empty() {
                        lines.push(format!("    trusted {at}"));
                    }
                }
                lines.push(String::new());
                0
            }
        },
        "revoke" => {
            let target = ctx.ns.text("dir").unwrap_or_default().to_owned();
            match store.revoke(&target) {
                RevokeResult::Error => {
                    lines.push(format!("Error: Could not revoke trust for: {target}"));
                    1
                }
                result if ctx.json_output => {
                    emit_json(
                        ctx,
                        io,
                        "skills trust revoke",
                        json!({"dir": target, "result": result.value()}),
                    );
                    0
                }
                RevokeResult::Removed => {
                    lines.push(format!("{check} Revoked trust for: {target}"));
                    0
                }
                RevokeResult::NotFound => {
                    lines.push(format!("No trust entry found for: {target}"));
                    0
                }
            }
        }
        "clear" => {
            if !store.clear() {
                lines.push("Error: Could not clear trusted directories.".into());
                1
            } else if ctx.json_output {
                emit_json(ctx, io, "skills trust clear", json!({"cleared": true}));
                0
            } else {
                lines.push(format!("{check} Cleared all trusted skill directories."));
                0
            }
        }
        _ => {
            let screen = crate::help::screen("skills trust", ctx.paths, ctx.prog, ctx.width);
            let _ = io.stdout.write_all(screen.as_bytes());
            0
        }
    };
    flush(io, &lines);
    code
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        assert_eq!(validate_name("web-research"), Ok(()));
        assert_eq!(validate_name("café"), Ok(()));
        assert_eq!(validate_name(" "), Err("cannot be empty"));
        assert_eq!(validate_name("a/b"), Err("cannot contain path components"));
        assert!(validate_name("Bad").is_err());
        assert_eq!(py_title("my-skill2x"), "My-Skill2X");
    }
}
