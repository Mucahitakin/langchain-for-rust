//! Separator presets.

/// A language with known structural separators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Language {
    /// Markdown.
    Markdown,
    /// Rust.
    Rust,
    /// Python.
    Python,
    /// JavaScript and TypeScript.
    JavaScript,
    /// Go.
    Go,
}

impl Language {
    /// Separators, coarsest first.
    pub const fn separators(self) -> &'static [&'static str] {
        match self {
            Self::Markdown => &[
                "\n# ",
                "\n## ",
                "\n### ",
                "\n#### ",
                "\n##### ",
                "\n###### ",
                "\n```",
                "\n---\n",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Rust => &[
                "\nmod ",
                "\npub mod ",
                "\nimpl ",
                "\nimpl<",
                "\ntrait ",
                "\npub trait ",
                "\nstruct ",
                "\npub struct ",
                "\nenum ",
                "\npub enum ",
                "\nfn ",
                "\npub fn ",
                "\nasync fn ",
                "\npub async fn ",
                "\n    fn ",
                "\n    pub fn ",
                "\nconst ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Python => {
                &["\nclass ", "\ndef ", "\nasync def ", "\n    def ", "\n\n", "\n", " ", ""]
            }
            Self::JavaScript => &[
                "\nexport ",
                "\nclass ",
                "\ninterface ",
                "\nfunction ",
                "\nasync function ",
                "\nconst ",
                "\nlet ",
                "\nvar ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Go => &["\nfunc ", "\ntype ", "\nvar ", "\nconst ", "\n\n", "\n", " ", ""],
        }
    }
}
