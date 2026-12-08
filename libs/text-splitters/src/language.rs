//! Languages with structural separators (Python's `Language` enum and
//! `RecursiveCharacterTextSplitter.get_separators_for_language`).

use std::fmt;
use std::str::FromStr;

use langchain_core::{Error, Result};

/// A programming or markup language (Python's `Language`).
///
/// [`separators`](Language::separators) are Python regular expressions,
/// copied verbatim from Python, coarsest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Language {
    /// C++ (`"cpp"`).
    Cpp,
    /// Go (`"go"`).
    Go,
    /// Java (`"java"`).
    Java,
    /// Kotlin (`"kotlin"`).
    Kotlin,
    /// JavaScript (`"js"`).
    JavaScript,
    /// TypeScript (`"ts"`).
    TypeScript,
    /// PHP (`"php"`).
    Php,
    /// Protocol Buffers (`"proto"`).
    Proto,
    /// Python (`"python"`).
    Python,
    /// R (`"r"`).
    R,
    /// reStructuredText (`"rst"`).
    Rst,
    /// Ruby (`"ruby"`).
    Ruby,
    /// Rust (`"rust"`).
    Rust,
    /// Scala (`"scala"`).
    Scala,
    /// Swift (`"swift"`).
    Swift,
    /// Markdown (`"markdown"`).
    Markdown,
    /// LaTeX (`"latex"`).
    Latex,
    /// HTML (`"html"`).
    Html,
    /// Solidity (`"sol"`).
    Sol,
    /// C# (`"csharp"`).
    CSharp,
    /// COBOL (`"cobol"`).
    Cobol,
    /// C (`"c"`).
    C,
    /// Lua (`"lua"`).
    Lua,
    /// Perl (`"perl"`). Python has no separators for it.
    Perl,
    /// Haskell (`"haskell"`).
    Haskell,
    /// Elixir (`"elixir"`).
    Elixir,
    /// PowerShell (`"powershell"`).
    PowerShell,
    /// Visual Basic 6 (`"visualbasic6"`).
    VisualBasic6,
}

impl Language {
    /// Python's `Language.JS`.
    pub const JS: Self = Self::JavaScript;
    /// Python's `Language.TS`.
    pub const TS: Self = Self::TypeScript;

    /// Every language, in Python's declaration order.
    pub const ALL: [Self; 28] = [
        Self::Cpp,
        Self::Go,
        Self::Java,
        Self::Kotlin,
        Self::JavaScript,
        Self::TypeScript,
        Self::Php,
        Self::Proto,
        Self::Python,
        Self::R,
        Self::Rst,
        Self::Ruby,
        Self::Rust,
        Self::Scala,
        Self::Swift,
        Self::Markdown,
        Self::Latex,
        Self::Html,
        Self::Sol,
        Self::CSharp,
        Self::Cobol,
        Self::C,
        Self::Lua,
        Self::Perl,
        Self::Haskell,
        Self::Elixir,
        Self::PowerShell,
        Self::VisualBasic6,
    ];

    /// The Python enum value, for example `"js"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpp => "cpp",
            Self::Go => "go",
            Self::Java => "java",
            Self::Kotlin => "kotlin",
            Self::JavaScript => "js",
            Self::TypeScript => "ts",
            Self::Php => "php",
            Self::Proto => "proto",
            Self::Python => "python",
            Self::R => "r",
            Self::Rst => "rst",
            Self::Ruby => "ruby",
            Self::Rust => "rust",
            Self::Scala => "scala",
            Self::Swift => "swift",
            Self::Markdown => "markdown",
            Self::Latex => "latex",
            Self::Html => "html",
            Self::Sol => "sol",
            Self::CSharp => "csharp",
            Self::Cobol => "cobol",
            Self::C => "c",
            Self::Lua => "lua",
            Self::Perl => "perl",
            Self::Haskell => "haskell",
            Self::Elixir => "elixir",
            Self::PowerShell => "powershell",
            Self::VisualBasic6 => "visualbasic6",
        }
    }

    /// Separators as Python regular expressions, coarsest first. Fails for
    /// languages Python has not implemented (Perl).
    pub fn separators(self) -> Result<&'static [&'static str]> {
        Ok(match self {
            Self::C | Self::Cpp => &[
                "\nclass ",
                "\nvoid ",
                "\nint ",
                "\nfloat ",
                "\ndouble ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\ncase ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Go => &[
                "\nfunc ",
                "\nvar ",
                "\nconst ",
                "\ntype ",
                "\nif ",
                "\nfor ",
                "\nswitch ",
                "\ncase ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Java => &[
                "\nclass ",
                "\npublic ",
                "\nprotected ",
                "\nprivate ",
                "\nstatic ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\ncase ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Kotlin => &[
                "\nclass ",
                "\npublic ",
                "\nprotected ",
                "\nprivate ",
                "\ninternal ",
                "\ncompanion ",
                "\nfun ",
                "\nval ",
                "\nvar ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nwhen ",
                "\nelse ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::JavaScript => &[
                "\nfunction ",
                "\nconst ",
                "\nlet ",
                "\nvar ",
                "\nclass ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\ncase ",
                "\ndefault ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::TypeScript => &[
                "\nenum ",
                "\ninterface ",
                "\nnamespace ",
                "\ntype ",
                "\nclass ",
                "\nfunction ",
                "\nconst ",
                "\nlet ",
                "\nvar ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\ncase ",
                "\ndefault ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Php => &[
                "\nfunction ",
                "\nclass ",
                "\nif ",
                "\nforeach ",
                "\nwhile ",
                "\ndo ",
                "\nswitch ",
                "\ncase ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Proto => &[
                "\nmessage ",
                "\nservice ",
                "\nenum ",
                "\noption ",
                "\nimport ",
                "\nsyntax ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Python => &["\nclass ", "\ndef ", "\n\tdef ", "\n\n", "\n", " ", ""],
            Self::R => &[
                "\nfunction ",
                "\nsetClass\\(",
                "\nsetMethod\\(",
                "\nsetGeneric\\(",
                "\nif ",
                "\nelse ",
                "\nfor ",
                "\nwhile ",
                "\nrepeat ",
                "\nlibrary\\(",
                "\nrequire\\(",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Rst => &["\n=+\n", "\n-+\n", "\n\\*+\n", "\n\n.. *\n\n", "\n\n", "\n", " ", ""],
            Self::Ruby => &[
                "\ndef ",
                "\nclass ",
                "\nif ",
                "\nunless ",
                "\nwhile ",
                "\nfor ",
                "\ndo ",
                "\nbegin ",
                "\nrescue ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Elixir => &[
                "\ndef ",
                "\ndefp ",
                "\ndefmodule ",
                "\ndefprotocol ",
                "\ndefmacro ",
                "\ndefmacrop ",
                "\nif ",
                "\nunless ",
                "\ncase ",
                "\ncond ",
                "\nwith ",
                "\nfor ",
                "\ndo ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Rust => &[
                "\nfn ", "\nconst ", "\nlet ", "\nif ", "\nwhile ", "\nfor ", "\nloop ",
                "\nmatch ", "\n\n", "\n", " ", "",
            ],
            Self::Scala => &[
                "\nclass ",
                "\nobject ",
                "\ndef ",
                "\nval ",
                "\nvar ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nmatch ",
                "\ncase ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Swift => &[
                "\nfunc ",
                "\nclass ",
                "\nstruct ",
                "\nenum ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\ndo ",
                "\nswitch ",
                "\ncase ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Markdown => &[
                "\n#{1,6} ",
                "```\n",
                "\n\\*\\*\\*+\n",
                "\n---+\n",
                "\n___+\n",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Latex => &[
                "\n\\\\chapter{",
                "\n\\\\section{",
                "\n\\\\subsection{",
                "\n\\\\subsubsection{",
                "\n\\\\begin{enumerate}",
                "\n\\\\begin{itemize}",
                "\n\\\\begin{description}",
                "\n\\\\begin{list}",
                "\n\\\\begin{quote}",
                "\n\\\\begin{quotation}",
                "\n\\\\begin{verse}",
                "\n\\\\begin{verbatim}",
                "\n\\\\begin{align}",
                "$$",
                "$",
                " ",
                "",
            ],
            Self::Html => &[
                "<body", "<div", "<p", "<br", "<li", "<h1", "<h2", "<h3", "<h4", "<h5", "<h6",
                "<span", "<table", "<tr", "<td", "<th", "<ul", "<ol", "<header", "<footer", "<nav",
                "<head", "<style", "<script", "<meta", "<title", "",
            ],
            Self::CSharp => &[
                "\ninterface ",
                "\nenum ",
                "\ndelegate ",
                "\nevent ",
                "\nclass ",
                "\nabstract ",
                "\npublic ",
                "\nprotected ",
                "\nprivate ",
                "\nstatic ",
                "\nreturn ",
                "\nif ",
                "\ncontinue ",
                "\nfor ",
                "\nforeach ",
                "\nwhile ",
                "\nswitch ",
                "\nbreak ",
                "\ncase ",
                "\nelse ",
                "\ntry ",
                "\nthrow ",
                "\nfinally ",
                "\ncatch ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Sol => &[
                "\npragma ",
                "\nusing ",
                "\ncontract ",
                "\ninterface ",
                "\nlibrary ",
                "\nconstructor ",
                "\ntype ",
                "\nfunction ",
                "\nevent ",
                "\nmodifier ",
                "\nerror ",
                "\nstruct ",
                "\nenum ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\ndo while ",
                "\nassembly ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Cobol => &[
                "\nIDENTIFICATION DIVISION.",
                "\nENVIRONMENT DIVISION.",
                "\nDATA DIVISION.",
                "\nPROCEDURE DIVISION.",
                "\nWORKING-STORAGE SECTION.",
                "\nLINKAGE SECTION.",
                "\nFILE SECTION.",
                "\nINPUT-OUTPUT SECTION.",
                "\nOPEN ",
                "\nCLOSE ",
                "\nREAD ",
                "\nWRITE ",
                "\nIF ",
                "\nELSE ",
                "\nMOVE ",
                "\nPERFORM ",
                "\nUNTIL ",
                "\nVARYING ",
                "\nACCEPT ",
                "\nDISPLAY ",
                "\nSTOP RUN.",
                "\n",
                " ",
                "",
            ],
            Self::Lua => &[
                "\nlocal ",
                "\nfunction ",
                "\nif ",
                "\nfor ",
                "\nwhile ",
                "\nrepeat ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::Haskell => &[
                "\nmain :: ",
                "\nmain = ",
                "\nlet ",
                "\nin ",
                "\ndo ",
                "\nwhere ",
                "\n:: ",
                "\n= ",
                "\ndata ",
                "\nnewtype ",
                "\ntype ",
                "\nmodule ",
                "\nimport ",
                "\nqualified ",
                "\nimport qualified ",
                "\nclass ",
                "\ninstance ",
                "\ncase ",
                "\n| ",
                "\n= {",
                "\n, ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::PowerShell => &[
                "\nfunction ",
                "\nparam ",
                "\nif ",
                "\nforeach ",
                "\nfor ",
                "\nwhile ",
                "\nswitch ",
                "\nclass ",
                "\ntry ",
                "\ncatch ",
                "\nfinally ",
                "\n\n",
                "\n",
                " ",
                "",
            ],
            Self::VisualBasic6 => &[
                r"\n(?!End\s)(?:Public|Private|Friend|Global|Static)\s+?Sub\s+",
                r"\n(?!End\s)(?:Public|Private|Friend|Global|Static)\s+?Function\s+",
                r"\n(?!End\s)(?:Public|Private|Friend|Global|Static)\s+?Property\s+(?:Get|Let|Set)\s+",
                r"\n(?!End\s)(?:Public|Private|Friend|Global|Static)\s+?Type\s+",
                r"\n(?!End\s)(?:Public|Private|Friend|Global|Static)\s+?Enum\s+",
                r"\n(?!End\s)If\s+",
                r"\nElseIf\s+",
                r"\nElse\s+",
                r"\nSelect\s+Case\s+",
                r"\nCase\s+",
                r"\nFor\s+",
                r"\nDo\s+",
                r"\nWhile\s+",
                r"\nWith\s+",
                r"\n\n",
                r"\n",
                " ",
                "",
            ],
            Self::Perl => {
                return Err(Error::InvalidInput(format!(
                    "Language {self} is not implemented yet!"
                )));
            }
        })
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Language {
    type Err = Error;

    /// Parses a Python enum value such as `"python"` or `"js"`.
    fn from_str(s: &str) -> Result<Self> {
        Self::ALL.into_iter().find(|l| l.as_str() == s).ok_or_else(|| {
            let all: Vec<String> =
                Self::ALL.iter().map(|l| format!("<Language.{l:?}: '{l}'>")).collect();
            Error::InvalidInput(format!(
                "Language {s} is not supported! Please choose from [{}]",
                all.join(", ")
            ))
        })
    }
}
