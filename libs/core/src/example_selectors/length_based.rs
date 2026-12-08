//! Python's `LengthBasedExampleSelector`.

use std::sync::{Arc, Mutex, PoisonError};

use super::{BaseExampleSelector, Example};
use crate::Result;
use crate::prompts::{PromptArgs, PromptTemplate};

type TextLength = Arc<dyn Fn(&str) -> usize + Send + Sync>;

/// Python's default length: the number of pieces after splitting on spaces
/// and newlines, `len(re.split("\n| ", text))`.
fn default_text_length(text: &str) -> usize {
    text.split(['\n', ' ']).count()
}

struct State {
    examples: Vec<Example>,
    lengths: Vec<usize>,
}

/// Takes examples in order while the prompt stays under a length budget.
/// Python's `LengthBasedExampleSelector`.
///
/// The budget is `max_length` (2048 by default) minus the length of the input
/// values; each example costs the length of its formatted text.
pub struct LengthBasedExampleSelector {
    state: Mutex<State>,
    example_prompt: PromptTemplate,
    get_text_length: TextLength,
    max_length: usize,
}

impl std::fmt::Debug for LengthBasedExampleSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LengthBasedExampleSelector")
            .field("example_prompt", &self.example_prompt)
            .field("max_length", &self.max_length)
            .finish_non_exhaustive()
    }
}

impl LengthBasedExampleSelector {
    /// Creates a selector; fails if an example does not fill the prompt.
    pub fn new(examples: Vec<Example>, example_prompt: PromptTemplate) -> Result<Self> {
        let selector = Self {
            state: Mutex::new(State { examples: Vec::new(), lengths: Vec::new() }),
            example_prompt,
            get_text_length: Arc::new(default_text_length),
            max_length: 2048,
        };
        for example in examples {
            selector.add_example(example)?;
        }
        Ok(selector)
    }

    /// Sets the budget. Python's `max_length`.
    #[must_use]
    pub fn with_max_length(mut self, max_length: usize) -> Self {
        self.max_length = max_length;
        self
    }

    /// Measures text another way. Python's `get_text_length`.
    pub fn with_text_length(
        mut self,
        get_text_length: impl Fn(&str) -> usize + Send + Sync + 'static,
    ) -> Result<Self> {
        self.get_text_length = Arc::new(get_text_length);
        let examples = std::mem::take(
            &mut self.state.get_mut().unwrap_or_else(PoisonError::into_inner).examples,
        );
        let mut lengths = Vec::with_capacity(examples.len());
        for example in &examples {
            lengths.push((self.get_text_length)(&self.format(example)?));
        }
        *self.state.get_mut().unwrap_or_else(PoisonError::into_inner) = State { examples, lengths };
        Ok(self)
    }

    fn format(&self, example: &Example) -> Result<String> {
        self.example_prompt.format(&example.iter().collect::<PromptArgs>())
    }
}

impl BaseExampleSelector for LengthBasedExampleSelector {
    fn add_example(&self, example: Example) -> Result<Option<String>> {
        let length = (self.get_text_length)(&self.format(&example)?);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.examples.push(example);
        state.lengths.push(length);
        Ok(None)
    }

    fn select_examples(&self, input_variables: &Example) -> Result<Vec<Example>> {
        let inputs = input_variables.values().map(String::as_str).collect::<Vec<_>>().join(" ");
        let mut remaining = self.max_length as i128 - (self.get_text_length)(&inputs) as i128;
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let mut selected = Vec::new();
        for (example, length) in state.examples.iter().zip(&state.lengths) {
            if remaining <= 0 {
                break;
            }
            let next = remaining - *length as i128;
            if next < 0 {
                break;
            }
            selected.push(example.clone());
            remaining = next;
        }
        Ok(selected)
    }
}
