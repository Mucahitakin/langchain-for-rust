//! The repair prompts, word for word as in LangChain.

/// Python's `NAIVE_FIX`, the prompt of `OutputFixingParser`.
pub const NAIVE_FIX: &str = "Instructions:
--------------
{instructions}
--------------
Completion:
--------------
{completion}
--------------

Above, the Completion did not satisfy the constraints given in the Instructions.
Error:
--------------
{error}
--------------

Please try again. Please only respond with an answer that satisfies the constraints laid out in the Instructions:";

/// Python's `NAIVE_COMPLETION_RETRY`, the prompt of `RetryOutputParser`.
pub const NAIVE_COMPLETION_RETRY: &str = "Prompt:
{prompt}
Completion:
{completion}

Above, the Completion did not satisfy the constraints given in the Prompt.
Please try again:";

/// Python's `NAIVE_COMPLETION_RETRY_WITH_ERROR`, the prompt of
/// `RetryWithErrorOutputParser`.
pub const NAIVE_COMPLETION_RETRY_WITH_ERROR: &str = "Prompt:
{prompt}
Completion:
{completion}

Above, the Completion did not satisfy the constraints given in the Prompt.
Details: {error}
Please try again:";
