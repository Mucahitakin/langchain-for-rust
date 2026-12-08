//! Few-shot prompts and example selectors, checked against LangChain's output.
#![allow(clippy::unwrap_used)]

use std::sync::Arc;

use langchain_core::example_selectors::{
    BaseExampleSelector, Example, LengthBasedExampleSelector, MaxMarginalRelevanceExampleSelector,
    NGramOverlapExampleSelector, SemanticSimilarityExampleSelector,
};
use langchain_core::messages::Message;
use langchain_core::prompts::{
    ChatPromptTemplate, FewShotChatMessagePromptTemplate, FewShotPromptTemplate,
    FewShotPromptWithTemplates, PromptArgs, PromptTemplate,
};
use langchain_core::runnables::Runnable;
use langchain_core::testing::HashEmbeddings;
use langchain_core::{InMemoryVectorStore, VectorStore};

fn example(pairs: &[(&str, &str)]) -> Example {
    pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect()
}

fn antonyms() -> Vec<Example> {
    [
        ("happy", "sad"),
        ("tall", "short"),
        ("energetic", "lethargic"),
        ("sunny", "gloomy"),
        ("windy", "calm"),
    ]
    .iter()
    .map(|(i, o)| example(&[("input", i), ("output", o)]))
    .collect()
}

fn example_prompt() -> PromptTemplate {
    PromptTemplate::new("Input: {input}\nOutput: {output}").unwrap()
}

#[tokio::test]
async fn few_shot_prompt_matches_python() {
    let prompt = FewShotPromptTemplate::new(
        antonyms()[..2].to_vec(),
        example_prompt(),
        "Input: {adjective}\nOutput:",
    )
    .unwrap()
    .with_prefix("Give the antonym of every input")
    .unwrap();
    assert_eq!(prompt.input_variables(), ["adjective"]);
    let text = prompt.invoke(PromptArgs::from([("adjective", "big")])).await.unwrap();
    assert_eq!(
        text,
        "Give the antonym of every input\n\nInput: happy\nOutput: sad\n\nInput: tall\nOutput: short\n\nInput: big\nOutput:"
    );
    // An empty prefix is left out; braces in examples stay literal.
    let prompt = FewShotPromptTemplate::new(
        vec![example(&[("input", "{x}"), ("output", "y")])],
        example_prompt(),
        "{q}",
    )
    .unwrap()
    .with_example_separator("\n---\n");
    assert_eq!(
        prompt.format(&PromptArgs::from([("q", "?")])).unwrap(),
        "Input: {x}\nOutput: y\n---\n?"
    );
}

#[test]
fn length_based_selector_matches_python() {
    let selector = Arc::new(
        LengthBasedExampleSelector::new(antonyms(), example_prompt()).unwrap().with_max_length(25),
    );
    let prompt = FewShotPromptTemplate::new(
        Arc::clone(&selector) as Arc<dyn BaseExampleSelector>,
        example_prompt(),
        "Input: {adjective}\nOutput:",
    )
    .unwrap()
    .with_prefix("Give the antonym of every input")
    .unwrap();
    // Each example is 4 words; "big" leaves 24, enough for all five.
    let short = prompt.format(&PromptArgs::from([("adjective", "big")])).unwrap();
    assert_eq!(short.matches("Input: ").count(), 6);
    // Ten words leave 15: three examples.
    let long = "big and huge and massive and large and gigantic and";
    let picked = selector.select_examples(&example(&[("adjective", long)])).unwrap();
    assert_eq!(picked, antonyms()[..3].to_vec());
    selector.add_example(example(&[("input", "big"), ("output", "small")])).unwrap();
    assert_eq!(selector.select_examples(&example(&[("adjective", "x")])).unwrap().len(), 6);
}

#[test]
fn ngram_overlap_selector_matches_python_docs() {
    let examples = vec![
        example(&[("input", "See Spot run."), ("output", "Ver correr a Spot.")]),
        example(&[("input", "My dog barks."), ("output", "Mi perro ladra.")]),
        example(&[("input", "Spot can run."), ("output", "Spot puede correr.")]),
    ];
    let selector = NGramOverlapExampleSelector::new(examples.clone(), example_prompt());
    let query = example(&[("sentence", "Spot can run fast.")]);
    let order: Vec<String> =
        selector.select_examples(&query).unwrap().into_iter().map(|e| e["input"].clone()).collect();
    assert_eq!(order, ["Spot can run.", "See Spot run.", "My dog barks."]);
    let selector = selector.with_threshold(0.0);
    assert_eq!(selector.select_examples(&query).unwrap().len(), 2);
    let selector = NGramOverlapExampleSelector::new(examples, example_prompt()).with_threshold(1.1);
    assert!(selector.select_examples(&query).unwrap().is_empty());
}

#[tokio::test]
async fn semantic_selectors_search_the_store() {
    let examples = vec![
        example(&[("input", "the cat sleeps"), ("output", "cat")]),
        example(&[("input", "dogs bark loudly"), ("output", "dog")]),
        example(&[("input", "the cat purrs"), ("output", "cat2")]),
    ];
    let store: Arc<dyn VectorStore> =
        Arc::new(InMemoryVectorStore::new(Arc::new(HashEmbeddings::new(1024))));
    let selector = SemanticSimilarityExampleSelector::from_examples(
        examples.clone(),
        Arc::clone(&store),
        1,
        Some(vec!["input".into()]),
    )
    .await
    .unwrap();
    let picked =
        selector.aselect_examples(&example(&[("input", "a dog will bark")])).await.unwrap();
    assert_eq!(picked, vec![examples[1].clone()]);
    assert!(selector.select_examples(&example(&[("input", "x")])).is_err());
    let keys = selector.clone().with_example_keys(["output"]);
    let picked = keys.aselect_examples(&example(&[("input", "cat sleeps")])).await.unwrap();
    assert_eq!(picked, vec![example(&[("output", "cat")])]);

    let mmr = MaxMarginalRelevanceExampleSelector::new(store).with_k(2).with_input_keys(["input"]);
    let picked = mmr.aselect_examples(&example(&[("input", "the cat")])).await.unwrap();
    assert_eq!(picked.len(), 2);
    let prompt = FewShotPromptTemplate::new(
        Arc::new(mmr) as Arc<dyn BaseExampleSelector>,
        example_prompt(),
        "Input: {input}",
    )
    .unwrap();
    assert!(prompt.format(&PromptArgs::from([("input", "cat")])).is_err());
    let text = prompt.aformat(&PromptArgs::from([("input", "the cat")])).await.unwrap();
    assert!(text.ends_with("\n\nInput: the cat"), "{text}");
}

#[tokio::test]
async fn few_shot_chat_prompt_matches_python() {
    let examples = vec![
        example(&[("input", "2+2"), ("output", "4")]),
        example(&[("input", "2+3"), ("output", "5")]),
    ];
    let example_prompt =
        ChatPromptTemplate::new().human("{input}").unwrap().ai("{output}").unwrap();
    let few_shot = FewShotChatMessagePromptTemplate::new(examples, example_prompt);
    assert_eq!(
        few_shot.format(&PromptArgs::new()).unwrap(),
        "Human: 2+2\nAI: 4\nHuman: 2+3\nAI: 5"
    );
    let prompt = ChatPromptTemplate::new()
        .system("You are a wondrous wizard of math.")
        .unwrap()
        .few_shot(few_shot)
        .human("{input}")
        .unwrap();
    let messages = prompt
        .invoke(PromptArgs::from([("input", "What's the square of a triangle?")]))
        .await
        .unwrap();
    assert_eq!(
        messages,
        [
            Message::system("You are a wondrous wizard of math."),
            Message::human("2+2"),
            Message::ai("4"),
            Message::human("2+3"),
            Message::ai("5"),
            Message::human("What's the square of a triangle?"),
        ]
    );
    assert_eq!(prompt.input_variables(), ["input"]);
}

#[test]
fn few_shot_with_templates_drops_empty_parts() {
    let prompt = FewShotPromptWithTemplates::new(
        antonyms()[..1].to_vec(),
        example_prompt(),
        PromptTemplate::new("Now: {adjective}").unwrap(),
    )
    .with_prefix(PromptTemplate::new("{intro}").unwrap());
    let args = PromptArgs::from([("adjective", "big"), ("intro", "")]);
    assert_eq!(prompt.format(&args).unwrap(), "Input: happy\nOutput: sad\n\nNow: big");
    let args = PromptArgs::from([("adjective", "big"), ("intro", "Antonyms:")]);
    assert_eq!(prompt.format(&args).unwrap(), "Antonyms:\n\nInput: happy\nOutput: sad\n\nNow: big");
}
