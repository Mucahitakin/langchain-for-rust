//! `LongContextReorder`: the "lost in the middle" order.

use langchain_core::Document;

/// Puts the most relevant documents at the start and the end and the least
/// relevant in the middle, as Python's `LongContextReorder` does
/// (<https://arxiv.org/abs/2307.03172>). Documents are expected most
/// relevant first.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LongContextReorder;

impl LongContextReorder {
    /// A reorderer.
    pub fn new() -> Self {
        Self
    }

    /// `transform_documents` (and `atransform_documents`): `_litm_reordering`.
    pub fn transform_documents(&self, documents: Vec<Document>) -> Vec<Document> {
        let mut documents = documents;
        documents.reverse();
        let mut reordered = std::collections::VecDeque::with_capacity(documents.len());
        for (i, document) in documents.into_iter().enumerate() {
            if i % 2 == 1 {
                reordered.push_back(document);
            } else {
                reordered.push_front(document);
            }
        }
        reordered.into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorders_like_python() {
        // `[d.page_content for d in LongContextReorder().transform_documents(
        //     [Document(str(i)) for i in range(7)])]`
        let documents = (0..7).map(|i| Document::new(i.to_string())).collect();
        let order: Vec<String> = LongContextReorder::new()
            .transform_documents(documents)
            .into_iter()
            .map(|d| d.page_content)
            .collect();
        assert_eq!(order, ["0", "2", "4", "6", "5", "3", "1"]);
        assert!(LongContextReorder::new().transform_documents(Vec::new()).is_empty());
    }
}
