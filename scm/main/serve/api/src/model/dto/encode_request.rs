/// Request for [`crate::model::InferenceModel::encode`].
#[derive(Debug, Clone, Copy)]
pub struct EncodeInferenceModelRequest<'a> {
    text: &'a str,
}

impl<'a> EncodeInferenceModelRequest<'a> {
    /// Construct a new encode request.
    pub fn new(text: &'a str) -> Self {
        Self { text }
    }

    /// Input text to tokenize.
    pub fn text(&self) -> &'a str {
        self.text
    }
}
