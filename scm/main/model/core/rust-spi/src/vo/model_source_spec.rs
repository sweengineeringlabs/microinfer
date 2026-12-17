use super::ModelSourceKind;

/// Model location and format specification for loading.
pub struct ModelSourceSpec<'a> {
    source: ModelSourceKind,
    id: Option<&'a str>,
    path: Option<&'a str>,
}

impl<'a> ModelSourceSpec<'a> {
    /// Construct a new [`ModelSourceSpec`].
    pub fn new(source: ModelSourceKind, id: Option<&'a str>, path: Option<&'a str>) -> Self {
        Self { source, id, path }
    }

    /// Weight source kind.
    pub fn source(&self) -> ModelSourceKind {
        self.source
    }

    /// Optional HuggingFace model ID.
    pub fn id(&self) -> Option<&'a str> {
        self.id
    }

    /// Optional local filesystem path.
    pub fn path(&self) -> Option<&'a str> {
        self.path
    }
}
