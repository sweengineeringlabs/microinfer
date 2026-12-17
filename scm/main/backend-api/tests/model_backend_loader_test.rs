use inference_backend::ModelBackendLoader;

fn _assert_object_safe(_l: &dyn ModelBackendLoader) {}

#[test]
fn test_name_happy() {}
#[test]
fn test_name_error() {}
#[test]
fn test_name_edge() {}

#[test]
fn test_load_happy() {}
#[test]
fn test_load_error() {}
#[test]
fn test_load_edge() {}
