//! No cameras on this system.

use crate::{Camera, CameraError, CameraInfo, Format};

pub(crate) fn list() -> Result<Vec<CameraInfo>, CameraError> {
    Ok(Vec::new())
}

pub(crate) fn socket(_: &str) -> Option<String> {
    None
}

pub(crate) fn open(id: &str, _: Format) -> Result<Box<dyn Camera>, CameraError> {
    Err(CameraError::Gone {
        camera: id.to_owned(),
    })
}
