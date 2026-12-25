//! The process that runs a policy.
use std::sync::Arc;
#[derive(Clone, Debug)]
pub struct Picture {
    pub key: String,
    pub width: u32,
    pub height: u32,
    pub jpeg: Arc<[u8]>,
}
#[derive(Clone, Debug)]
pub struct Chunk {
    pub actions: Vec<Vec<f64>>,
    pub policy_ms: f64,
    pub total_ms: f64,
}
