pub mod config;
pub mod guard;
pub mod handoff;
pub mod note;
pub mod snapshot;
pub mod vault;

pub use config::{
    AiPermissionRule, AutonomyMode, LlmConfig, MemoryType, ModuleDefinition, RagConfig,
    VaultConfig, VaultScope,
};
pub use guard::SecretGuard;
pub use handoff::{HandoffMailbox, HandoffMessage, SendHandoffRequest};
pub use note::{sanitize_filename, slugify, Note, NoteFrontmatter, TypedRelation};
pub use snapshot::{SnapshotManager, SnapshotRecord};
pub use vault::{Vault, WriteOutcome};
