//! Spawning Renderite Host (Wine + `LinuxBootstrap.sh` vs `dotnet Renderite.Host.dll`).

mod output;
mod priority;
mod runtime_config;
mod spawn;
mod startup_failure;

pub use output::spawn_output_drainer;
pub use priority::set_host_above_normal_priority;
pub(crate) use spawn::{HostLaunch, spawn_host};
pub(crate) use startup_failure::describe_early_exit;
