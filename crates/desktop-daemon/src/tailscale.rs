use std::net::IpAddr;

use anyhow::Result;

pub use desktop_core::tailscale::{
    TailscaleWhoisCache, find_tailscale_bin, parse_ifconfig_tailscale_ipv4,
    parse_ip_addr_tailscale_ipv4,
};

/// Detect this machine's Tailscale IPv4 address (`100.64.0.0/10`).
pub fn detect_tailscale_ipv4() -> Result<IpAddr> {
    desktop_core::tailscale::detect_tailscale_ipv4().map_err(anyhow::Error::msg)
}
