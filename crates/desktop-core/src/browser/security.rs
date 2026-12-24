use std::fs;
use std::path::{Path, PathBuf};

use desktop_proto::{AppInfo, BrowserFastLaneConfig, validate_cdp_endpoint};

/// Replacement text emitted whenever secret/password redaction masks a CDP field value.
pub const SECRET_REDACTED_VALUE: &str = "••••••••";

/// Built-in metadata for a supported Chromium-family browser.
#[derive(Debug, Clone, Copy)]
pub struct SupportedBrowser {
    pub canonical_name: &'static str,
    pub bundle_ids: &'static [&'static str],
    pub app_names: &'static [&'static str],
    /// Relative paths under `$HOME` on macOS containing `DevToolsActivePort`.
    pub macos_profile_dirs: &'static [&'static str],
    /// Relative paths under `$HOME` on Linux containing `DevToolsActivePort`.
    pub linux_profile_dirs: &'static [&'static str],
}

/// Built-in registry of Chromium browsers supported by the CDP fast lane.
pub const SUPPORTED_BROWSERS: &[SupportedBrowser] = &[
    SupportedBrowser {
        canonical_name: "Helium",
        bundle_ids: &["net.imput.helium"],
        app_names: &["Helium"],
        macos_profile_dirs: &["Library/Application Support/net.imput.helium"],
        linux_profile_dirs: &[".config/net.imput.helium", ".config/helium"],
    },
    SupportedBrowser {
        canonical_name: "Google Chrome",
        bundle_ids: &[
            "com.google.Chrome",
            "com.google.Chrome.beta",
            "com.google.Chrome.canary",
            "com.google.Chrome.dev",
        ],
        app_names: &[
            "Google Chrome",
            "Google Chrome Beta",
            "Google Chrome Canary",
            "Google Chrome Dev",
        ],
        macos_profile_dirs: &[
            "Library/Application Support/Google/Chrome",
            "Library/Application Support/Google/Chrome Beta",
            "Library/Application Support/Google/Chrome Canary",
            "Library/Application Support/Google/Chrome Dev",
        ],
        linux_profile_dirs: &[
            ".config/google-chrome",
            ".config/google-chrome-beta",
            ".config/google-chrome-unstable",
        ],
    },
    SupportedBrowser {
        canonical_name: "Brave Browser",
        bundle_ids: &[
            "com.brave.Browser",
            "com.brave.Browser.beta",
            "com.brave.Browser.nightly",
        ],
        app_names: &[
            "Brave Browser",
            "Brave Browser Beta",
            "Brave Browser Nightly",
            "Brave",
        ],
        macos_profile_dirs: &[
            "Library/Application Support/BraveSoftware/Brave-Browser",
            "Library/Application Support/BraveSoftware/Brave-Browser-Beta",
            "Library/Application Support/BraveSoftware/Brave-Browser-Nightly",
        ],
        linux_profile_dirs: &[
            ".config/BraveSoftware/Brave-Browser",
            ".config/BraveSoftware/Brave-Browser-Beta",
            ".config/BraveSoftware/Brave-Browser-Nightly",
        ],
    },
    SupportedBrowser {
        canonical_name: "Arc",
        bundle_ids: &["company.thebrowser.Browser"],
        app_names: &["Arc"],
        macos_profile_dirs: &["Library/Application Support/Arc/User Data"],
        linux_profile_dirs: &[],
    },
    SupportedBrowser {
        canonical_name: "Chromium",
        bundle_ids: &["org.chromium.Chromium"],
        app_names: &["Chromium"],
        macos_profile_dirs: &["Library/Application Support/Chromium"],
        linux_profile_dirs: &[".config/chromium"],
    },
    SupportedBrowser {
        canonical_name: "Microsoft Edge",
        bundle_ids: &[
            "com.microsoft.edgemac",
            "com.microsoft.edgemac.Beta",
            "com.microsoft.edgemac.Canary",
        ],
        app_names: &["Microsoft Edge"],
        macos_profile_dirs: &["Library/Application Support/Microsoft Edge"],
        linux_profile_dirs: &[".config/microsoft-edge"],
    },
    SupportedBrowser {
        canonical_name: "Vivaldi",
        bundle_ids: &["com.vivaldi.Vivaldi"],
        app_names: &["Vivaldi"],
        macos_profile_dirs: &["Library/Application Support/Vivaldi"],
        linux_profile_dirs: &[".config/vivaldi"],
    },
];

/// Validated loopback CDP endpoint ready for connection or `/json/version` discovery.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum CdpEndpoint {
    /// Direct browser WebSocket endpoint (e.g. from `DevToolsActivePort` or explicit `ws://`).
    Ws {
        host: String,
        port: u16,
        path: String,
    },
    /// Loopback HTTP discovery endpoint (resolves `GET /json/version` -> `webSocketDebuggerUrl`).
    HttpDiscovery { host: String, port: u16 },
}

impl CdpEndpoint {
    #[must_use]
    pub fn pool_key(&self) -> String {
        match self {
            Self::Ws { host, port, path } => format!("ws://{host}:{port}{path}"),
            Self::HttpDiscovery { host, port } => format!("http://{host}:{port}"),
        }
    }
}

/// Summary of a Chromium CDP target returned by `Target.getTargets`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CdpTargetInfo {
    pub target_id: String,
    pub target_type: String,
    pub title: String,
    pub url: String,
    pub attached: bool,
}

/// Outcome of evaluating a tab URL against built-in scheme denials and user origin rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OriginDecision {
    Allow { canonical_origin: String },
    Deny { reason: String },
}

/// Returns `true` if `ref_id` belongs to the Chromium CDP fast lane (`@bN` or `b<M>:@bN`).
#[must_use]
pub fn is_browser_ref(ref_id: &str) -> bool {
    let bare = ref_id.split_once(':').map_or(ref_id, |(_, suffix)| suffix);
    let Some(digits) = bare.strip_prefix("@b") else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Returns `true` if `snapshot_id` was generated by the Chromium CDP fast lane (`b<N>`).
#[must_use]
pub fn is_browser_snapshot_id(snapshot_id: &str) -> bool {
    let Some(digits) = snapshot_id.strip_prefix('b') else {
        return false;
    };
    !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())
}

/// Match `app` against the built-in Chromium browser registry and optional `config.browsers`
/// allowlist.
#[must_use]
pub fn match_supported_browser(
    app: &AppInfo,
    config: &BrowserFastLaneConfig,
) -> Option<&'static SupportedBrowser> {
    if !config.enabled {
        return None;
    }
    if !config.browsers.is_empty()
        && !config
            .browsers
            .iter()
            .any(|rule| app.matches_policy_rule(rule))
    {
        return None;
    }
    SUPPORTED_BROWSERS.iter().find(|browser| {
        browser
            .bundle_ids
            .iter()
            .any(|bid| app.matches_policy_rule(bid))
            || browser
                .app_names
                .iter()
                .any(|name| app.matches_policy_rule(name))
    })
}

/// Parse a validated loopback `ws://` or `http://` CDP endpoint string.
#[must_use]
pub fn parse_cdp_endpoint(raw: &str) -> Option<CdpEndpoint> {
    if validate_cdp_endpoint(raw).is_err() {
        return None;
    }
    let trimmed = raw.trim();
    let lower = trimmed.to_ascii_lowercase();
    let (is_ws, rest) = if lower.starts_with("ws://") {
        (true, &trimmed[5..])
    } else if lower.starts_with("http://") {
        (false, &trimmed[7..])
    } else {
        return None;
    };
    let (authority, path) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, ""),
    };
    let (host, port_str) = if let Some(after_open) = authority.strip_prefix('[') {
        let (ipv6, tail) = after_open.split_once(']')?;
        let port = tail.strip_prefix(':')?;
        (format!("[{ipv6}]"), port)
    } else {
        let (h, p) = authority.rsplit_once(':')?;
        (h.to_ascii_lowercase(), p)
    };
    let port: u16 = port_str.parse().ok()?;
    if port == 0 {
        return None;
    }
    if is_ws {
        let ws_path = if path.is_empty() { "/" } else { path };
        Some(CdpEndpoint::Ws {
            host,
            port,
            path: ws_path.to_string(),
        })
    } else {
        Some(CdpEndpoint::HttpDiscovery { host, port })
    }
}

/// Parse the 2-line Chromium `DevToolsActivePort` file written under a browser's user-data dir:
/// ```text
/// 9222
/// /devtools/browser/<uuid>
/// ```
#[must_use]
pub fn parse_devtools_active_port(contents: &str) -> Option<CdpEndpoint> {
    let mut lines = contents.lines().map(str::trim).filter(|l| !l.is_empty());
    let port_line = lines.next()?;
    let path_line = lines.next()?;
    let port: u16 = port_line.parse().ok()?;
    if port == 0 {
        return None;
    }
    if !path_line.starts_with("/devtools/browser/")
        || path_line.len() > 256
        || path_line
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
        || path_line.contains('?')
        || path_line.contains('#')
        || path_line.split('/').any(|seg| seg == "..")
    {
        return None;
    }
    Some(CdpEndpoint::Ws {
        host: "127.0.0.1".to_string(),
        port,
        path: path_line.to_string(),
    })
}

/// Discover a validated loopback CDP endpoint for `app`:
/// 1. Explicit `[browser.endpoints]` entry matching `app`.
/// 2. `DevToolsActivePort` inside the browser's user-data directory.
#[must_use]
pub fn discover_cdp_endpoint(
    app: &AppInfo,
    browser: &SupportedBrowser,
    config: &BrowserFastLaneConfig,
    home_dir: Option<&Path>,
    is_macos: bool,
) -> Option<CdpEndpoint> {
    for (key, raw_endpoint) in &config.endpoints {
        if app.matches_policy_rule(key) {
            return parse_cdp_endpoint(raw_endpoint);
        }
    }
    let home = home_dir?;
    let dirs = if is_macos {
        browser.macos_profile_dirs
    } else {
        browser.linux_profile_dirs
    };
    for rel in dirs {
        let candidate: PathBuf = home.join(rel).join("DevToolsActivePort");
        if let Ok(contents) = fs::read_to_string(&candidate)
            && let Some(ep) = parse_devtools_active_port(&contents)
        {
            return Some(ep);
        }
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedOrigin {
    scheme: String,
    host: String,
    port: u16,
}

fn default_port_for_scheme(scheme: &str) -> Option<u16> {
    match scheme {
        "http" => Some(80),
        "https" => Some(443),
        _ => None,
    }
}

fn parse_http_origin(url: &str) -> Option<ParsedOrigin> {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed
            .bytes()
            .any(|b| b.is_ascii_control() || b.is_ascii_whitespace())
    {
        return None;
    }
    let (scheme_raw, rest) = trimmed.split_once("://")?;
    let scheme = scheme_raw.to_ascii_lowercase();
    let default_port = default_port_for_scheme(&scheme)?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return None;
    }
    let (host, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let (ipv6, tail) = after_open.split_once(']')?;
        if ipv6.is_empty() {
            return None;
        }
        let port = if tail.is_empty() {
            default_port
        } else {
            let p: u16 = tail.strip_prefix(':')?.parse().ok()?;
            if p == 0 {
                return None;
            }
            p
        };
        (format!("[{}]", ipv6.to_ascii_lowercase()), port)
    } else if let Some((h, p)) = authority.rsplit_once(':') {
        let port: u16 = p.parse().ok()?;
        if h.is_empty() || port == 0 {
            return None;
        }
        (h.to_ascii_lowercase(), port)
    } else {
        (authority.to_ascii_lowercase(), default_port)
    };
    if !host.starts_with('[') && host.split('.').any(|lbl| lbl.is_empty()) {
        return None;
    }
    Some(ParsedOrigin { scheme, host, port })
}

fn format_canonical_origin(origin: &ParsedOrigin) -> String {
    let default_port = default_port_for_scheme(&origin.scheme);
    if Some(origin.port) == default_port {
        format!("{}://{}", origin.scheme, origin.host)
    } else {
        format!("{}://{}:{}", origin.scheme, origin.host, origin.port)
    }
}

fn origin_matches_pattern(origin: &ParsedOrigin, pattern: &str) -> bool {
    let trimmed = pattern.trim().to_ascii_lowercase();
    let Some((scheme, authority)) = trimmed.split_once("://") else {
        return false;
    };
    if scheme != origin.scheme {
        return false;
    }
    let Some(default_port) = default_port_for_scheme(scheme) else {
        return false;
    };
    let (pat_host, pat_port) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((ipv6, tail)) = after_open.split_once(']') else {
            return false;
        };
        let port = if tail.is_empty() {
            Some(default_port)
        } else if tail == ":*" {
            None
        } else if let Some(p_str) = tail.strip_prefix(':') {
            let Ok(p) = p_str.parse::<u16>() else {
                return false;
            };
            Some(p)
        } else {
            return false;
        };
        (format!("[{ipv6}]"), port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        let port = if p_str == "*" {
            None
        } else {
            let Ok(p) = p_str.parse::<u16>() else {
                return false;
            };
            Some(p)
        };
        (h.to_string(), port)
    } else {
        (authority.to_string(), Some(default_port))
    };

    if let Some(expected_port) = pat_port
        && origin.port != expected_port
    {
        return false;
    }

    if let Some(suffix) = pat_host.strip_prefix("*.") {
        // Strict subdomain match: `app.example.com` matches `*.example.com`,
        // while `evil-example.com` and bare `example.com` do NOT match.
        let dot_suffix = format!(".{suffix}");
        origin.host.ends_with(&dot_suffix) && origin.host.len() > dot_suffix.len()
    } else {
        origin.host == pat_host
    }
}

/// Evaluate a tab's URL against built-in sensitive scheme denials and user `allow_origins` /
/// `deny_origins` policy.
#[must_use]
pub fn evaluate_target_url(url: &str, config: &BrowserFastLaneConfig) -> OriginDecision {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return OriginDecision::Deny {
            reason: "empty tab URL".to_string(),
        };
    }
    let Some(colon_pos) = trimmed.find(':') else {
        return OriginDecision::Deny {
            reason: "URL missing scheme".to_string(),
        };
    };
    let scheme = trimmed[..colon_pos].to_ascii_lowercase();
    match scheme.as_str() {
        "http" | "https" => {
            let Some(origin) = parse_http_origin(trimmed) else {
                return OriginDecision::Deny {
                    reason: "malformed http/https URL".to_string(),
                };
            };
            let canonical = format_canonical_origin(&origin);
            if config
                .deny_origins
                .iter()
                .any(|pat| origin_matches_pattern(&origin, pat))
            {
                return OriginDecision::Deny {
                    reason: format!("origin {canonical} is denied by browser.deny_origins"),
                };
            }
            if !config.allow_origins.is_empty()
                && !config
                    .allow_origins
                    .iter()
                    .any(|pat| origin_matches_pattern(&origin, pat))
            {
                return OriginDecision::Deny {
                    reason: format!("origin {canonical} is not in browser.allow_origins"),
                };
            }
            OriginDecision::Allow {
                canonical_origin: canonical,
            }
        }
        "file" => {
            if config.allow_file_origins {
                OriginDecision::Allow {
                    canonical_origin: "file://".to_string(),
                }
            } else {
                OriginDecision::Deny {
                    reason: "file:// origins are denied unless browser.allow_file_origins = true"
                        .to_string(),
                }
            }
        }
        other => OriginDecision::Deny {
            reason: format!("scheme {other}: is disallowed for CDP attachment"),
        },
    }
}

/// Strip browser name / profile suffixes from an OS browser window title so it can be matched
/// cleanly against CDP `Target.getTargets` page titles.
///
/// Examples:
/// - `"Pull Requests · GitHub - Helium"` -> `"Pull Requests · GitHub"`
/// - `"Docs - Google Chrome - Personal"` -> `"Docs"`
/// - `"Helium"` -> `""`
#[must_use]
pub fn normalize_browser_window_title(window_title: &str, browser_names: &[&str]) -> String {
    let mut s = window_title.trim();
    if browser_names.iter().any(|n| s.eq_ignore_ascii_case(n)) {
        return String::new();
    }
    for sep in [" - ", " – ", " — "] {
        for name in browser_names {
            let needle = format!("{sep}{name}");
            let s_lc = s.to_ascii_lowercase();
            let needle_lc = needle.to_ascii_lowercase();
            if let Some(pos) = s_lc.rfind(&needle_lc) {
                let tail = &s[pos + needle.len()..];
                // Strip only if `<sep><BrowserName>` is at the end or followed by a profile suffix (` - Profile`).
                if tail.is_empty()
                    || tail.starts_with(" - ")
                    || tail.starts_with(" – ")
                    || tail.starts_with(" — ")
                {
                    s = s[..pos].trim();
                }
            }
        }
    }
    s.to_string()
}

/// Match an OS browser window title to a single unambiguous `type == "page"` CDP target.
///
/// Returns `None` whenever zero targets match or multiple targets match ambiguously so the
/// caller falls back safely to OS Accessibility rather than attaching to the wrong tab.
#[must_use]
pub fn match_page_target<'a>(
    window_title: &str,
    browser: &SupportedBrowser,
    targets: &'a [CdpTargetInfo],
) -> Option<&'a CdpTargetInfo> {
    let pages: Vec<&CdpTargetInfo> = targets.iter().filter(|t| t.target_type == "page").collect();
    if pages.is_empty() {
        return None;
    }

    let norm_win = normalize_browser_window_title(window_title, browser.app_names);
    if norm_win.is_empty() {
        return if pages.len() == 1 {
            Some(pages[0])
        } else {
            None
        };
    }

    // 1. Exact case-insensitive title match (must be unique).
    let exact: Vec<&CdpTargetInfo> = pages
        .iter()
        .copied()
        .filter(|t| t.title.trim().eq_ignore_ascii_case(&norm_win))
        .collect();
    if exact.len() == 1 {
        return Some(exact[0]);
    }
    if exact.len() > 1 {
        return None;
    }

    // 2. Unique prefix match for OS-truncated long window titles (>= 8 chars on BOTH sides so
    //    short unrelated tab titles like "X" never hijack a longer window title).
    if norm_win.chars().count() >= 8 {
        let win_lc = norm_win.to_lowercase();
        let prefix: Vec<&CdpTargetInfo> = pages
            .iter()
            .copied()
            .filter(|t| {
                let t_lc = t.title.trim().to_lowercase();
                t_lc.chars().count() >= 8
                    && (t_lc.starts_with(&win_lc) || win_lc.starts_with(&t_lc))
            })
            .collect();
        if prefix.len() == 1 {
            return Some(prefix[0]);
        }
    }

    None
}

/// Returns `true` if an HTML `autocomplete` attribute contains a password, OTP, or payment-card
/// secret token.
#[must_use]
pub fn is_secret_autocomplete(autocomplete: &str) -> bool {
    autocomplete.split_ascii_whitespace().any(|tok| {
        matches!(
            tok.to_ascii_lowercase().as_str(),
            "current-password"
                | "new-password"
                | "one-time-code"
                | "cc-number"
                | "cc-csc"
                | "cc-exp"
                | "cc-exp-month"
                | "cc-exp-year"
        )
    })
}

/// Returns `true` when a CDP AX node represents a password or secret input that must be redacted
/// whenever secret redaction is active.
#[must_use]
pub fn is_secret_ax_node(mapped_role: &str, is_password: bool, autocomplete: Option<&str>) -> bool {
    mapped_role == "textfield:secure"
        || is_password
        || autocomplete.is_some_and(is_secret_autocomplete)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn helium_app() -> AppInfo {
        AppInfo {
            name: "Helium".into(),
            bundle_id: Some("net.imput.helium".into()),
            pid: Some(9086),
            path: Some("/Applications/Helium.app".into()),
            running: true,
        }
    }

    #[test]
    fn browser_ref_and_snapshot_id_predicates() {
        assert!(is_browser_ref("@b1"));
        assert!(is_browser_ref("@b42"));
        assert!(is_browser_ref("b3:@b12"));
        assert!(!is_browser_ref("@e1"));
        assert!(!is_browser_ref("@b"));
        assert!(!is_browser_ref("@b1a"));
        assert!(!is_browser_ref("s1:@e1"));

        assert!(is_browser_snapshot_id("b1"));
        assert!(is_browser_snapshot_id("b99"));
        assert!(!is_browser_snapshot_id("s1"));
        assert!(!is_browser_snapshot_id("b"));
    }

    #[test]
    fn match_supported_browser_respects_opt_in_and_allowlist() {
        let app = helium_app();
        let disabled = BrowserFastLaneConfig::default();
        assert!(match_supported_browser(&app, &disabled).is_none());

        let enabled = BrowserFastLaneConfig {
            enabled: true,
            ..BrowserFastLaneConfig::default()
        };
        assert_eq!(
            match_supported_browser(&app, &enabled).map(|b| b.canonical_name),
            Some("Helium")
        );

        let restricted = BrowserFastLaneConfig {
            enabled: true,
            browsers: vec!["Google Chrome".into()],
            ..BrowserFastLaneConfig::default()
        };
        assert!(match_supported_browser(&app, &restricted).is_none());

        let notes = AppInfo {
            name: "Notes".into(),
            bundle_id: Some("com.apple.Notes".into()),
            pid: Some(12),
            path: None,
            running: true,
        };
        assert!(match_supported_browser(&notes, &enabled).is_none());
    }

    #[test]
    fn parses_valid_devtools_active_port_and_rejects_malformed() {
        let ok = parse_devtools_active_port("9222\n/devtools/browser/550e8400-e29b\n").unwrap();
        assert_eq!(
            ok,
            CdpEndpoint::Ws {
                host: "127.0.0.1".into(),
                port: 9222,
                path: "/devtools/browser/550e8400-e29b".into(),
            }
        );

        for bad in [
            "",
            "0\n/devtools/browser/abc\n",
            "9222\n/json/list\n",
            "9222\n/devtools/browser/../secret\n",
            "9222\n/devtools/browser/abc?x=1\n",
            "notaport\n/devtools/browser/abc\n",
        ] {
            assert!(
                parse_devtools_active_port(bad).is_none(),
                "expected rejection for {bad:?}"
            );
        }
    }

    #[test]
    fn origin_isolation_enforces_schemes_deny_precedence_and_wildcards() {
        let mut cfg = BrowserFastLaneConfig {
            enabled: true,
            deny_origins: vec![
                "https://*.bank.example".into(),
                "https://vault.example.com".into(),
            ],
            ..BrowserFastLaneConfig::default()
        };

        // Internal browser and dangerous schemes are always denied.
        for bad in [
            "chrome://settings",
            "chrome://inspect/#remote-debugging",
            "devtools://devtools/bundled/inspector.html",
            "chrome-extension://abcdef/popup.html",
            "helium://settings",
            "about:blank",
            "javascript:alert(1)",
            "data:text/html,hi",
            "file:///etc/passwd",
        ] {
            assert!(
                matches!(evaluate_target_url(bad, &cfg), OriginDecision::Deny { .. }),
                "expected deny for {bad}"
            );
        }

        // Standard https page allowed, denied subdomain & exact origin blocked.
        assert_eq!(
            evaluate_target_url("https://github.com/syz51/agent-desktop", &cfg),
            OriginDecision::Allow {
                canonical_origin: "https://github.com".into(),
            }
        );
        assert!(matches!(
            evaluate_target_url("https://online.bank.example/accounts", &cfg),
            OriginDecision::Deny { .. }
        ));
        // Wildcard `*.bank.example` must NOT match `evil-bank.example` or bare `bank.example`.
        assert_eq!(
            evaluate_target_url("https://evil-bank.example/", &cfg),
            OriginDecision::Allow {
                canonical_origin: "https://evil-bank.example".into(),
            }
        );

        // allow_origins restricts to matching origins; deny_origins still wins on overlap.
        cfg.allow_origins = vec![
            "https://*.example.com".into(),
            "http://localhost:*".into(),
            "https://vault.example.com".into(),
        ];
        assert_eq!(
            evaluate_target_url("https://app.example.com/dashboard", &cfg),
            OriginDecision::Allow {
                canonical_origin: "https://app.example.com".into(),
            }
        );
        assert_eq!(
            evaluate_target_url("http://localhost:3000/app", &cfg),
            OriginDecision::Allow {
                canonical_origin: "http://localhost:3000".into(),
            }
        );
        assert!(matches!(
            evaluate_target_url("https://vault.example.com/items", &cfg),
            OriginDecision::Deny { .. }
        ));
        assert!(matches!(
            evaluate_target_url("https://github.com/", &cfg),
            OriginDecision::Deny { .. }
        ));

        // file:// opt-in works only when allow_file_origins = true.
        cfg.allow_file_origins = true;
        assert_eq!(
            evaluate_target_url("file:///tmp/demo.html", &cfg),
            OriginDecision::Allow {
                canonical_origin: "file://".into(),
            }
        );
    }

    #[test]
    fn tab_matching_strips_browser_suffix_and_refuses_ambiguous_titles() {
        let helium = &SUPPORTED_BROWSERS[0];
        let chrome = &SUPPORTED_BROWSERS[1];
        assert_eq!(
            normalize_browser_window_title("Dashboard - Helium", helium.app_names),
            "Dashboard"
        );
        assert_eq!(
            normalize_browser_window_title("Inbox - Google Chrome - Work", chrome.app_names),
            "Inbox"
        );

        let targets = vec![
            CdpTargetInfo {
                target_id: "t1".into(),
                target_type: "page".into(),
                title: "Dashboard".into(),
                url: "https://app.example.com".into(),
                attached: false,
            },
            CdpTargetInfo {
                target_id: "t2".into(),
                target_type: "page".into(),
                title: "Duplicate".into(),
                url: "https://a.example.com".into(),
                attached: false,
            },
            CdpTargetInfo {
                target_id: "t3".into(),
                target_type: "page".into(),
                title: "Duplicate".into(),
                url: "https://b.example.com".into(),
                attached: false,
            },
            CdpTargetInfo {
                target_id: "sw1".into(),
                target_type: "service_worker".into(),
                title: "Dashboard".into(),
                url: "https://app.example.com/sw.js".into(),
                attached: false,
            },
        ];

        assert_eq!(
            match_page_target("Dashboard - Helium", helium, &targets).map(|t| t.target_id.as_str()),
            Some("t1")
        );
        // Ambiguous duplicate page titles must fall back to OS AX (None).
        assert!(match_page_target("Duplicate - Helium", helium, &targets).is_none());
        // Unknown title falls back (None).
        assert!(match_page_target("Settings - Helium", helium, &targets).is_none());

        // Short unrelated tab title ("X") must never match a longer unrelated window title.
        let short_targets = vec![CdpTargetInfo {
            target_id: "t-short".into(),
            target_type: "page".into(),
            title: "X".into(),
            url: "https://x.example.com".into(),
            attached: false,
        }];
        assert!(
            match_page_target(
                "X - Notifications - Audio playing - Helium",
                helium,
                &short_targets
            )
            .is_none()
        );
    }

    #[test]
    fn secret_autocomplete_and_node_detection() {
        assert!(is_secret_autocomplete("current-password"));
        assert!(is_secret_autocomplete("section-login new-password"));
        assert!(is_secret_autocomplete("one-time-code"));
        assert!(is_secret_autocomplete("cc-number"));
        assert!(!is_secret_autocomplete("username"));
        assert!(!is_secret_autocomplete("email"));

        assert!(is_secret_ax_node("textfield:secure", false, None));
        assert!(is_secret_ax_node("textfield", true, None));
        assert!(is_secret_ax_node("textfield", false, Some("cc-csc")));
        assert!(!is_secret_ax_node("textfield", false, Some("name")));
    }
}
