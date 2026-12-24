use std::collections::{HashMap, VecDeque};

use desktop_proto::{
    ElementAction, FindMatch, Rect, Snapshot, SnapshotDiff, SnapshotDiffNode, UiNode,
    rendered_display_name, sanitize_text,
};

use crate::backend::AnnotateBox;

/// Default number of children per parent explored in the primary BFS pass before deferring the
/// remaining tail of a wide list/sidebar to the overflow queue.
pub const DEFAULT_PRIMARY_FANOUT: usize = 16;

/// Normalized metadata for a single visited accessibility element.
#[derive(Debug, Clone)]
pub struct AxNodeData {
    pub role: String,
    pub subrole: Option<String>,
    pub title: Option<String>,
    pub label: Option<String>,
    pub value: Option<String>,
    pub bounds: Option<Rect>,
    pub enabled: bool,
    pub focused: bool,
    pub selected: bool,
    pub actions: Vec<ElementAction>,
}

/// Traversal budgets controlling bounded BFS snapshot collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkBudget {
    pub max_depth: usize,
    pub max_nodes: usize,
    pub max_visits: usize,
    pub primary_fanout: usize,
}

impl WalkBudget {
    #[must_use]
    pub fn new(max_depth: usize, max_nodes: usize) -> Self {
        let max_visits = if max_nodes <= 1 {
            1
        } else {
            max_nodes.saturating_mul(5).clamp(512, 5_000)
        };
        Self {
            max_depth,
            max_nodes,
            max_visits,
            primary_fanout: DEFAULT_PRIMARY_FANOUT,
        }
    }
}

/// Maximum width or height (in display points) at or below which a non-focused, non-root
/// accessibility element is pruned as a clipped offscreen sliver (e.g., Chromium/Electron
/// virtualized DOM elements clamped to `1px` instead of `0px`).
pub const MAX_CLIPPED_SLIVER_DIM: f64 = 2.0;

/// Returns `true` for non-root, non-focused elements whose known finite bounding box has
/// `width <= 2.0 || height <= 2.0`.
///
/// Root elements (`depth == 0`), focused elements, and elements with `bounds: None` or
/// non-finite bounds are never treated as clipped slivers.
#[must_use]
pub fn is_clipped_sliver(depth: usize, bounds: Option<Rect>, focused: bool) -> bool {
    if depth == 0 || focused {
        return false;
    }
    let Some(rect) = bounds else {
        return false;
    };
    rect.is_finite()
        && (rect.width <= MAX_CLIPPED_SLIVER_DIM || rect.height <= MAX_CLIPPED_SLIVER_DIM)
}

/// Returns true for anonymous structural wrappers (e.g. Chromium/Electron `<div>` `AXGroup`s
/// and table/outline `AXCell` wrappers) and empty whitespace-only `text` leaves that carry no
/// semantic label/value/state and should be flattened while keeping descendants.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn is_decorative_container(
    depth: usize,
    role: &str,
    title: Option<&str>,
    label: Option<&str>,
    value: Option<&str>,
    focused: bool,
    selected: bool,
    actions: &[ElementAction],
) -> bool {
    if depth > 0 && matches!(role, "listmarker" | "list_marker") {
        return true;
    }
    let only_generic_container_actions = actions.iter().all(|a| {
        matches!(
            a,
            ElementAction::ShowMenu | ElementAction::Press | ElementAction::Raise
        )
    });
    if depth > 0
        && role == "text"
        && title.is_none_or(|s| s.trim().is_empty())
        && label.is_none_or(|s| s.trim().is_empty())
        && value.is_none_or(|s| s.trim().is_empty())
        && !focused
        && !selected
        && (actions.is_empty() || only_generic_container_actions)
    {
        return true;
    }
    depth > 0
        && matches!(
            role,
            "group"
                | "generic"
                | "scrollarea"
                | "splitgroup"
                | "panel"
                | "filler"
                | "unknown"
                | "cell"
                | "table_cell"
        )
        && title.is_none_or(|s| s.trim().is_empty())
        && label.is_none_or(|s| s.trim().is_empty())
        && value.is_none_or(str::is_empty)
        && !focused
        && !selected
        && (actions.is_empty() || only_generic_container_actions)
}

/// Returns true for canonical interactive control roles.
#[must_use]
pub fn is_primary_interactive_role(role: &str) -> bool {
    matches!(
        role,
        "button"
            | "textfield"
            | "textfield:secure"
            | "textarea"
            | "checkbox"
            | "radio"
            | "tab"
            | "tabbutton"
            | "link"
            | "menuitem"
            | "popup"
            | "combobox"
            | "slider"
            | "switch"
            | "searchfield"
            | "incrementor"
            | "stepper"
            | "disclosuretriangle"
            | "colorwell"
            | "segmentedcontrol"
    )
}

/// Returns true for structural container/landmark roles that should not be treated as leaf
/// interactive controls merely because Chromium exposes generic `AXShowMenu` / `AXPress`.
#[must_use]
pub fn is_structural_container_role(role: &str) -> bool {
    matches!(
        role,
        "window"
            | "application"
            | "webarea"
            | "group"
            | "generic"
            | "scrollarea"
            | "splitgroup"
            | "toolbar"
            | "menubar"
            | "menu"
            | "tabgroup"
            | "list"
            | "table"
            | "tree"
            | "dialog"
            | "panel"
            | "filler"
            | "unknown"
    )
}

fn has_explicit_input_action(actions: &[ElementAction]) -> bool {
    actions.iter().any(|a| {
        matches!(
            a,
            ElementAction::SetValue
                | ElementAction::Confirm
                | ElementAction::Increment
                | ElementAction::Decrement
                | ElementAction::Focus
        )
    })
}

/// Returns true when a node should be prioritized as an interactive control during snapshot
/// budgeting (ahead of static text and non-interactive informative nodes).
#[must_use]
pub fn is_interactive_node(
    role: &str,
    title: Option<&str>,
    label: Option<&str>,
    value: Option<&str>,
    focused: bool,
    selected: bool,
    actions: &[ElementAction],
) -> bool {
    if is_primary_interactive_role(role)
        || focused
        || selected
        || has_explicit_input_action(actions)
    {
        return true;
    }
    if actions.contains(&ElementAction::Press) {
        if !is_structural_container_role(role) && !matches!(role, "text" | "heading") {
            return true;
        }
        if role == "group" && (title.is_some() || label.is_some() || value.is_some()) {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NodeTier {
    Root,
    Decorative,
    Interactive,
    Informative,
}

/// Metadata linking a popped queue item back to its parent and original sibling position.
#[derive(Debug, Clone, Copy)]
pub struct PendingMeta {
    parent_idx: Option<usize>,
    child_order: usize,
    depth: usize,
}

impl PendingMeta {
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth
    }
}

/// Next handle scheduled by [`SnapshotWalkBuilder`].
#[derive(Debug)]
pub struct PendingNode<H> {
    handle: H,
    meta: PendingMeta,
}

impl<H> PendingNode<H> {
    #[must_use]
    pub fn into_parts(self) -> (H, PendingMeta) {
        (self.handle, self.meta)
    }
}

/// Action the backend driver should take after recording a visited node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecordOutcome {
    /// Fetch this element's children and pass them to [`SnapshotWalkBuilder::enqueue_children`].
    Expand(usize),
    /// Do not expand; optionally check whether children exist so `truncated` is accurate.
    CheckChildrenForTruncation,
    /// Budget is already saturated and more queued nodes exist (`truncated` is already set).
    Done,
}

/// Output of a completed bounded BFS snapshot walk.
pub struct WalkOutput<R> {
    pub root: UiNode,
    pub refs: HashMap<String, R>,
    pub truncated: bool,
    pub total_visited: usize,
    pub emitted_nodes: usize,
}

struct ArenaEntry<R> {
    parent_idx: Option<usize>,
    child_order: usize,
    tier: NodeTier,
    data: Option<AxNodeData>,
    stored_ref: Option<R>,
}

/// Sans-IO round-robin breadth-first accessibility tree walker shared by macOS and Linux backends.
///
/// Key properties:
/// - **Round-robin BFS across parents**: sibling panes (left sidebar, main content, right panel)
///   advance together level-by-level instead of letting the first deep subtree starve later panes.
/// - **Primary fanout cap + deferred overflow**: wide lists/sidebars explore their first
///   `primary_fanout` children in pass 1 and defer the remaining tail until shallower panes have
///   been visited, then drain deferred items fairly if budget remains.
/// - **Decorative container flattening**: anonymous wrapper groups (0, 1, or N children) are
///   spliced out so their descendants are lifted cleanly without burning node budget.
/// - **Interactive-first selection**: when a dense tree exceeds `max_nodes`, interactive controls
///   are retained ahead of static text while preserving exact original child ordering and
///   deterministic top-down pre-order `@e1..@eN` refs.
pub struct SnapshotWalkBuilder<H, R> {
    budget: WalkBudget,
    arena: Vec<ArenaEntry<R>>,
    cur_level: VecDeque<VecDeque<PendingNode<H>>>,
    next_level: VecDeque<VecDeque<PendingNode<H>>>,
    deferred: VecDeque<VecDeque<PendingNode<H>>>,
    total_visited: usize,
    priority_count: usize,
    truncated: bool,
}

impl<H, R> SnapshotWalkBuilder<H, R> {
    #[must_use]
    pub fn new(root_handle: H, budget: WalkBudget) -> Self {
        let mut cur_level = VecDeque::new();
        let mut root_bucket = VecDeque::with_capacity(1);
        root_bucket.push_back(PendingNode {
            handle: root_handle,
            meta: PendingMeta {
                parent_idx: None,
                child_order: 0,
                depth: 0,
            },
        });
        cur_level.push_back(root_bucket);
        Self {
            budget,
            arena: Vec::new(),
            cur_level,
            next_level: VecDeque::new(),
            deferred: VecDeque::new(),
            total_visited: 0,
            priority_count: 0,
            truncated: false,
        }
    }

    fn has_queued(&self) -> bool {
        !self.cur_level.is_empty() || !self.next_level.is_empty() || !self.deferred.is_empty()
    }

    /// Pop the next element handle to inspect, or `None` when traversal is complete or bounded.
    pub fn next_pending(&mut self) -> Option<PendingNode<H>> {
        if !self.has_queued() {
            return None;
        }
        if self.total_visited >= self.budget.max_visits
            || self.priority_count >= self.budget.max_nodes
        {
            self.truncated = true;
            return None;
        }

        if let Some(item) = pop_round_robin(&mut self.cur_level) {
            self.total_visited += 1;
            return Some(item);
        }

        if !self.next_level.is_empty() {
            self.cur_level = std::mem::take(&mut self.next_level);
            if let Some(item) = pop_round_robin(&mut self.cur_level) {
                self.total_visited += 1;
                return Some(item);
            }
        }

        if !self.deferred.is_empty() {
            let fanout = self.budget.primary_fanout.max(1);
            let mut remaining_deferred = VecDeque::new();
            while let Some(mut bucket) = self.deferred.pop_front() {
                let mut wave = VecDeque::new();
                for _ in 0..fanout {
                    if let Some(item) = bucket.pop_front() {
                        wave.push_back(item);
                    } else {
                        break;
                    }
                }
                if !wave.is_empty() {
                    self.cur_level.push_back(wave);
                }
                if !bucket.is_empty() {
                    remaining_deferred.push_back(bucket);
                }
            }
            self.deferred = remaining_deferred;
            if let Some(item) = pop_round_robin(&mut self.cur_level) {
                self.total_visited += 1;
                return Some(item);
            }
        }

        None
    }

    /// Returns true once the walk has hit either the interactive node cap or visit cap.
    #[must_use]
    pub fn is_budget_saturated(&self) -> bool {
        self.total_visited >= self.budget.max_visits || self.priority_count >= self.budget.max_nodes
    }

    /// Mark the snapshot as truncated (e.g. wall-clock deadline reached or children past max depth).
    pub fn mark_truncated(&mut self) {
        self.truncated = true;
    }

    /// Record a visited node and return whether the caller should expand its children.
    pub fn record_node(
        &mut self,
        meta: PendingMeta,
        data: AxNodeData,
        stored_ref: Option<R>,
    ) -> RecordOutcome {
        let tier = if meta.parent_idx.is_none() {
            NodeTier::Root
        } else if is_clipped_sliver(meta.depth, data.bounds, data.focused)
            || is_decorative_container(
                meta.depth,
                &data.role,
                data.title.as_deref(),
                data.label.as_deref(),
                data.value.as_deref(),
                data.focused,
                data.selected,
                &data.actions,
            )
        {
            NodeTier::Decorative
        } else if is_interactive_node(
            &data.role,
            data.title.as_deref(),
            data.label.as_deref(),
            data.value.as_deref(),
            data.focused,
            data.selected,
            &data.actions,
        ) {
            NodeTier::Interactive
        } else {
            NodeTier::Informative
        };

        if matches!(tier, NodeTier::Root | NodeTier::Interactive) {
            self.priority_count += 1;
        }

        let stored_ref = if tier == NodeTier::Decorative {
            None
        } else {
            stored_ref
        };

        let idx = self.arena.len();
        self.arena.push(ArenaEntry {
            parent_idx: meta.parent_idx,
            child_order: meta.child_order,
            tier,
            data: Some(data),
            stored_ref,
        });

        if meta.depth >= self.budget.max_depth {
            return if self.truncated {
                RecordOutcome::Done
            } else {
                RecordOutcome::CheckChildrenForTruncation
            };
        }
        if self.is_budget_saturated() {
            if self.has_queued() {
                self.truncated = true;
                return RecordOutcome::Done;
            }
            return if self.truncated {
                RecordOutcome::Done
            } else {
                RecordOutcome::CheckChildrenForTruncation
            };
        }
        RecordOutcome::Expand(idx)
    }

    /// Enqueue the direct children of `parent_idx` at `child_depth`.
    ///
    /// The first `primary_fanout` children enter the next BFS level; any overflow children are
    /// deferred so a single wide list/sidebar never starves sibling panes.
    pub fn enqueue_children(&mut self, parent_idx: usize, child_depth: usize, children: Vec<H>) {
        self.enqueue_children_from(parent_idx, child_depth, 0, children);
    }

    /// Enqueue a slice of direct children starting at sibling index `start_order` (used by
    /// backends that paginate child handles lazily, such as AT-SPI2 over D-Bus).
    pub fn enqueue_children_from(
        &mut self,
        parent_idx: usize,
        child_depth: usize,
        start_order: usize,
        children: Vec<H>,
    ) {
        if children.is_empty() {
            return;
        }
        let fanout = self.budget.primary_fanout.max(1);
        let mut primary = VecDeque::new();
        let mut overflow = VecDeque::new();
        for (offset, handle) in children.into_iter().enumerate() {
            let pending = PendingNode {
                handle,
                meta: PendingMeta {
                    parent_idx: Some(parent_idx),
                    child_order: start_order + offset,
                    depth: child_depth,
                },
            };
            if offset < fanout {
                primary.push_back(pending);
            } else {
                overflow.push_back(pending);
            }
        }
        if !primary.is_empty() {
            self.next_level.push_back(primary);
        }
        if !overflow.is_empty() {
            self.deferred.push_back(overflow);
        }
    }

    /// Finalize the snapshot: enforce `max_nodes` prioritizing interactive controls, splice
    /// decorative/dropped wrappers, preserve original sibling order, and assign `@e1..@eN` refs.
    #[must_use]
    pub fn finish(self, fallback_root: UiNode) -> WalkOutput<R> {
        self.finish_with_seq(fallback_root, |_| 1)
    }

    /// Finalize the snapshot using `alloc_start(emitted_count)` to choose the starting `@eN`
    /// sequence number so multi-snapshot LRU stores can assign non-overlapping `@eN` ranges.
    #[must_use]
    pub fn finish_with_seq<F>(self, fallback_root: UiNode, alloc_start: F) -> WalkOutput<R>
    where
        F: FnOnce(usize) -> usize,
    {
        self.finish_with_prefix(fallback_root, "@e", alloc_start)
    }

    /// Finalize the snapshot using a custom ref prefix (e.g. `"@e"` for OS AX or `"@b"` for the
    /// Chromium CDP fast lane) and `alloc_start(emitted_count)`.
    #[must_use]
    pub fn finish_with_prefix<F>(
        mut self,
        mut fallback_root: UiNode,
        ref_prefix: &str,
        alloc_start: F,
    ) -> WalkOutput<R>
    where
        F: FnOnce(usize) -> usize,
    {
        let n = self.arena.len();
        if n == 0 || self.budget.max_nodes == 0 {
            let start = alloc_start(1);
            fallback_root.ref_id = format!("{ref_prefix}{start}");
            return WalkOutput {
                root: fallback_root,
                refs: HashMap::new(),
                truncated: self.truncated,
                total_visited: self.total_visited.max(1),
                emitted_nodes: 1,
            };
        }

        let mut children_of: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx, entry) in self.arena.iter().enumerate().skip(1) {
            if let Some(p) = entry.parent_idx {
                children_of[p].push(idx);
            }
        }
        for kids in &mut children_of {
            kids.sort_by_key(|&idx| self.arena[idx].child_order);
        }

        // Pre-pass A: splice redundant same-title non-leaf structural wrappers (e.g. Electron
        // `window "Title" -> group "Title" -> webarea "Title"`) before budget selection so they
        // never consume interactive slots.
        demote_redundant_wrappers(0, None, &mut self.arena, &children_of);

        // Pre-pass B: prune redundant plain leaf `text` children whose text is already rendered
        // in their direct semantic parent's label, freeing budget slots for real controls.
        demote_redundant_child_text(&mut self.arena, &children_of);

        let mut kept = vec![false; n];
        kept[0] = true;
        let mut kept_count = 1usize;
        let mut omitted_non_decorative = false;

        // Pass 1: retain interactive controls first in BFS discovery order (balanced across panes).
        for (idx, entry) in self.arena.iter().enumerate().skip(1) {
            if entry.tier == NodeTier::Interactive {
                if kept_count < self.budget.max_nodes {
                    kept[idx] = true;
                    kept_count += 1;
                } else {
                    omitted_non_decorative = true;
                }
            }
        }

        // Pass 2: fill remaining budget with informative nodes in BFS discovery order.
        for (idx, entry) in self.arena.iter().enumerate().skip(1) {
            if entry.tier == NodeTier::Informative {
                if kept_count < self.budget.max_nodes {
                    kept[idx] = true;
                    kept_count += 1;
                } else {
                    omitted_non_decorative = true;
                }
            }
        }

        let truncated = self.truncated || omitted_non_decorative;

        let start_seq = alloc_start(kept_count);
        let mut refs = HashMap::with_capacity(kept_count);
        let mut seq = start_seq;
        let built = build_subtree(
            0,
            &mut self.arena,
            &children_of,
            &kept,
            ref_prefix,
            &mut refs,
            &mut seq,
        );
        let root = built.into_iter().next().unwrap_or_else(|| {
            fallback_root.ref_id = format!("{ref_prefix}{start_seq}");
            fallback_root
        });
        let emitted_nodes = seq.saturating_sub(start_seq).max(1);

        WalkOutput {
            root,
            refs,
            truncated,
            total_visited: self.total_visited.max(emitted_nodes),
            emitted_nodes,
        }
    }
}

/// Returns `Some(lowercased_text)` when a leaf `text` node renders at most one text string
/// (either empty, or only display name, or only value, or identical name & value).
/// Returns `None` when both display name and a distinct non-empty `value` are rendered, so
/// redundancy pruning never drops a distinct `value`.
fn plain_text_leaf_content(data: &AxNodeData) -> Option<String> {
    let name = rendered_display_name(data.title.as_deref(), data.label.as_deref());
    let val = data
        .value
        .as_deref()
        .map(|s| sanitize_text(s, 120))
        .filter(|s| !s.is_empty());
    match (name, val) {
        (Some(n), Some(v)) if n != v => None,
        (Some(n), _) => Some(n.to_lowercase()),
        (None, Some(v)) => Some(v.to_lowercase()),
        (None, None) => Some(String::new()),
    }
}

fn demote_redundant_wrappers<R>(
    idx: usize,
    ancestor_title: Option<&str>,
    arena: &mut [ArenaEntry<R>],
    children_of: &[Vec<usize>],
) {
    let mut next_ancestor_title: Option<String> = ancestor_title.map(str::to_string);

    if arena[idx].tier != NodeTier::Decorative
        && let Some(data) = arena[idx].data.as_ref()
    {
        let own_title = rendered_display_name(data.title.as_deref(), data.label.as_deref())
            .map(|s| s.to_lowercase());
        let is_redundant = idx > 0
            && has_non_decorative_descendant(idx, arena, children_of)
            && matches!(
                data.role.as_str(),
                "group" | "generic" | "webarea" | "scrollarea" | "splitgroup" | "panel"
            )
            && !data.focused
            && !data.selected
            && data.enabled
            && data.value.is_none()
            && data.actions.iter().all(|a| {
                matches!(
                    a,
                    ElementAction::ShowMenu | ElementAction::Press | ElementAction::Raise
                )
            })
            && own_title.as_deref().is_some()
            && own_title.as_deref() == ancestor_title;

        if is_redundant {
            arena[idx].tier = NodeTier::Decorative;
            arena[idx].stored_ref = None;
        } else {
            // Only carry a title to direct non-decorative descendants; unlabeled non-decorative
            // containers (e.g. `list`/`row`) break ancestor-title inheritance.
            next_ancestor_title = own_title;
        }
    }

    for &child in &children_of[idx] {
        demote_redundant_wrappers(child, next_ancestor_title.as_deref(), arena, children_of);
    }
}

fn is_semantic_label_parent_role(role: &str) -> bool {
    matches!(
        role,
        "button"
            | "link"
            | "heading"
            | "tab"
            | "tabbutton"
            | "menuitem"
            | "checkbox"
            | "radio"
            | "switch"
            | "popup"
            | "combobox"
            | "row"
            | "cell"
            | "treeitem"
            | "listitem"
            | "option"
            | "group"
    )
}

fn collect_direct_non_decorative<R>(
    parent: usize,
    arena: &[ArenaEntry<R>],
    children_of: &[Vec<usize>],
    out: &mut Vec<usize>,
) {
    for &child in &children_of[parent] {
        if arena[child].tier == NodeTier::Decorative {
            collect_direct_non_decorative(child, arena, children_of, out);
        } else {
            out.push(child);
        }
    }
}

fn has_non_decorative_descendant<R>(
    idx: usize,
    arena: &[ArenaEntry<R>],
    children_of: &[Vec<usize>],
) -> bool {
    for &child in &children_of[idx] {
        if arena[child].tier != NodeTier::Decorative
            || has_non_decorative_descendant(child, arena, children_of)
        {
            return true;
        }
    }
    false
}

fn strip_whitespace(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

fn contains_word_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    for (pos, _) in haystack.match_indices(needle) {
        let left_ok = pos == 0
            || !haystack[..pos]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric);
        let end = pos + needle.len();
        let right_ok = end == haystack.len()
            || !haystack[end..]
                .chars()
                .next()
                .is_some_and(char::is_alphanumeric);
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

fn demote_redundant_child_text<R>(arena: &mut [ArenaEntry<R>], children_of: &[Vec<usize>]) {
    let n = arena.len();
    let mut to_demote = Vec::new();

    for p in 0..n {
        if arena[p].tier == NodeTier::Decorative {
            continue;
        }
        let Some(parent_data) = arena[p].data.as_ref() else {
            continue;
        };
        if !is_semantic_label_parent_role(&parent_data.role) {
            continue;
        }
        let Some(parent_label) =
            rendered_display_name(parent_data.title.as_deref(), parent_data.label.as_deref())
                .map(|s| s.to_lowercase())
        else {
            continue;
        };

        let mut direct = Vec::new();
        collect_direct_non_decorative(p, arena, children_of, &mut direct);
        if direct.is_empty() {
            continue;
        }

        let mut text_leaves: Vec<(usize, String)> = Vec::new();
        for &c in &direct {
            let Some(cd) = arena[c].data.as_ref() else {
                continue;
            };
            if cd.role == "text"
                && !cd.focused
                && !cd.selected
                && cd.enabled
                && !has_explicit_input_action(&cd.actions)
                && !has_non_decorative_descendant(c, arena, children_of)
                && let Some(content) = plain_text_leaf_content(cd)
            {
                text_leaves.push((c, content));
            }
        }
        if text_leaves.is_empty() {
            continue;
        }

        let non_empty: Vec<&str> = text_leaves
            .iter()
            .map(|(_, t)| t.as_str())
            .filter(|t| !t.is_empty())
            .collect();
        let concat_spaced = non_empty.join(" ");
        let concat_compact = strip_whitespace(&concat_spaced);
        let parent_compact = strip_whitespace(&parent_label);

        let all_match_via_concat = !concat_compact.is_empty()
            && (concat_compact == parent_compact
                || (concat_compact.chars().count() >= 4
                    && (contains_word_bounded(&parent_label, &concat_spaced)
                        || (parent_compact.contains(&concat_compact)
                            && concat_compact.chars().count() * 2
                                >= parent_compact.chars().count()))));

        if all_match_via_concat {
            for (c, _) in text_leaves {
                to_demote.push(c);
            }
        } else {
            for (c, t) in text_leaves {
                if t.is_empty()
                    || t == parent_label
                    || (t.chars().count() >= 3 && contains_word_bounded(&parent_label, &t))
                {
                    to_demote.push(c);
                }
            }
        }
    }

    for idx in to_demote {
        arena[idx].tier = NodeTier::Decorative;
        arena[idx].stored_ref = None;
    }
}

fn pop_round_robin<T>(buckets: &mut VecDeque<VecDeque<T>>) -> Option<T> {
    while let Some(mut bucket) = buckets.pop_front() {
        if let Some(item) = bucket.pop_front() {
            if !bucket.is_empty() {
                buckets.push_back(bucket);
            }
            return Some(item);
        }
    }
    None
}

fn build_subtree<R>(
    idx: usize,
    arena: &mut [ArenaEntry<R>],
    children_of: &[Vec<usize>],
    kept: &[bool],
    ref_prefix: &str,
    refs: &mut HashMap<String, R>,
    seq: &mut usize,
) -> Vec<UiNode> {
    if kept[idx] {
        let Some(data) = arena[idx].data.take() else {
            return Vec::new();
        };
        let ref_id = format!("{ref_prefix}{}", *seq);
        *seq += 1;
        if let Some(stored) = arena[idx].stored_ref.take() {
            refs.insert(ref_id.clone(), stored);
        }
        let mut children = Vec::new();
        for &child_idx in &children_of[idx] {
            children.extend(build_subtree(
                child_idx,
                arena,
                children_of,
                kept,
                ref_prefix,
                refs,
                seq,
            ));
        }
        vec![UiNode {
            ref_id,
            role: data.role,
            subrole: data.subrole,
            title: data.title,
            label: data.label,
            value: data.value,
            bounds: data.bounds,
            enabled: data.enabled,
            focused: data.focused,
            selected: data.selected,
            actions: data.actions,
            children,
        }]
    } else {
        let mut lifted = Vec::new();
        for &child_idx in &children_of[idx] {
            lifted.extend(build_subtree(
                child_idx,
                arena,
                children_of,
                kept,
                ref_prefix,
                refs,
                seq,
            ));
        }
        lifted
    }
}

/// Returns `true` for labeled wrapper roles whose display label may be inherited by a direct
/// unlabeled primary interactive child (e.g. `<div aria-label="Copy ..."><button><svg/></button></div>`).
#[must_use]
pub fn is_label_inheriting_wrapper_role(role: &str) -> bool {
    matches!(
        role,
        "group" | "generic" | "row" | "cell" | "listitem" | "panel"
    )
}

/// Search a snapshot's UI tree by case-insensitive substring across title, label, value, and role.
///
/// Direct unlabeled primary interactive children (such as an icon-only `<button>` inside a
/// labeled `<group aria-label="Copy ...">`) inherit their immediate wrapper parent's label for
/// query matching so `find(query: "Copy", role: "button")` resolves the actual clickable control.
#[must_use]
pub fn find_in_snapshot(
    snapshot: &Snapshot,
    query: &str,
    role_filter: Option<&str>,
    limit: usize,
) -> Vec<FindMatch> {
    let q = query.trim().to_ascii_lowercase();
    let role_q = role_filter
        .map(|r| r.trim().to_ascii_lowercase())
        .filter(|r| !r.is_empty());
    let mut matches = Vec::new();
    let mut path = Vec::new();
    visit_find(
        &snapshot.root,
        &q,
        role_q.as_deref(),
        None,
        limit,
        &mut path,
        &mut matches,
    );
    matches
}

fn visit_find(
    node: &UiNode,
    query: &str,
    role_filter: Option<&str>,
    inherited_wrapper_label: Option<&str>,
    limit: usize,
    path: &mut Vec<String>,
    out: &mut Vec<FindMatch>,
) {
    if out.len() >= limit {
        return;
    }
    let role_matches = role_filter.is_none_or(|rf| node.role.to_ascii_lowercase().contains(rf));
    let has_own_text = node.title.as_deref().is_some_and(|s| !s.trim().is_empty())
        || node.label.as_deref().is_some_and(|s| !s.trim().is_empty())
        || node.value.as_deref().is_some_and(|s| !s.is_empty());
    let inherited_match = !has_own_text
        && is_primary_interactive_role(&node.role)
        && inherited_wrapper_label.is_some_and(|lbl| lbl.contains(query));
    let text_matches = query.is_empty()
        || node
            .title
            .as_deref()
            .is_some_and(|t| t.to_ascii_lowercase().contains(query))
        || node
            .label
            .as_deref()
            .is_some_and(|l| l.to_ascii_lowercase().contains(query))
        || node
            .value
            .as_deref()
            .is_some_and(|v| v.to_ascii_lowercase().contains(query))
        || node.role.to_ascii_lowercase().contains(query)
        || inherited_match;

    if role_matches && text_matches {
        out.push(FindMatch {
            ref_id: node.ref_id.clone(),
            role: node.role.clone(),
            title: node.title.clone(),
            label: node.label.clone(),
            value: node.value.clone(),
            bounds: node.bounds,
            actions: node.actions.clone(),
            path: path.clone(),
        });
    }

    let own_display = rendered_display_name(node.title.as_deref(), node.label.as_deref());
    let next_inherited = if is_label_inheriting_wrapper_role(&node.role) {
        if let Some(d) = own_display.as_deref() {
            Some(d.to_ascii_lowercase())
        } else {
            inherited_wrapper_label.map(str::to_string)
        }
    } else {
        None
    };

    let label = own_display
        .map(|s| format!("{}:{s}", node.role))
        .unwrap_or_else(|| node.role.clone());
    path.push(label);
    for child in &node.children {
        visit_find(
            child,
            query,
            role_filter,
            next_inherited.as_deref(),
            limit,
            path,
            out,
        );
        if out.len() >= limit {
            break;
        }
    }
    path.pop();
}

const MAX_DIFF_REMOVED_ITEMS: usize = 40;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DiffNodeKey {
    parent_path: String,
    role: String,
    display_name: String,
    ordinal: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DiffNodeState {
    value: Option<String>,
    enabled: bool,
    focused: bool,
    selected: bool,
}

fn collect_diff_entries(
    node: &UiNode,
    path: &mut Vec<String>,
    seen_counts: &mut HashMap<(String, String, String), usize>,
    out: &mut Vec<(DiffNodeKey, DiffNodeState, SnapshotDiffNode)>,
) {
    let display_name =
        rendered_display_name(node.title.as_deref(), node.label.as_deref()).unwrap_or_default();
    let compact_path: Vec<String> = path
        .iter()
        .filter(|seg| !seg.starts_with("window:") && seg.as_str() != "window")
        .cloned()
        .collect();
    let parent_path = compact_path.join(" > ");
    let base_key = (parent_path.clone(), node.role.clone(), display_name.clone());
    let ordinal = {
        let entry = seen_counts.entry(base_key).or_insert(0);
        let cur = *entry;
        *entry += 1;
        cur
    };
    let key = DiffNodeKey {
        parent_path,
        role: node.role.clone(),
        display_name: display_name.clone(),
        ordinal,
    };
    let state = DiffNodeState {
        value: node.value.clone(),
        enabled: node.enabled,
        focused: node.focused,
        selected: node.selected,
    };
    let diff_node = SnapshotDiffNode {
        ref_id: node.ref_id.clone(),
        role: node.role.clone(),
        subrole: node.subrole.clone(),
        title: node.title.clone(),
        label: node.label.clone(),
        value: node.value.clone(),
        enabled: node.enabled,
        focused: node.focused,
        selected: node.selected,
        actions: node.actions.clone(),
        path: compact_path,
    };
    out.push((key, state, diff_node));

    let seg = if display_name.is_empty() {
        node.role.clone()
    } else {
        format!("{}:{display_name}", node.role)
    };
    path.push(seg);
    for child in &node.children {
        collect_diff_entries(child, path, seen_counts, out);
    }
    path.pop();
}

/// Compute a compact structural delta between an optional previous snapshot and a new snapshot.
#[must_use]
pub fn compute_snapshot_diff(prev: Option<&Snapshot>, next: &Snapshot) -> SnapshotDiff {
    compute_snapshot_diff_with_aliases(prev, next).0
}

/// Compute a compact structural delta between an optional previous snapshot and a new snapshot,
/// also returning `(prev_ref_id, next_ref_id)` pairs for every unchanged node so the engine can
/// carry forward unchanged `@eN` ref IDs into the new snapshot's `SnapshotRefLru` slot.
#[must_use]
fn ref_namespace(ref_id: &str) -> &str {
    let bare = ref_id.split_once(':').map_or(ref_id, |(_, s)| s);
    let end = bare
        .find(|c: char| c.is_ascii_digit())
        .unwrap_or(bare.len());
    &bare[..end]
}

pub fn compute_snapshot_diff_with_aliases(
    prev: Option<&Snapshot>,
    next: &Snapshot,
) -> (SnapshotDiff, Vec<(String, String)>) {
    let same_target = prev.is_some_and(|p| {
        p.app.canonical_key() == next.app.canonical_key()
            && (p.window_id.is_none() || next.window_id.is_none() || p.window_id == next.window_id)
            && ref_namespace(&p.root.ref_id) == ref_namespace(&next.root.ref_id)
    });
    let base = prev.filter(|_| same_target);

    let mut next_entries = Vec::new();
    let mut next_path = Vec::new();
    let mut next_counts = HashMap::new();
    collect_diff_entries(
        &next.root,
        &mut next_path,
        &mut next_counts,
        &mut next_entries,
    );

    let mut prev_map: HashMap<DiffNodeKey, (DiffNodeState, String, String)> = HashMap::new();
    let mut prev_order: Vec<DiffNodeKey> = Vec::new();
    if let Some(p) = base {
        let mut prev_entries = Vec::new();
        let mut prev_path = Vec::new();
        let mut prev_counts = HashMap::new();
        collect_diff_entries(&p.root, &mut prev_path, &mut prev_counts, &mut prev_entries);
        for (key, state, node) in prev_entries {
            let summary = if key.display_name.is_empty() {
                if let Some(val) = &node.value {
                    format!("{} {:?}", key.role, sanitize_text(val, 40))
                } else {
                    key.role.clone()
                }
            } else {
                format!("{} {:?}", key.role, sanitize_text(&key.display_name, 48))
            };
            prev_order.push(key.clone());
            prev_map.insert(key, (state, summary, node.ref_id));
        }
    }

    let mut added = Vec::new();
    let mut changed = Vec::new();
    let mut unchanged_aliases = Vec::new();
    let mut unchanged_count = 0usize;
    let mut seen_in_next = std::collections::HashSet::with_capacity(next_entries.len());

    for (key, state, diff_node) in next_entries {
        seen_in_next.insert(key.clone());
        match prev_map.get(&key) {
            Some((prev_state, _, prev_ref_id)) => {
                if *prev_state == state {
                    unchanged_count += 1;
                    if *prev_ref_id != diff_node.ref_id {
                        unchanged_aliases.push((prev_ref_id.clone(), diff_node.ref_id));
                    }
                } else {
                    changed.push(diff_node);
                }
            }
            None => added.push(diff_node),
        }
    }

    let mut removed = Vec::new();
    let mut extra_removed = 0usize;
    for key in prev_order {
        if !seen_in_next.contains(&key)
            && let Some((_, summary, _)) = prev_map.get(&key)
        {
            if removed.len() < MAX_DIFF_REMOVED_ITEMS {
                removed.push(summary.clone());
            } else {
                extra_removed += 1;
            }
        }
    }
    if extra_removed > 0 {
        removed.push(format!("... (+{extra_removed} more removed)"));
    }

    let diff = SnapshotDiff {
        snapshot_id: next.snapshot_id.clone(),
        base_snapshot_id: base.map(|p| p.snapshot_id.clone()),
        app: next.app.clone(),
        window_id: next.window_id,
        window_title: next.window_title.clone(),
        title_changed: base.is_some_and(|p| p.window_title != next.window_title),
        truncated: next.truncated,
        total_nodes: next.total_nodes,
        emitted_nodes: next.emitted_nodes,
        unchanged_count,
        added,
        changed,
        removed,
    };
    (diff, unchanged_aliases)
}

/// Rewrite `UiNode.ref_id` values in `snapshot` according to `new_to_old` so carried-forward
/// unchanged ref IDs persist into subsequent `PostAction::Diff` baselines.
pub fn rewrite_snapshot_refs(snapshot: &mut Snapshot, new_to_old: &HashMap<String, String>) {
    fn visit(node: &mut UiNode, map: &HashMap<String, String>) {
        if let Some(old_ref) = map.get(&node.ref_id) {
            node.ref_id = old_ref.clone();
        }
        for child in &mut node.children {
            visit(child, map);
        }
    }
    if !new_to_old.is_empty() {
        visit(&mut snapshot.root, new_to_old);
    }
}

/// Fast deterministic FNV-1a structural fingerprint of a snapshot (ignoring transient `@eN` ref IDs
/// and `elapsed_ms`), used by `WaitCondition::Settled` to detect UI quietness.
#[must_use]
pub fn snapshot_structural_fingerprint(snapshot: &Snapshot) -> u64 {
    fn mix(h: &mut u64, bytes: &[u8]) {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
        *h ^= 0xff;
        *h = h.wrapping_mul(0x0100_0000_01b3);
    }
    fn walk(node: &UiNode, h: &mut u64) {
        mix(h, node.role.as_bytes());
        if let Some(t) = &node.title {
            mix(h, t.as_bytes());
        }
        if let Some(l) = &node.label {
            mix(h, l.as_bytes());
        }
        if let Some(v) = &node.value {
            mix(h, v.as_bytes());
        }
        let flags =
            u8::from(node.enabled) | (u8::from(node.focused) << 1) | (u8::from(node.selected) << 2);
        mix(h, &[flags]);
        mix(h, &(node.children.len() as u32).to_le_bytes());
        for c in &node.children {
            walk(c, h);
        }
    }

    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    if let Some(title) = &snapshot.window_title {
        mix(&mut h, title.as_bytes());
    }
    walk(&snapshot.root, &mut h);
    h
}

/// Minimum width/height (in display points) for a Set-of-Marks target box.
const MIN_ANNOTATE_DIM: f64 = 4.0;
/// IoU threshold above which two overlapping candidate boxes are treated as duplicates.
const DUPLICATE_IOU_THRESHOLD: f64 = 0.80;
/// Spatial grid resolution (3 columns x 3 rows) used for pane-balanced capping.
const SPATIAL_GRID_COLS: usize = 3;
const SPATIAL_GRID_ROWS: usize = 3;

#[derive(Debug, Clone)]
struct AnnotateCandidate {
    ref_id: String,
    bounds: Rect,
    tier: u8,
    preorder_idx: usize,
    depth: usize,
}

/// Collect bounded, deduplicated interactive elements from a snapshot for Set-of-Marks annotation.
///
/// Filters out decorative wrappers, static text nodes that merely inherit Chromium `AXShowMenu` /
/// `AXPress`, off-screen elements, and overlapping container boxes. When more eligible controls
/// exist than `max_boxes`, selects round-robin across a 3x3 spatial grid so left, center, and
/// right panes all receive coverage, returning boxes in deterministic pre-order (`@eN`).
#[must_use]
pub fn collect_annotate_boxes(snapshot: &Snapshot, max_boxes: usize) -> Vec<AnnotateBox> {
    if max_boxes == 0 {
        return Vec::new();
    }

    let window_bounds = snapshot
        .window_bounds
        .or(snapshot.root.bounds)
        .filter(|b| is_finite_non_empty(*b));

    let mut candidates = Vec::new();
    let mut seq = 0usize;
    gather_annotate_candidates(&snapshot.root, 0, window_bounds, &mut seq, &mut candidates);

    let deduped = deduplicate_annotate_candidates(candidates);
    let selected = if deduped.len() <= max_boxes {
        deduped
    } else {
        select_spatially_balanced(deduped, window_bounds, max_boxes)
    };

    let mut ordered = selected;
    ordered.sort_by_key(|c| c.preorder_idx);
    ordered
        .into_iter()
        .map(|c| AnnotateBox {
            ref_id: c.ref_id,
            bounds: c.bounds,
        })
        .collect()
}

/// Returns `(has_eligible_descendant, has_text_descendant)`.
fn gather_annotate_candidates(
    node: &UiNode,
    depth: usize,
    window_bounds: Option<Rect>,
    seq: &mut usize,
    out: &mut Vec<AnnotateCandidate>,
) -> (bool, bool) {
    let preorder_idx = *seq;
    *seq += 1;

    let mut has_eligible_descendant = false;
    let mut has_text_descendant = false;
    for child in &node.children {
        let (child_eligible, child_text) =
            gather_annotate_candidates(child, depth + 1, window_bounds, seq, out);
        has_eligible_descendant |= child_eligible;
        has_text_descendant |= child_text;
    }

    let self_has_text = has_non_empty_text(node);
    let mut self_eligible = false;

    if let Some(bounds) = node.bounds
        && is_valid_annotate_rect(bounds)
        && window_bounds.is_none_or(|wb| rects_intersect(bounds, wb))
        && let Some(tier) = classify_annotate_tier(
            node,
            bounds,
            window_bounds,
            has_eligible_descendant,
            self_has_text || has_text_descendant,
        )
    {
        out.push(AnnotateCandidate {
            ref_id: node.ref_id.clone(),
            bounds,
            tier,
            preorder_idx,
            depth,
        });
        self_eligible = true;
    }

    (
        has_eligible_descendant || self_eligible,
        has_text_descendant || self_has_text,
    )
}

fn classify_annotate_tier(
    node: &UiNode,
    bounds: Rect,
    window_bounds: Option<Rect>,
    has_eligible_descendant: bool,
    has_label_or_text: bool,
) -> Option<u8> {
    let role = node.role.as_str();
    let is_text_input = matches!(
        role,
        "textfield" | "textfield:secure" | "textarea" | "searchfield"
    );

    if is_primary_interactive_role(role) {
        if !is_text_input
            && has_eligible_descendant
            && window_bounds.is_some_and(|wb| rect_area(bounds) >= 0.75 * rect_area(wb))
        {
            return None;
        }
        return Some(0);
    }

    // Never annotate static text/headings (Chromium attaches generic ShowMenu/Press/Focus to them),
    // except explicitly editable text nodes exposing SetValue.
    if matches!(role, "text" | "heading") {
        return node.actions.contains(&ElementAction::SetValue).then_some(0);
    }

    // List/table/tree rows/items are annotatable when clickable/selected and labeled.
    // Rows that wrap a full-size inner button are deduplicated geometrically later, while rows
    // with small inline controls (e.g. a trailing archive/delete button or disclosure arrow)
    // remain individually clickable.
    if matches!(role, "row" | "cell" | "treeitem" | "listitem" | "option") {
        let clickable = node.selected
            || node.actions.iter().any(|a| {
                matches!(
                    a,
                    ElementAction::Press
                        | ElementAction::Confirm
                        | ElementAction::Focus
                        | ElementAction::SetValue
                )
            });
        let too_large = window_bounds.is_some_and(|wb| rect_area(bounds) >= 0.50 * rect_area(wb));
        if clickable && has_label_or_text && !too_large {
            return Some(1);
        }
        return None;
    }

    // Explicitly labeled leaf clickable `group` / `image` controls (e.g. custom Electron tiles),
    // excluding ShowMenu/Raise-only containers and large backdrop panes.
    if matches!(role, "group" | "image") {
        let explicit_press = node.actions.iter().any(|a| {
            matches!(
                a,
                ElementAction::Press | ElementAction::Confirm | ElementAction::SetValue
            )
        });
        let too_large = window_bounds.is_some_and(|wb| rect_area(bounds) >= 0.50 * rect_area(wb));
        if explicit_press && !has_eligible_descendant && has_non_empty_text(node) && !too_large {
            return Some(1);
        }
        return None;
    }

    // Never annotate remaining structural containers (`window`, `webarea`, `scrollarea`, etc.).
    if is_structural_container_role(role) {
        return None;
    }

    // Any other custom non-structural role with explicit input actions.
    if has_explicit_input_action(&node.actions) {
        return Some(0);
    }

    let explicit_press = node
        .actions
        .iter()
        .any(|a| matches!(a, ElementAction::Press | ElementAction::Confirm));
    if explicit_press && !has_eligible_descendant && has_label_or_text {
        return Some(1);
    }

    None
}

fn deduplicate_annotate_candidates(
    mut candidates: Vec<AnnotateCandidate>,
) -> Vec<AnnotateCandidate> {
    // Prefer higher-priority tier, deeper (more specific) control, smaller area, then tree order.
    candidates.sort_by(|a, b| {
        a.tier
            .cmp(&b.tier)
            .then_with(|| b.depth.cmp(&a.depth))
            .then_with(|| {
                rect_area(a.bounds)
                    .partial_cmp(&rect_area(b.bounds))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| a.preorder_idx.cmp(&b.preorder_idx))
    });

    let mut kept: Vec<AnnotateCandidate> = Vec::with_capacity(candidates.len());
    for cand in candidates {
        let redundant = kept.iter().any(|existing| {
            if rect_iou(cand.bounds, existing.bounds) >= DUPLICATE_IOU_THRESHOLD {
                return true;
            }
            // Drop an enclosing wrapper box when an already-kept more specific control fills >= 70%
            // of its area (while keeping e.g. a large textarea that has a small button inside it).
            if cand.tier >= existing.tier
                && covers_with_tolerance(cand.bounds, existing.bounds, 2.0)
                && rect_area(existing.bounds) >= 0.70 * rect_area(cand.bounds)
            {
                return true;
            }
            false
        });
        if !redundant {
            kept.push(cand);
        }
    }
    kept
}

fn select_spatially_balanced(
    candidates: Vec<AnnotateCandidate>,
    window_bounds: Option<Rect>,
    max_boxes: usize,
) -> Vec<AnnotateCandidate> {
    let env = window_bounds.unwrap_or_else(|| union_rect(&candidates));
    let bucket_count = SPATIAL_GRID_COLS * SPATIAL_GRID_ROWS;
    let mut grid: Vec<Vec<AnnotateCandidate>> = vec![Vec::new(); bucket_count];

    for cand in candidates {
        let center = cand.bounds.center();
        let nx = if env.width > 0.0 {
            ((center.x - env.x) / env.width).clamp(0.0, 0.999_999)
        } else {
            0.0
        };
        let ny = if env.height > 0.0 {
            ((center.y - env.y) / env.height).clamp(0.0, 0.999_999)
        } else {
            0.0
        };
        let col = (nx * SPATIAL_GRID_COLS as f64) as usize;
        let row = (ny * SPATIAL_GRID_ROWS as f64) as usize;
        let idx =
            row.min(SPATIAL_GRID_ROWS - 1) * SPATIAL_GRID_COLS + col.min(SPATIAL_GRID_COLS - 1);
        grid[idx].push(cand);
    }

    let mut queues: VecDeque<VecDeque<AnnotateCandidate>> = VecDeque::new();
    for mut cell in grid {
        if cell.is_empty() {
            continue;
        }
        cell.sort_by_key(|c| (c.tier, c.preorder_idx));
        queues.push_back(cell.into());
    }

    let mut selected = Vec::with_capacity(max_boxes);
    while selected.len() < max_boxes {
        let Some(cand) = pop_round_robin(&mut queues) else {
            break;
        };
        selected.push(cand);
    }
    selected
}

fn has_non_empty_text(node: &UiNode) -> bool {
    node.title.as_deref().is_some_and(|s| !s.trim().is_empty())
        || node.label.as_deref().is_some_and(|s| !s.trim().is_empty())
        || node.value.as_deref().is_some_and(|s| !s.trim().is_empty())
}

fn is_finite_non_empty(r: Rect) -> bool {
    r.x.is_finite()
        && r.y.is_finite()
        && r.width.is_finite()
        && r.height.is_finite()
        && r.width > 0.0
        && r.height > 0.0
}

fn is_valid_annotate_rect(r: Rect) -> bool {
    is_finite_non_empty(r) && r.width >= MIN_ANNOTATE_DIM && r.height >= MIN_ANNOTATE_DIM
}

fn rect_area(r: Rect) -> f64 {
    r.width.max(0.0) * r.height.max(0.0)
}

fn rects_intersect(a: Rect, b: Rect) -> bool {
    a.x < b.x + b.width && a.x + a.width > b.x && a.y < b.y + b.height && a.y + a.height > b.y
}

fn covers_with_tolerance(outer: Rect, inner: Rect, tol: f64) -> bool {
    outer.x - tol <= inner.x
        && outer.y - tol <= inner.y
        && outer.x + outer.width + tol >= inner.x + inner.width
        && outer.y + outer.height + tol >= inner.y + inner.height
}

fn rect_iou(a: Rect, b: Rect) -> f64 {
    let ix0 = a.x.max(b.x);
    let iy0 = a.y.max(b.y);
    let ix1 = (a.x + a.width).min(b.x + b.width);
    let iy1 = (a.y + a.height).min(b.y + b.height);
    let iw = (ix1 - ix0).max(0.0);
    let ih = (iy1 - iy0).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let union = rect_area(a) + rect_area(b) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

fn union_rect(candidates: &[AnnotateCandidate]) -> Rect {
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for c in candidates {
        min_x = min_x.min(c.bounds.x);
        min_y = min_y.min(c.bounds.y);
        max_x = max_x.max(c.bounds.x + c.bounds.width);
        max_y = max_y.max(c.bounds.y + c.bounds.height);
    }
    if !min_x.is_finite() {
        return Rect {
            x: 0.0,
            y: 0.0,
            width: 1.0,
            height: 1.0,
        };
    }
    Rect {
        x: min_x,
        y: min_y,
        width: (max_x - min_x).max(1.0),
        height: (max_y - min_y).max(1.0),
    }
}

#[cfg(test)]
mod tests {
    use desktop_proto::AppInfo;

    use super::*;

    #[derive(Clone)]
    struct FakeAxNode {
        id: usize,
        data: AxNodeData,
        children: Vec<FakeAxNode>,
    }

    fn make_ax(
        role: &str,
        title: Option<&str>,
        bounds: Option<Rect>,
        actions: Vec<ElementAction>,
    ) -> AxNodeData {
        AxNodeData {
            role: role.into(),
            subrole: None,
            title: title.map(str::to_string),
            label: None,
            value: None,
            bounds,
            enabled: true,
            focused: false,
            selected: false,
            actions,
        }
    }

    fn walk_fake_tree(root: FakeAxNode, budget: WalkBudget) -> WalkOutput<usize> {
        let mut builder = SnapshotWalkBuilder::new(root, budget);
        while let Some(pending) = builder.next_pending() {
            let (node, meta) = pending.into_parts();
            let depth = meta.depth();
            let FakeAxNode { id, data, children } = node;
            match builder.record_node(meta, data, Some(id)) {
                RecordOutcome::Expand(idx) => {
                    builder.enqueue_children(idx, depth + 1, children);
                }
                RecordOutcome::CheckChildrenForTruncation => {
                    if !children.is_empty() {
                        builder.mark_truncated();
                    }
                }
                RecordOutcome::Done => {}
            }
        }
        builder.finish(UiNode {
            ref_id: "@e1".into(),
            role: "window".into(),
            subrole: None,
            title: None,
            label: None,
            value: None,
            bounds: None,
            enabled: true,
            focused: false,
            selected: false,
            actions: vec![],
            children: vec![],
        })
    }

    fn rect(x: f64, y: f64, width: f64, height: f64) -> Rect {
        Rect {
            x,
            y,
            width,
            height,
        }
    }

    fn build_dense_electron_tree() -> FakeAxNode {
        let mut next_id = 1usize;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // Left sidebar: 50 rows x (wrapper div -> inner div -> static text + timestamp text) = 200+ non-interactive nodes
        // with Chromium's generic ShowMenu/Press actions on wrappers and static text.
        let mut sidebar_rows = Vec::new();
        for i in 0..50 {
            let y = 60.0 + (i as f64) * 16.0;
            let text_node = FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "text",
                    Some(&format!("Thread {i}")),
                    Some(rect(16.0, y, 180.0, 14.0)),
                    vec![ElementAction::ShowMenu, ElementAction::Press],
                ),
                children: vec![],
            };
            let ts_node = FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "text",
                    Some("2m"),
                    Some(rect(200.0, y, 40.0, 14.0)),
                    vec![ElementAction::ShowMenu],
                ),
                children: vec![],
            };
            let inner_div = FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "group",
                    None,
                    Some(rect(12.0, y, 240.0, 16.0)),
                    vec![ElementAction::ShowMenu, ElementAction::Press],
                ),
                children: vec![text_node, ts_node],
            };
            let outer_div = FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "group",
                    None,
                    Some(rect(8.0, y, 250.0, 16.0)),
                    vec![ElementAction::ShowMenu],
                ),
                children: vec![inner_div],
            };
            sidebar_rows.push(outer_div);
        }

        let sidebar_btn = FakeAxNode {
            id: alloc(),
            data: make_ax(
                "button",
                Some("New Thread"),
                Some(rect(12.0, 20.0, 120.0, 28.0)),
                vec![ElementAction::Press, ElementAction::ShowMenu],
            ),
            children: vec![],
        };
        let mut sidebar_children = vec![sidebar_btn];
        sidebar_children.extend(sidebar_rows);

        let left_sidebar = FakeAxNode {
            id: alloc(),
            data: make_ax(
                "group",
                None,
                Some(rect(0.0, 0.0, 280.0, 900.0)),
                vec![ElementAction::ShowMenu],
            ),
            children: sidebar_children,
        };

        // Center chat pane with nested wrappers around interactive controls.
        let center_pane = FakeAxNode {
            id: alloc(),
            data: make_ax(
                "group",
                None,
                Some(rect(280.0, 0.0, 840.0, 900.0)),
                vec![ElementAction::ShowMenu],
            ),
            children: vec![
                FakeAxNode {
                    id: alloc(),
                    data: make_ax(
                        "group",
                        None,
                        Some(rect(290.0, 10.0, 820.0, 40.0)),
                        vec![ElementAction::ShowMenu],
                    ),
                    children: vec![
                        FakeAxNode {
                            id: alloc(),
                            data: make_ax(
                                "popup",
                                Some("Model Selector"),
                                Some(rect(300.0, 16.0, 180.0, 28.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![],
                        },
                        FakeAxNode {
                            id: alloc(),
                            data: make_ax(
                                "checkbox",
                                Some("Auto-approve"),
                                Some(rect(500.0, 16.0, 120.0, 28.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![],
                        },
                    ],
                },
                FakeAxNode {
                    id: alloc(),
                    data: make_ax(
                        "group",
                        None,
                        Some(rect(290.0, 740.0, 820.0, 140.0)),
                        vec![ElementAction::ShowMenu],
                    ),
                    children: vec![
                        FakeAxNode {
                            id: alloc(),
                            data: make_ax(
                                "textarea",
                                Some("Message composer"),
                                Some(rect(300.0, 750.0, 700.0, 120.0)),
                                vec![ElementAction::SetValue],
                            ),
                            children: vec![],
                        },
                        FakeAxNode {
                            id: alloc(),
                            data: make_ax(
                                "button",
                                Some("Send"),
                                Some(rect(1010.0, 830.0, 80.0, 32.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![],
                        },
                    ],
                },
            ],
        };

        // Right sidebar with tabs and action buttons.
        let right_pane = FakeAxNode {
            id: alloc(),
            data: make_ax(
                "group",
                None,
                Some(rect(1120.0, 0.0, 320.0, 900.0)),
                vec![ElementAction::ShowMenu],
            ),
            children: vec![
                FakeAxNode {
                    id: alloc(),
                    data: make_ax(
                        "tabgroup",
                        Some("Inspector Tabs"),
                        Some(rect(1130.0, 12.0, 300.0, 32.0)),
                        vec![ElementAction::ShowMenu],
                    ),
                    children: vec![
                        FakeAxNode {
                            id: alloc(),
                            data: make_ax(
                                "tab",
                                Some("Diff"),
                                Some(rect(1135.0, 14.0, 90.0, 28.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![],
                        },
                        FakeAxNode {
                            id: alloc(),
                            data: make_ax(
                                "tab",
                                Some("Files"),
                                Some(rect(1235.0, 14.0, 90.0, 28.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![],
                        },
                    ],
                },
                FakeAxNode {
                    id: alloc(),
                    data: make_ax(
                        "button",
                        Some("Commit Changes"),
                        Some(rect(1140.0, 820.0, 260.0, 36.0)),
                        vec![ElementAction::Press],
                    ),
                    children: vec![],
                },
            ],
        };

        FakeAxNode {
            id: alloc(),
            data: make_ax(
                "window",
                Some("T3 Code"),
                Some(rect(0.0, 0.0, 1440.0, 900.0)),
                vec![ElementAction::Raise, ElementAction::ShowMenu],
            ),
            children: vec![FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "webarea",
                    Some("T3 Code"),
                    Some(rect(0.0, 0.0, 1440.0, 900.0)),
                    vec![ElementAction::ShowMenu],
                ),
                children: vec![left_sidebar, center_pane, right_pane],
            }],
        }
    }

    fn collect_titles(node: &UiNode, out: &mut Vec<(String, String, String)>) {
        out.push((
            node.ref_id.clone(),
            node.role.clone(),
            node.title.clone().unwrap_or_default(),
        ));
        for c in &node.children {
            collect_titles(c, out);
        }
    }

    fn make_snapshot_from_walk(out: WalkOutput<usize>) -> Snapshot {
        Snapshot {
            snapshot_id: "s1".into(),
            app: AppInfo {
                name: "T3 Code".into(),
                bundle_id: Some("com.example.t3".into()),
                pid: Some(123),
                path: None,
                running: true,
            },
            window_id: Some(1),
            window_title: Some("T3 Code".into()),
            window_bounds: Some(rect(0.0, 0.0, 1440.0, 900.0)),
            truncated: out.truncated,
            total_nodes: out.total_visited,
            emitted_nodes: out.emitted_nodes,
            elapsed_ms: 1,
            root: out.root,
        }
    }

    #[test]
    fn dense_sidebar_does_not_starve_center_and_right_panes_in_snapshot_or_som() {
        let tree = build_dense_electron_tree();
        // Even with a tight budget (60 nodes, much smaller than the 150+ sidebar wrapper/text nodes),
        // BFS + decorative flattening + interactive prioritization must discover all panes.
        let out = walk_fake_tree(tree, WalkBudget::new(24, 60));
        assert!(out.emitted_nodes <= 60);
        assert_eq!(out.refs.len(), out.emitted_nodes);
        assert_eq!(out.root.ref_id, "@e1");

        let mut visited = Vec::new();
        collect_titles(&out.root, &mut visited);

        // Verify anonymous decorative wrapper groups were spliced away.
        assert!(
            !visited
                .iter()
                .any(|(_, role, title)| role == "group" && title.is_empty()),
            "anonymous wrapper groups should be flattened: {visited:?}"
        );

        // Verify deterministic sequential pre-order @e1..@eN numbering.
        for (i, (ref_id, _, _)) in visited.iter().enumerate() {
            assert_eq!(ref_id, &format!("@e{}", i + 1));
        }

        // Verify interactive controls from left, center, and right panes are all present.
        for expected in [
            "New Thread",
            "Model Selector",
            "Auto-approve",
            "Message composer",
            "Send",
            "Diff",
            "Files",
            "Commit Changes",
        ] {
            assert!(
                visited.iter().any(|(_, _, t)| t == expected),
                "missing control {expected:?} in snapshot"
            );
        }

        // Verify Set-of-Marks annotation covers all 8 interactive controls across all 3 panes
        // and skips static text, window, webarea, and tabgroup containers!
        let snap = make_snapshot_from_walk(out);
        let boxes = collect_annotate_boxes(&snap, 80);
        let annotated_titles: Vec<String> = boxes
            .iter()
            .filter_map(|b| {
                visited
                    .iter()
                    .find(|(r, _, _)| r == &b.ref_id)
                    .map(|(_, _, t)| t.clone())
            })
            .collect();

        for expected in [
            "New Thread",
            "Model Selector",
            "Auto-approve",
            "Message composer",
            "Send",
            "Diff",
            "Files",
            "Commit Changes",
        ] {
            assert!(
                annotated_titles.iter().any(|t| t == expected),
                "missing SoM box for {expected:?}: {annotated_titles:?}"
            );
        }
        assert_eq!(
            annotated_titles.len(),
            8,
            "should annotate only the 8 interactive controls, not static text or wrappers: {annotated_titles:?}"
        );
    }

    #[test]
    fn wide_interactive_sidebar_still_reaches_center_and_right_panes() {
        let mut next_id = 1usize;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // 120 interactive buttons in the left sidebar directly under a list container.
        let sidebar_buttons: Vec<FakeAxNode> = (0..120)
            .map(|i| FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "button",
                    Some(&format!("Sidebar Btn {i}")),
                    Some(rect(10.0, 10.0 + (i as f64) * 7.0, 220.0, 6.0)),
                    vec![ElementAction::Press],
                ),
                children: vec![],
            })
            .collect();

        let root = FakeAxNode {
            id: alloc(),
            data: make_ax(
                "window",
                Some("App"),
                Some(rect(0.0, 0.0, 1440.0, 900.0)),
                vec![],
            ),
            children: vec![
                FakeAxNode {
                    id: alloc(),
                    data: make_ax("group", None, None, vec![]),
                    children: sidebar_buttons,
                },
                FakeAxNode {
                    id: alloc(),
                    data: make_ax("group", None, None, vec![]),
                    children: vec![FakeAxNode {
                        id: alloc(),
                        data: make_ax("group", None, None, vec![]),
                        children: vec![FakeAxNode {
                            id: alloc(),
                            data: make_ax(
                                "button",
                                Some("Center Action"),
                                Some(rect(600.0, 400.0, 120.0, 36.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![],
                        }],
                    }],
                },
                FakeAxNode {
                    id: alloc(),
                    data: make_ax("group", None, None, vec![]),
                    children: vec![FakeAxNode {
                        id: alloc(),
                        data: make_ax(
                            "button",
                            Some("Right Action"),
                            Some(rect(1260.0, 400.0, 120.0, 36.0)),
                            vec![ElementAction::Press],
                        ),
                        children: vec![],
                    }],
                },
            ],
        };

        let out = walk_fake_tree(root, WalkBudget::new(24, 50));
        assert_eq!(out.emitted_nodes, 50);
        assert!(out.truncated);

        let mut visited = Vec::new();
        collect_titles(&out.root, &mut visited);
        assert!(visited.iter().any(|(_, _, t)| t == "Center Action"));
        assert!(visited.iter().any(|(_, _, t)| t == "Right Action"));

        // Even with a tight SoM cap of 20 boxes, spatial balancing must include left, center, right.
        let snap = make_snapshot_from_walk(out);
        let boxes = collect_annotate_boxes(&snap, 20);
        assert_eq!(boxes.len(), 20);
        assert!(boxes.iter().any(|b| b.bounds.x < 280.0));
        assert!(boxes.iter().any(|b| (500.0..800.0).contains(&b.bounds.x)));
        assert!(boxes.iter().any(|b| b.bounds.x > 1120.0));
    }

    #[test]
    fn annotate_deduplicates_overlapping_wrappers_and_keeps_floating_button_in_textarea() {
        let root = UiNode {
            ref_id: "@e1".into(),
            role: "window".into(),
            subrole: None,
            title: Some("Win".into()),
            label: None,
            value: None,
            bounds: Some(rect(0.0, 0.0, 1000.0, 800.0)),
            enabled: true,
            focused: false,
            selected: false,
            actions: vec![ElementAction::Raise, ElementAction::ShowMenu],
            children: vec![
                // Row wrapping an identical-bounds button: only the inner button should be kept.
                UiNode {
                    ref_id: "@e2".into(),
                    role: "row".into(),
                    subrole: None,
                    title: Some("Thread 1".into()),
                    label: None,
                    value: None,
                    bounds: Some(rect(10.0, 20.0, 200.0, 36.0)),
                    enabled: true,
                    focused: false,
                    selected: true,
                    actions: vec![ElementAction::Press],
                    children: vec![UiNode {
                        ref_id: "@e3".into(),
                        role: "button".into(),
                        subrole: None,
                        title: Some("Thread 1".into()),
                        label: None,
                        value: None,
                        bounds: Some(rect(10.0, 20.0, 200.0, 36.0)),
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::Press],
                        children: vec![],
                    }],
                },
                // Duplicate tab + inner button at virtually identical bounds -> keep inner button.
                UiNode {
                    ref_id: "@e4".into(),
                    role: "tab".into(),
                    subrole: None,
                    title: Some("Diff".into()),
                    label: None,
                    value: None,
                    bounds: Some(rect(800.0, 10.0, 80.0, 28.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::Press],
                    children: vec![UiNode {
                        ref_id: "@e5".into(),
                        role: "button".into(),
                        subrole: None,
                        title: Some("Diff".into()),
                        label: None,
                        value: None,
                        bounds: Some(rect(801.0, 11.0, 78.0, 26.0)),
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::Press],
                        children: vec![],
                    }],
                },
                // Large textarea containing a small Send button -> BOTH must be kept.
                UiNode {
                    ref_id: "@e6".into(),
                    role: "textarea".into(),
                    subrole: None,
                    title: Some("Composer".into()),
                    label: None,
                    value: None,
                    bounds: Some(rect(250.0, 600.0, 600.0, 150.0)),
                    enabled: true,
                    focused: true,
                    selected: false,
                    actions: vec![ElementAction::SetValue],
                    children: vec![UiNode {
                        ref_id: "@e7".into(),
                        role: "button".into(),
                        subrole: None,
                        title: Some("Send".into()),
                        label: None,
                        value: None,
                        bounds: Some(rect(780.0, 700.0, 60.0, 32.0)),
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::Press],
                        children: vec![],
                    }],
                },
                // Off-screen scrolled button should be skipped.
                UiNode {
                    ref_id: "@e8".into(),
                    role: "button".into(),
                    subrole: None,
                    title: Some("Offscreen".into()),
                    label: None,
                    value: None,
                    bounds: Some(rect(10.0, 1200.0, 100.0, 30.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::Press],
                    children: vec![],
                },
                // Clickable row with only static text child (no button child) SHOULD be annotated.
                UiNode {
                    ref_id: "@e9".into(),
                    role: "row".into(),
                    subrole: None,
                    title: None,
                    label: None,
                    value: None,
                    bounds: Some(rect(10.0, 70.0, 200.0, 32.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::Press],
                    children: vec![UiNode {
                        ref_id: "@e10".into(),
                        role: "text".into(),
                        subrole: None,
                        title: Some("Thread 2".into()),
                        label: None,
                        value: None,
                        bounds: Some(rect(16.0, 74.0, 150.0, 20.0)),
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::Press, ElementAction::ShowMenu],
                        children: vec![],
                    }],
                },
                // Clickable sidebar row with a small trailing Delete button: BOTH row and button
                // must be annotated (dedup only drops rows >= 70% covered by an inner control).
                UiNode {
                    ref_id: "@e11".into(),
                    role: "row".into(),
                    subrole: None,
                    title: Some("Thread 3".into()),
                    label: None,
                    value: None,
                    bounds: Some(rect(10.0, 120.0, 240.0, 40.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::Press, ElementAction::Focus],
                    children: vec![UiNode {
                        ref_id: "@e12".into(),
                        role: "button".into(),
                        subrole: None,
                        title: Some("Delete".into()),
                        label: None,
                        value: None,
                        bounds: Some(rect(224.0, 130.0, 20.0, 20.0)),
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![ElementAction::Press],
                        children: vec![],
                    }],
                },
                // Large backdrop image exposing Confirm must still be filtered by the 50% size cap.
                UiNode {
                    ref_id: "@e13".into(),
                    role: "image".into(),
                    subrole: None,
                    title: Some("Backdrop".into()),
                    label: None,
                    value: None,
                    bounds: Some(rect(0.0, 0.0, 900.0, 700.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::Confirm],
                    children: vec![],
                },
                // Static text with Focus (not SetValue) must not be annotated.
                UiNode {
                    ref_id: "@e14".into(),
                    role: "text".into(),
                    subrole: None,
                    title: Some("Focusable caption".into()),
                    label: None,
                    value: None,
                    bounds: Some(rect(300.0, 20.0, 180.0, 20.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::Focus],
                    children: vec![],
                },
            ],
        };

        let snap = Snapshot {
            snapshot_id: "s2".into(),
            app: AppInfo {
                name: "Test".into(),
                bundle_id: None,
                pid: None,
                path: None,
                running: true,
            },
            window_id: Some(1),
            window_title: Some("Win".into()),
            window_bounds: Some(rect(0.0, 0.0, 1000.0, 800.0)),
            truncated: false,
            total_nodes: 14,
            emitted_nodes: 14,
            elapsed_ms: 1,
            root,
        };

        let boxes = collect_annotate_boxes(&snap, 80);
        let ids: Vec<&str> = boxes.iter().map(|b| b.ref_id.as_str()).collect();
        assert_eq!(ids, vec!["@e3", "@e5", "@e6", "@e7", "@e9", "@e11", "@e12"]);
    }

    #[test]
    fn deferred_overflow_preserves_original_sibling_order_and_truncation_flags() {
        // A list with 25 buttons (> DEFAULT_PRIMARY_FANOUT) under a window with max_nodes = 250
        // should emit all 25 buttons in exact original sibling order with truncated = false.
        let children: Vec<FakeAxNode> = (0..25)
            .map(|i| FakeAxNode {
                id: i + 2,
                data: make_ax(
                    "button",
                    Some(&format!("Item {i}")),
                    Some(rect(10.0, 10.0 + (i as f64) * 24.0, 120.0, 20.0)),
                    vec![ElementAction::Press],
                ),
                children: vec![],
            })
            .collect();

        let root = FakeAxNode {
            id: 1,
            data: make_ax(
                "window",
                Some("List"),
                Some(rect(0.0, 0.0, 400.0, 700.0)),
                vec![],
            ),
            children,
        };

        let out = walk_fake_tree(root.clone(), WalkBudget::new(24, 250));
        assert!(!out.truncated);
        assert_eq!(out.emitted_nodes, 26);
        let titles: Vec<&str> = out
            .root
            .children
            .iter()
            .filter_map(|c| c.title.as_deref())
            .collect();
        let expected: Vec<String> = (0..25).map(|i| format!("Item {i}")).collect();
        assert_eq!(titles, expected);

        // max_nodes = 1 on a tree with children must report truncated = true and emit only @e1.
        let one = walk_fake_tree(root.clone(), WalkBudget::new(24, 1));
        assert!(one.truncated);
        assert_eq!(one.emitted_nodes, 1);
        assert!(one.root.children.is_empty());

        // max_depth = 0 on a tree with children must report truncated = true.
        let shallow = walk_fake_tree(root, WalkBudget::new(0, 250));
        assert!(shallow.truncated);
        assert_eq!(shallow.emitted_nodes, 1);
    }

    #[test]
    fn handles_map_matches_emitted_preorder_refs() {
        let tree = build_dense_electron_tree();
        let out = walk_fake_tree(tree, WalkBudget::new(24, 250));
        let mut nodes = Vec::new();
        collect_titles(&out.root, &mut nodes);
        assert_eq!(out.refs.len(), nodes.len());
        for (ref_id, _, _) in &nodes {
            assert!(
                out.refs.contains_key(ref_id),
                "missing live ref handle for {ref_id}"
            );
        }
    }

    #[test]
    fn prunes_redundant_wrappers_list_markers_and_child_text_with_guards() {
        let make_text = |id: usize, val: &str| FakeAxNode {
            id,
            data: AxNodeData {
                role: "text".into(),
                subrole: None,
                title: None,
                label: None,
                value: Some(val.into()),
                bounds: Some(rect(10.0, 10.0, 40.0, 14.0)),
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![ElementAction::ShowMenu],
            },
            children: vec![],
        };

        let long_card_title = format!("{} trailing-detail-past-eighty-chars", "A".repeat(82));

        let root = FakeAxNode {
            id: 1,
            data: make_ax(
                "window",
                Some("agent-desktop"),
                Some(rect(0.0, 0.0, 1200.0, 800.0)),
                vec![ElementAction::Raise],
            ),
            children: vec![FakeAxNode {
                id: 2,
                // Redundant same-title non-leaf wrapper even with Electron AXPress/AXShowMenu.
                data: make_ax(
                    "group",
                    Some("agent-desktop"),
                    Some(rect(0.0, 0.0, 1200.0, 800.0)),
                    vec![ElementAction::Press, ElementAction::ShowMenu],
                ),
                children: vec![FakeAxNode {
                    id: 3,
                    data: make_ax(
                        "webarea",
                        Some("agent-desktop"),
                        Some(rect(0.0, 0.0, 1200.0, 800.0)),
                        vec![ElementAction::ShowMenu],
                    ),
                    children: vec![
                        // 1. Button whose 6 child text fragments concatenate to its label -> all 6 dropped.
                        FakeAxNode {
                            id: 10,
                            data: make_ax(
                                "button",
                                Some("Changes vs origin/main +0 -0"),
                                Some(rect(10.0, 10.0, 220.0, 30.0)),
                                vec![ElementAction::Press, ElementAction::ShowMenu],
                            ),
                            children: vec![
                                make_text(11, "Changes"),
                                make_text(12, "vs origin/main"),
                                make_text(13, "+"),
                                make_text(14, "0"),
                                make_text(15, "-"),
                                make_text(16, "0"),
                            ],
                        },
                        // 2. Thread card button: duplicate title & repo dropped, unique timestamp + inner button kept.
                        FakeAxNode {
                            id: 20,
                            data: make_ax(
                                "button",
                                Some("Release Checklist Notes, acme/demo"),
                                Some(rect(10.0, 50.0, 240.0, 70.0)),
                                vec![ElementAction::Press, ElementAction::ShowMenu],
                            ),
                            children: vec![
                                make_text(21, "acme/demo"),
                                make_text(22, "14h"),
                                FakeAxNode {
                                    id: 23,
                                    data: make_ax(
                                        "button",
                                        Some("Unpin thread"),
                                        Some(rect(20.0, 55.0, 16.0, 16.0)),
                                        vec![ElementAction::Press],
                                    ),
                                    children: vec![],
                                },
                                make_text(24, "Release Checklist Notes"),
                            ],
                        },
                        // 2b. Leaf text with matching title + distinct value, or whitespace title + value: must be KEPT.
                        FakeAxNode {
                            id: 25,
                            data: make_ax(
                                "group",
                                Some("Status"),
                                Some(rect(10.0, 115.0, 200.0, 20.0)),
                                vec![],
                            ),
                            children: vec![
                                FakeAxNode {
                                    id: 26,
                                    data: AxNodeData {
                                        role: "text".into(),
                                        subrole: None,
                                        title: Some("Status".into()),
                                        label: None,
                                        value: Some("Error: timeout".into()),
                                        bounds: None,
                                        enabled: true,
                                        focused: false,
                                        selected: false,
                                        actions: vec![],
                                    },
                                    children: vec![],
                                },
                                FakeAxNode {
                                    id: 27,
                                    data: AxNodeData {
                                        role: "text".into(),
                                        subrole: None,
                                        title: Some("   ".into()),
                                        label: None,
                                        value: Some("Important".into()),
                                        bounds: None,
                                        enabled: true,
                                        focused: false,
                                        selected: false,
                                        actions: vec![],
                                    },
                                    children: vec![],
                                },
                            ],
                        },
                        // 3. Long card title (>80 chars): text past char 80 is NOT rendered in parent, must stay.
                        FakeAxNode {
                            id: 30,
                            data: make_ax(
                                "button",
                                Some(&long_card_title),
                                Some(rect(10.0, 130.0, 240.0, 40.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![make_text(31, "trailing-detail-past-eighty-chars")],
                        },
                        // 4. Short badge "0" inside "Open 10 tabs": must NOT be falsely dropped.
                        FakeAxNode {
                            id: 40,
                            data: make_ax(
                                "button",
                                Some("Open 10 tabs"),
                                Some(rect(10.0, 180.0, 120.0, 24.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![make_text(41, "0")],
                        },
                        // 5. Unlabeled row inside window "agent-desktop": window title must NOT bleed into row's text.
                        FakeAxNode {
                            id: 50,
                            data: make_ax(
                                "row",
                                None,
                                Some(rect(10.0, 210.0, 200.0, 24.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![make_text(51, "agent-desktop")],
                        },
                        // 6. List markers (macOS + Linux variants) are dropped as decorative.
                        FakeAxNode {
                            id: 60,
                            data: make_ax("listmarker", Some("•"), None, vec![]),
                            children: vec![],
                        },
                        FakeAxNode {
                            id: 61,
                            data: make_ax("list_marker", Some("-"), None, vec![]),
                            children: vec![],
                        },
                        // 7. Leaf clickable group (or group with only decorative children) matching window title must NOT be spliced.
                        FakeAxNode {
                            id: 70,
                            data: make_ax(
                                "group",
                                Some("agent-desktop"),
                                Some(rect(10.0, 250.0, 140.0, 28.0)),
                                vec![ElementAction::Press],
                            ),
                            children: vec![FakeAxNode {
                                id: 71,
                                data: make_ax("listmarker", Some("•"), None, vec![]),
                                children: vec![],
                            }],
                        },
                        // 8. Clickable group inside unlabeled list sharing window title must NOT inherit window title.
                        FakeAxNode {
                            id: 72,
                            data: make_ax(
                                "list",
                                None,
                                Some(rect(10.0, 290.0, 200.0, 40.0)),
                                vec![],
                            ),
                            children: vec![FakeAxNode {
                                id: 73,
                                data: make_ax(
                                    "group",
                                    Some("agent-desktop"),
                                    Some(rect(10.0, 290.0, 200.0, 24.0)),
                                    vec![ElementAction::Press],
                                ),
                                children: vec![make_text(74, "branch: main")],
                            }],
                        },
                    ],
                }],
            }],
        };

        let out = walk_fake_tree(root, WalkBudget::new(24, 250));
        assert!(!out.truncated);

        let snap = Snapshot {
            snapshot_id: "s1".into(),
            app: AppInfo {
                name: "Test".into(),
                bundle_id: None,
                pid: None,
                path: None,
                running: true,
            },
            window_id: Some(1),
            window_title: Some("agent-desktop".into()),
            window_bounds: Some(rect(0.0, 0.0, 1200.0, 800.0)),
            truncated: out.truncated,
            total_nodes: out.total_visited,
            emitted_nodes: out.emitted_nodes,
            elapsed_ms: 1,
            root: out.root,
        };
        let rendered = snap.render_compact();

        // Triple window/group/webarea wrapper collapsed directly to window's children.
        assert!(!rendered.contains("webarea"));
        assert!(!rendered.contains("listmarker"));
        assert!(!rendered.contains("list_marker"));

        // Changes button has zero redundant child text nodes.
        let changes_btn = snap
            .root
            .children
            .iter()
            .find(|n| n.title.as_deref() == Some("Changes vs origin/main +0 -0"))
            .expect("Changes button kept");
        assert!(changes_btn.children.is_empty());

        // Thread card kept "14h" and "Unpin thread", dropped "acme/demo" and duplicate title.
        let card_btn = snap
            .root
            .children
            .iter()
            .find(|n| n.title.as_deref() == Some("Release Checklist Notes, acme/demo"))
            .expect("Card button kept");
        let card_child_texts: Vec<String> = card_btn
            .children
            .iter()
            .map(|c| {
                c.title
                    .clone()
                    .or_else(|| c.value.clone())
                    .unwrap_or_default()
            })
            .collect();
        assert_eq!(card_child_texts, vec!["14h", "Unpin thread"]);

        // Distinct value and whitespace-title leaf text nodes must be kept.
        assert!(rendered.contains("value=\"Error: timeout\""));
        assert!(rendered.contains("text \"Important\""));

        // Long card kept child text beyond char 80.
        assert!(rendered.contains("trailing-detail-past-eighty-chars"));
        // Short badge "0" kept.
        assert!(rendered.contains("text \"0\""));
        // Sidebar row kept "agent-desktop" text (no window-title bleed) and clickable row keeps actions=[press].
        assert!(rendered.contains("row actions=[press]\n  @e"));
        assert!(rendered.contains("text \"agent-desktop\""));
        // Decorative-only-child clickable group and nested group inside unlabeled list both kept.
        assert_eq!(
            rendered
                .matches("group \"agent-desktop\" actions=[press]")
                .count(),
            2
        );
        assert!(rendered.contains("text \"branch: main\""));
        // Ref map stays 1:1 with emitted nodes.
        let mut nodes = Vec::new();
        collect_titles(&snap.root, &mut nodes);
        assert_eq!(out.refs.len(), nodes.len());
    }

    #[test]
    fn flattens_anonymous_table_cells_while_preserving_descendants_and_semantic_cells() {
        let mut next_id = 1usize;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // 32 Finder-style rows x 4 anonymous cell wrappers (128 cells) would exceed a 250-node
        // budget if cells were emitted, but flattening empty anonymous cells keeps all rows and
        // interactive/text descendants without truncation.
        let mut rows = Vec::new();
        for i in 0..32 {
            let y = 80.0 + (i as f64) * 22.0;
            let name_field = FakeAxNode {
                id: alloc(),
                data: AxNodeData {
                    role: "textfield".into(),
                    subrole: None,
                    title: None,
                    label: None,
                    value: Some(format!("file-{i}.rs")),
                    bounds: Some(rect(40.0, y, 180.0, 18.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::SetValue, ElementAction::ShowMenu],
                },
                children: vec![],
            };
            let date_text = FakeAxNode {
                id: alloc(),
                data: AxNodeData {
                    role: "text".into(),
                    subrole: None,
                    title: None,
                    label: None,
                    value: Some("Today".into()),
                    bounds: Some(rect(230.0, y, 90.0, 18.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::ShowMenu],
                },
                children: vec![],
            };
            let size_text = FakeAxNode {
                id: alloc(),
                data: AxNodeData {
                    role: "text".into(),
                    subrole: None,
                    title: None,
                    label: None,
                    value: Some(format!("{i} KB")),
                    bounds: Some(rect(330.0, y, 60.0, 18.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![],
                },
                children: vec![],
            };
            let name_cell = FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "cell",
                    None,
                    Some(rect(20.0, y, 200.0, 20.0)),
                    vec![ElementAction::ShowMenu, ElementAction::Press],
                ),
                children: vec![name_field],
            };
            let date_cell = FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "cell",
                    None,
                    Some(rect(225.0, y, 100.0, 20.0)),
                    vec![ElementAction::ShowMenu],
                ),
                children: vec![date_text],
            };
            let size_cell = FakeAxNode {
                id: alloc(),
                data: make_ax(
                    if i % 2 == 0 { "cell" } else { "table_cell" },
                    None,
                    Some(rect(325.0, y, 70.0, 20.0)),
                    vec![],
                ),
                children: vec![size_text],
            };
            let empty_cell = FakeAxNode {
                id: alloc(),
                data: AxNodeData {
                    role: "cell".into(),
                    subrole: None,
                    title: Some("   ".into()),
                    label: Some(String::new()),
                    value: Some(String::new()),
                    bounds: Some(rect(400.0, y, 40.0, 20.0)),
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::ShowMenu],
                },
                children: vec![],
            };
            rows.push(FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "row",
                    None,
                    Some(rect(16.0, y, 430.0, 20.0)),
                    vec![ElementAction::Press],
                ),
                children: vec![name_cell, date_cell, size_cell, empty_cell],
            });
        }

        // Semantic cells that carry label/value/state/explicit input action MUST be kept.
        let semantic_row = FakeAxNode {
            id: alloc(),
            data: make_ax("row", Some("Special"), None, vec![]),
            children: vec![
                FakeAxNode {
                    id: alloc(),
                    data: make_ax("cell", Some("Titled Cell"), None, vec![]),
                    children: vec![],
                },
                FakeAxNode {
                    id: alloc(),
                    data: AxNodeData {
                        role: "cell".into(),
                        subrole: None,
                        title: None,
                        label: Some("Labeled Cell".into()),
                        value: None,
                        bounds: None,
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![],
                    },
                    children: vec![],
                },
                FakeAxNode {
                    id: alloc(),
                    data: AxNodeData {
                        role: "cell".into(),
                        subrole: None,
                        title: None,
                        label: None,
                        value: Some("Valued Cell".into()),
                        bounds: None,
                        enabled: true,
                        focused: false,
                        selected: false,
                        actions: vec![],
                    },
                    children: vec![],
                },
                FakeAxNode {
                    id: alloc(),
                    data: AxNodeData {
                        role: "cell".into(),
                        subrole: None,
                        title: None,
                        label: None,
                        value: None,
                        bounds: None,
                        enabled: true,
                        focused: true,
                        selected: false,
                        actions: vec![],
                    },
                    children: vec![],
                },
                FakeAxNode {
                    id: alloc(),
                    data: AxNodeData {
                        role: "cell".into(),
                        subrole: None,
                        title: None,
                        label: None,
                        value: None,
                        bounds: None,
                        enabled: true,
                        focused: false,
                        selected: true,
                        actions: vec![],
                    },
                    children: vec![],
                },
                FakeAxNode {
                    id: alloc(),
                    data: make_ax("cell", None, None, vec![ElementAction::SetValue]),
                    children: vec![],
                },
            ],
        };
        rows.push(semantic_row);

        let root = FakeAxNode {
            id: alloc(),
            data: make_ax(
                "window",
                Some("Finder"),
                Some(rect(0.0, 0.0, 900.0, 800.0)),
                vec![ElementAction::Raise],
            ),
            children: vec![FakeAxNode {
                id: alloc(),
                data: make_ax("tree", Some("List View"), None, vec![]),
                children: rows,
            }],
        };

        // Depth-0 cell root must never be treated as decorative.
        assert!(!is_decorative_container(
            0,
            "cell",
            None,
            None,
            None,
            false,
            false,
            &[],
        ));

        let out = walk_fake_tree(root, WalkBudget::new(12, 250));
        assert!(
            !out.truncated,
            "flattening 128 anonymous cells should keep 32-row Finder table under 250-node budget (emitted={})",
            out.emitted_nodes
        );

        let tree_node = &out.root.children[0];
        assert_eq!(tree_node.role, "tree");
        assert_eq!(tree_node.children.len(), 33);

        // First 32 rows should have their textfield + 2 text descendants directly lifted (no cell wrappers).
        for (i, row) in tree_node.children[..32].iter().enumerate() {
            assert_eq!(row.role, "row");
            assert_eq!(
                row.children.len(),
                3,
                "row {i} should lift textfield + 2 text nodes and drop empty cell"
            );
            assert_eq!(row.children[0].role, "textfield");
            assert_eq!(
                row.children[0].value.as_deref(),
                Some(format!("file-{i}.rs").as_str())
            );
            assert_eq!(row.children[1].role, "text");
            assert_eq!(row.children[1].value.as_deref(), Some("Today"));
            assert_eq!(row.children[2].role, "text");
            assert_eq!(
                row.children[2].value.as_deref(),
                Some(format!("{i} KB").as_str())
            );
            assert!(out.refs.contains_key(&row.children[0].ref_id));
        }

        // Semantic cells in the final row must all survive intact.
        let special = &tree_node.children[32];
        assert_eq!(special.title.as_deref(), Some("Special"));
        assert_eq!(special.children.len(), 6);
        assert!(special.children.iter().all(|c| c.role == "cell"));
        assert_eq!(special.children[0].title.as_deref(), Some("Titled Cell"));
        assert_eq!(special.children[1].label.as_deref(), Some("Labeled Cell"));
        assert_eq!(special.children[2].value.as_deref(), Some("Valued Cell"));
        assert!(special.children[3].focused);
        assert!(special.children[4].selected);
        assert_eq!(special.children[5].actions, vec![ElementAction::SetValue]);
    }

    #[test]
    fn finish_with_seq_assigns_non_overlapping_ranges_and_exact_emitted_count() {
        let root = FakeAxNode {
            id: 1,
            data: make_ax("window", Some("App B"), None, vec![]),
            children: vec![
                FakeAxNode {
                    id: 2,
                    data: make_ax("button", Some("OK"), None, vec![ElementAction::Press]),
                    children: vec![],
                },
                FakeAxNode {
                    id: 3,
                    data: make_ax("button", Some("Cancel"), None, vec![ElementAction::Press]),
                    children: vec![],
                },
            ],
        };
        let mut builder = SnapshotWalkBuilder::new(root, WalkBudget::new(8, 20));
        while let Some(pending) = builder.next_pending() {
            let (node, meta) = pending.into_parts();
            let depth = meta.depth();
            let FakeAxNode { id, data, children } = node;
            if let RecordOutcome::Expand(idx) = builder.record_node(meta, data, Some(id)) {
                builder.enqueue_children(idx, depth + 1, children);
            }
        }
        let mut requested_count = 0;
        let out = builder.finish_with_seq(
            UiNode {
                ref_id: "@e1".into(),
                role: "window".into(),
                subrole: None,
                title: None,
                label: None,
                value: None,
                bounds: None,
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![],
                children: vec![],
            },
            |count| {
                requested_count = count;
                10
            },
        );
        assert_eq!(requested_count, 3);
        assert_eq!(out.emitted_nodes, 3);
        assert_eq!(out.root.ref_id, "@e10");
        assert_eq!(out.root.children[0].ref_id, "@e11");
        assert_eq!(out.root.children[1].ref_id, "@e12");
        assert_eq!(out.refs.get("@e10"), Some(&1));
        assert_eq!(out.refs.get("@e11"), Some(&2));
        assert_eq!(out.refs.get("@e12"), Some(&3));
    }

    #[test]
    fn prunes_clipped_slivers_and_empty_text_without_consuming_budget_while_keeping_real_and_focused()
     {
        let mut next_id = 1usize;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        // 10 consecutive 1px/2px clipped offscreen Electron scroll slivers (buttons + text)
        // plus a 0px/1px wrapper containing a real visible descendant button.
        let mut children = Vec::new();
        for i in 0..7 {
            children.push(FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "button",
                    Some(&format!("Clipped Row {i}")),
                    Some(rect(896.0, 234.0, 737.0, 1.0)),
                    vec![ElementAction::Press],
                ),
                children: vec![],
            });
        }
        children.push(FakeAxNode {
            id: alloc(),
            data: make_ax(
                "button",
                Some("Clipped Narrow 2px"),
                Some(rect(1552.0, 234.0, 2.0, 25.0)),
                vec![ElementAction::Press],
            ),
            children: vec![],
        });
        children.push(FakeAxNode {
            id: alloc(),
            data: make_ax(
                "text",
                Some("Zero Height"),
                Some(rect(100.0, 100.0, 200.0, 0.0)),
                vec![],
            ),
            children: vec![],
        });
        // Whitespace-only static text with no focus/selection/input actions is spliced away.
        children.push(FakeAxNode {
            id: alloc(),
            data: AxNodeData {
                role: "text".into(),
                subrole: None,
                title: Some("   ".into()),
                label: None,
                value: Some("\n\t ".into()),
                bounds: Some(rect(10.0, 10.0, 12.0, 14.0)),
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![ElementAction::ShowMenu],
            },
            children: vec![],
        });
        // 1px clipped wrapper container with a visible descendant button: wrapper spliced, child kept!
        children.push(FakeAxNode {
            id: alloc(),
            data: make_ax(
                "group",
                Some("Sticky Anchor"),
                Some(rect(20.0, 20.0, 400.0, 1.0)),
                vec![],
            ),
            children: vec![FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "button",
                    Some("Lifted Visible Button"),
                    Some(rect(20.0, 24.0, 120.0, 32.0)),
                    vec![ElementAction::Press],
                ),
                children: vec![],
            }],
        });
        // Focused 1px sliver MUST be kept.
        let mut focused_sliver = make_ax(
            "textfield",
            Some("Focused Sliver"),
            Some(rect(300.0, 400.0, 200.0, 1.0)),
            vec![ElementAction::SetValue],
        );
        focused_sliver.focused = true;
        children.push(FakeAxNode {
            id: alloc(),
            data: focused_sliver,
            children: vec![],
        });
        // Real small controls (>= 3px and >= 8px) and bounds: None elements MUST be kept.
        children.push(FakeAxNode {
            id: alloc(),
            data: make_ax(
                "button",
                Some("Small 8px Icon"),
                Some(rect(40.0, 80.0, 8.0, 8.0)),
                vec![ElementAction::Press],
            ),
            children: vec![],
        });
        children.push(FakeAxNode {
            id: alloc(),
            data: make_ax(
                "button",
                Some("Tiny 3px Edge"),
                Some(rect(52.0, 80.0, 3.0, 3.0)),
                vec![ElementAction::Press],
            ),
            children: vec![],
        });
        children.push(FakeAxNode {
            id: alloc(),
            data: make_ax(
                "button",
                Some("No Bounds Control"),
                None,
                vec![ElementAction::Press],
            ),
            children: vec![],
        });

        // Root node itself is kept even if its bounds happen to be <= 2px.
        let root = FakeAxNode {
            id: alloc(),
            data: make_ax(
                "window",
                Some("Tiny Root"),
                Some(rect(0.0, 0.0, 1.0, 1.0)),
                vec![],
            ),
            children,
        };

        // Tight max_nodes = 6: root + 5 kept controls = 6 exact nodes. If any of the 9 slivers
        // consumed priority_count/max_nodes, the walk would truncate and drop real controls!
        let out = walk_fake_tree(root, WalkBudget::new(12, 6));
        assert!(
            !out.truncated,
            "slivers must not consume max_nodes or priority_count"
        );
        assert_eq!(out.emitted_nodes, 6);

        let mut titles = Vec::new();
        collect_titles(&out.root, &mut titles);
        let kept_titles: Vec<&str> = titles.iter().map(|(_, _, t)| t.as_str()).collect();
        assert_eq!(
            kept_titles,
            vec![
                "Tiny Root",
                "Lifted Visible Button",
                "Focused Sliver",
                "Small 8px Icon",
                "Tiny 3px Edge",
                "No Bounds Control",
            ]
        );
        assert_eq!(out.refs.len(), 6);
    }

    #[test]
    fn walk_budget_scales_visits_and_honors_large_max_nodes_on_decorative_chromium_tree() {
        assert_eq!(WalkBudget::new(12, 1).max_visits, 1);
        assert_eq!(WalkBudget::new(12, 80).max_visits, 512);
        assert_eq!(WalkBudget::new(12, 250).max_visits, 1_250);
        assert_eq!(WalkBudget::new(12, 900).max_visits, 4_500);
        assert_eq!(WalkBudget::new(12, 1_000).max_visits, 5_000);
        assert_eq!(WalkBudget::new(12, usize::MAX).max_visits, 5_000);

        // Synthetic 75%-decorative 4,000-node Chromium/YouTube-style AX tree:
        // 1,000 semantic buttons each wrapped in 3 anonymous decorative `group` containers
        // (1 root + 1,000 * 4 = 4,001 total nodes, 75% decorative).
        let mut next_id = 2usize;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        let mut rows = Vec::with_capacity(1_000);
        for i in 0..1_000 {
            let button = FakeAxNode {
                id: alloc(),
                data: make_ax(
                    "button",
                    Some(&format!("Video {i}")),
                    Some(rect(16.0, 40.0 + (i as f64) * 32.0, 240.0, 28.0)),
                    vec![ElementAction::Press],
                ),
                children: vec![],
            };
            let wrap3 = FakeAxNode {
                id: alloc(),
                data: make_ax("group", None, None, vec![]),
                children: vec![button],
            };
            let wrap2 = FakeAxNode {
                id: alloc(),
                data: make_ax("group", None, None, vec![]),
                children: vec![wrap3],
            };
            let wrap1 = FakeAxNode {
                id: alloc(),
                data: make_ax("group", None, None, vec![]),
                children: vec![wrap2],
            };
            rows.push(wrap1);
        }

        let root = FakeAxNode {
            id: 1,
            data: make_ax(
                "window",
                Some("YouTube - Chrome"),
                Some(rect(0.0, 0.0, 1440.0, 900.0)),
                vec![],
            ),
            children: rows,
        };

        let out = walk_fake_tree(root, WalkBudget::new(16, 900));
        assert!(
            out.emitted_nodes >= 700,
            "expected >= 700 semantic nodes on 75%-decorative 4,000-node tree with max_nodes=900, got {} (visited={})",
            out.emitted_nodes,
            out.total_visited
        );
        assert!(out.emitted_nodes <= 900);
        assert!(out.total_visited <= 4_500);
    }

    #[test]
    fn find_in_snapshot_inherits_wrapper_label_for_unlabeled_interactive_child() {
        let snap = Snapshot {
            snapshot_id: "s-inherit".into(),
            app: AppInfo {
                name: "Helium".into(),
                bundle_id: Some("net.imput.helium".into()),
                pid: Some(10),
                path: None,
                running: true,
            },
            window_id: Some(1),
            window_title: Some("App".into()),
            window_bounds: None,
            truncated: false,
            total_nodes: 5,
            emitted_nodes: 5,
            elapsed_ms: 1,
            root: UiNode {
                ref_id: "@e1".into(),
                role: "window".into(),
                subrole: None,
                title: Some("App".into()),
                label: None,
                value: None,
                bounds: None,
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![],
                children: vec![UiNode {
                    ref_id: "@e2".into(),
                    role: "group".into(),
                    subrole: None,
                    title: None,
                    label: Some("Copy thread ID".into()),
                    value: None,
                    bounds: None,
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![],
                    children: vec![
                        UiNode {
                            ref_id: "@e3".into(),
                            role: "button".into(),
                            subrole: None,
                            title: None,
                            label: None,
                            value: None,
                            bounds: None,
                            enabled: true,
                            focused: false,
                            selected: false,
                            actions: vec![ElementAction::Press],
                            children: vec![],
                        },
                        UiNode {
                            ref_id: "@e4".into(),
                            role: "button".into(),
                            subrole: None,
                            title: Some("Delete".into()),
                            label: None,
                            value: None,
                            bounds: None,
                            enabled: true,
                            focused: false,
                            selected: false,
                            actions: vec![ElementAction::Press],
                            children: vec![],
                        },
                    ],
                }],
            },
        };

        let matches = find_in_snapshot(&snap, "Copy thread ID", Some("button"), 5);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].ref_id, "@e3");
        assert_eq!(matches[0].role, "button");
        assert!(matches[0].path.iter().any(|p| p.contains("Copy thread ID")));
    }

    #[test]
    fn compute_snapshot_diff_tracks_added_changed_removed_and_unchanged() {
        let mk_snap = |id: &str, title: &str, val: &str, extra_btn: bool, keep_old: bool| {
            let mut children = vec![UiNode {
                ref_id: "@e2".into(),
                role: "textfield".into(),
                subrole: None,
                title: Some("Search".into()),
                label: None,
                value: Some(val.into()),
                bounds: None,
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![ElementAction::SetValue],
                children: vec![],
            }];
            if keep_old {
                children.push(UiNode {
                    ref_id: "@e3".into(),
                    role: "button".into(),
                    subrole: None,
                    title: Some("Cancel".into()),
                    label: None,
                    value: None,
                    bounds: None,
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::Press],
                    children: vec![],
                });
            }
            if extra_btn {
                children.push(UiNode {
                    ref_id: "@e4".into(),
                    role: "button".into(),
                    subrole: None,
                    title: Some("Continue".into()),
                    label: None,
                    value: None,
                    bounds: None,
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![ElementAction::Press],
                    children: vec![],
                });
            }
            Snapshot {
                snapshot_id: id.into(),
                app: AppInfo {
                    name: "Notes".into(),
                    bundle_id: Some("com.apple.Notes".into()),
                    pid: Some(42),
                    path: None,
                    running: true,
                },
                window_id: Some(101),
                window_title: Some(title.into()),
                window_bounds: None,
                truncated: false,
                total_nodes: children.len() + 1,
                emitted_nodes: children.len() + 1,
                elapsed_ms: 5,
                root: UiNode {
                    ref_id: "@e1".into(),
                    role: "window".into(),
                    subrole: None,
                    title: Some(title.into()),
                    label: None,
                    value: None,
                    bounds: None,
                    enabled: true,
                    focused: false,
                    selected: false,
                    actions: vec![],
                    children,
                },
            }
        };

        let s1 = mk_snap("s1", "Draft", "a", false, true);
        let s2 = mk_snap("s2", "Saved", "ab", true, false);
        let diff = compute_snapshot_diff(Some(&s1), &s2);
        assert_eq!(diff.base_snapshot_id.as_deref(), Some("s1"));
        assert_eq!(diff.snapshot_id, "s2");
        assert!(diff.title_changed);
        assert_eq!(diff.added.iter().filter(|n| n.role == "button").count(), 1);
        assert!(
            diff.added
                .iter()
                .any(|n| n.title.as_deref() == Some("Continue"))
        );
        assert!(
            diff.changed
                .iter()
                .any(|n| n.role == "textfield" && n.value.as_deref() == Some("ab"))
        );
        assert!(diff.removed.iter().any(|r| r.contains("Cancel")));
        let rendered = diff.render_compact();
        assert!(rendered.contains("snapshot_id: s2 (diff vs s1)"));
        assert!(rendered.contains("(changed)"));
        assert!(rendered.contains("Continue"));
        assert!(rendered.contains("Cancel"));

        // Identical snapshot produces no-changes diff and identical structural fingerprint.
        let same_diff = compute_snapshot_diff(Some(&s2), &s2);
        assert!(same_diff.added.is_empty());
        assert!(same_diff.changed.is_empty());
        assert!(same_diff.removed.is_empty());
        assert_eq!(
            snapshot_structural_fingerprint(&s2),
            snapshot_structural_fingerprint(&s2)
        );
        assert_ne!(
            snapshot_structural_fingerprint(&s1),
            snapshot_structural_fingerprint(&s2)
        );
    }
}
