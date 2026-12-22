// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The gate's mutable ledger: the per-scope review budget behind a
//! reserve/refund interface, plus the per-conversation stall latch — the
//! gate's only shared mutable state, behind one lock.

use std::collections::{HashMap, HashSet};
use std::hash::{DefaultHasher, Hash, Hasher};

use parking_lot::Mutex;
use switchyard_protocol::{Request, Role};

use super::BENCH_SESSION_HEADER;

/// Failed consults tolerated per scope before the gate stops consulting;
/// failures refund the budget, so this cap is what bounds a down advisor.
const MAX_FAILED_CONSULTS: u32 = 3;
/// Bounds tracked budget scopes and stall keys; a scope dropped at the bound
/// re-arms like a process restart (rare, harmless).
const MAX_TRACKED_SCOPES: usize = 1_024;

/// Review budget scope; resolution and precedence live in [`budget_scope`].
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
pub(super) enum ScopeKey {
    Instance,
    Client(String),
    Session(String),
}

/// Token identifying one in-flight review reservation within a [`ScopeState`].
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
pub(super) struct ReservationId(u64);

/// Token identifying one provisional stall-checkpoint claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct StallLatch(u64);

/// Token identifying one [`ScopeState`] instance so delayed finalization cannot evict a successor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ScopeGeneration(u64);

/// Per-scope review ledger.
struct ScopeState {
    generation: ScopeGeneration,
    completed_reviews: u32,
    active_reservations: HashSet<ReservationId>,
    failed_consults: u32,
    exhaustion_logged: bool,
}

impl ScopeState {
    fn new(generation: ScopeGeneration) -> Self {
        Self {
            generation,
            completed_reviews: 0,
            active_reservations: HashSet::new(),
            failed_consults: 0,
            exhaustion_logged: false,
        }
    }

    fn reviews_exhausted(&self, max_reviews: u32) -> bool {
        (self.completed_reviews as usize).saturating_add(self.active_reservations.len())
            >= max_reviews as usize
    }
}

/// Shared mutable gate state; locked briefly, never across an await.
#[derive(Default)]
struct GateState {
    scopes: HashMap<ScopeKey, ScopeState>,
    stall_fired: HashMap<u64, StallLatch>,
    next_reservation_id: u64,
}

/// Per-scope review budget plus the stall checkpoint's per-conversation latch.
pub(super) struct ReviewBudget {
    max_reviews: u32,
    state: Mutex<GateState>,
}

impl ReviewBudget {
    /// A fresh ledger allowing `max_reviews` reviews per scope.
    pub(super) fn new(max_reviews: u32) -> Self {
        Self {
            max_reviews,
            state: Mutex::new(GateState::default()),
        }
    }

    /// Whether the scope's budget or failure cap is spent; logs once per scope.
    pub(super) fn check_exhausted(&self, scope: &ScopeKey) -> bool {
        let mut state = self.state.lock();
        let Some(entry) = state.scopes.get_mut(scope) else {
            return false;
        };
        let exhausted = entry.reviews_exhausted(self.max_reviews)
            || entry.failed_consults >= MAX_FAILED_CONSULTS;
        if exhausted && !entry.exhaustion_logged {
            entry.exhaustion_logged = true;
            tracing::info!(
                target: "libsy",
                scope = ?scope,
                "advisor gate: review budget spent; passing through"
            );
        }
        exhausted
    }

    /// Reserves a review until the consult completes, fails, or is cancelled.
    pub(super) fn try_reserve(&self, scope: &ScopeKey) -> Option<ReservationId> {
        let mut state = self.state.lock();
        Self::ensure_scope_capacity(&mut state, scope);
        let max_reviews = self.max_reviews;
        let entry = Self::get_or_insert_scope(&mut state, scope);
        if entry.reviews_exhausted(max_reviews) || entry.failed_consults >= MAX_FAILED_CONSULTS {
            return None;
        }
        let next_id = state.next_reservation_id;
        state.next_reservation_id = next_id.wrapping_add(1);
        let ticket = ReservationId(next_id);
        let entry = state.scopes.get_mut(scope)?;
        entry.active_reservations.insert(ticket);
        Some(ticket)
    }

    fn ensure_scope_capacity(state: &mut GateState, scope: &ScopeKey) {
        if state.scopes.len() < MAX_TRACKED_SCOPES || state.scopes.contains_key(scope) {
            return;
        }
        let evict = state
            .scopes
            .iter()
            .find(|(key, entry)| {
                **key != ScopeKey::Instance && entry.active_reservations.is_empty()
            })
            .or_else(|| {
                state
                    .scopes
                    .iter()
                    .find(|(key, _)| **key != ScopeKey::Instance)
            })
            .map(|(key, _)| key.clone());
        if let Some(key) = evict {
            state.scopes.remove(&key);
        }
    }

    fn get_or_insert_scope<'a>(state: &'a mut GateState, scope: &ScopeKey) -> &'a mut ScopeState {
        let GateState {
            scopes,
            next_reservation_id,
            ..
        } = state;
        scopes.entry(scope.clone()).or_insert_with(|| {
            let gen_id = *next_reservation_id;
            *next_reservation_id = gen_id.wrapping_add(1);
            ScopeState::new(ScopeGeneration(gen_id))
        })
    }

    /// Commits an active reservation after an actionable verdict (`APPROVE` or `REDO`).
    pub(super) fn complete_review(&self, scope: &ScopeKey, ticket: ReservationId) {
        let mut state = self.state.lock();
        if let Some(entry) = state.scopes.get_mut(scope)
            && entry.active_reservations.remove(&ticket)
        {
            entry.completed_reviews = entry.completed_reviews.saturating_add(1);
        }
    }

    /// Releases an uncompleted reservation when the caller drops or cancels the stream.
    pub(super) fn cancel_reservation(&self, scope: &ScopeKey, ticket: ReservationId) {
        let mut state = self.state.lock();
        if let Some(entry) = state.scopes.get_mut(scope) {
            entry.active_reservations.remove(&ticket);
        }
    }

    /// Refunds a reserved review after a provider failure and counts toward the failure cap.
    pub(super) fn refund_failure(&self, scope: &ScopeKey, ticket: ReservationId) {
        let mut state = self.state.lock();
        if let Some(entry) = state.scopes.get_mut(scope)
            && entry.active_reservations.remove(&ticket)
        {
            entry.failed_consults = entry.failed_consults.saturating_add(1);
        }
    }

    /// Binds a final turn to the current scope generation so delayed cleanup leaves successors intact.
    pub(super) fn snapshot_generation(&self, scope: &ScopeKey) -> Option<ScopeGeneration> {
        if *scope == ScopeKey::Instance {
            return None;
        }
        let mut state = self.state.lock();
        Self::ensure_scope_capacity(&mut state, scope);
        Some(Self::get_or_insert_scope(&mut state, scope).generation)
    }

    /// Drops a completed session's ledger entry when `generation` still owns `scope`.
    pub(super) fn evict_scope_generation(&self, scope: &ScopeKey, generation: ScopeGeneration) {
        if *scope == ScopeKey::Instance {
            return;
        }
        let mut state = self.state.lock();
        if state.scopes.get(scope).map(|entry| entry.generation) == Some(generation) {
            state.scopes.remove(scope);
        }
    }

    #[cfg(test)]
    pub(super) fn evict_scope(&self, scope: &ScopeKey) {
        if *scope == ScopeKey::Instance {
            return;
        }
        self.state.lock().scopes.remove(scope);
    }

    /// Atomically latches the stall checkpoint for a conversation key; returns
    /// a [`StallLatch`] token only to the call that claimed the latch.
    pub(super) fn try_mark_stall_fired(&self, key: u64) -> Option<StallLatch> {
        let mut state = self.state.lock();
        if state.stall_fired.contains_key(&key) {
            return None;
        }
        if state.stall_fired.len() >= MAX_TRACKED_SCOPES {
            let drop = state.stall_fired.keys().next().copied();
            if let Some(evicted) = drop {
                state.stall_fired.remove(&evicted);
            }
        }
        let latch = StallLatch(state.next_reservation_id);
        state.next_reservation_id = state.next_reservation_id.wrapping_add(1);
        state.stall_fired.insert(key, latch);
        Some(latch)
    }

    /// Re-arms the stall checkpoint when `latch` still owns `key`, without
    /// clearing a replacement latch claimed after capacity eviction.
    pub(super) fn clear_stall_fired(&self, key: u64, latch: StallLatch) {
        let mut state = self.state.lock();
        if state.stall_fired.get(&key) == Some(&latch) {
            state.stall_fired.remove(&key);
        }
    }
}

/// Resolves the review budget scope: the benchmark harness header, then the
/// host-resolved session id, then one shared instance scope.
pub(super) fn budget_scope(request: &Request) -> ScopeKey {
    let metadata = request.metadata.as_ref();
    if let Some(value) = metadata
        .and_then(|metadata| metadata.http_headers.as_ref())
        .and_then(|headers| headers.get(BENCH_SESSION_HEADER))
        .and_then(|value| value.to_str().ok())
        && !value.is_empty()
    {
        return ScopeKey::Client(value.to_string());
    }
    if let Some(id) = metadata.and_then(|metadata| metadata.session_id.as_deref())
        && !id.is_empty()
    {
        return ScopeKey::Session(id.to_string());
    }
    ScopeKey::Instance
}

/// Latches the stall checkpoint per conversation: hash of the first user
/// message's text, which is constant across a session's turns.
pub(super) fn stall_key(request: &Request) -> u64 {
    let text = request
        .llm_request
        .messages
        .iter()
        .find(|message| message.role == Role::User)
        .and_then(|message| message.text_content("\n"))
        .unwrap_or_default();
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope() -> ScopeKey {
        ScopeKey::Session("s1".to_string())
    }

    #[test]
    fn reserving_spends_the_budget() {
        let budget = ReviewBudget::new(1);
        assert!(!budget.check_exhausted(&scope()));
        let ticket = budget.try_reserve(&scope()).expect("reserved");
        assert!(budget.check_exhausted(&scope()));
        assert!(budget.try_reserve(&scope()).is_none());
        budget.complete_review(&scope(), ticket);
        assert!(budget.check_exhausted(&scope()));
        assert!(budget.try_reserve(&scope()).is_none());
    }

    #[test]
    fn a_refund_reopens_the_budget_until_the_failure_cap() {
        let budget = ReviewBudget::new(1);
        for _ in 0..MAX_FAILED_CONSULTS {
            let ticket = budget.try_reserve(&scope()).expect("reserved");
            budget.refund_failure(&scope(), ticket);
        }
        // Every review was refunded, so it is the failure cap that is spent.
        assert!(budget.check_exhausted(&scope()));
        assert!(budget.try_reserve(&scope()).is_none());
    }

    #[test]
    fn eviction_rearms_a_session_scope_but_never_the_instance() {
        let budget = ReviewBudget::new(1);
        assert!(budget.try_reserve(&scope()).is_some());
        budget.evict_scope(&scope());
        assert!(budget.try_reserve(&scope()).is_some());

        assert!(budget.try_reserve(&ScopeKey::Instance).is_some());
        budget.evict_scope(&ScopeKey::Instance);
        assert!(budget.try_reserve(&ScopeKey::Instance).is_none());
    }

    #[test]
    fn late_refund_from_evicted_generation_cannot_reopen_reused_scope() {
        let budget = ReviewBudget::new(1);
        let stale_ticket = budget
            .try_reserve(&scope())
            .expect("first generation reserved");
        budget.evict_scope(&scope());

        let fresh_ticket = budget.try_reserve(&scope()).expect("reused scope reserved");
        budget.complete_review(&scope(), fresh_ticket);
        assert!(budget.check_exhausted(&scope()));

        budget.refund_failure(&scope(), stale_ticket);
        assert!(budget.check_exhausted(&scope()));
        assert!(budget.try_reserve(&scope()).is_none());
    }

    #[test]
    fn the_stall_latch_admits_one_caller_per_key() {
        let budget = ReviewBudget::new(1);
        assert!(budget.try_mark_stall_fired(7).is_some());
        assert!(budget.try_mark_stall_fired(7).is_none());
        assert!(budget.try_mark_stall_fired(8).is_some());
    }

    #[test]
    fn clearing_the_stall_latch_readmits_the_key_only_for_matching_token() {
        let budget = ReviewBudget::new(1);
        let first = budget.try_mark_stall_fired(7).expect("claimed");
        budget.evict_scope(&scope());
        budget.clear_stall_fired(7, first);
        let replacement = budget.try_mark_stall_fired(7).expect("re-armed");
        assert!(budget.try_mark_stall_fired(7).is_none());

        // Stale latch token cannot clear a replacement claim.
        budget.clear_stall_fired(7, first);
        assert!(budget.try_mark_stall_fired(7).is_none());
        budget.clear_stall_fired(7, replacement);
        assert!(budget.try_mark_stall_fired(7).is_some());
    }
}
