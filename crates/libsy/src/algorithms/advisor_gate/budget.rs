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

/// Non-inserting fence captured when a `session_final` turn enters `route`.
pub(super) struct FinalFence {
    entry_epoch: u64,
    started_unbound: bool,
    bound_generation: Mutex<Option<ScopeGeneration>>,
}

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
    retired_epochs: HashMap<ScopeKey, u64>,
    active_unbound_fences: HashMap<ScopeKey, usize>,
    stall_fired: HashMap<u64, StallLatch>,
    next_id: u64,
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

    fn alloc_id(state: &mut GateState) -> u64 {
        state.next_id = state.next_id.wrapping_add(1);
        state.next_id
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

    /// Captures the scope's current generation without inserting a ledger or evicting peers.
    pub(super) fn begin_final_fence(&self, scope: &ScopeKey) -> Option<FinalFence> {
        if *scope == ScopeKey::Instance {
            return None;
        }
        let mut state = self.state.lock();
        let entry_epoch = Self::alloc_id(&mut state);
        let entry_gen = state.scopes.get(scope).map(|entry| entry.generation);
        let started_unbound = entry_gen.is_none();
        if started_unbound {
            *state
                .active_unbound_fences
                .entry(scope.clone())
                .or_insert(0) += 1;
        }
        Some(FinalFence {
            entry_epoch,
            started_unbound,
            bound_generation: Mutex::new(entry_gen),
        })
    }

    /// Reserves a review until the consult completes, fails, or is cancelled.
    ///
    /// When `final_fence` is present and the scope's captured generation has already been
    /// retired, returns `None` without creating an unowned ledger.
    pub(super) fn try_reserve_for_turn(
        &self,
        scope: &ScopeKey,
        final_fence: Option<&FinalFence>,
    ) -> Option<ReservationId> {
        let mut state = self.state.lock();
        if let Some(fence) = final_fence {
            let mut bound = fence.bound_generation.lock();
            match *bound {
                Some(expected) => {
                    if state.scopes.get(scope).map(|entry| entry.generation) != Some(expected) {
                        return None;
                    }
                }
                None => {
                    if state.retired_epochs.get(scope).copied().unwrap_or(0) > fence.entry_epoch {
                        return None;
                    }
                    Self::ensure_scope_capacity(&mut state, scope);
                    let generation = Self::get_or_insert_scope(&mut state, scope).generation;
                    *bound = Some(generation);
                }
            }
        } else {
            Self::ensure_scope_capacity(&mut state, scope);
            let _ = Self::get_or_insert_scope(&mut state, scope);
        }

        let max_reviews = self.max_reviews;
        let entry = state.scopes.get(scope)?;
        if entry.reviews_exhausted(max_reviews) || entry.failed_consults >= MAX_FAILED_CONSULTS {
            return None;
        }
        let ticket = ReservationId(Self::alloc_id(&mut state));
        let entry = state.scopes.get_mut(scope)?;
        entry.active_reservations.insert(ticket);
        Some(ticket)
    }

    #[cfg(test)]
    pub(super) fn try_reserve(&self, scope: &ScopeKey) -> Option<ReservationId> {
        self.try_reserve_for_turn(scope, None)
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
            Self::record_retired_epoch(state, &key);
            state.scopes.remove(&key);
        }
    }

    fn get_or_insert_scope<'a>(state: &'a mut GateState, scope: &ScopeKey) -> &'a mut ScopeState {
        let GateState {
            scopes, next_id, ..
        } = state;
        scopes.entry(scope.clone()).or_insert_with(|| {
            *next_id = next_id.wrapping_add(1);
            ScopeState::new(ScopeGeneration(*next_id))
        })
    }

    fn prune_retired_epochs(state: &mut GateState, keep: Option<&ScopeKey>) {
        while state.retired_epochs.len() > MAX_TRACKED_SCOPES {
            let Some(oldest) = state
                .retired_epochs
                .iter()
                .filter(|(key, _)| {
                    Some(*key) != keep && !state.active_unbound_fences.contains_key(*key)
                })
                .min_by_key(|(_, epoch)| *epoch)
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            state.retired_epochs.remove(&oldest);
        }
    }

    fn record_retired_epoch(state: &mut GateState, scope: &ScopeKey) {
        let epoch = Self::alloc_id(state);
        state.retired_epochs.insert(scope.clone(), epoch);
        Self::prune_retired_epochs(state, Some(scope));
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

    /// Retires the scope ledger bound to `fence`, leaving any replacement session intact.
    pub(super) fn finish_final_fence(&self, scope: &ScopeKey, fence: &FinalFence) {
        if *scope == ScopeKey::Instance {
            return;
        }
        let mut state = self.state.lock();
        if fence.started_unbound
            && let Some(active) = state.active_unbound_fences.get_mut(scope)
        {
            *active = active.saturating_sub(1);
            if *active == 0 {
                state.active_unbound_fences.remove(scope);
            }
        }
        let bound = *fence.bound_generation.lock();
        match bound {
            Some(expected) => {
                if state.scopes.get(scope).map(|entry| entry.generation) == Some(expected) {
                    state.scopes.remove(scope);
                    Self::record_retired_epoch(&mut state, scope);
                }
            }
            None => {
                if state.retired_epochs.get(scope).copied().unwrap_or(0) <= fence.entry_epoch {
                    state.scopes.remove(scope);
                    Self::record_retired_epoch(&mut state, scope);
                }
            }
        }
        Self::prune_retired_epochs(&mut state, None);
    }

    #[cfg(test)]
    pub(super) fn evict_scope(&self, scope: &ScopeKey) {
        if *scope == ScopeKey::Instance {
            return;
        }
        let mut state = self.state.lock();
        state.scopes.remove(scope);
        Self::record_retired_epoch(&mut state, scope);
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
        let latch = StallLatch(Self::alloc_id(&mut state));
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
    fn non_consulting_final_fence_does_not_evict_peers_at_capacity() {
        let budget = ReviewBudget::new(1);
        for idx in 0..MAX_TRACKED_SCOPES {
            let peer = ScopeKey::Session(format!("peer-{idx}"));
            let ticket = budget.try_reserve(&peer).expect("peer reserved");
            budget.complete_review(&peer, ticket);
        }

        // An untracked session_final turn that never calls try_reserve_for_turn
        // must not create a scope ledger or evict any existing peer's budget.
        let untracked = ScopeKey::Session("untracked-final".to_string());
        let fence = budget.begin_final_fence(&untracked).expect("fence");
        budget.finish_final_fence(&untracked, &fence);

        for idx in 0..MAX_TRACKED_SCOPES {
            let peer = ScopeKey::Session(format!("peer-{idx}"));
            assert!(
                budget.check_exhausted(&peer),
                "peer-{idx} must retain its spent budget"
            );
        }
    }

    #[test]
    fn stale_final_fence_after_eviction_creates_no_unowned_ledger() {
        let budget = ReviewBudget::new(1);
        let s = scope();

        // Seed generation A, then let overlapping final routes F1 and F2 snapshot A.
        let seed = budget.try_reserve(&s).expect("seed");
        budget.cancel_reservation(&s, seed);
        let f1 = budget.begin_final_fence(&s).expect("f1");
        let f2 = budget.begin_final_fence(&s).expect("f2");

        // F2 finishes first and retires generation A.
        budget.finish_final_fence(&s, &f2);

        // F1 resumes and tries to reserve: generation A is gone, so F1 must NOT
        // create ledger B or consume the next session's review budget.
        assert!(budget.try_reserve_for_turn(&s, Some(&f1)).is_none());
        budget.finish_final_fence(&s, &f1);

        // Next session reusing `s` gets its full review budget.
        assert!(!budget.check_exhausted(&s));
        assert!(budget.try_reserve(&s).is_some());
    }

    #[test]
    fn capacity_eviction_and_retirement_churn_preserve_successor_ledger() {
        let budget = ReviewBudget::new(1);
        let s = scope();

        // Scenario 1: unbound F begins while S is absent; S completes a review, is evicted
        // by 1,023 active peers + 1 new peer, S is recreated and completes a review, then F ends.
        let f_cap = budget.begin_final_fence(&s).expect("f_cap");
        let first_t = budget.try_reserve(&s).expect("first S");
        budget.complete_review(&s, first_t);

        let mut held = Vec::new();
        for idx in 0..(MAX_TRACKED_SCOPES - 1) {
            let peer = ScopeKey::Session(format!("active-peer-{idx}"));
            held.push((peer.clone(), budget.try_reserve(&peer).expect("peer")));
        }
        let overflow_peer = ScopeKey::Session("overflow-peer".to_string());
        let overflow_t = budget.try_reserve(&overflow_peer).expect("overflow");
        budget.cancel_reservation(&overflow_peer, overflow_t);
        for (peer, t) in held {
            budget.cancel_reservation(&peer, t);
        }

        // Replacement session on S completes its review; delayed f_cap must NOT delete it.
        let replacement_t = budget.try_reserve(&s).expect("replacement S");
        budget.complete_review(&s, replacement_t);
        budget.finish_final_fence(&s, &f_cap);
        assert!(budget.check_exhausted(&s));

        // Scenario 2: F1 and F2 begin while S2 is absent; F2 retires S2, successor spends S2,
        // 2,000 unrelated final turns churn retired_epochs, then F1 finishes — S2 stays spent.
        let s2 = ScopeKey::Session("s2".to_string());
        let f1 = budget.begin_final_fence(&s2).expect("f1");
        let f2 = budget.begin_final_fence(&s2).expect("f2");
        budget.finish_final_fence(&s2, &f2);
        let s2_succ = budget.try_reserve(&s2).expect("s2 successor");
        budget.complete_review(&s2, s2_succ);
        for idx in 0..(MAX_TRACKED_SCOPES * 2) {
            let churn = ScopeKey::Session(format!("churn-{idx}"));
            let cf = budget.begin_final_fence(&churn).expect("cf");
            budget.finish_final_fence(&churn, &cf);
        }
        budget.finish_final_fence(&s2, &f1);
        assert!(budget.check_exhausted(&s2));
        assert!(budget.state.lock().retired_epochs.len() <= MAX_TRACKED_SCOPES);
    }

    /// Finite-state model check enumerating all valid interleavings of a non-final turn `T`,
    /// two overlapping final turns `F1` and `F2`, and a successor session on the same scope.
    #[test]
    fn exhaustive_final_interleavings_never_leak_ledgers_or_starve_successor() {
        #[derive(Clone, Copy)]
        enum Outcome {
            SkipReserve,
            Complete,
            Fail,
            Cancel,
        }

        // Step IDs:
        // 0: T enters & acts, 1: F1 begin_fence, 2: F1 reserve/act, 3: F1 finish_fence,
        // 4: F2 begin_fence, 5: F2 reserve/act, 6: F2 finish_fence.
        fn valid_schedules() -> Vec<Vec<u8>> {
            let mut out = Vec::new();
            fn dfs(cur: &mut Vec<u8>, mask: u8, out: &mut Vec<Vec<u8>>) {
                if mask == 0b111_1111 {
                    out.push(cur.clone());
                    return;
                }
                for step in 0..7u8 {
                    if (mask & (1 << step)) != 0 {
                        continue;
                    }
                    let prereq_ok = match step {
                        2 => (mask & (1 << 1)) != 0,
                        3 => (mask & (1 << 2)) != 0,
                        5 => (mask & (1 << 4)) != 0,
                        6 => (mask & (1 << 5)) != 0,
                        _ => true,
                    };
                    if prereq_ok {
                        cur.push(step);
                        dfs(cur, mask | (1 << step), out);
                        cur.pop();
                    }
                }
            }
            dfs(&mut Vec::new(), 0, &mut out);
            out
        }

        let schedules = valid_schedules();
        assert_eq!(schedules.len(), 140);
        let outcomes = [
            Outcome::SkipReserve,
            Outcome::Complete,
            Outcome::Fail,
            Outcome::Cancel,
        ];

        for t_out in outcomes {
            for f1_out in outcomes {
                for f2_out in outcomes {
                    for sched in &schedules {
                        let budget = ReviewBudget::new(1);
                        let s = scope();
                        let mut f1_fence: Option<FinalFence> = None;
                        let mut f2_fence: Option<FinalFence> = None;

                        let act = |out: Outcome, fence: Option<&FinalFence>| {
                            if matches!(out, Outcome::SkipReserve) {
                                return;
                            }
                            if let Some(ticket) = budget.try_reserve_for_turn(&s, fence) {
                                match out {
                                    Outcome::SkipReserve => {}
                                    Outcome::Complete => budget.complete_review(&s, ticket),
                                    Outcome::Fail => budget.refund_failure(&s, ticket),
                                    Outcome::Cancel => budget.cancel_reservation(&s, ticket),
                                }
                            }
                        };

                        for &step in sched {
                            match step {
                                0 => act(t_out, None),
                                1 => f1_fence = budget.begin_final_fence(&s),
                                2 => act(f1_out, f1_fence.as_ref()),
                                3 => {
                                    if let Some(ref f) = f1_fence {
                                        budget.finish_final_fence(&s, f);
                                    }
                                }
                                4 => f2_fence = budget.begin_final_fence(&s),
                                5 => act(f2_out, f2_fence.as_ref()),
                                6 => {
                                    if let Some(ref f) = f2_fence {
                                        budget.finish_final_fence(&s, f);
                                    }
                                }
                                _ => unreachable!(),
                            }
                        }

                        let pos = |target: u8| sched.iter().position(|&x| x == target).unwrap_or(0);
                        let (pos_t, pos_f1_beg, pos_f1_end, pos_f2_beg, pos_f2_end) =
                            (pos(0), pos(1), pos(3), pos(4), pos(6));

                        if pos_t < pos_f1_end.min(pos_f2_end) {
                            // `T` belonged to the closing session, and both F1 and F2 have now
                            // finished: zero unowned ledger may remain, so a successor session
                            // MUST receive its full review budget.
                            assert!(
                                !budget.check_exhausted(&s),
                                "successor starved on schedule {sched:?}"
                            );
                            assert!(
                                budget.try_reserve(&s).is_some(),
                                "successor failed to reserve on schedule {sched:?}"
                            );
                        } else if matches!(t_out, Outcome::Complete)
                            && ((pos_f1_end < pos_t
                                && pos_f2_beg < pos_f1_end
                                && pos_t < pos_f2_end)
                                || (pos_f2_end < pos_t
                                    && pos_f1_beg < pos_f2_end
                                    && pos_t < pos_f1_end))
                        {
                            // First final turn retired session 1 while the second final turn was
                            // already in flight; `T` then started session 2 and completed its review
                            // BEFORE the delayed second final turn finished. Session 2's completed
                            // review MUST NOT be wiped by the delayed final turn!
                            assert!(
                                budget.check_exhausted(&s),
                                "delayed final wiped successor ledger on schedule {sched:?}"
                            );
                        }
                    }
                }
            }
        }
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

        budget.clear_stall_fired(7, first);
        assert!(budget.try_mark_stall_fired(7).is_none());
        budget.clear_stall_fired(7, replacement);
        assert!(budget.try_mark_stall_fired(7).is_some());
    }
}
