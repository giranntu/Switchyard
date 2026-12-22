// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use libsy::{Algorithm, Call, LibsyError, RuntimeModels};
use switchyard_protocol::{
    Category, ContentBlock, LlmRequest, Message, ModelId, Request, Role, ToolResult, text_request,
};

use crate::{PrefillForward, PrefillRouterAlgo, Result};

struct RecordingForward {
    calls: Arc<AtomicUsize>,
    prompts: Arc<std::sync::Mutex<Vec<String>>>,
}

impl PrefillForward for RecordingForward {
    fn output_count(&self) -> usize {
        2
    }

    fn forward(&mut self, prompts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.prompts
            .lock()
            .expect("test prompts lock")
            .extend_from_slice(prompts);
        Ok(prompts
            .iter()
            .map(|prompt| {
                if prompt.contains("follow-up") {
                    vec![0.1, 0.9]
                } else {
                    vec![0.8, 0.2]
                }
            })
            .collect())
    }

    fn unload(&mut self) -> Result<()> {
        Ok(())
    }
}

fn target_set() -> Vec<ModelId> {
    vec![ModelId::from("small"), ModelId::from("large")]
}

fn forward() -> (
    RecordingForward,
    Arc<AtomicUsize>,
    Arc<std::sync::Mutex<Vec<String>>>,
) {
    let calls = Arc::new(AtomicUsize::new(0));
    let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
    (
        RecordingForward {
            calls: Arc::clone(&calls),
            prompts: Arc::clone(&prompts),
        },
        calls,
        prompts,
    )
}

async fn serve_decision(call: libsy::CallDecision) -> libsy::Result<()> {
    let response = switchyard_protocol::DecisionResponse {
        id: None,
        model: Some(call.model.clone()),
        answers: Default::default(),
        usage: Default::default(),
    };
    call.respond(std::future::ready(Ok(response))).await
}

async fn selected(route: Arc<dyn Algorithm>, request: Request) -> libsy::Result<String> {
    let outcome = libsy::drive(
        route,
        request,
        Arc::new(RuntimeModels::new([(Category::Any, target_set())].into())),
        |call| async move {
            let call = match call {
                Call::Model(call) => *call,
                Call::Decision(call) => return serve_decision(*call).await,
            };
            call.respond(std::future::ready(Ok(switchyard_protocol::Response {
                llm_response: switchyard_protocol::LlmResponse::Agg(
                    switchyard_protocol::text_response(None, "unused"),
                ),
                metadata: None,
                upstream_headers: Default::default(),
            })))
            .await
        },
    )
    .await?;
    Ok(outcome.selected_model_id()?.to_string())
}

fn request(messages: Vec<Message>) -> Request {
    Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: None,
    }
}

#[tokio::test]
async fn empty_trailing_turn_does_not_score_the_previous_exchange() -> libsy::Result<()> {
    let (forward, calls, prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );
    // The newest user turn has no text; the turn before the assistant's reply
    // belongs to a finished exchange and must not be scored in its place.
    let routed = selected(
        route,
        request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "done"),
            Message::text(Role::User, "   "),
        ]),
    )
    .await?;
    assert_eq!(routed, "small");
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert!(prompts.lock().expect("test prompts lock").is_empty());
    Ok(())
}

#[tokio::test]
async fn empty_user_turn_beside_the_person_still_scores_the_person() -> libsy::Result<()> {
    let (forward, _calls, prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );
    // No assistant reply between the two: the empty turn is skipped and the
    // person's text in the same exchange is scored.
    selected(
        route,
        request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::User, "   "),
        ]),
    )
    .await?;
    assert_eq!(
        prompts.lock().expect("test prompts lock").as_slice(),
        ["initial task"]
    );
    Ok(())
}

#[tokio::test]
async fn tool_result_after_the_person_is_walked_past_not_skipped() -> libsy::Result<()> {
    let (forward, _calls, prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );
    // A tool result is a text-less user message inside the current exchange;
    // it must not count as a skipped turn that ends the search at the tool call.
    selected(
        route,
        request(vec![
            Message::text(Role::User, "follow-up task"),
            Message::text(Role::Assistant, "calling a tool"),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "call-1".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "tool output".to_string(),
                    }],
                    is_error: None,
                })],
            ),
        ]),
    )
    .await?;
    assert_eq!(
        prompts.lock().expect("test prompts lock").as_slice(),
        ["follow-up task"]
    );
    Ok(())
}

#[tokio::test]
async fn routes_on_latest_user_text_and_reuses_decision_for_tool_steps() -> libsy::Result<()> {
    let (forward, calls, prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );

    let routed = selected(
        Arc::clone(&route),
        request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "working"),
            Message::text(Role::User, "follow-up task"),
        ]),
    )
    .await?;
    assert_eq!(routed, "large");
    assert_eq!(
        prompts.lock().expect("test prompts lock").as_slice(),
        ["follow-up task"]
    );

    let continuation = selected(
        Arc::clone(&route),
        request(vec![
            Message::text(Role::User, "initial task"),
            Message::text(Role::Assistant, "working"),
            Message::text(Role::User, "follow-up task"),
            Message::text(Role::Assistant, "calling a tool"),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "call-1".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "tool output".to_string(),
                    }],
                    is_error: None,
                })],
            ),
        ]),
    )
    .await?;
    assert_eq!(continuation, "large");
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    let fallback = selected(
        Arc::clone(&route),
        Request {
            llm_request: text_request(Some("auto".to_string()), ""),
            raw_request: None,
            metadata: None,
        },
    )
    .await?;
    assert_eq!(fallback, "small");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    Ok(())
}

#[tokio::test]
async fn session_final_serves_retained_target_then_releases_session_assignment() -> libsy::Result<()>
{
    let (forward, calls, _prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );

    let with_session = |messages: Vec<Message>, session_final: bool| Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some("prefill-session-1".to_string()),
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    };
    let tool_continuation = || {
        vec![
            Message::text(Role::Assistant, "calling tool"),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "call-prefill".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "rows=17".to_string(),
                    }],
                    is_error: None,
                })],
            ),
        ]
    };

    // Prime scores "follow-up" -> "large" and latches the session.
    let primed = selected(
        Arc::clone(&route),
        with_session(vec![Message::text(Role::User, "follow-up task")], false),
    )
    .await?;
    assert_eq!(primed, "large");
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Closing tool continuation still uses the retained "large" target, then releases it.
    let closing = selected(Arc::clone(&route), with_session(tool_continuation(), true)).await?;
    assert_eq!(closing, "large");
    assert_eq!(calls.load(Ordering::Relaxed), 1);

    // Reusing the session ID afterward starts clean without the previous assignment.
    let after_final = selected(route, with_session(tool_continuation(), false)).await?;
    assert_eq!(after_final, "small");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    Ok(())
}

#[tokio::test]
async fn final_release_preserves_unkeyed_fallbacks_and_subagent_isolation() -> libsy::Result<()> {
    let (forward, calls, _prompts) = forward();
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(target_set(), forward).map_err(|error| {
            LibsyError::AlgorithmError {
                message: error.to_string(),
            }
        })?,
    );

    let tool_with_opening = |opening: &str| {
        vec![
            Message::text(Role::User, opening),
            Message::text(Role::Assistant, "calling tool"),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "call-1".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "ok".to_string(),
                    }],
                    is_error: None,
                })],
            ),
        ]
    };
    let tool_only = || {
        vec![
            Message::text(Role::Assistant, "calling tool"),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "call-1".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "ok".to_string(),
                    }],
                    is_error: None,
                })],
            ),
        ]
    };

    // 1. Unkeyed conversations sharing an opening prompt keep their fallback affinity
    //    (0 extra forward calls) when one unkeyed caller sets session_final without a session_id.
    let unkeyed_open = Request {
        llm_request: text_request(Some("auto".to_string()), "follow-up shared"),
        raw_request: None,
        metadata: None,
    };
    assert_eq!(selected(Arc::clone(&route), unkeyed_open).await?, "large");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    let unkeyed_final = Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages: tool_with_opening("follow-up shared"),
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_final: Some(true),
            ..switchyard_protocol::Metadata::default()
        }),
    };
    assert_eq!(selected(Arc::clone(&route), unkeyed_final).await?, "large");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    let unkeyed_peer = Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages: tool_with_opening("follow-up shared"),
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: None,
    };
    assert_eq!(selected(Arc::clone(&route), unkeyed_peer).await?, "large");
    assert_eq!(
        calls.load(Ordering::Relaxed),
        1,
        "peer unkeyed conversation must keep retained fallback without re-scoring"
    );

    // 2. Unidentifiable child cannot clear root or identified-child state; identified child
    //    clears only itself; root clears the session family.
    let build_req = |messages: Vec<Message>,
                     agent_id: Option<&str>,
                     is_subagent: bool,
                     session_final: bool| Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some("sess-family".to_string()),
            agent_id: agent_id.map(str::to_string),
            is_subagent,
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    };

    assert_eq!(
        selected(
            Arc::clone(&route),
            build_req(
                vec![Message::text(Role::User, "follow-up root")],
                None,
                false,
                false
            )
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(
            Arc::clone(&route),
            build_req(
                vec![Message::text(Role::User, "follow-up child")],
                Some("worker-1"),
                true,
                false
            )
        )
        .await?,
        "large"
    );

    // Unidentifiable child (is_subagent = true, agent_id = None) with session_final = true
    // must NOT evict root or worker-1.
    let _ = selected(Arc::clone(&route), build_req(tool_only(), None, true, true)).await?;
    assert_eq!(
        selected(
            Arc::clone(&route),
            build_req(tool_only(), None, false, false)
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(
            Arc::clone(&route),
            build_req(tool_only(), Some("worker-1"), true, false)
        )
        .await?,
        "large"
    );

    // Identified child closing clears only worker-1, keeping root intact.
    assert_eq!(
        selected(
            Arc::clone(&route),
            build_req(tool_only(), Some("worker-1"), true, true)
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(
            Arc::clone(&route),
            build_req(tool_only(), Some("worker-1"), true, false)
        )
        .await?,
        "small"
    );
    assert_eq!(
        selected(
            Arc::clone(&route),
            build_req(tool_only(), None, false, false)
        )
        .await?,
        "large"
    );

    // Root closing clears the root session.
    assert_eq!(
        selected(
            Arc::clone(&route),
            build_req(tool_only(), None, false, true)
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(route, build_req(tool_only(), None, false, false)).await?,
        "small"
    );
    Ok(())
}

#[tokio::test]
async fn overlapping_session_turns_serialize_across_session_final() -> libsy::Result<()> {
    struct GatedForward {
        entered_tx: Option<std::sync::mpsc::SyncSender<()>>,
        release_rx: Option<std::sync::mpsc::Receiver<()>>,
    }

    impl PrefillForward for GatedForward {
        fn output_count(&self) -> usize {
            2
        }

        fn forward(&mut self, prompts: &[String]) -> Result<Vec<Vec<f32>>> {
            if let Some(tx) = self.entered_tx.take() {
                let _ = tx.send(());
            }
            if let Some(rx) = self.release_rx.take() {
                let _ = rx.recv();
            }
            Ok(prompts
                .iter()
                .map(|prompt| {
                    if prompt.contains("follow-up") {
                        vec![0.1, 0.9]
                    } else {
                        vec![0.8, 0.2]
                    }
                })
                .collect())
        }

        fn unload(&mut self) -> Result<()> {
            Ok(())
        }
    }

    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
    let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);
    let route: Arc<dyn Algorithm> = Arc::new(
        PrefillRouterAlgo::from_forward(
            target_set(),
            GatedForward {
                entered_tx: Some(entered_tx),
                release_rx: Some(release_rx),
            },
        )
        .map_err(|error| LibsyError::AlgorithmError {
            message: error.to_string(),
        })?,
    );

    let session_req = |messages: Vec<Message>, session_final: bool| Request {
        llm_request: LlmRequest {
            model: Some("auto".to_string()),
            messages,
            ..LlmRequest::default()
        },
        raw_request: None,
        metadata: Some(switchyard_protocol::Metadata {
            session_id: Some("sess-overlap".to_string()),
            session_final: Some(session_final),
            ..switchyard_protocol::Metadata::default()
        }),
    };
    let continuation = || {
        vec![
            Message::text(Role::Assistant, "tool"),
            Message::new(
                Role::User,
                vec![ContentBlock::ToolResult(ToolResult {
                    tool_call_id: "c1".to_string(),
                    content: vec![ContentBlock::Text {
                        text: "done".to_string(),
                    }],
                    is_error: None,
                })],
            ),
        ]
    };

    // Start slow Turn 1 ("follow-up" -> "large") and block inside forward().
    let slow_turn = tokio::spawn(selected(
        Arc::clone(&route),
        session_req(vec![Message::text(Role::User, "follow-up slow")], false),
    ));
    tokio::task::spawn_blocking(move || entered_rx.recv().expect("entered forward"))
        .await
        .expect("join");

    // Start concurrent Turn 2 (session_final = true) while Turn 1 is still predicting.
    let final_turn = tokio::spawn(selected(
        Arc::clone(&route),
        session_req(continuation(), true),
    ));
    tokio::task::yield_now().await;
    assert!(
        !final_turn.is_finished(),
        "session_final turn must wait for earlier in-flight prediction on the same session"
    );

    // Release Turn 1: Turn 1 latches "large", then Turn 2 serves "large" and clears the session.
    release_tx.send(()).expect("release forward");
    assert_eq!(slow_turn.await.expect("slow join")?, "large");
    assert_eq!(final_turn.await.expect("final join")?, "large");

    // Subsequent continuation sees clean state (Turn 1 did not write after finalization).
    assert_eq!(
        selected(Arc::clone(&route), session_req(continuation(), false)).await?,
        "small"
    );

    // Reusing the session ID for a new user turn retains "large" cleanly across continuations.
    assert_eq!(
        selected(
            Arc::clone(&route),
            session_req(vec![Message::text(Role::User, "follow-up reused")], false),
        )
        .await?,
        "large"
    );
    assert_eq!(
        selected(route, session_req(continuation(), false)).await?,
        "large"
    );
    Ok(())
}
