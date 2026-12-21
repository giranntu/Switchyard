// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public factory contracts for configured routes without provider clients.

use std::sync::Arc;

use switchyard_protocol::{Category, Metadata, ModelId, Request, text_request};
use switchyard_runner::{AlgorithmFactory, Runner};

const MISSING_KEY: &str = "SWITCHYARD_FACTORY_TEST_KEY_THAT_IS_NOT_SET";
const DEPLOYMENT: &str = r#"
schema_version = 1
[llm_clients.answers]
format = "openai_chat"
base_url = "https://example.test/v1"
api_key_env = "SWITCHYARD_FACTORY_TEST_KEY_THAT_IS_NOT_SET"
[targets]
fast = { id = "upstream/fast", llm_client = "answers" }
capable = { id = "upstream/capable", llm_client = "answers" }
[decision_clients.judge]
format = "openai_decisions"
endpoint = "https://example.test/v1/decisions"
api_key_env = "SWITCHYARD_FACTORY_TEST_KEY_THAT_IS_NOT_SET"
timeout_ms = 2000
[decision_targets.judge]
id = "upstream/judge"
decision_client = "judge"
[routes.parent]
id = "public/main"
type = "passthrough"
target = "fast"
[routes.parent.subagents]
type = "passthrough"
target = "capable"
[routes.classifier]
id = "public/classify"
type = "llm_classifier"
classifier_target = "judge"
strong_target = "capable"
weak_target = "fast"
[routes.classifier.decision]
cutoff = 0.7
"#;

#[test]
fn full_deployment_builds_without_provider_credentials() {
    assert!(std::env::var_os(MISSING_KEY).is_none());
    let factory = AlgorithmFactory::from_toml(DEPLOYMENT).expect("deployment should parse");
    let algorithms = factory.build().expect("algorithms need no provider keys");
    assert_eq!(
        algorithms.keys().map(String::as_str).collect::<Vec<_>>(),
        ["public/classify", "public/main"]
    );
    let (algorithm, models) = &algorithms["public/classify"];
    assert_eq!(algorithm.name(), "llm_task_classifier");
    assert_eq!(
        models.models_for(&Category::Judge),
        [ModelId::from("upstream/judge")]
    );
    assert_eq!(
        models.models_for(&Category::Capable),
        [ModelId::from("capable")]
    );
    assert_eq!(
        models.models_for(&Category::Efficient),
        [ModelId::from("fast")]
    );
    assert_eq!(
        models.models_for(&Category::Any),
        [ModelId::from("fast"), ModelId::from("capable")]
    );

    for (target, provider) in [
        ("fast", "upstream/fast"),
        ("capable", "upstream/capable"),
        ("upstream/judge", "upstream/judge"),
    ] {
        assert_eq!(
            models.provider_model(&ModelId::from(target)).as_str(),
            provider
        );
    }

    let configured = factory.build_configured().expect("configured handles");
    let parent = configured["public/main"].target_models();
    assert_eq!(
        parent.keys().map(ModelId::as_str).collect::<Vec<_>>(),
        ["capable", "fast"]
    );
    assert_eq!(parent[&ModelId::from("capable")].client, "answers");
    assert_eq!(parent[&ModelId::from("capable")].id, "upstream/capable");
    let judged = configured["public/classify"].target_models();
    assert_eq!(judged[&ModelId::from("upstream/judge")].client, "judge");
    assert!(!judged.contains_key(&ModelId::from("judge")));

    let error = Runner::from_toml(DEPLOYMENT)
        .err()
        .expect("the native runner still requires configured credentials");
    assert!(error.to_string().contains(MISSING_KEY), "{error}");
}

#[tokio::test]
async fn configured_parent_and_subagent_targets_stay_separate() {
    let mut algorithms = AlgorithmFactory::from_toml(DEPLOYMENT)
        .expect("deployment should parse")
        .build()
        .expect("algorithms should build");
    let (algorithm, models) = algorithms.remove("public/main").expect("public route id");
    assert_eq!(models.models_for(&Category::Any), [ModelId::from("fast")]);
    assert_eq!(
        models.subagent_models_for(&Category::Any),
        [ModelId::from("capable")]
    );
    let models = Arc::new(models);
    for (delegated, selected) in [(false, "fast"), (true, "capable")] {
        let request = Request {
            llm_request: text_request(Some("public/main".to_string()), "hello"),
            metadata: delegated.then(|| Metadata {
                session_id: Some("task".to_string()),
                agent_id: Some("child".to_string()),
                is_subagent: true,
                is_delegated_work: true,
                ..Metadata::default()
            }),
            ..Request::default()
        };
        let outcome = libsy::drive(
            Arc::clone(&algorithm),
            request,
            Arc::clone(&models),
            |_| async { panic!("passthrough must not dispatch provider calls") },
        )
        .await
        .expect("configured route should resolve");
        assert_eq!(outcome.selected_model_ids, [ModelId::from(selected)]);
        assert!(outcome.response.is_none());
    }
}

#[test]
fn invalid_routing_configuration_is_rejected() {
    for (source, expected) in [
        (
            format!(
                "{DEPLOYMENT}\n[routes.parent.eligibility]\nrequire_explicit_requirements = true\n"
            ),
            "target eligibility requires Runner admission",
        ),
        (
            DEPLOYMENT.replacen("target = \"fast\"", "target = \"missing\"", 1),
            "unknown target missing",
        ),
        (
            DEPLOYMENT.replace("id = \"public/classify\"", "id = \"public/main\""),
            "route ids must be unique",
        ),
        (
            DEPLOYMENT.replace(
                "type = \"passthrough\"",
                "type = \"passthrough\"\nbogus = true",
            ),
            "bogus",
        ),
        (
            DEPLOYMENT.replace(
                "weak_target = \"fast\"\n",
                "weak_target = \"fast\"\nunmatched_steps = 2\n",
            ),
            "decision cannot use LLM judge settings",
        ),
    ] {
        let error = AlgorithmFactory::from_toml(&source)
            .and_then(|factory| factory.build())
            .err()
            .expect("invalid deployment should fail");
        assert!(error.to_string().contains(expected), "{error}");
    }
}

const TEAM: &str = r#"
[teams.coding]
lead = "capable"
[teams.coding.roles.review]
target = "fast"
description = "Check regressions."
when = "After implementation."
"#;

#[test]
fn team_aliases_share_the_route_catalog_without_reading_credentials() {
    let source = format!("{DEPLOYMENT}{TEAM}{}", TEAM.replace("coding", "testing"));
    let factory = AlgorithmFactory::from_toml(&source).unwrap();
    let algorithms = factory.build().unwrap();
    let routes = switchyard_runner::route_targets(&source).unwrap();
    assert_eq!(algorithms.len(), 6);
    assert_eq!(routes.len(), algorithms.len());
    assert!(algorithms.contains_key("public/main"));
    assert!(factory.team("unknown").is_none());
    for name in ["coding", "testing"] {
        let team = factory.team(name).unwrap();
        for (role, target) in [("lead", "capable"), ("review", "fast")] {
            let alias = &team[role].model;
            assert_eq!(alias, &format!("{name}.{role}"));
            assert!(algorithms.contains_key(alias));
            let route = routes.iter().find(|r| r.id.as_str() == alias).unwrap();
            assert_eq!(route.kind, "passthrough");
            assert_eq!(route.answer_targets[0].name, target);
        }
    }
    assert!(
        switchyard_runner::api_key_variables(&source)
            .unwrap()
            .contains(MISSING_KEY)
    );
}

#[test]
fn malformed_teams_and_alias_collisions_fail_at_load_time() {
    for invalid in [
        TEAM.replace("coding", "bad-name"),
        TEAM.replace("roles.review", "roles.lead"),
        TEAM.replace("roles.review", "roles.\"two.parts\""),
        TEAM.replace("capable", "missing"),
        TEAM.replace("fast", "missing"),
        TEAM.replace("After implementation.", " "),
        TEAM.replace("description", "instructions"),
        TEAM.replace("target", "route"),
        format!("{TEAM}\n[routes.\"coding.review\"]\nid = 'other'\ntype = 'noop'"),
        format!("{TEAM}\n[routes.other]\nid = 'coding.lead'\ntype = 'noop'"),
    ] {
        let source = format!("{DEPLOYMENT}{invalid}");
        assert!(AlgorithmFactory::from_toml(&source).is_err(), "{invalid}");
    }
}

#[tokio::test]
async fn configured_algorithm_carries_host_state_across_handles_and_rejects_cache_aware() {
    use futures_util::StreamExt;
    use libsy::{State, Step};
    use switchyard_protocol::{ContentBlock, LlmRequest, Message, Role, ToolCall, ToolResult};

    let toml = r#"
schema_version = 1

[llm_clients.standard]
format = "openai_chat"
base_url = "https://standard.invalid/v1"
api_key_env = "SWITCHYARD_FACTORY_UNUSED_KEY"

[targets]
fast = { id = "provider/fast", llm_client = "standard" }
balanced = { id = "provider/balanced", llm_client = "standard" }
capable = { id = "provider/capable", llm_client = "standard" }

[routes.pooled]
id = "switchyard/pooled"
type = "stage_router"
efficient_target = "fast"
capable_target = "capable"
picker = "efficient_first"
confidence_threshold = 0.5
hold_turns = 2

[routes.pooled.pool]
targets = ["fast", "balanced", "capable"]

[routes.cached]
id = "switchyard/cached"
type = "stage_router"
efficient_target = "fast"
capable_target = "capable"
picker = "efficient_first"
confidence_threshold = 0.5
cache_aware = true
"#;

    let mut pod_a = AlgorithmFactory::from_toml(toml)
        .expect("deployment should parse")
        .build_configured()
        .expect("configured handles should build");
    let mut pod_b = AlgorithmFactory::from_toml(toml)
        .expect("deployment should parse")
        .build_configured()
        .expect("configured handles should build");

    let cached = pod_a.remove("switchyard/cached").expect("cached route");
    assert!(!cached.supports_host_state());
    let mut rejected = cached
        .run_stream_with_host_state(Request::default(), State::default())
        .expect("eligibility check should pass before stream item");
    let err: libsy::LibsyError = match rejected.next().await {
        Some(Err(err)) => err,
        _ => panic!("cache_aware stage_router must reject caller-managed state"),
    };
    assert!(
        err.to_string().contains("tracks completed calls"),
        "unexpected error: {err}"
    );

    let pooled_a = pod_a.remove("switchyard/pooled").expect("pooled route");
    let pooled_b = pod_b.remove("switchyard/pooled").expect("pooled route");
    assert!(pooled_a.supports_host_state());

    let session_meta = Some(Metadata {
        session_id: Some("sess-pool-1".to_string()),
        ..Metadata::default()
    });
    let opening_req = Request {
        llm_request: text_request(Some("switchyard/pooled".to_string()), "implement feature"),
        metadata: session_meta.clone(),
        ..Request::default()
    };
    let mut s1 = pooled_a
        .run_stream_with_host_state(opening_req.clone(), State::default())
        .expect("opening stream");
    let Some(Ok(Step::Done(opening))) = s1.next().await else {
        panic!("expected Done step on opening turn");
    };
    assert_eq!(opening.selected_model_ids[0], ModelId::from("balanced"));

    let failed_tool_req = Request {
        llm_request: LlmRequest {
            model: Some("switchyard/pooled".to_string()),
            messages: vec![
                Message::new(
                    Role::User,
                    vec![ContentBlock::Text {
                        text: "implement feature".to_string(),
                    }],
                ),
                Message::new(
                    Role::Assistant,
                    vec![ContentBlock::ToolCall(ToolCall {
                        id: "call-1".to_string(),
                        name: "Bash".to_string(),
                        arguments: serde_json::json!({"command": "cargo test"}),
                    })],
                ),
                Message::new(
                    Role::Tool,
                    vec![ContentBlock::ToolResult(ToolResult {
                        tool_call_id: "call-1".to_string(),
                        content: vec![ContentBlock::Text {
                            text: "fatal runtime error: out of memory".to_string(),
                        }],
                        is_error: Some(true),
                    })],
                ),
            ],
            ..LlmRequest::default()
        },
        metadata: session_meta.clone(),
        ..Request::default()
    };
    let mut s2 = pooled_a
        .run_stream_with_host_state(failed_tool_req, opening.state)
        .expect("escalation stream");
    let Some(Ok(Step::Done(escalated))) = s2.next().await else {
        panic!("expected Done step after critical failure");
    };
    assert_eq!(escalated.selected_model_ids[0], ModelId::from("capable"));

    let benign_tool_req = Request {
        llm_request: LlmRequest {
            model: Some("switchyard/pooled".to_string()),
            messages: vec![
                Message::new(
                    Role::User,
                    vec![ContentBlock::Text {
                        text: "implement feature".to_string(),
                    }],
                ),
                Message::new(
                    Role::Assistant,
                    vec![ContentBlock::ToolCall(ToolCall {
                        id: "call-2".to_string(),
                        name: "Bash".to_string(),
                        arguments: serde_json::json!({"command": "echo ok"}),
                    })],
                ),
                Message::new(
                    Role::Tool,
                    vec![ContentBlock::ToolResult(ToolResult {
                        tool_call_id: "call-2".to_string(),
                        content: vec![ContentBlock::Text {
                            text: "ok".to_string(),
                        }],
                        is_error: Some(false),
                    })],
                ),
            ],
            ..LlmRequest::default()
        },
        metadata: session_meta,
        ..Request::default()
    };

    // Independent pod_b routes to fast with empty state, and honors capable hold_turns
    // when supplied escalated.state even with the same session_id.
    let mut s3 = pooled_b
        .run_stream_with_host_state(benign_tool_req.clone(), State::default())
        .expect("fresh stream on pod_b");
    let Some(Ok(Step::Done(fresh))) = s3.next().await else {
        panic!("expected Done step on fresh pod_b");
    };
    assert_eq!(fresh.selected_model_ids[0], ModelId::from("balanced"));

    let mut s4 = pooled_b
        .run_stream_with_host_state(benign_tool_req, escalated.state)
        .expect("resumed stream on pod_b");
    let Some(Ok(Step::Done(resumed))) = s4.next().await else {
        panic!("expected Done step on resumed pod_b");
    };
    assert_eq!(resumed.selected_model_ids[0], ModelId::from("capable"));

    // Task-scoped eligibility retains requirements in process memory and must fail closed
    // when caller-managed state is requested, whereas request-scoped eligibility succeeds.
    let task_scoped_toml = format!(
        "{DEPLOYMENT}\n[routes.parent.eligibility]\nscope = \"task\"\nrequire_explicit_requirements = false\n"
    );
    let task_handle = AlgorithmFactory::from_toml(&task_scoped_toml)
        .expect("task-scoped deployment should parse")
        .build_configured()
        .expect("task-scoped handle should build")
        .remove("public/main")
        .expect("route should exist");
    assert!(!task_handle.supports_host_state());
    let task_err =
        match task_handle.run_stream_with_host_state(Request::default(), State::default()) {
            Err(err) => err,
            Ok(_) => panic!("task-scoped eligibility must reject caller-managed state"),
        };
    assert!(
        task_err
            .to_string()
            .contains("task-scoped target eligibility"),
        "unexpected error: {task_err}"
    );
}
