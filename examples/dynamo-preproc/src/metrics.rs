// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prometheus pool observations and process-local request accounting.

use anyhow::{Context, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap},
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use switchyard_protocol::{InfraSignals, ModelId, ModelInfraSignals, PoolLoad};
use switchyard_runner::{Route, Runner};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    endpoint: String,
    poll_interval_ms: u64,
    timeout_ms: u64,
    models: Vec<Model>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Engine {
    #[default]
    Sglang,
    Vllm,
}

impl Engine {
    const fn metric_names(self) -> (&'static str, &'static str) {
        match self {
            Self::Sglang => ("sglang:num_queue_reqs", "sglang:num_running_reqs"),
            Self::Vllm => ("vllm:num_requests_waiting", "vllm:num_requests_running"),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    model: ModelId,
    /// Prometheus labels selecting the model pool.
    selector: String,
    #[serde(default)]
    engine: Engine,
}

#[derive(Deserialize)]
struct Response {
    status: String,
    data: Vector,
    #[serde(default)]
    warnings: Vec<String>,
}

#[derive(Deserialize)]
struct Vector {
    result: Vec<Sample>,
}

#[derive(Deserialize)]
struct Sample {
    value: (f64, String),
}

struct Collector {
    config: Config,
    client: reqwest::Client,
}

impl Collector {
    fn load(path: &Path) -> anyhow::Result<Self> {
        let config: Config = toml::from_str(&std::fs::read_to_string(path)?)?;
        ensure!(
            config.poll_interval_ms > 0
                && config.timeout_ms > 0
                && config.timeout_ms <= config.poll_interval_ms
                && !config.models.is_empty(),
            "invalid collection limits"
        );
        let mut models = BTreeSet::new();
        for model in &config.models {
            ensure!(
                !model.selector.trim().is_empty() && models.insert(&model.model),
                "selectors must be nonempty and models unique"
            );
        }
        let url = reqwest::Url::parse(&config.endpoint)?;
        ensure!(
            matches!(url.scheme(), "http" | "https")
                && url.username().is_empty()
                && url.password().is_none(),
            "invalid Prometheus endpoint"
        );
        let client = reqwest::Client::builder()
            .timeout(Duration::from_millis(config.timeout_ms))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self { config, client })
    }

    async fn query(&self, query: String, time: &str) -> anyhow::Result<f64> {
        let mut url = reqwest::Url::parse(&self.config.endpoint)?;
        url.query_pairs_mut()
            .extend_pairs([("query", query.as_str()), ("time", time)]);
        let response: Response = self
            .client
            .get(url)
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        ensure!(
            response.status == "success" && response.warnings.is_empty(),
            "incomplete Prometheus response"
        );
        let [sample] = response.data.result.as_slice() else {
            anyhow::bail!("expected one pool aggregate");
        };
        let value: f64 = sample.value.1.parse()?;
        ensure!(value.is_finite() && value >= 0.0, "invalid pool metric");
        Ok(value)
    }

    async fn collect(&self, model: &Model) -> anyhow::Result<PoolLoad> {
        let started = Instant::now();
        let time = SystemTime::now()
            .duration_since(UNIX_EPOCH)?
            .as_secs_f64()
            .to_string();
        let selector = &model.selector;
        let (queue_metric, running_metric) = model.engine.metric_names();
        let queue = format!("{queue_metric}{{{selector}}}");
        let running = format!("{running_metric}{{{selector}}}");
        // Aggregated samples carry query time; freshness needs the original scrape times.
        let (min_waiting, max_waiting, running, queue_age, running_age) = tokio::try_join!(
            self.query(format!("min({queue})"), &time),
            self.query(format!("max({queue})"), &time),
            self.query(format!("sum({running})"), &time),
            self.query(format!("time() - min(timestamp({queue}))"), &time),
            self.query(format!("time() - min(timestamp({running}))"), &time)
        )?;
        Ok(PoolLoad {
            sampled_at: started
                .checked_sub(Duration::try_from_secs_f64(queue_age.max(running_age))?)
                .context("invalid sample age")?,
            min_waiting: count(min_waiting)?,
            max_waiting: count(max_waiting)?,
            running: count(running)?,
        })
    }
}

fn count(value: f64) -> anyhow::Result<u64> {
    ensure!(
        value.is_finite() && value >= 0.0 && value.fract() == 0.0 && value < u64::MAX as f64,
        "invalid count"
    );
    Ok(value as u64)
}

#[derive(Debug)]
struct PoolSlot {
    targets: Vec<ModelId>,
    load: Option<PoolLoad>,
    local_inflight: u64,
}

#[derive(Debug, Default)]
struct MetricsState {
    pools: Vec<PoolSlot>,
    target_to_pool: HashMap<ModelId, usize>,
    unmapped_inflight: HashMap<ModelId, u64>,
}

impl MetricsState {
    fn from_runner(models: &[Model], runner: &Runner) -> Self {
        let mut pools = Vec::with_capacity(models.len());
        let mut target_to_pool = HashMap::new();
        for (idx, model) in models.iter().enumerate() {
            let mut targets = runner.targets_for_provider_model(&model.model);
            if targets.is_empty() && runner.has_target(&model.model) {
                targets.push(model.model.clone());
            }
            if targets.is_empty() {
                tracing::warn!(
                    model = %model.model,
                    "METRICS_CONFIG model matches no route target provider id; spillover signals unavailable"
                );
            }
            for target in &targets {
                target_to_pool.insert(target.clone(), idx);
            }
            pools.push(PoolSlot {
                targets,
                load: None,
                local_inflight: 0,
            });
        }
        Self {
            pools,
            target_to_pool,
            unmapped_inflight: HashMap::new(),
        }
    }

    fn build_signals(&self) -> InfraSignals {
        let mut signals = InfraSignals::new();
        for slot in &self.pools {
            for target in &slot.targets {
                signals.insert(
                    target.clone(),
                    ModelInfraSignals {
                        load: slot.load.clone(),
                        local_inflight: slot.local_inflight,
                    },
                );
            }
        }
        signals
    }
}

pub struct Metrics {
    state: Arc<Mutex<MetricsState>>,
    poller: tokio::task::JoinHandle<()>,
}

impl Metrics {
    pub fn load(path: &Path, runner: &Runner) -> anyhow::Result<Self> {
        let collector = Collector::load(path)?;
        let state = Arc::new(Mutex::new(MetricsState::from_runner(
            &collector.config.models,
            runner,
        )));
        let shared = state.clone();
        let poller = tokio::spawn(async move {
            let mut interval =
                tokio::time::interval(Duration::from_millis(collector.config.poll_interval_ms));
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                for (idx, model) in collector.config.models.iter().enumerate() {
                    let load = collector
                        .collect(model)
                        .await
                        .inspect_err(|error| {
                            tracing::warn!(model = %model.model, %error, "pool metrics unavailable");
                        })
                        .ok();
                    // Clear failed observations without resetting in-flight counts.
                    shared.lock().unwrap_or_else(|p| p.into_inner()).pools[idx].load = load;
                }
            }
        });
        Ok(Self { state, poller })
    }

    pub fn track(
        &self,
        route: &Route,
        outcome: &mut switchyard_runner::RoutingOutcome,
    ) -> anyhow::Result<InFlight> {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let signals = state.build_signals();
        route.apply_infra(outcome, &signals)?;
        let selected = outcome.selected_model_id()?.clone();
        let slot = match state.target_to_pool.get(&selected).copied() {
            Some(idx) => {
                state.pools[idx].local_inflight += 1;
                InFlightSlot::Pool(idx)
            }
            None => {
                *state.unmapped_inflight.entry(selected.clone()).or_default() += 1;
                InFlightSlot::Target(selected)
            }
        };
        Ok(InFlight {
            state: self.state.clone(),
            slot,
        })
    }
}

impl Drop for Metrics {
    fn drop(&mut self) {
        self.poller.abort();
    }
}

#[derive(Debug)]
enum InFlightSlot {
    Pool(usize),
    Target(ModelId),
}

/// Lives until the ExtProc response stream finishes, errors or is dropped.
#[derive(Debug)]
pub struct InFlight {
    state: Arc<Mutex<MetricsState>>,
    slot: InFlightSlot,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match &self.slot {
            InFlightSlot::Pool(idx) => {
                if let Some(pool) = state.pools.get_mut(*idx) {
                    pool.local_inflight -= 1;
                }
            }
            InFlightSlot::Target(target) => {
                if let Some(count) = state.unmapped_inflight.get_mut(target) {
                    *count -= 1;
                }
            }
        }
    }
}

#[cfg(test)]
impl Metrics {
    pub fn empty_for_test() -> Self {
        Self {
            state: Arc::new(Mutex::new(MetricsState::default())),
            poller: tokio::spawn(std::future::pending()),
        }
    }

    pub fn inflight_for_test(&self) -> u64 {
        let state = self.state.lock().unwrap();
        state.pools.iter().map(|p| p.local_inflight).sum::<u64>()
            + state.unmapped_inflight.values().sum::<u64>()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Json, Router, extract::Query, routing::get};
    use serde_json::json;
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn counts_require_finite_nonnegative_integers() {
        for value in [f64::NAN, -1.0, 1.5, f64::INFINITY, u64::MAX as f64] {
            assert!(count(value).is_err());
        }
        assert_eq!(count(0.0).unwrap(), 0);
        assert_eq!(count(8.0).unwrap(), 8);
    }

    #[tokio::test]
    async fn collection_preserves_missing_and_stale_signals() {
        let mode = Arc::new(AtomicUsize::new(0));
        let serving = mode.clone();
        let app = Router::new().route(
            "/api/v1/query",
            get(move |Query(query): Query<BTreeMap<String, String>>| {
                let mode = serving.load(Ordering::SeqCst);
                async move {
                    assert!(query.contains_key("time"));
                    let q = &query["query"];
                    let value = match q.split('(').next().unwrap() {
                        "time" if mode == 3 && q.contains("running") => "10",
                        "time" => "0.01",
                        "min" => "4",
                        "max" => "5",
                        "sum" => "2",
                        _ => panic!("unexpected query: {q}"),
                    };
                    let result = if mode == 1 {
                        vec![]
                    } else {
                        vec![json!({"metric":{}, "value":[1,value]})]
                    };
                    Json(
                        json!({"status":"success","data":{"resultType":"vector","result":result},
                    "warnings": if mode == 2 { vec!["partial response"] } else { vec![] }}),
                    )
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let mut config: Config = toml::from_str(include_str!("../config/metrics.toml")).unwrap();
        config.endpoint = format!("http://{address}/api/v1/query");
        let collector = Collector {
            config,
            client: reqwest::Client::new(),
        };
        for case in 0..4 {
            mode.store(case, Ordering::SeqCst);
            let result = collector.collect(&collector.config.models[0]).await;
            if case == 1 || case == 2 {
                assert!(result.is_err());
            } else {
                let load = result.unwrap();
                assert_eq!(
                    (load.min_waiting, load.max_waiting, load.running),
                    (4, 5, 2)
                );
                assert!(
                    load.sampled_at.elapsed()
                        >= Duration::from_secs_f64(if case == 3 { 10.0 } else { 0.01 })
                );
            }
        }
        server.abort();
    }

    #[tokio::test]
    async fn vllm_and_sglang_engines_query_their_own_prometheus_metrics() {
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let recorded = seen.clone();
        let app = Router::new().route(
            "/api/v1/query",
            get(move |Query(query): Query<BTreeMap<String, String>>| {
                let recorded = recorded.clone();
                async move {
                    let q = query["query"].clone();
                    recorded.lock().unwrap().push(q.clone());
                    let value = if q.starts_with("time()") { "0.01" } else { "3" };
                    Json(json!({
                        "status": "success",
                        "data": {"resultType": "vector", "result": [{"metric": {}, "value": [1, value]}]}
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let config: Config = toml::from_str(&format!(
            r#"
endpoint = "http://{address}/api/v1/query"
poll_interval_ms = 1000
timeout_ms = 500

[[models]]
model = "small-sglang"
selector = 'pool="small"'

[[models]]
model = "large-vllm"
selector = 'pool="large"'
engine = "vllm"
"#
        ))
        .unwrap();
        let collector = Collector {
            config,
            client: reqwest::Client::new(),
        };
        let sglang_load = collector
            .collect(&collector.config.models[0])
            .await
            .unwrap();
        let vllm_load = collector
            .collect(&collector.config.models[1])
            .await
            .unwrap();
        assert_eq!((sglang_load.min_waiting, vllm_load.min_waiting), (3, 3));
        let queries = seen.lock().unwrap().clone();
        assert!(
            queries
                .iter()
                .any(|q| q.contains("sglang:num_queue_reqs{pool=\"small\"}"))
        );
        assert!(
            queries
                .iter()
                .any(|q| q.contains("sglang:num_running_reqs{pool=\"small\"}"))
        );
        assert!(
            queries
                .iter()
                .any(|q| q.contains("vllm:num_requests_waiting{pool=\"large\"}"))
        );
        assert!(
            queries
                .iter()
                .any(|q| q.contains("vllm:num_requests_running{pool=\"large\"}"))
        );
        server.abort();
    }

    #[test]
    fn shipped_task_classifier_spills_aliased_targets_and_caps_capable_inflight() {
        let runner =
            switchyard_runner::Runner::from_toml(include_str!("../config/task-classifier.toml"))
                .unwrap();
        let route = runner.route("auto").unwrap();
        let config: Config = toml::from_str(include_str!("../config/metrics.toml")).unwrap();
        let mut state = MetricsState::from_runner(&config.models, &runner);
        for (idx, waiting) in [(0, 6), (1, 0)] {
            state.pools[idx].load = Some(PoolLoad {
                sampled_at: Instant::now(),
                min_waiting: waiting,
                max_waiting: waiting,
                running: 0,
            });
        }
        let metrics = Metrics {
            state: Arc::new(Mutex::new(state)),
            poller: tokio::runtime::Runtime::new()
                .unwrap()
                .spawn(std::future::pending()),
        };

        let mut o1 = switchyard_runner::RoutingOutcome::route_to(
            "qwen-small".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g1 = metrics.track(route, &mut o1).unwrap();
        assert_eq!(o1.selected_model_id().unwrap(), "qwen-large");

        let mut o2 = switchyard_runner::RoutingOutcome::route_to(
            "qwen-small".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g2 = metrics.track(route, &mut o2).unwrap();
        assert_eq!(o2.selected_model_id().unwrap(), "qwen-large");

        let mut o3 = switchyard_runner::RoutingOutcome::route_to(
            "qwen-small".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g3 = metrics.track(route, &mut o3).unwrap();
        assert_eq!(o3.selected_model_id().unwrap(), "qwen-small");

        drop((g1, g2, g3));
        assert_eq!(metrics.inflight_for_test(), 0);
    }

    #[test]
    fn colliding_target_and_provider_names_do_not_cross_pools_for_load_or_inflight() {
        let runner = switchyard_runner::Runner::from_toml(
            r#"
schema_version = 1

[llm_clients.dynamo]
format = "openai_chat"
base_url = "http://gateway.invalid/v1"

[targets.fast]
id = "provider/fast"
llm_client = "dynamo"

[targets."provider/unrelated"]
id = "provider/capable"
llm_client = "dynamo"

[targets.unrelated]
id = "provider/unrelated"
llm_client = "dynamo"

[routes.task]
id = "auto"
type = "llm_classifier"
mode = "capability"
classifier_target = "provider/unrelated"
weak_target = "fast"
strong_target = "provider/unrelated"
base_threshold = 0.5

[routes.task.infra]
max_signal_age_ms = 3000
min_waiting_requests = 4
max_capable_inflight = 1

[routes.other]
id = "other"
type = "passthrough"
target = "unrelated"
"#,
        )
        .unwrap();

        let models = [
            Model {
                model: "provider/fast".into(),
                selector: "a".into(),
                engine: Engine::Sglang,
            },
            Model {
                model: "provider/capable".into(),
                selector: "b".into(),
                engine: Engine::Sglang,
            },
            Model {
                model: "provider/unrelated".into(),
                selector: "c".into(),
                engine: Engine::Sglang,
            },
        ];
        let mut state = MetricsState::from_runner(&models, &runner);
        state.pools[0].load = Some(PoolLoad {
            sampled_at: Instant::now(),
            min_waiting: 6,
            max_waiting: 6,
            running: 0,
        });
        state.pools[1].load = None;
        state.pools[2].load = Some(PoolLoad {
            sampled_at: Instant::now(),
            min_waiting: 0,
            max_waiting: 0,
            running: 0,
        });
        let metrics = Metrics {
            state: Arc::new(Mutex::new(state)),
            poller: tokio::runtime::Runtime::new()
                .unwrap()
                .spawn(std::future::pending()),
        };

        let auto_route = runner.route("auto").unwrap();
        let other_route = runner.route("other").unwrap();

        // Destination `provider/capable` has `load = None`, so `provider/unrelated`'s idle
        // observation must NOT authorize spillover even though its provider ID matches the
        // destination's target name.
        let mut blocked = switchyard_runner::RoutingOutcome::route_to(
            "fast".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let g_blocked = metrics.track(auto_route, &mut blocked).unwrap();
        assert_eq!(blocked.selected_model_id().unwrap(), "fast");
        drop(g_blocked);

        // Once `provider/capable` is healthy, an active stream on `other` (`unrelated`) must
        // NOT consume `provider/capable`'s `max_capable_inflight = 1` allowance.
        metrics.state.lock().unwrap().pools[1].load = Some(PoolLoad {
            sampled_at: Instant::now(),
            min_waiting: 0,
            max_waiting: 0,
            running: 0,
        });
        let mut unrelated_out = switchyard_runner::RoutingOutcome::route_to(
            "unrelated".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let _unrelated_stream = metrics.track(other_route, &mut unrelated_out).unwrap();

        let mut spilled = switchyard_runner::RoutingOutcome::route_to(
            "fast".into(),
            vec![],
            switchyard_protocol::Request::default(),
        );
        let _spilled_stream = metrics.track(auto_route, &mut spilled).unwrap();
        assert_eq!(spilled.selected_model_id().unwrap(), "provider/unrelated");
    }
}
