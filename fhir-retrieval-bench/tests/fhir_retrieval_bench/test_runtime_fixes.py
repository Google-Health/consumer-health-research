"""Regression tests for runtime crash fixes in fhir_retrieval_bench and ns_agent_adk."""

import datetime
import os
import unittest
from unittest import mock

import numpy as np

from fhir_retrieval_bench import config as bench_config
from fhir_retrieval_bench.strategies import embedding_csl
from fhir_retrieval_bench.utils import api as bench_api
from fhir_retrieval_bench.utils import embeddings as bench_embeddings
from ns_agent_adk import engine as ns_engine
from ns_agent_adk.config import config as ns_config
from ns_agent_adk.core import graph as ns_graph
from ns_agent_adk.core import linearizer as ns_linearizer
from ns_agent_adk.utils import embeddings as ns_embeddings


class TestRuntimeCrashFixes(unittest.TestCase):

  def test_embedding_csl_strategy_reuses_output_dir_and_allows_none(self):
    creds = bench_api.Credentials(genai_api_keys=["fake-key"])
    answer_cfg = bench_config.LLMConfig(model="gemini-2.5-flash", backend="public")
    emb_cfg = bench_config.EmbeddingConfig(
        model="gemini-embedding-001", backend="public"
    )

    with mock.patch("google.genai.Client"):
      # Default output_dir=None should not crash.
      s_none = embedding_csl.EmbeddingCSLStrategy(
          creds=creds, answer_config=answer_cfg, embedding_config=emb_cfg
      )
      self.assertIsNone(s_none.similarities_dir)

      # Repeated instantiation on the same output_dir should not crash.
      with mock.patch("os.path.join", side_effect=os.path.join):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
          s1 = embedding_csl.EmbeddingCSLStrategy(
              creds=creds,
              answer_config=answer_cfg,
              embedding_config=emb_cfg,
              output_dir=tmpdir,
          )
          s2 = embedding_csl.EmbeddingCSLStrategy(
              creds=creds,
              answer_config=answer_cfg,
              embedding_config=emb_cfg,
              output_dir=tmpdir,
          )
          self.assertTrue(os.path.isdir(s1.similarities_dir))
          self.assertEqual(s1.similarities_dir, s2.similarities_dir)

  def test_save_embedding_pool_bare_relative_filename(self):
    import tempfile

    pool = {"node1": np.array([1.0, 2.0], dtype=np.float32)}
    with tempfile.TemporaryDirectory() as tmpdir:
      cwd = os.getcwd()
      try:
        os.chdir(tmpdir)
        bench_embeddings.save_embedding_pool(pool, "bench_pool.parquet")
        ns_embeddings.save_embedding_pool(pool, "ns_pool.parquet")
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "bench_pool.parquet")))
        self.assertTrue(os.path.exists(os.path.join(tmpdir, "ns_pool.parquet")))
      finally:
        os.chdir(cwd)

  def test_graph_mixed_timestamped_and_untimestamped_encounters(self):
    bundle = {
        "entry": [
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc_dated",
                    "period": {"start": "2024-01-01T10:00:00Z"},
                }
            },
            {
                "resource": {
                    "resourceType": "Encounter",
                    "id": "enc_undated",
                }
            },
        ]
    }
    graph = ns_graph.ChronologicalHypergraph()
    graph.build_from_bundle(bundle)
    self.assertEqual(len(graph.spine), 2)

  def test_linearizer_naive_anchor_date_and_naive_time_range(self):
    graph = ns_graph.ChronologicalHypergraph()
    cfg = ns_config.Config()
    embedder = mock.MagicMock()
    embedder.embed.return_value = np.array([[1.0, 0.0]])
    embedder.similarity.return_value = 0.8
    cfg.get_embedder = mock.MagicMock(return_value=embedder)

    node = ns_graph.FHIRNode(
        id="obs1",
        resource_type="Observation",
        timestamp=datetime.datetime(2024, 1, 1, 12, 0, tzinfo=datetime.timezone.utc),
        data={"code": {"text": "Glucose"}},
    )
    graph.get_all_nodes = mock.MagicMock(return_value=[node])

    linearizer = ns_linearizer.CausalSaliencyLinearizer(
        graph, cfg, anchor_date=datetime.datetime(2024, 1, 2, 0, 0)
    )
    with mock.patch("ns_agent_adk.core.linearizer.temporal_parser") as mock_tp:
      mock_tr = mock.MagicMock()
      mock_tr.query_type = "between"
      mock_tr.start = datetime.datetime(2024, 1, 1, 0, 0)
      mock_tr.end = datetime.datetime(2024, 1, 2, 0, 0)
      mock_tr.anchor_event = None
      mock_tp.get_temporal_intent.return_value = mock_tr
      scores_between = linearizer.calculate_saliency("glucose between dates")
      self.assertIn("obs1", scores_between)

      mock_tr_recent = mock.MagicMock()
      mock_tr_recent.query_type = "recent"
      mock_tr_recent.anchor_event = None
      mock_tp.get_temporal_intent.return_value = mock_tr_recent
      scores_recent = linearizer.calculate_saliency("recent glucose")
      self.assertIn("obs1", scores_recent)

  def test_parse_events_handles_none_usage_fields(self):
    usage = mock.MagicMock()
    usage.prompt_token_count = None
    usage.total_token_count = None
    usage.candidates_token_count = None
    usage.thoughts_token_count = None

    event = mock.MagicMock()
    event.timestamp = 1.0
    event.author = "NeuroSymbolicAgent"
    event.content = mock.MagicMock(
        parts=[mock.MagicMock(text="ok", function_call=None, function_response=None)]
    )
    event.usage_metadata = usage

    stats = ns_engine.parse_events([event])
    self.assertEqual(len(stats["steps"]), 1)
    self.assertEqual(stats["steps"][0]["tokens_generated_this_step"], 0)
    self.assertEqual(stats["aggregate_summary"]["peak_cumulative_tokens"], 0)

  def test_anthropic_vertex_retry_preserves_system_and_rotates_keyring(self):
    seen_systems = []
    seen_projects = []

    def fake_create(**kwargs):
      seen_systems.append(kwargs.get("system"))
      seen_projects.append(backend._client._project)
      if len(seen_systems) == 1:
        raise RuntimeError("429 Too Many Requests")
      msg = mock.MagicMock()
      msg.content = [mock.MagicMock(text="ok")]
      return msg

    class FakeAnthropicVertex:

      def __init__(self, region, project_id):
        self._region = region
        self._project = project_id
        self.messages = mock.MagicMock()
        self.messages.create.side_effect = fake_create

    with (
        mock.patch("fhir_retrieval_bench.utils.api.AnthropicVertex", side_effect=FakeAnthropicVertex),
        mock.patch("time.sleep"),
    ):
      backend = bench_api.AnthropicVertexBackend([("proj1", "us-east5"), ("proj2", "europe-west1")])
      cfg = bench_config.LLMConfig(model="claude-sonnet-4-5", backend="vertex")
      out = backend.generate(cfg, "hello", extra_config={"system": "BE_SAFE"})

    self.assertEqual(out, "ok")
    self.assertEqual(seen_systems, ["BE_SAFE", "BE_SAFE"])
    self.assertEqual(seen_projects, ["proj1", "proj2"])


if __name__ == "__main__":
  unittest.main()
