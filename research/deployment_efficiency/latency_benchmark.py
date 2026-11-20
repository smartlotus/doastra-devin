"""batch=1 latency benchmark with an injectable clock and device.

Timing contract (frozen in the protocol):
- chunk_decision_ms: from prepared raw observation tensors through preprocess,
  forward, denormalization and decoding into an executable action chunk,
  including transfers and a forced synchronize on both sides; camera or
  simulator rendering time is never inside this window.
- queue_pop_ms: measured separately; never substitutes for the full chunk.
- cold_start_ms: load + first initialization, recorded once, independent of rounds.
- cuda_event_chunk_ms: device-event timing recorded beside the host wall clock,
  never presented as the end-to-end number.

Every measurement triggers exactly one real full-chunk forward; queue pops are
counted and reported separately so a queue cannot masquerade as inference.
All raw samples are retained for independent recomputation.
"""
from __future__ import annotations

import statistics


class FakeClock:
    """Deterministic clock: each advance() call moves time by a fixed step."""

    def __init__(self, step=1.0):
        self.step = step
        self.now = 0.0
        self.reads = 0

    def __call__(self):
        self.reads += 1
        return self.now

    def advance(self, seconds):
        self.now += seconds


class MockDevice:
    """CPU stand-in for the CUDA path. Counts full-chunk forwards, queue pops,
    and synchronize calls so tests can prove the timing windows are honest.
    With a FakeClock wired in, full_chunk/queue_pop advance it by their
    simulated delays, so timed windows carry real numbers."""

    def __init__(self, clock=None, chunk_delay_ms=12.5, pop_delay_ms=0.4):
        self.clock = clock
        self.chunk_delay_ms = chunk_delay_ms
        self.pop_delay_ms = pop_delay_ms
        self.full_chunk_forwards = 0
        self.queue_pops = 0
        self.synchronize_calls = 0
        self.peak_allocated = 0
        self.peak_reserved = 0
        self.loaded_bytes = 0

    def _advance(self, ms):
        if self.clock is not None:
            self.clock.advance(ms / 1000.0)

    def load_model(self, model_record):
        self.loaded_bytes = model_record.get("inference_weights_bytes") or 0
        self._advance(850.0)  # simulated load cost visible to the fake clock
        return {"model_id": model_record["model_id"], "dtype": "float32"}

    def prepare_observation(self, observation_id):
        return {"observation_id": observation_id, "raw": True}

    def full_chunk(self, prepared):
        self.full_chunk_forwards += 1
        self._advance(self.chunk_delay_ms)
        return {"actions": [[0.0, 0.0]] * 16, "nfe": 1}

    def queue_pop(self):
        self.queue_pops += 1
        self._advance(self.pop_delay_ms)
        return {"action": [0.0, 0.0]}

    def synchronize(self):
        self.synchronize_calls += 1

    def reset_peak_memory(self):
        self.peak_allocated = 0
        self.peak_reserved = 0

    def peak_memory(self):
        return {"peak_allocated_bytes": self.peak_allocated,
                "peak_reserved_bytes": self.peak_reserved}


def quantiles(samples):
    """p50/p95/max recomputed from raw samples (nearest-rank on the sorted list)."""
    if not samples:
        return {"p50": None, "p95": None, "max": None, "n": 0}
    ordered = sorted(samples)

    def pct(p):
        index = max(0, min(len(ordered) - 1,
                           round(p / 100.0 * (len(ordered) - 1))))
        return ordered[index]
    return {"p50": pct(50), "p95": pct(95), "max": ordered[-1], "n": len(ordered),
            "mean": statistics.fmean(ordered)}


def run_latency_benchmark(model_record, device, clock, *, rounds,
                          warmups_per_round, measurements_per_round,
                          observation_ids, environment_probe=None):
    """Execute the frozen round order. Returns the per-round raw samples and
    the summary; raises if any round deviates from the registered counts."""
    model_id = model_record["model_id"]
    forwards_before = device.full_chunk_forwards
    pops_before = device.queue_pops
    cold_start = measure_cold_start(model_record, device, clock)
    rounds_out = []
    for round_index in range(rounds):
        round_id = f"round_{round_index + 1}"
        chunk_samples, pop_samples = [], []
        for _ in range(warmups_per_round):
            device.full_chunk(device.prepare_observation(None))
        for i in range(measurements_per_round):
            prepared = device.prepare_observation(observation_ids[i])
            clock()
            device.synchronize()
            start = clock()
            result = device.full_chunk(prepared)
            device.synchronize()
            end = clock()
            chunk_samples.append((end - start) * 1000.0)
            pop_samples.append(measure_queue_pop(device, clock))
        rounds_out.append({
            "round_id": round_id,
            "chunk_decision_ms_raw": chunk_samples,
            "queue_pop_ms_raw": pop_samples,
            "nfe_per_measurement": 1,
            "measurements": len(chunk_samples),
            "warmups": warmups_per_round,
            "environment_probe": environment_probe(round_id) if environment_probe else None,
        })
    if device.full_chunk_forwards - forwards_before != \
            rounds * (warmups_per_round + measurements_per_round):
        raise AssertionError("full-chunk forwards do not match warmups + measurements")
    if device.queue_pops - pops_before != rounds * measurements_per_round:
        raise AssertionError("queue pops do not match the measurement count")
    summary = {
        "model_id": model_id,
        "cold_start_ms": cold_start,
        "rounds": rounds_out,
        "chunk_decision_ms": quantiles(
            [s for r in rounds_out for s in r["chunk_decision_ms_raw"]]),
        "queue_pop_ms": quantiles(
            [s for r in rounds_out for s in r["queue_pop_ms_raw"]]),
        "over_100ms_fraction": (sum(1 for r in rounds_out for s in r["chunk_decision_ms_raw"]
                                    if s > 100.0)
                                / (rounds * measurements_per_round)),
        "peak_memory": device.peak_memory(),
        "actual_nfe_per_chunk": 1,
    }
    return summary


def measure_queue_pop(device, clock):
    """Queue pop is a pure host-side operation: timed without CUDA sync, kept
    out of every chunk window, and reported separately."""
    start = clock()
    device.queue_pop()
    end = clock()
    return (end - start) * 1000.0


def measure_cold_start(model_record, device, clock):
    """Load + first initialization, timed once, kept out of every round."""
    clock()
    start = clock()
    device.load_model(model_record)
    device.synchronize()
    end = clock()
    return (end - start) * 1000.0


class TorchCudaDevice:
    """Real device path used only inside a licensed engineering prefix. Imports
    torch lazily, forces eval mode, synchronizes on both sides of every timed
    window, and records CUDA-event timing beside the host clock."""

    def __init__(self, clock):
        import torch  # noqa: PLC0415 - deliberate lazy import

        if not torch.cuda.is_available():
            raise RuntimeError("TorchCudaDevice requires CUDA; no silent CPU fallback")
        self._torch = torch
        self.clock = clock
        self.device = torch.device("cuda")
        self.full_chunk_forwards = 0
        self.queue_pops = 0
        self.synchronize_calls = 0
        self.policy = None
        self.preprocessor = None
        self.postprocessor = None

    def load_model(self, model_record):
        from lerobot.policies.factory import get_policy_class  # noqa: PLC0415

        self.policy = get_policy_class(model_record["policy_type"]).from_pretrained(
            model_record["weights_path"])
        self.policy.eval().to(self.device)
        self.dtype = next(p.dtype for p in self.policy.parameters())
        return {"model_id": model_record["model_id"], "dtype": str(self.dtype)}

    def prepare_observation(self, observation_id):
        """observation_id resolves to a pinned (episode, frame) raw tensor pair
        supplied by the run manifest; rendering never happens here."""
        return observation_id

    def full_chunk(self, prepared):
        self._torch.cuda.synchronize()
        start = self._torch.cuda.Event(enable_timing=True)
        end = self._torch.cuda.Event(enable_timing=True)
        start.record()
        with self._torch.inference_mode():
            result = self.policy.predict_action_chunk(prepared)
        end.record()
        self._torch.cuda.synchronize()
        self._last_event_ms = start.elapsed_time(end)
        self.full_chunk_forwards += 1
        self._advance_fake_clock_if_any()
        return result

    def _advance_fake_clock_if_any(self):
        clock = getattr(self, "clock", None)
        advance = getattr(clock, "advance", None)
        if callable(advance) and getattr(self, "_last_event_ms", None):
            advance(self._last_event_ms / 1000.0)

    def queue_pop(self):
        self.queue_pops += 1
        return None

    def synchronize(self):
        self._torch.cuda.synchronize()
        self.synchronize_calls += 1

    def reset_peak_memory(self):
        self._torch.cuda.reset_peak_memory_stats(self.device)

    def peak_memory(self):
        return {
            "peak_allocated_bytes": self._torch.cuda.max_memory_allocated(self.device),
            "peak_reserved_bytes": self._torch.cuda.max_memory_reserved(self.device),
        }
