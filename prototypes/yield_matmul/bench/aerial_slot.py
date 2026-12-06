"""A real 5G NR uplink slot as the high-priority work: the PUSCH receiver of NVIDIA
cuPHY (channel estimation, equalization, soft demapping, LDPC decoding, CRC), driven
through pyAerial on the slot stream.

Drop-in for ``run_stage1b.Slot``: ``launch()``, ``after()``, ``ev``, ``stream``,
``alone_us``. Needs pyAerial (NVIDIA Aerial CUDA-Accelerated RAN, built for this GPU)
in the same process as torch, so both share the device's primary context.

Per slot, as in a gNB, cuPHY's dynamic setup (phases 1 and 2, about 0.3 ms of CPU; it
ends with a sync of the slot stream only) runs on the host before the slot, and the slot
itself is ``run_pusch_rx`` on the slot stream (``launch``). The slot's configuration does
not change, so the parameter objects are built once (in a gNB they come from the MAC each
slot, in C++). With ``threaded=True`` the setup runs on a worker thread right after the
previous slot, so the scheduler thread is not held. That needs a small patch to pyAerial's
PUSCH binding (see the README): ``run_pusch_rx`` releases the GIL, and a new
``resetup_pusch_rx`` re-runs setup phases 1 and 2 on the already converted parameters
without the GIL; without the patch the setup holds the GIL (and runs much slower next to
a scheduler thread that spins). HARQ buffers are
allocated once. Every slot's transport block is checked (CRC flag and bytes) after its
event completes, so a co-location run also reports decode failures.
"""
import time

import cupy as cp
import cupyx
import cuda.bindings.runtime as cudart
import numpy as np
import torch
from aerial.phy5g.config import (AerialPdschTxConfig, AerialPuschRxConfig, PdschConfig,
                                 PdschCwConfig, PdschUeConfig, PuschConfig, PuschUeConfig)
from aerial.phy5g.ldpc import get_mcs, get_tb_size, random_tb
from aerial.phy5g.pdsch import PdschTxPipelineFactory
from aerial.phy5g.pusch import PuschRxPipelineFactory
from aerial.phy5g.pusch import pusch_rx as prx
from aerial.pycuphy.types import PuschLdpcKernelLaunch
from aerial.pycuphy.util import get_pusch_dyn_prms_phase_2
from aerial.util.cuda import CudaStream

CELL, RNTI, START_SYM, N_SYM = 41, 1234, 2, 12
DMRS_SYMS = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]


class TorchStream(CudaStream):
    """pyAerial's stream wrapper around an existing torch stream (not owned)."""

    def __init__(self, s):                       # noqa: D107  (no cudaStreamCreate)
        self._cupy_stream = None
        self._handle = cudart.cudaStream_t(s.cuda_stream)
        self._keep = s

    def __del__(self):
        self._handle = None


class AerialSlot:
    """One uplink slot: 100 MHz (273 PRBs, 30 kHz), ``rx`` antennas, ``layers`` layers."""

    def __init__(self, stream, rx=4, layers=1, mcs=27, prbs=273, snr_db=30.0, seed=0,
                 threaded=True):
        self.stream = stream
        self.cs = TorchStream(stream)
        self.ev = torch.cuda.Event()
        ports = (1 << layers) - 1
        mod, rate = get_mcs(mcs, 1)
        self.tb_bytes = get_tb_size(mod_order=mod, code_rate=rate, dmrs_syms=DMRS_SYMS,
                                    num_prbs=prbs, start_sym=START_SYM, num_symbols=N_SYM,
                                    num_layers=layers) // 8
        self.cfg = dict(rx=rx, layers=layers, mcs=mcs, prbs=prbs, mod_order=mod,
                        tb_bytes=self.tb_bytes, snr_db=snr_db, threaded=threaded)
        self.cfg["gil_free_setup"] = None
        pusch = [PuschConfig(
            ue_configs=[PuschUeConfig(scid=0, layers=layers, dmrs_ports=ports, rnti=RNTI,
                                      data_scid=0, mcs_table=0, mcs_index=mcs,
                                      code_rate=int(rate * 10), mod_order=mod,
                                      tb_size=self.tb_bytes)],
            num_dmrs_cdm_grps_no_data=2, dmrs_scrm_id=CELL, start_prb=0, num_prbs=prbs,
            dmrs_syms=DMRS_SYMS, dmrs_max_len=1, dmrs_add_ln_pos=0, start_sym=START_SYM,
            num_symbols=N_SYM)]
        self.rxp = PuschRxPipelineFactory().create(
            AerialPuschRxConfig(cell_id=CELL, num_rx_ant=rx, enable_pusch_tdi=1,
                                eq_coeff_algo=1,
                                ldpc_kernel_launch=PuschLdpcKernelLaunch
                                .PUSCH_RX_LDPC_STREAM_SEQUENTIAL),
            self.cs)
        self.y, self.tb = self._received_slot(layers, mod, rate, mcs, prbs, ports, rx,
                                              snr_db, seed)
        # the setup parameters, built once (phase 1, then phase 2 with the HARQ buffer)
        self.p1 = prx._pusch_config_to_cuphy(cuda_stream=self.cs, rx_data=[self.y], slot=0,
                                             pusch_configs=pusch)
        # outputs in pinned memory: cuPHY copies them to the host at the end of a run,
        # and a copy to pageable memory makes run_pusch_rx wait for the GPU
        self._pinned = {}
        for f, v in self.p1.dataOut._asdict().items():
            if isinstance(v, np.ndarray) and v.size:
                pv = cupyx.empty_pinned(v.shape, dtype=v.dtype)
                pv[...] = v
                self._pinned[f] = pv
        self.p1 = self.p1._replace(dataOut=self.p1.dataOut._replace(**self._pinned))
        self.rxp.pusch_pipeline.setup_pusch_rx(self.p1)
        self.hlen = int(self.p1.dataOut.harqBufferSizeInBytes[0])
        self.hbuf = cudart.cudaMalloc(self.hlen)[1]
        self.p2 = get_pusch_dyn_prms_phase_2(self.p1, [self.hbuf])
        self.hbuf_int = int(self.hbuf)
        self.ready, self.pending = False, False
        self.primed = False
        pl = self.rxp.pusch_pipeline
        self.fast = hasattr(pl, "resetup_pusch_rx")
        self.native = threaded and hasattr(pl, "resetup_pusch_rx_async")
        self.cfg["setup"] = "native_thread" if self.native else "inline"
        self.crc_fail = self.byte_fail = self.checked = 0
        self.late_setup = 0
        self.setup_us, self.hist, self.cur = [], [], None
        self.ev0 = torch.cuda.Event(enable_timing=True)
        self.ev = torch.cuda.Event(enable_timing=True)
        self.prepare()                          # the first setup converts the parameters
        self.ready = True
        ts = []
        for _ in range(60):
            self.after()
            if self.native:
                pl.wait_setup()                  # time the slot, not its setup
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record(stream)
            self.launch()
            e.record(stream)
            e.synchronize()
            ts.append(s.elapsed_time(e) * 1e3)
        self.alone_us = float(np.median(ts[10:]))
        self.after()
        self.prepare_us = float(np.median(self.setup_us[10:]))
        if self.crc_fail or self.byte_fail:
            raise RuntimeError(f"cuPHY slot does not decode alone: {self.stats()}")
        self.reset_counts()

    def _received_slot(self, layers, mod, rate, mcs, prbs, ports, rx, snr_db, seed):
        """A transport block through the cuPHY transmitter, an 8-tap Rayleigh channel
        per antenna pair and AWGN (fixed, so every slot decodes the same block)."""
        tx = PdschTxPipelineFactory().create(
            AerialPdschTxConfig(cell_id=CELL, num_tx_ant=layers), self.cs)
        pdsch = PdschConfig(
            ue_configs=[PdschUeConfig(
                cw_configs=[PdschCwConfig(mcs_table=0, mcs_index=mcs,
                                          code_rate=int(rate * 10), mod_order=mod)],
                scid=0, dmrs_scrm_id=CELL, layers=layers, dmrs_ports=ports, rnti=RNTI,
                data_scid=0, precoding_matrix=None)],
            num_dmrs_cdm_grps_no_data=2, start_prb=0, num_prbs=prbs, dmrs_syms=DMRS_SYMS,
            start_sym=START_SYM, num_symbols=N_SYM)
        rng = np.random.default_rng(seed)
        tb = random_tb(mod_order=mod, code_rate=rate, dmrs_syms=DMRS_SYMS, num_prbs=prbs,
                       start_sym=START_SYM, num_symbols=N_SYM, num_layers=layers)
        x = cp.asnumpy(tx(slot=0, tb_inputs=[cp.array(tb, dtype=cp.uint8, order="F")],
                          config=[pdsch]))            # (n_sc, n_sym, n_tx)
        self.stream.synchronize()
        n_sc, _, n_tx = x.shape
        taps = rng.standard_normal((rx, n_tx, 8)) + 1j * rng.standard_normal((rx, n_tx, 8))
        taps *= np.exp(-np.arange(8) / 2.0) / np.sqrt(2 * 8)
        h = np.fft.fft(taps, n=n_sc, axis=-1)
        y = np.einsum("rts,sxt->sxr", h, x)
        sd = np.sqrt(np.mean(np.abs(y) ** 2) / 10 ** (snr_db / 10) / 2)
        y += sd * (rng.standard_normal(y.shape) + 1j * rng.standard_normal(y.shape))
        with self.cs:
            yd = cp.array(y.astype(np.complex64), order="F")
        self.stream.synchronize()
        return yd, np.asarray(tb, dtype=np.uint8)

    def prepare(self):
        """cuPHY's host-side dynamic setup for the next slot (phases 1 and 2), inline."""
        t0 = time.perf_counter()
        pl = self.rxp.pusch_pipeline
        cudart.cudaMemsetAsync(self.hbuf, 0, self.hlen, self.cs.handle)
        if self.fast and self.primed:
            pl.resetup_pusch_rx()                 # phases 1 and 2 in C++, GIL released
        else:
            pl.setup_pusch_rx(self.p1)
            pl.setup_pusch_rx(self.p2)
            self.primed = True
        self.setup_us.append((time.perf_counter() - t0) * 1e6)

    def after(self, r=None, t_done=None):
        """Between slots: check the finished slot (and log its timeline), then start the
        next one's setup (on the native thread, or inline)."""
        if self.pending:
            self.check()
            self.pending = False
            c = self.cur
            c["gpu_us"] = self.ev0.elapsed_time(self.ev) * 1e3
            if r is not None:
                c["late_us"] = (c["t_call"] - r) / 1e3
                c["resp_us"] = (t_done - r) / 1e3
                c["done_after_ret_us"] = (t_done - c["t_ret"]) / 1e3
            del c["t_call"], c["t_ret"]
            self.hist.append(c)
        if self.ready:
            return
        self.ready = True
        if self.native:
            self.rxp.pusch_pipeline.resetup_pusch_rx_async(self.hbuf_int, self.hlen)
        else:
            self.prepare()

    def launch(self):
        t_call = time.perf_counter_ns()
        if not self.ready:
            self.after()
        w0 = time.perf_counter_ns()
        if self.native:
            self.setup_us.append(self.rxp.pusch_pipeline.wait_setup())
        w = (time.perf_counter_ns() - w0) / 1e3
        if w > 5.0:
            self.late_setup += 1               # the slot waited for its setup
        self.ev0.record(self.stream)
        self.rxp.pusch_pipeline.run_pusch_rx()
        self.ev.record(self.stream)
        t_ret = time.perf_counter_ns()
        self.cur = dict(t_call=t_call, t_ret=t_ret, setup_wait_us=w,
                        run_call_us=(t_ret - w0) / 1e3 - w)
        self.ready, self.pending = False, True

    def finish(self):
        """After ``ev`` completed: check the slot (no timeline; the caller has GPU stamps)."""
        self.check()
        self.pending = False

    def check(self):
        """After ``ev`` completed: did the last slot decode its transport block?"""
        o = self.p2.dataOut
        self.checked += 1
        self.crc_fail += int(np.asarray(o.tbCrcs)[0]) != 0
        self.byte_fail += not np.array_equal(
            np.asarray(o.tbPayloads)[:self.tb_bytes], self.tb)
        # poison the outputs: every slot carries the same block, so a copy that had not
        # landed yet would otherwise pass on the last slot's bytes
        np.asarray(o.tbCrcs)[...] = 1
        np.asarray(o.tbPayloads)[:self.tb_bytes] = ~self.tb

    def reset_counts(self):
        self.crc_fail = self.byte_fail = self.checked = self.late_setup = 0
        self.setup_us, self.hist = [], []

    def stats(self):
        su = self.setup_us or [0.0]
        out = dict(slot_kind="cuphy_pusch", **self.cfg, slots_checked=self.checked,
                   crc_fail=self.crc_fail, byte_fail=self.byte_fail,
                   slots_waiting_for_setup=self.late_setup,
                   setup_host_us=dict(p50=float(np.percentile(su, 50)),
                                      p99=float(np.percentile(su, 99)),
                                      max=float(np.max(su))),
                   prepare_host_us=getattr(self, "prepare_us", None))
        h = [c for c in self.hist if "resp_us" in c]
        if h:
            for k in ("late_us", "setup_wait_us", "run_call_us", "gpu_us",
                      "done_after_ret_us", "resp_us"):
                v = [c[k] for c in h]
                out[f"timeline_{k}"] = dict(p50=float(np.percentile(v, 50)),
                                           p99=float(np.percentile(v, 99)),
                                           max=float(np.max(v)))
            slow = sorted(range(len(h)), key=lambda i: -h[i]["resp_us"])[:40]
            out["slowest"] = [dict(slot=i, **{k: round(v, 1) for k, v in h[i].items()})
                              for i in sorted(slow)]
        return out
