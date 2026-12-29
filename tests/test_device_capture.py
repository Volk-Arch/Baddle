"""An older CUDA graph must not be finalized while recording a new one."""
import gc
from types import SimpleNamespace
from unittest import TestCase, mock

import torch

from house import device


class CaptureTests(TestCase):
    def test_collection_is_suspended_only_during_recording_even_on_failure(self):
        enabled = gc.isenabled()
        self.addCleanup(gc.enable if enabled else gc.disable)
        fake = mock.MagicMock()
        with mock.patch.object(device, "torch_device", return_value=(fake, torch.device("cuda"))):
            for automatic in (True, False):
                (gc.enable if automatic else gc.disable)()
                states = []

                def body(io):
                    states.append(gc.isenabled())
                    if len(states) == 2:
                        raise RuntimeError("failed recording")

                with self.assertRaisesRegex(RuntimeError, "failed recording"):
                    device.capture(SimpleNamespace(), body)
                self.assertEqual(states, [automatic, False])
                self.assertEqual(gc.isenabled(), automatic)

    def test_automatic_collection_of_old_graphs_between_real_captures(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self.addCleanup(gc.set_threshold, *gc.get_threshold())
        self.addCleanup(gc.enable if gc.isenabled() else gc.disable)
        gc.enable()
        gc.set_threshold(100, 5, 5)

        def body(io):
            # Allocate cyclic garbage to create collection opportunities.
            junk = [[] for _ in range(256)]
            junk.append(junk)
            if torch.cuda.is_current_stream_capturing():
                self.assertFalse(gc.isenabled())
            return io.x + 1

        for i in range(6):
            io = SimpleNamespace(x=torch.ones(32, device="cuda"))
            io.cycle = io
            device.capture(io, body)
            self.assertTrue(gc.isenabled())
            io.x.fill_(i)
            io.graph.replay()
            torch.testing.assert_close(io.out, torch.full_like(io.x, i + 1))
            del io
        gc.collect()
