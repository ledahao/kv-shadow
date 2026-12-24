"""Hardware restrictions are local. All device and engine probes below are synthetic."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from kvshadow import agent, hardware, tier
from kvshadow.blocks import Writer
from kvshadow.cold import local_nvme, scan
from kvshadow.nvme.arena import Arena


class Hardware(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        hardware.host.cache_clear()
        self.addCleanup(hardware.host.cache_clear)

    def test_names(self):
        for name in ("4xGB10", "dsgb10_rank", "DGX Spark", "NVIDIA GB10", "dgx-spark-4"):
            self.assertTrue(hardware.is_gb10(name))
        for name in ("NVIDIA GB100", "NVIDIA GB200", "RTX PRO 6000", "Spark", None):
            self.assertFalse(hardware.is_gb10(name))

    @patch("kvshadow.hardware.MODEL_FILES", ())
    @patch("sys.platform", "linux")
    @patch("platform.machine", return_value="aarch64")
    def test_arm64_hidden_gpu_is_not_classified_as_gb10(self, _):
        for output, expected in (
            ("\n", "unknown_arm64"),
            ("[N/A]\n", "unknown_arm64"),
            ("NVIDIA H100 80GB HBM3\n", "other"),
            ("NVIDIA GB100\nNVIDIA GB10\n", "gb10"),
        ):
            hardware.host.cache_clear()
            with patch("subprocess.check_output", return_value=output):
                self.assertEqual(hardware.host(), expected)
        hardware.host.cache_clear()
        with patch("subprocess.check_output", side_effect=subprocess.TimeoutExpired("probe", 2)):
            self.assertEqual(hardware.host(), "unknown_arm64")
            with self.assertRaisesRegex(ValueError, "native NVMe only"):
                hardware.require_tier(hardware.host())

    def test_device_tree(self):
        model = self.root / "model"
        model.write_bytes(b"nvidia,dgx-spark\0")
        with patch.object(hardware, "MODEL_FILES", [model]), patch.object(hardware, "gpu_names") as smi:
            self.assertEqual(hardware.host(), "gb10")
            smi.assert_not_called()

    @patch.dict(os.environ, KV_SHADOW_HARDWARE="gb10")
    def test_no_kv_allocations_or_hints(self):
        for make in (
            lambda: tier.Tier(self.root / "hot", 1, 4096),
            lambda: Arena(self.root, 4096, "example"),
            lambda: Writer(None, 1024, bytes),
            lambda: agent.profile(self.root, "v1", "test", "warm", 10),
        ):
            with self.assertRaisesRegex(ValueError, "native NVMe only"):
                make()
        self.assertFalse(tier.hint(self.root / "hot", "a" * 64, 100))
        self.assertFalse(agent.hint(self.root / "socket", 1, 1, 100, 100, 10, 1))
        self.assertEqual(list(self.root.iterdir()), [])

    @patch.dict(os.environ, KV_SHADOW_HARDWARE="gb10")
    def test_vllm_guard_precedes_engine_initialization(self):
        class FailIfStarted:
            def __init__(self, *args, **kwargs):
                raise AssertionError("engine constructor called")

        mock = SimpleNamespace(FileSystemTierManager=FailIfStarted, LookupResult=None,
                               _JobRecord=None, KVConnectorBase_V1=FailIfStarted,
                               KVConnectorMetadata=object, KVConnectorRole=None,
                               gpu_sync_allowed=None, load=None, save=None)
        modules = {name: mock for name in (
            "torch", "safetensors.torch", "vllm.utils.gpu_sync_debug",
            "vllm.v1.kv_offload.tiering.fs.manager",
            "vllm.distributed.kv_transfer.kv_connector.v1.base",
        )}
        with patch.dict(sys.modules, modules):
            from kvshadow.connector import ShadowConnector
            from kvshadow.nvme.plugin import KVShadow
            from kvshadow.v2 import BlockConnector

            for ctor in (ShadowConnector, BlockConnector, KVShadow):
                with self.assertRaisesRegex(ValueError, "native NVMe only"):
                    ctor(None, None) if ctor is KVShadow else ctor(None, None, None)

    @unittest.skipUnless(sys.platform == "linux", "Linux sysfs")
    def test_pcie_backing_requires_transport_evidence(self):
        device = os.makedev(259, 1)
        link = self.root / "dev/block/259:1"
        link.parent.mkdir(parents=True)
        block = self.root / "nvme0n1p2"
        block.mkdir()
        link.symlink_to(block)
        self.assertIsNone(local_nvme(device, self.root))
        transport = self.root / "class/nvme/nvme0/transport"
        transport.parent.mkdir(parents=True)
        transport.write_text("tcp\n")
        self.assertFalse(local_nvme(device, self.root))
        transport.write_text("pcie\n")
        self.assertTrue(local_nvme(device, self.root))

    def test_log_boundary_does_not_invent_io(self):
        log = self.root / "rank0"
        line = b"serve: session a back from disk: 123 MiB, 200 positions, in 4 ms\n"
        log.write_bytes(b"x" * 65536 + line + line + line[:-1])
        self.assertEqual(scan(log)["Restores"], 1)
        self.assertEqual(scan(log, len(line) * 2 - 1)["Restores"], 1)
        self.assertEqual(scan(log, len(line) * 2 - 2)["Restores"], 0)
        self.assertTrue(scan(log, 64)["Partial"])
