"""Deterministic native lifetime/failure tests; no cluster or GPU required."""

import concurrent.futures
import gc
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hf3fs_py_batch_test as native


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = str(Path(self.temp.name) / "pages.bin")
        self.reader = native.Batch(self.path, 4096, 64, 8, True)
        self.writer = native.Batch(self.path, 4096, 64, 8, False)
        self.offsets = list(range(0, 512, 64))
        self.data = [bytearray([i + 1] * 64) for i in range(8)]
        self.assertEqual(
            self.writer.io(self.offsets, native.Buffers(self.data)), [64] * 8
        )

    def tearDown(self):
        for key in list(os.environ):
            if key.startswith("TEST_"):
                os.environ.pop(key)
        self.reader.close()
        self.writer.close()
        gc.collect()
        self.assertEqual(native.live_objects(), 0)
        self.temp.cleanup()

    def test_out_of_order_partial_completions(self):
        os.environ["TEST_WAIT_PARTIAL"] = "1"
        out = [bytearray(64) for _ in range(8)]
        self.assertEqual(self.reader.io(self.offsets, native.Buffers(out)), [64] * 8)
        self.assertEqual(out, self.data)

    def test_failed_read_does_not_copy_staging_bytes(self):
        os.environ["TEST_CQE_ERROR"] = "4"
        out = [bytearray([123] * 64) for _ in range(8)]
        result = self.reader.io(self.offsets, native.Buffers(out))
        self.assertLess(result[3], 0)
        self.assertEqual(out[3], bytearray([123] * 64))
        for i in range(8):
            if i != 3:
                self.assertEqual(out[i], self.data[i])

    def test_prepare_and_submit_failures_drain(self):
        for setting in ("TEST_PREP_FAIL", "TEST_SUBMIT_FAIL"):
            with self.subTest(setting=setting):
                os.environ[setting] = "3"
                out = [bytearray(64) for _ in range(8)]
                with self.assertRaises(RuntimeError):
                    self.reader.io(self.offsets, native.Buffers(out))
                os.environ.pop(setting)
                self.assertEqual(
                    self.reader.io(self.offsets, native.Buffers(out)), [64] * 8
                )
                self.assertEqual(out, self.data)

    def test_validate_entire_batch_before_io(self):
        for offsets, buffers in (
            ([0, 4096], [bytearray(64)] * 2),
            ([0], [bytearray(65)]),
            ([0], [bytes(64)]),
            ([0, 64], [bytearray(64)]),
        ):
            with self.assertRaises(RuntimeError):
                self.reader.io(offsets, native.Buffers(buffers))
        with self.assertRaises(RuntimeError):
            native.Buffers([memoryview(bytearray(128))[::2]])
        self.assertEqual(self.reader.io([], native.Buffers([])), [])
        out = [bytearray(64) for _ in range(8)]
        self.assertEqual(self.reader.io(self.offsets, native.Buffers(out)), [64] * 8)
        self.assertEqual(out, self.data)

    def test_exports_own_and_pin_python_buffer(self):
        page = bytearray(64)
        owner = native.Buffers([page])
        with self.assertRaises(BufferError):
            page.extend(b"x")
        self.reader.io([0], owner)
        self.assertEqual(page, self.data[0])
        del owner
        gc.collect()
        page.extend(b"x")
        # The exporter remains alive even when its last Python name is gone.
        owner = native.Buffers([bytearray(64)])
        self.assertEqual(self.reader.io([64], owner), [64])

    def test_concurrent_calls_and_idempotent_close(self):
        def read():
            out = [bytearray(64) for _ in range(8)]
            self.assertEqual(
                self.reader.io(self.offsets, native.Buffers(out)), [64] * 8
            )
            self.assertEqual(out, self.data)

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: read(), range(32)))
        self.writer.flush()
        self.reader.close()
        self.reader.close()
        with self.assertRaises(RuntimeError):
            self.reader.io([0], native.Buffers([bytearray(64)]))

    def test_padded_pages_zero_tail_and_reopen(self):
        path = self.path + ".padded"
        payload, io_bytes, stride = 224640, 225280, 262144
        offsets = [0, stride, 4 * stride]  # includes a 1 MiB boundary
        pages = [bytearray([i + 11] * payload) for i in range(3)]
        writer = native.Batch(path, 8 * stride, io_bytes, 4, False, payload)
        try:
            self.assertEqual(writer.io(offsets, native.Buffers(pages)), [payload] * 3)
            with open(path, "rb") as f:
                for off, page in zip(offsets, pages):
                    f.seek(off)
                    self.assertEqual(f.read(io_bytes), page + bytes(io_bytes - payload))
            # Reject the entire invalid batch, including a sub-page write.
            for offs, bufs in (([0, 1], pages[:2]), ([0], [bytearray(payload-1)]),
                               ([8 * stride - 4096], pages[:1])):
                with self.assertRaises(RuntimeError):
                    writer.io(offs, native.Buffers(bufs))
        finally:
            writer.close()
        reader = native.Batch(path, 8 * stride, io_bytes, 4, True, payload)
        try:
            out = [bytearray(payload) for _ in pages]
            self.assertEqual(reader.io(offsets, native.Buffers(out)), [payload] * 3)
            self.assertEqual(out, pages)
            os.environ["TEST_CQE_SHORT"] = str(payload)
            out = [bytearray([99] * payload) for _ in pages]
            self.assertTrue(all(r < 0 for r in reader.io(offsets, native.Buffers(out))))
            self.assertTrue(all(p == bytearray([99] * payload) for p in out))
        finally:
            reader.close()

    def test_padded_failed_submission_can_retry(self):
        path = self.path + ".padded"
        ring = native.Batch(path, 32768, 4096, 4, False, 4000)
        try:
            pages = native.Buffers([bytearray(4000)] * 4)
            for setting in ("TEST_PREP_FAIL", "TEST_SUBMIT_FAIL"):
                os.environ[setting] = "2"
                with self.assertRaises(RuntimeError):
                    ring.io([0, 4096, 8192, 12288], pages)
                del os.environ[setting]
                self.assertEqual(ring.io([0, 4096, 8192, 12288], pages), [4000] * 4)
        finally:
            ring.close()

    def test_existing_file_size_not_changed(self):
        with self.assertRaises(RuntimeError):
            native.Batch(self.path, 8192, 64, 8, True)
        self.assertEqual(Path(self.path).stat().st_size, 4096)


class PairedReadTests(unittest.TestCase):
    stride = 4096

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "pairs.bin"
        self.first = [bytes([slot + 1]) * 17 for slot in range(7)]
        self.second = [bytes([slot + 11]) * 9 for slot in range(7)]
        self.path.write_bytes(b"".join(
            (first + second).ljust(self.stride, b"\xff")
            for first, second in zip(self.first, self.second)
        ))
        # A ring entry holds two adjacent slots; a batch holds two entries.
        self.reader = native.Batch(str(self.path), self.path.stat().st_size, 2 * self.stride, 2, True, 0, True)
        self.addCleanup(self.reader.close)

    def read_slots(self, slots):
        first = [bytearray(len(self.first[0])) for _ in slots]
        second = [bytearray(len(self.second[0])) for _ in slots]
        count = self.reader.read_pairs(
            [slot * self.stride for slot in slots], native.Buffers(first), native.Buffers(second), self.stride
        )
        return count, first, second

    def test_scatter_consecutive_and_sparse_slots_across_batches(self):
        slots = [5, 6, 2, 0, 1, 4]
        with patch.dict(os.environ, TEST_WAIT_PARTIAL="1"):
            count, first, second = self.read_slots(slots)
        self.assertEqual(count, len(slots))
        self.assertEqual(first, [self.first[slot] for slot in slots])
        self.assertEqual(second, [self.second[slot] for slot in slots])
        self.assertEqual(self.read_slots([]), (0, [], []))

    def test_incomplete_extent_returns_prefix_and_can_retry(self):
        slots = [0, 1, 2, 3, 6]
        with patch.dict(os.environ, TEST_CQE_ERROR="2"):
            count, first, second = self.read_slots(slots)
        self.assertEqual(count, 2)
        self.assertEqual(first[:2], self.first[:2])
        self.assertEqual(second[:2], self.second[:2])
        self.assertEqual(first[2:], [bytes(17)] * 3)
        self.assertEqual(second[2:], [bytes(9)] * 3)
        # One complete slot's worth of bytes is still a short two-slot extent.
        with patch.dict(os.environ, TEST_CQE_SHORT=str(self.stride)):
            count, first, second = self.read_slots(slots)
        self.assertEqual(count, 0)
        self.assertEqual(first, [bytes(17)] * len(slots))
        self.assertEqual(second, [bytes(9)] * len(slots))
        self.assertEqual(self.read_slots(slots)[0], len(slots))

    def test_validate_paired_destinations_before_first_read(self):
        first = [bytearray(17), bytearray(17)]
        second = [bytearray(9), bytearray(9)]
        for offsets, fields, stride in (
            ([0, 1], second, self.stride),
            ([0, self.path.stat().st_size], second, self.stride),
            ([0, self.stride], second, self.stride - 1),
            ([0, self.stride], second[:1], self.stride),
            ([0, self.stride], [second[0], bytes(9)], self.stride),
            ([0, self.stride], [second[0], bytearray(10)], self.stride),
        ):
            with self.subTest(offsets=offsets, stride=stride), self.assertRaises(RuntimeError):
                self.reader.read_pairs(offsets, native.Buffers(first), native.Buffers(fields), stride)
        self.assertEqual(first, [bytes(17)] * 2)
        self.assertEqual(second, [bytes(9)] * 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
