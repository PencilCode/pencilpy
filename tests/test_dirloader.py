#!/usr/bin/env python3
"""Tests for pencilpy.dirloader: same results as the first (single-threaded,
locking) version, and no more stalls.

    python3 -I tests/test_dirloader.py
"""
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from pencilpy import dirloader                      # noqa: E402
import dirloader_v1_reference as v1                  # noqa: E402

REAL_STAT = os.stat


def write(path, text):
    with open(path, 'w') as f:
        f.write(text)


def make_dir(n, seed=1, dots=3, thumbs=True):
    root = tempfile.mkdtemp(prefix='dirloader-test-')
    rnd = random.Random(seed)
    base = 1700000000
    for i in range(n):
        name = 'u%05d' % i if i % 7 else 'ab%05d' % i
        p = os.path.join(root, name)
        if i % 3 == 0:
            os.mkdir(p)
        else:
            write(p, 'x' * rnd.randint(0, 50))
        # many ties and sub-second times
        t = base + rnd.choice([0, 0, 1, 5, 100, 100000]) + rnd.random() * (i % 2)
        os.utime(p, (t, t))
        if thumbs and i % 11 == 0:
            os.makedirs(os.path.join(root, '.thumb'), exist_ok=True)
            write(os.path.join(root, '.thumb', name + '.png'), 'png')
    for d in range(dots):
        write(os.path.join(root, '.dot%d' % d), 'd')
    return root


class slow_stat(object):
    """Add latency to stat calls under one directory, like a cold network disk."""

    def __init__(self, root, delay):
        self.root, self.delay = root, delay

    def __enter__(self):
        def slow(path, *a, **k):
            if isinstance(path, str) and path.startswith(self.root):
                time.sleep(self.delay)
            return REAL_STAT(path, *a, **k)
        self.p = mock.patch('os.stat', slow)
        self.p.start()
        return self

    def __exit__(self, *e):
        self.p.stop()


class Equivalence(unittest.TestCase):
    def check(self, n):
        root = make_dir(n)
        try:
            old = v1.DirLoader(root)
            self.assertTrue(old.rebuild())
            new = dirloader.DirLoader(root)
            self.assertTrue(new.rebuild())
            self.assertEqual(old.list, new.list)
            self.assertEqual(old.map, new.map)
            for prefix, count in [('', 12), ('u0', 12), ('ab0000', 5), ('u00010', 100),
                                  ('nosuch', 3), ('', 0), ('u00001', float('nan'))]:
                self.assertEqual(old.read_prefix(prefix, count), new.read_prefix(prefix, count))
            # one entry changes: both update the same way
            victim = old.list[len(old.list) // 2]['name']
            os.utime(os.path.join(root, victim), (1800000000.5, 1800000000.5))
            old.update(victim); new.update(victim)
            self.assertEqual(old.list, new.list)
            self.assertEqual(old.map, new.map)
            os.remove(os.path.join(root, victim)) if not os.path.isdir(os.path.join(root, victim)) else os.rmdir(os.path.join(root, victim))
            old.update(victim); new.update(victim)
            self.assertEqual(old.list, new.list)
            self.assertNotIn(victim, new.map)
            # escape attempts stay refused
            new.update('../x'); old.update('../x')
            self.assertEqual(old.list, new.list)
        finally:
            shutil.rmtree(root)

    def test_small_directory_read_inline(self):
        self.check(120)

    def test_large_directory_read_in_parallel(self):
        self.check(1500)


class NoStall(unittest.TestCase):
    def test_update_does_not_wait_for_a_rebuild(self):
        root = make_dir(600)
        try:
            dc = dirloader.DirLoader(root)
            with slow_stat(root, 0.04):
                t0 = time.time()
                dc.rebuild(wait=False)
                self.assertIsNotNone(dc.rebuilding)
                name = 'u00001'
                t1 = time.time()
                dc.update(name)                # one entry: about two stat calls
                took = time.time() - t1
                still_running = dc.rebuilding is not None
                self.assertTrue(still_running, 'rebuild finished before update returned')
                self.assertLess(took, 0.5)
                self.assertIn(name, dc.map)
                dc.rebuilding.done.wait(30)
            self.assertEqual(len(dc.list), 600)
        finally:
            shutil.rmtree(root)

    def test_waiting_caller_gets_a_partial_answer_after_the_time_limit(self):
        root = make_dir(600)
        try:
            dc = dirloader.DirLoader(root)
            dc.time_limit = 0.3
            with slow_stat(root, 0.04):
                t0 = time.time()
                job = None
                ok = dc.rebuild()
                took = time.time() - t0
                job = dc.rebuilding
                partial = len(dc.list)
                self.assertTrue(ok)
                self.assertLess(took, 1.5)
                self.assertIsNotNone(job, 'full rebuild should still be running')
                self.assertTrue(0 < partial < 600, 'partial list expected, got %d' % partial)
                job.done.wait(60)
            self.assertEqual(len(dc.list), 600)
            self.assertGreater(dc.rebuild_time, 0)
        finally:
            shutil.rmtree(root)

    def test_second_caller_shares_the_rebuild(self):
        root = make_dir(600)
        try:
            dc = dirloader.DirLoader(root)
            starts = []
            orig = dirloader._Rebuild.run

            def counting(self):
                starts.append(1)
                return orig(self)
            with mock.patch.object(dirloader._Rebuild, 'run', counting), slow_stat(root, 0.02):
                results = []
                ts = [threading.Thread(target=lambda: results.append(dc.rebuild())) for _ in range(5)]
                for t in ts: t.start()
                for t in ts: t.join(60)
            self.assertEqual(len(starts), 1)
            self.assertEqual(results, [True] * 5)
            self.assertEqual(len(dc.list), 600)
        finally:
            shutil.rmtree(root)

    def test_batch_time_limit_stops_a_runaway_rebuild(self):
        root = make_dir(600)
        try:
            dc = dirloader.DirLoader(root)
            dc.batch_time_limit = 0.2
            with slow_stat(root, 0.04):
                dc.rebuild(wait=False)
                job = dc.rebuilding
                self.assertTrue(job.done.wait(10), 'rebuild did not stop at its time limit')
            self.assertLess(len(dc.list), 600)
            self.assertIsNone(dc.rebuilding)
        finally:
            shutil.rmtree(root)

    def test_unreadable_directory_reports_failure(self):
        dc = dirloader.DirLoader('/nonexistent-directory-for-test')
        self.assertFalse(dc.rebuild())
        self.assertIsNone(dc.rebuilding)
        self.assertEqual(dc.list, [])

    def test_readers_and_updaters_during_rebuilds(self):
        root = make_dir(900)
        errors = []
        try:
            dc = dirloader.DirLoader(root)
            stop = threading.Event()

            def reader():
                try:
                    while not stop.is_set():
                        r = dc.read_prefix('u0', 12)
                        assert len(r) <= 12
                except Exception as e:     # pragma: no cover
                    errors.append(e)

            def updater():
                try:
                    i = 0
                    while not stop.is_set():
                        dc.update('u%05d' % (i % 900)); i += 1
                except Exception as e:     # pragma: no cover
                    errors.append(e)

            ts = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=updater) for _ in range(2)]
            for t in ts: t.start()
            for _ in range(6):
                dc.rebuild()
            stop.set()
            for t in ts: t.join(10)
            self.assertEqual(errors, [])
            ref = v1.DirLoader(root); ref.rebuild()
            self.assertEqual(sorted(r['name'] for r in dc.list), sorted(r['name'] for r in ref.list))
        finally:
            shutil.rmtree(root)


if __name__ == '__main__':
    unittest.main(verbosity=2)
