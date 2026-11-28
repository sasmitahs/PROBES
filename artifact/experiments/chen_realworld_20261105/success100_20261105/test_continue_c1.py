import unittest

import continue_c1 as continuation


class StopTests(unittest.TestCase):
    def test_grid_is_c1_only(self):
        cells = continuation.cells()
        self.assertEqual(len(cells), 72)
        self.assertEqual(len(set(cells)), 72)
        self.assertEqual({cell[3] for cell in cells}, {'appendix_c1'})

    def test_failed_attempts_and_resume(self):
        visited = []

        def produce(repeat):
            visited.append(repeat)
            return dict(repeat=repeat, outcome=dict(status='success' if repeat % 2 else 'failure'))

        first, attempts, successes = continuation.collect_chunk(0, 0, produce, target=3, limit=3)
        self.assertEqual((attempts, successes), (3, 1))
        second, attempts, successes = continuation.collect_chunk(attempts, successes, produce, target=3)
        self.assertEqual((attempts, successes), (6, 3))
        self.assertEqual(visited, list(range(6)))
        self.assertEqual(len(first+second), 6)
        self.assertEqual(continuation.collect_chunk(attempts, successes, produce, target=3), ([], 6, 3))

    def test_gap_and_post_target_rejected(self):
        record = dict(repeat=2, outcome=dict(status='success'))
        with self.assertRaises(ValueError):
            continuation.advance(1, 0, record)
        with self.assertRaises(ValueError):
            continuation.advance(2, 100, record)


if __name__ == '__main__':
    unittest.main()