import unittest

from generated import parameter_server_pb2 as ps_pb2
from tests.helpers import NodeTestCase
from types_ps import Values


class TestParameterServer(NodeTestCase):
    def test_absent_keys_return_initial_zeros(self):
        task = self.worker_node.pull([900, 901])
        response = task.wait()
        self.assertIsInstance(response, Values)
        self.assertEqual(response.keys, [900, 901])
        self.assertEqual(response.data, [0.0, 0.0])
        self.assertEqual(response.width, 1)

    def test_concurrent_pushes(self):
        target = (10, 12)
        task1 = self.worker_node.push(target, [1.0, 2.0])
        task2 = self.worker_node.push(target, [3.0, 4.0])
        ack1 = task1.wait()
        ack2 = task2.wait()

        self.assertIn("clock", ack1)
        self.assertIn("clock", ack2)

        res = self.worker_node.pull(target).wait()
        self.assertIsInstance(res, Values)
        self.assertEqual(res.keys, [10, 11])
        self.assertEqual(res.data, [-4.0, -6.0])
        self.assertEqual(res.width, 1)

    def test_key_targets_agreement(self):
        gradients = [1.0, 2.0, 3.0, 4.0]
        key_range = (20, 24)
        key_list = [20, 21, 22, 23]

        # Push using a KeyRange
        _ = self.worker_node.push(key_range, gradients).wait()
        # Pull using a KeyRange
        pull_by_range = self.worker_node.pull(key_range).wait()
        # Pull using a KeyList         
        pull_by_list = self.worker_node.pull(key_list).wait()

        self.assertEqual(pull_by_list.keys, key_list)
        self.assertEqual(pull_by_range.keys, key_list)
        self.assertEqual(pull_by_list.data, pull_by_range.data)
        self.assertEqual(pull_by_list.data, [-1.0, -2.0, -3.0, -4.0])
        self.assertEqual(pull_by_list.width, pull_by_range.width)

        # New Push with KeyList
        _ = self.worker_node.push(key_list, [0.5, 0.5, 0.5, 0.5]).wait()
        # New Pull with KeyRange
        after_list_push_range_pull = self.worker_node.pull(key_range).wait()
        # New Pull with KeyList
        after_list_push_list_pull = self.worker_node.pull(key_list).wait()

        self.assertEqual(
            after_list_push_range_pull.data,
            after_list_push_list_pull.data,
        )
        self.assertEqual(
            after_list_push_list_pull.data,
            [-1.5, -2.5, -3.5, -4.5],
        )

    def test_dependencies_are_honoured(self):
        target = (10, 12)
        task1 = self.worker_node.push(target, [1.0, 2.0])

        opts1 = ps_pb2.CallOptions(dependencies=[task1.task_id])
        task2 = self.worker_node.push(target, [3.0, 4.0], opts=opts1)

        opts2 = ps_pb2.CallOptions(dependencies=[task2.task_id])
        dependent_pull = self.worker_node.pull(target, opts=opts2)

        res = dependent_pull.wait()
        self.assertEqual(res.keys, [10, 11])
        self.assertEqual(res.data, [-4.0, -6.0])

    def test_missing_dependency_raises(self):
        missing_dep = ps_pb2.TaskId(
            worker_id=ps_pb2.WorkerId(uid=self.worker_id),
            uid=9999,
        )
        opts = ps_pb2.CallOptions(dependencies=[missing_dep])

        task = self.worker_node.push([10], [1.0], opts=opts)
        with self.assertRaises(Exception) as ctx:
            task.wait()
        self.assertIn("DEPENDENCY_FAILED", str(ctx.exception))

    def test_failed_dependency_raises(self):
        bad_push = self.worker_node.push([500], [1.0])

        with self.assertRaises(Exception):
            bad_push.wait()

        opts = ps_pb2.CallOptions(dependencies=[bad_push.task_id])

        dependent_push = self.worker_node.push([10], [2.0], opts=opts)

        with self.assertRaises(Exception) as ctx:
            dependent_push.wait()

        self.assertIn("DEPENDENCY_FAILED", str(ctx.exception))

    def test_not_owner_raises(self):
        task = self.worker_node.push([100], [1.0])
        with self.assertRaises(Exception) as ctx:
            task.wait()
        self.assertIn("NOT_OWNER", str(ctx.exception))

    def test_invalid_argument_raises(self):
        task = self.worker_node.push([10, 11], [1.0])
        with self.assertRaises(Exception) as ctx:
            task.wait()
        self.assertIn("INVALID_ARGUMENT", str(ctx.exception))

if __name__ == "__main__":
    unittest.main()

